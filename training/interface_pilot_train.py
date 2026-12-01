"""Run the pinned, target-normalized interface-replay pilot on CUDA."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

from training.sampler_control import deterministic_runtime, tensor_digest, warm_start

import torch

from config import TrainConfig
from evals.evidence import file_sha256
from evals.format_probe_run import BASE_SHA
from model import GPT, GPTConfig
from train import atomic_save, lr_for
from training.function_window_pilot import initialize_optimizer
from training.interface_pilot_rehearsal import (
    ARMS, ATTEMPTS, BATCH, CONTEXT, EXPECTED_TARGETS, MODEL_SEED, PAIRS_SHA, PLAN_SHA,
    load_batches, summarize,
)

REHEARSAL_SHA = "c1a7d7ec166ec5ee120c3ea33a04bee8a649b0693cae104e20d050c3e8156580"
TIME_LIMIT = 1200


def recipe(model):
    cfg = model.cfg
    return TrainConfig(block_size=CONTEXT, n_layer=cfg.n_layer, n_head=cfg.n_head,
                       n_embd=cfg.n_embd, dropout=cfg.dropout, vocab_size=cfg.vocab_size,
                       tokenizer="bpe_code", batch_size=BATCH, grad_accum_steps=1,
                       learning_rate=1e-5, min_lr_ratio=0.1, lr_schedule="cosine",
                       max_iters=ATTEMPTS, lr_decay_iters=ATTEMPTS - 1, warmup_iters=2,
                       beta2=0.95, weight_decay=0.1, grad_clip=1.0, seed=MODEL_SEED)


def checked_update(model, optimizer, scaler, autocast, x, y, *, grad_clip):
    if not bool(y.ne(-100).any()):
        raise ValueError("empty target batch")
    optimizer.zero_grad(set_to_none=True)
    with autocast():
        # GPT flattens the batch and uses cross-entropy with ignore_index=-100.
        # The resulting mean weights each visible target once across all rows.
        _, loss = model(x, y)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("nonfinite pilot loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    if not bool(torch.isfinite(norm)):
        raise RuntimeError("nonfinite pilot gradient")
    previous = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < previous:
        raise RuntimeError("pilot optimizer update was skipped")
    return float(loss.detach())


def preflight(device):
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("the interface pilot requires an available CUDA worker")
    torch.manual_seed(MODEL_SEED)
    model = GPT(GPTConfig(vocab_size=64, block_size=CONTEXT, n_layer=1,
                          n_head=2, n_embd=32, dropout=0.1)).to(device)
    cfg = TrainConfig(block_size=CONTEXT, batch_size=BATCH)
    optimizer, autocast, scaler, precision = initialize_optimizer(model, cfg, device)
    x = torch.arange(BATCH * CONTEXT, device=device).reshape(BATCH, CONTEXT) % 64
    y = (x + 1) % 64
    y[:, :CONTEXT - 64] = -100
    y[0, :CONTEXT - 7] = -100
    loss = checked_update(model, optimizer, scaler, autocast, x, y, grad_clip=cfg.grad_clip)
    if not optimizer.state:
        raise RuntimeError("CUDA canary did not update disposable optimizer state")
    return {"device": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "precision": precision, "canary_loss": loss,
            "canary_targets": int(y.ne(-100).sum())}


def verify_rehearsal(path, batches):
    if file_sha256(path) != REHEARSAL_SHA:
        raise ValueError("rehearsal report checksum mismatch")
    report = json.loads(path.read_text())
    if report["plan_sha256"] != PLAN_SHA or report["checkpoint_sha256"] != BASE_SHA:
        raise ValueError("rehearsal does not cover this pilot")
    for arm, actual in summarize(batches).items():
        if any(report["arms"][arm][key] != value for key, value in actual.items()):
            raise ValueError(f"{arm} batches differ from rehearsal")
    return report["arms"]


def train_arm(arm, args, batches, tokenizer, evidence, root, *, plan_sha=PLAN_SHA, rehearsal_sha=REHEARSAL_SHA):
    start = time.monotonic()
    model, _, model_cfg = warm_start(args.base, BASE_SHA, tokenizer, args.device, MODEL_SEED)
    initial = tensor_digest(model)
    if initial != evidence["initial_tensors_sha256"] or model.cfg.block_size < CONTEXT:
        raise ValueError("loaded model does not match rehearsal")
    cfg = recipe(model)
    optimizer, autocast, scaler, precision = initialize_optimizer(model, cfg, args.device)
    torch.manual_seed(MODEL_SEED)
    state = {"initial_tensors_sha256": initial, "precision": precision, "scaler": scaler.state_dict(),
             "cpu_rng_sha256": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
             "cuda_rng_sha256": hashlib.sha256(torch.cuda.get_rng_state(args.device).numpy().tobytes()).hexdigest()}
    history = []
    model.train()
    for step, (x, y) in enumerate(batches):
        if time.monotonic() - start >= TIME_LIMIT:
            raise TimeoutError(f"{arm} exceeded its training budget")
        lr = lr_for(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        targets = int(y.ne(-100).sum())
        if targets != evidence["targets_by_attempt"][step]:
            raise ValueError("batch labels differ from the rehearsed budget")
        loss = checked_update(model, optimizer, scaler, autocast, x.to(args.device),
                              y.to(args.device), grad_clip=cfg.grad_clip)
        if time.monotonic() - start >= TIME_LIMIT:
            raise TimeoutError(f"{arm} exceeded its training budget")
        row = {"step": step + 1, "targets": targets, "loss": loss, "lr": lr}
        history.append(row)
        print(json.dumps({"arm": arm, **row}), flush=True)
    if len(history) != ATTEMPTS or sum(row["targets"] for row in history) != EXPECTED_TARGETS:
        raise RuntimeError("arm did not complete the frozen schedule")
    if any(not bool(torch.isfinite(param).all()) for param in model.parameters()):
        raise RuntimeError("endpoint contains nonfinite weights")
    meta = {"arm": arm, "step": ATTEMPTS, "target_tokens": EXPECTED_TARGETS,
            "parent_checkpoint_sha256": BASE_SHA, "plan_sha256": plan_sha,
            "rehearsal_sha256": rehearsal_sha, "optimizer_resume_available": False}
    path = root / f"{arm}.pt"
    atomic_save({"model_cfg": model_cfg, "model_state": model.state_dict(),
                 "tokenizer": tokenizer.to_dict(), "training": meta}, path)
    return {**meta, "initial": state, "recipe": vars(cfg), "history": history,
            "checkpoint_sha256": file_sha256(path), "final_tensors_sha256": tensor_digest(model)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "train"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    paths = ("plan", "pairs", "tokenizer", "rehearsal", "base", "out")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--corpus", type=Path)
    replay.add_argument("--packed-prose", type=Path)
    for name in paths:
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        if any(getattr(args, name) is None for name in paths) or not (args.corpus or args.packed_prose):
            parser.error("train requires all frozen artifact paths")
        if args.out.exists():
            parser.error("choose a new endpoint directory")
    with deterministic_runtime():
        runtime = preflight(args.device)
        print(json.dumps({"preflight": runtime}), flush=True)
        if args.command == "preflight":
            return
        batches, tokenizer = load_batches(args.plan, args.pairs, args.tokenizer, args.corpus,
                                          packed_prose=args.packed_prose)
        expected = verify_rehearsal(args.rehearsal, batches)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".interface-pilot-", dir=args.out.parent) as temp:
            staged = Path(temp) / "endpoints"
            staged.mkdir()
            arms = {arm: train_arm(arm, args, batches[arm], tokenizer, expected[arm], staged) for arm in ARMS}
            for arm in ARMS[1:]:
                if any(arms[arm][key] != arms["solve"][key] for key in ("initial", "recipe")):
                    raise RuntimeError("pilot arms had different initialization or recipes")
            if file_sha256(args.base) != BASE_SHA:
                raise ValueError("accepted checkpoint changed during the pilot")
            (staged / "training.json").write_text(json.dumps({
                "schema": "interface_replay_training_v1", "candidate_status": "pending_evaluation",
                "runtime": runtime, "pairs_sha256": PAIRS_SHA, "arms": arms,
            }, indent=2, sort_keys=True) + "\n")
            staged.rename(args.out)


if __name__ == "__main__":
    main()
