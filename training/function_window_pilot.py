"""Execute the two frozen complete-function training arms on a CUDA worker."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

from training.sampler_control import deterministic_runtime, tensor_digest, warm_start

import torch

from config import TrainConfig
from data.shards import sha256_file
from evals.format_probe_run import BASE_SHA
from model import GPT, GPTConfig
from train import atomic_save, configure_optimizer, lr_for, make_autocast, train_step
from training.function_window_rehearsal import (
    ACCUMULATION, ARMS, BATCH, BLOCK, EPOCHS, MODEL_SEED, PAIRS, PLAN_SHA,
    PairedBatches, load_windows,
)

ATTEMPTS = PAIRS * EPOCHS // (BATCH * ACCUMULATION)
ARM_SECONDS = 3600
INITIAL_TENSORS = "0e9e84f72940bbe26a8333ea739461e187a5d53487aefef9c3ba4da39326ad78"


def recipe(model):
    cfg = model.cfg
    return TrainConfig(block_size=BLOCK, n_layer=cfg.n_layer, n_head=cfg.n_head,
                       n_embd=cfg.n_embd, dropout=cfg.dropout, vocab_size=cfg.vocab_size,
                       tokenizer="bpe_code", batch_size=BATCH, grad_accum_steps=ACCUMULATION,
                       learning_rate=1e-5, min_lr_ratio=0.1, lr_schedule="cosine",
                       max_iters=ATTEMPTS, lr_decay_iters=ATTEMPTS, warmup_iters=8,
                       beta2=0.95, weight_decay=0.1, grad_clip=1.0, seed=MODEL_SEED)


def initialize_optimizer(model, cfg, device):
    optimizer = configure_optimizer(model, cfg, device)
    autocast, scaler, precision = make_autocast(device)
    if scaler.is_enabled():
        scaler.load_state_dict({**scaler.state_dict(), "scale": 1024.0})
    if optimizer.state:
        raise ValueError("paired arms require a fresh optimizer")
    return optimizer, autocast, scaler, precision


def checked_update(model, optimizer, scaler, batches, cfg, device, autocast):
    previous_scale = scaler.get_scale()
    loss = train_step(model, optimizer, scaler, batches, cfg, device, autocast, None)
    if not bool(torch.isfinite(loss)) or scaler.get_scale() < previous_scale:
        raise RuntimeError("nonfinite train loss or skipped optimizer update")
    return float(loss)


def runtime_preflight(device):
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("the frozen pilot requires an available CUDA worker")
    # Use disposable weights to exercise fused AdamW, SDPA, autocast and scaling
    # before the accepted checkpoint or the training corpus is opened.
    torch.manual_seed(MODEL_SEED)
    model = GPT(GPTConfig(vocab_size=64, block_size=16, n_layer=1,
                          n_head=2, n_embd=32, dropout=0.1)).to(device)
    cfg = TrainConfig(batch_size=2, grad_accum_steps=2, block_size=16)
    optimizer, autocast, scaler, precision = initialize_optimizer(model, cfg, device)

    class CanaryBatch:
        def sample(self, batch_size, block_size, *args, **kwargs):
            tokens = torch.arange(batch_size * (block_size + 1)).reshape(batch_size, -1)
            return tokens[:, :-1], tokens[:, 1:]

    loss = checked_update(model, optimizer, scaler, CanaryBatch(), cfg, device, autocast)
    if not optimizer.state:
        raise RuntimeError("runtime canary did not update disposable optimizer state")
    return {"device": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "precision": precision, "canary_loss": loss}


def run_arm(arm, base, windows, tokenizer, device, staging):
    start = time.monotonic()
    model, _, model_cfg = warm_start(base, BASE_SHA, tokenizer, device, MODEL_SEED)
    initial = tensor_digest(model)
    if initial != INITIAL_TENSORS:
        raise ValueError("initial parameters differ from the verified rehearsal")
    cfg = recipe(model)
    optimizer, autocast, scaler, precision = initialize_optimizer(model, cfg, device)
    torch.manual_seed(MODEL_SEED)
    initial_state = {
        "tensors": initial, "precision": precision, "scaler": scaler.state_dict(),
        "cpu_rng": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        "cuda_rng": hashlib.sha256(torch.cuda.get_rng_state(device).numpy().tobytes()).hexdigest(),
    }
    batches = PairedBatches(windows)
    model.train()
    for step in range(ATTEMPTS):
        if time.monotonic() - start >= ARM_SECONDS:
            raise TimeoutError(f"{arm} exceeded the frozen arm deadline")
        for group in optimizer.param_groups:
            group["lr"] = lr_for(step, cfg)
        loss = checked_update(model, optimizer, scaler, batches, cfg, device, autocast)
        if time.monotonic() - start >= ARM_SECONDS:
            raise TimeoutError(f"{arm} exceeded the frozen arm deadline")
        if (step + 1) % 8 == 0:
            print(json.dumps({"arm": arm, "attempt": step + 1, "loss": loss}), flush=True)
    if batches.position != PAIRS * EPOCHS:
        raise RuntimeError("arm did not consume the frozen pair schedule")
    if any(not bool(torch.isfinite(param).all()) for param in model.parameters()):
        raise RuntimeError("endpoint contains nonfinite weights")
    provenance = {"arm": arm, "step": ATTEMPTS, "parent_checkpoint_sha256": BASE_SHA,
                  "pair_plan_sha256": PLAN_SHA, "optimizer_resume_available": False,
                  "target_tokens": batches.position * BLOCK}
    checkpoint = staging / f"{arm}.pt"
    atomic_save({"model_cfg": model_cfg, "model_state": model.state_dict(),
                 "tokenizer": tokenizer.to_dict(), "training": provenance}, checkpoint)
    return {"initial": initial_state, "recipe": vars(cfg), "final_tensor_sha256": tensor_digest(model),
            "checkpoint_sha256": sha256_file(checkpoint), **provenance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "train"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    for name in ("data-dir", "plan", "base", "out"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.command == "train" and not all((args.data_dir, args.plan, args.base, args.out)):
        parser.error("training requires --data-dir, --plan, --base and --out")
    if args.command == "train" and args.out.exists():
        parser.error("choose a new output directory for paired endpoints")
    with deterministic_runtime():
        runtime = runtime_preflight(args.device)
        print(json.dumps({"preflight": runtime}), flush=True)
        if args.command == "preflight":
            return
        windows, tokenizer = load_windows(args.data_dir, args.plan)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".paired-pilot-", dir=args.out.parent) as folder:
            staging = Path(folder) / "endpoints"
            staging.mkdir()
            arms = {arm: run_arm(arm, args.base, windows[arm], tokenizer, args.device, staging)
                    for arm in ARMS}
            if any(arms["control"][key] != arms["treatment"][key] for key in ("initial", "recipe")):
                raise RuntimeError("paired arms used different initialization or recipes")
            if sha256_file(args.base) != BASE_SHA:
                raise ValueError("accepted checkpoint changed during training")
            (staging / "training.json").write_text(json.dumps({
                "schema": "function_window_pilot_training_v1", "runtime": runtime, "arms": arms,
                "qualification": "pending",
            }, indent=2, sort_keys=True) + "\n")
            staging.rename(args.out)


if __name__ == "__main__":
    main()
