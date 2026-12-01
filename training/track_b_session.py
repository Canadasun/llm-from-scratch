"""Create and verify durable checkpoint handoffs for bounded Track B sessions."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import tempfile

import train
from evals.evidence import file_sha256
from evals.format_probe_run import TOKENIZER_SHA, digest, tokenizer_digest
from training.track_b_rehearsal import (
    ACCUM, BATCH, CORPUS_SHA, MODEL, SHARD_SHA, TOKENS_PER_UPDATE, TOTAL_UPDATES,
    read_endpoint, rehearsal_runtime,
)

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "docs/training/track-b-recipe.json"
BACKEND = "efficient"
SCHEMA = "track_b_session_handoff_v1"
CODE_FILES = ("train.py", "model.py", "config.py", "data/shards.py", "training/sampler_control.py",
              "training/track_b_rehearsal.py", "training/track_b_session.py", "tokenizer_code.py",
              "tokenization.py", "special_tokens.py")


def exact_recipe():
    return file_sha256(RECIPE), digest({name: file_sha256(ROOT / name) for name in CODE_FILES})


def runtime_fingerprint():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise RuntimeError("session requires the verified Tesla T4 runtime")
    drivers = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True, timeout=10,
    ).strip().splitlines()
    return {"gpu": torch.cuda.get_device_name(0), "devices": torch.cuda.device_count(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "python": platform.python_version(), "drivers": drivers}


def read_handoff(directory, expected_sha, runtime=None):
    path = directory / "handoff.json"
    if file_sha256(path) != expected_sha:
        raise ValueError("handoff checksum mismatch")
    row = json.loads(path.read_text())
    recipe, code = exact_recipe()
    if (row["schema"] != SCHEMA or row["recipe_sha256"] != recipe or row["code_sha256"] != code
            or row["attention_backend"] != BACKEND or row["shard_sha256"] != SHARD_SHA
            or row["corpus_sha256"] != CORPUS_SHA or row["tokenizer_sha256"] != TOKENIZER_SHA
            or row["tokens_per_update"] != TOKENS_PER_UPDATE or row["update_cap"] != TOTAL_UPDATES
            or (runtime is not None and row["runtime"] != runtime)):
        raise ValueError("handoff recipe or runtime differs from the frozen session")
    start, end = row["start_step"], row["end_step"]
    if not 0 <= start < end <= TOTAL_UPDATES or row["total_target_tokens"] != end * TOKENS_PER_UPDATE:
        raise ValueError("handoff target accounting is invalid")
    if row["session_target_tokens"] != (end - start) * TOKENS_PER_UPDATE:
        raise ValueError("handoff segment target accounting is invalid")
    status, checkpoint = read_endpoint(directory, end)
    cfg = checkpoint["train_cfg"]
    expected_cfg = {"max_iters": TOTAL_UPDATES, "lr_decay_iters": TOTAL_UPDATES,
                    "block_size": MODEL["block_size"], "batch_size": BATCH, "grad_accum_steps": ACCUM,
                    "seed": 1337, "learning_rate": 0.0006, "warmup_iters": 1000,
                    "lr_schedule": "cosine", "min_lr_ratio": 0.1, "beta2": 0.95,
                    "grad_clip": 1.0, "weight_decay": 0.1, "strict_updates": True,
                    "sampling_mode": "uniform_windows_v1"}
    if any(cfg.get(key) != value for key, value in expected_cfg.items()):
        raise ValueError("checkpoint training configuration differs")
    if (status["ckpt_sha256"] != row["checkpoint_sha256"]
            or file_sha256(directory / "status.json") != row["status_sha256"]
            or status["resumed_from_step"] != (start if start else None)
            or not checkpoint["cuda_rng_state"] or checkpoint["batch_rng_state"] is None
            or tokenizer_digest(checkpoint["tokenizer"]) != TOKENIZER_SHA):
        raise ValueError("checkpoint, status, or RNG identity mismatch")
    return row


def run(args):
    runtime = runtime_fingerprint()
    if file_sha256(args.data_dir / "corpus-manifest.json") != CORPUS_SHA:
        raise ValueError("corpus provenance checksum mismatch")
    start = 0
    if args.resume_dir:
        parent = read_handoff(args.resume_dir, args.expect_parent_sha256, runtime)
        start = parent["end_step"]
    if not start < args.stop_step <= TOTAL_UPDATES or not 0 < args.deadline_seconds <= 28800:
        raise ValueError("invalid bounded session stop or deadline")
    common = [
        "--preset", "gpu_base", "--device", "cuda", "--data-dir", str(args.data_dir),
        "--expect-data-sha256", SHARD_SHA, "--sampling-mode", "uniform_windows_v1",
        "--strict-updates", "--batch-size", str(BATCH), "--grad-accum-steps", str(ACCUM),
        "--learning-rate", "0.0006", "--warmup-iters", "1000", "--max-iters", str(TOTAL_UPDATES),
        "--lr-decay-iters", str(TOTAL_UPDATES), "--eval-iters", "2", "--eval-interval", "1000",
        "--checkpoint-interval", "500", "--checkpoint-minutes", "30", "--log-interval", "20",
        "--stop-at-step", str(args.stop_step), "--deadline-seconds", str(args.deadline_seconds),
    ]
    if args.resume_dir:
        common.extend(("--resume", str(args.resume_dir / "ckpt.pt")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".track-b-session-", dir=args.out.parent) as temp:
        staged = Path(temp) / "handoff"
        with rehearsal_runtime(BACKEND):
            train.main([*common, "--out-dir", str(staged)])
        status = json.loads((staged / "status.json").read_text())
        step = status["completed_steps"]
        if (not start < step <= args.stop_step
                or status["state"] not in ("deadline", "stop-at-step", "completed")):
            raise RuntimeError("session did not produce an eligible bounded checkpoint")
        recipe, code = exact_recipe()
        handoff = {"schema": SCHEMA, "recipe_sha256": recipe, "code_sha256": code,
                   "attention_backend": BACKEND, "runtime": runtime,
                   "shard_sha256": SHARD_SHA, "corpus_sha256": CORPUS_SHA,
                   "tokenizer_sha256": TOKENIZER_SHA, "checkpoint_sha256": status["ckpt_sha256"],
                   "status_sha256": file_sha256(staged / "status.json"),
                   "parent_handoff_sha256": args.expect_parent_sha256,
                   "start_step": start, "end_step": step, "update_cap": TOTAL_UPDATES,
                   "tokens_per_update": TOKENS_PER_UPDATE, "total_target_tokens": step * TOKENS_PER_UPDATE,
                   "session_target_tokens": (step - start) * TOKENS_PER_UPDATE}
        marker = staged / "handoff.json"
        marker.write_text(json.dumps(handoff, indent=2, sort_keys=True) + "\n")
        sha = file_sha256(marker)
        read_handoff(staged, sha, runtime)
        staged.rename(args.out)
    print(json.dumps({"handoff_sha256": sha, "checkpoint_sha256": handoff["checkpoint_sha256"],
                      "completed_steps": step}, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop-step", type=int, required=True)
    parser.add_argument("--deadline-seconds", type=int, required=True)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--expect-parent-sha256")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new handoff directory")
    if bool(args.resume_dir) != bool(args.expect_parent_sha256):
        parser.error("resume requires both a parent directory and independently verified SHA-256")
    run(args)


if __name__ == "__main__":
    main()
