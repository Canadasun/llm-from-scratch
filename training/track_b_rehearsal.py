"""Run the real fresh-start trainer and verify exact segmented CUDA resume."""

import argparse
import json
import math
from pathlib import Path
from contextlib import contextmanager
import statistics
import tempfile

from training.sampler_control import deterministic_runtime

import torch

from data.shards import load_manifest
from evals.evidence import file_sha256
from evals.format_probe_run import TOKENIZER_SHA, tokenizer_digest
import train

SHARD_SHA = "57af602d753c003ae446721d9ad25144c56a432e3b5daf52925a9b6ed9fafcfd"
CORPUS_SHA = "948c3e8df13c651f0d2d58b01efc5d7c78520501844686dddf32b4681a55b139"
CONTEXT = 1024
BATCH = 8
ACCUM = 16
TOTAL_UPDATES = 19073
TOKENS_PER_UPDATE = CONTEXT * BATCH * ACCUM
REHEARSAL_UPDATES = 8
CUT = 4
MODEL = {"block_size": CONTEXT, "n_layer": 12, "n_head": 10, "n_embd": 640, "dropout": 0.0, "vocab_size": 16384}


def same(left, right):
    if isinstance(left, torch.Tensor):
        return (isinstance(right, torch.Tensor) and left.shape == right.shape
                and left.dtype == right.dtype and torch.equal(left, right))
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return left == right


def read_endpoint(directory, step):
    status = json.loads((directory / "status.json").read_text())
    path = directory / "ckpt.pt"
    if (status["ckpt_sha256"] != file_sha256(path) or status["completed_steps"] != step
            or status["tokens_per_step"] != TOKENS_PER_UPDATE or status["data_sha256"] != SHARD_SHA
            or status["sampling_mode"] != "uniform_windows_v1"):
        raise ValueError("checkpoint status failed checksum or token accounting")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["completed_steps"] != step or checkpoint["model_cfg"] != MODEL
            or not checkpoint["train_cfg"]["strict_updates"] or checkpoint["corpus_hash"] != SHARD_SHA
            or tokenizer_digest(checkpoint["tokenizer"]) != TOKENIZER_SHA
            or not checkpoint["optimizer_state"]["state"]):
        raise ValueError("checkpoint recipe or optimizer is incomplete")
    if any(not bool(torch.isfinite(tensor).all()) for tensor in checkpoint["model_state"].values()):
        raise ValueError("checkpoint contains nonfinite weights")
    return status, checkpoint


def verify_schedule(data_dir):
    manifest, digest, tokenizer = load_manifest(data_dir, verify=True, expect_sha256=SHARD_SHA)
    if file_sha256(data_dir / "corpus-manifest.json") != CORPUS_SHA:
        raise ValueError("corpus provenance checksum mismatch")
    if tokenizer_digest(tokenizer.to_dict()) != TOKENIZER_SHA:
        raise ValueError("tokenizer checksum mismatch")
    coverage = {}
    for split in ("train", "val"):
        records = manifest["splits"][split]["shards"]
        if any(row["tokens"] <= CONTEXT for row in records):
            raise ValueError("at least one shard has no legal window")
        coverage[split] = {"tokens": sum(row["tokens"] for row in records),
                           "legal_starts": sum(row["tokens"] - CONTEXT for row in records)}
    return {"shard_sha256": digest, "tokenizer_sha256": TOKENIZER_SHA,
            "corpus_sha256": CORPUS_SHA, "coverage": coverage}


@contextmanager
def rehearsal_runtime(attention):
    if attention not in ("math", "efficient"):
        raise ValueError("unknown attention backend")
    with deterministic_runtime():
        if attention == "efficient":
            # Disable the math fallback so unsupported GPU kernels fail visibly.
            torch.backends.cuda.enable_math_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        yield


def run(data_dir, attention="math"):
    if not torch.cuda.is_available():
        raise RuntimeError("Track B rehearsal requires CUDA")
    data = verify_schedule(data_dir)
    common = ["--preset", "gpu_base", "--device", "cuda", "--data-dir", str(data_dir),
              "--expect-data-sha256", SHARD_SHA, "--sampling-mode", "uniform_windows_v1",
              "--strict-updates", "--batch-size", str(BATCH), "--grad-accum-steps", str(ACCUM),
              "--learning-rate", "0.0006", "--warmup-iters", "1000", "--max-iters", str(REHEARSAL_UPDATES),
              "--lr-decay-iters", str(TOTAL_UPDATES), "--eval-iters", "2", "--eval-interval", "1000",
              "--checkpoint-interval", "1000", "--log-interval", "1"]
    with rehearsal_runtime(attention), tempfile.TemporaryDirectory(prefix="track-b-rehearsal-") as temp:
        root = Path(temp)
        whole, first, resumed = (root / name for name in ("whole", "first", "resumed"))
        train.main([*common, "--out-dir", str(whole)])
        train.main([*common, "--out-dir", str(first), "--stop-at-step", str(CUT)])
        first_status, interrupted = read_endpoint(first, CUT)
        del interrupted
        if first_status["state"] != "stop-at-step" or first_status["resumed_from_step"] is not None:
            raise ValueError("segmentation did not stop at the frozen boundary")
        train.main([*common, "--resume", str(first / "ckpt.pt"), "--out-dir", str(resumed)])
        a_status, a = read_endpoint(whole, REHEARSAL_UPDATES)
        b_status, b = read_endpoint(resumed, REHEARSAL_UPDATES)
        if (a_status["state"] != "completed" or b_status["state"] != "completed"
                or a_status["resumed_from_step"] is not None or b_status["resumed_from_step"] != CUT):
            raise ValueError("rehearsal did not reach both expected endpoints")
        fields = ("model_state", "optimizer_state", "scaler_state", "rng_state",
                  "batch_rng_state", "cuda_rng_state", "best_val_loss")
        comparisons = {field: same(a[field], b[field]) for field in fields}
        if not all(comparisons.values()):
            raise RuntimeError(f"exact resume verification failed: {comparisons}")
        logs = [json.loads(line) for line in (whole / "train_log.jsonl").read_text().splitlines()]
        updates = [row for row in logs if "train_loss" in row]
        if ([row["step"] for row in updates] != list(range(1, REHEARSAL_UPDATES + 1))
                or not all(math.isfinite(row["train_loss"]) and row["tokens_per_second"] > 0 for row in updates)):
            raise ValueError("nonfinite or nonmonotonic rehearsal log")
        speed = statistics.median(row["tokens_per_second"] for row in updates[2:])
        return {"schema": "track_b_cuda_rehearsal_v1", **data, "comparisons": comparisons,
                "attention_backend": attention,
                "whole_status": a_status, "resume_status": b_status, "interruption_status": first_status,
                "cuda": torch.version.cuda, "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0),
                "gpu_count": torch.cuda.device_count(),
                "tokens_per_update": TOKENS_PER_UPDATE, "updates_per_path": REHEARSAL_UPDATES,
                "rehearsal_processed_targets": REHEARSAL_UPDATES * TOKENS_PER_UPDATE * 2,
                "median_steady_step_targets_per_second": speed,
                "projected_compute_hours_without_overhead": TOTAL_UPDATES * TOKENS_PER_UPDATE / speed / 3600,
                "whole_path_targets_per_second_including_overhead":
                    REHEARSAL_UPDATES * TOKENS_PER_UPDATE / a_status["elapsed_seconds"],
                "extra_segment_elapsed_seconds": round(first_status["elapsed_seconds"]
                                                        + b_status["elapsed_seconds"]
                                                        - a_status["elapsed_seconds"], 1),
                "run_updates_cap": TOTAL_UPDATES, "run_targets_cap": TOTAL_UPDATES * TOKENS_PER_UPDATE}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--attention", choices=("math", "efficient"), default="math")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new report path")
    result = verify_schedule(args.data_dir) if args.data_only else run(args.data_dir, args.attention)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
