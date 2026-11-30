"""Load the frozen paired-window plan and rehearse its exact batches without training."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from data.shards import load_manifest, sha256_file
from evals.format_probe_run import BASE_SHA
from training.function_window_plan import BLOCK, PAIRS, SHARD_SHA
from training.sampler_control import deterministic_runtime, tensor_digest, warm_start

PLAN_SHA = "374d3d5ffb492272bcb6dae831aa7fc72fe208f7fe35c5ef197a7d943122d6b5"
ARMS = ("control", "treatment")
EPOCHS = 4
BATCH = 8
ACCUMULATION = 4
MODEL_SEED = 1337
ORDER_SEED = 1338


def load_windows(data_dir, plan_path):
    if sha256_file(plan_path) != PLAN_SHA:
        raise ValueError("frozen plan checksum mismatch")
    plan = json.loads(plan_path.read_text())
    manifest, digest, tokenizer = load_manifest(data_dir, verify=True, expect_sha256=SHARD_SHA)
    if (plan["schema"] != "function_window_pairs_v1" or len(plan["pairs"]) != PAIRS
            or plan["block_size"] != BLOCK or plan["shard_manifest_sha256"] != digest
            or plan["tokenizer_sha256"] != manifest["tokenizer_sha256"]
            or plan["corpus_manifest_sha256"] != sha256_file(data_dir / "corpus-manifest.json")):
        raise ValueError("paired plan and loaded shards do not match")
    arrays, boundaries = {}, {}
    for rec in manifest["splits"]["train"]["shards"]:
        name = rec["file"]
        arrays[name] = np.memmap(data_dir / name, mode="r", dtype="<u2")
        starts = np.fromfile(data_dir / rec["index"], dtype="<u8").tolist()
        boundaries[name] = dict(zip(starts, starts[1:] + [rec["tokens"]]))
    windows = {arm: [] for arm in ARMS}
    for pair in plan["pairs"]:
        name = pair["shard"]
        if boundaries[name].get(pair["doc_start"]) != pair["doc_end"]:
            raise ValueError("paired document is outside the indexed training data")
        for arm in ARMS:
            row = pair[arm]
            start = row["start"]
            end = start + BLOCK + 1
            if not pair["doc_start"] <= start < end < pair["doc_end"]:
                raise ValueError("paired window exceeds its document")
            data = arrays[name][start:end]
            if hashlib.sha256(data.tobytes()).hexdigest() != row["sha256"]:
                raise ValueError("paired window checksum mismatch")
            windows[arm].append(data)
    return {arm: torch.from_numpy(np.stack(rows).astype(np.int64)) for arm, rows in windows.items()}, tokenizer


def pair_order():
    rng = random.Random(ORDER_SEED)
    order = []
    for _ in range(EPOCHS):
        epoch = list(range(PAIRS))
        rng.shuffle(epoch)
        order.extend(epoch)
    return order


class PairedBatches:
    """Single-use cursor with the sampler signature expected by train_step."""

    def __init__(self, windows):
        if windows.shape != (PAIRS, BLOCK + 1) or windows.dtype != torch.int64:
            raise ValueError("invalid paired window tensor")
        self.windows = windows
        self.order = pair_order()
        self.position = 0

    def sample(self, batch_size, block_size, generator, doc_aligned=None, sampling_mode=None):
        if batch_size != BATCH or block_size != BLOCK:
            raise ValueError("batch does not match the frozen protocol")
        end = self.position + batch_size
        if end > len(self.order):
            raise ValueError("paired batch budget exhausted")
        batch = self.windows[self.order[self.position:end]]
        self.position = end
        return batch[:, :-1], batch[:, 1:]


def rehearse(data_dir, plan_path, base):
    windows, tokenizer = load_windows(data_dir, plan_path)
    arms = {}
    with deterministic_runtime():
        for arm in ARMS:
            model, _, cfg = warm_start(base, BASE_SHA, tokenizer, "cpu", MODEL_SEED)
            if cfg["block_size"] < BLOCK:
                raise ValueError("model context is smaller than the frozen window")
            initial = tensor_digest(model)
            batches = PairedBatches(windows[arm])
            order_digest, target_digest = hashlib.sha256(), hashlib.sha256()
            count = 0
            for _ in range(PAIRS * EPOCHS // BATCH):
                start = batches.position
                x, y = batches.sample(BATCH, BLOCK, None)
                if not torch.equal(x[:, 1:], y[:, :-1]):
                    raise ValueError("invalid shifted targets")
                order_digest.update(np.asarray(batches.order[start:batches.position], dtype="<u4").tobytes())
                target_digest.update(y.numpy().astype("<u2").tobytes())
                count += y.numel()
            if count != PAIRS * EPOCHS * BLOCK or batches.position != PAIRS * EPOCHS:
                raise ValueError("rehearsal did not consume the frozen budget")
            arms[arm] = {"initial_tensor_sha256": initial, "pair_order_sha256": order_digest.hexdigest(),
                         "targets_sha256": target_digest.hexdigest(), "target_tokens": count,
                         "microbatches": batches.position // BATCH}
            del model
    for field in ("initial_tensor_sha256", "pair_order_sha256", "target_tokens", "microbatches"):
        if arms["control"][field] != arms["treatment"][field]:
            raise ValueError(f"paired rehearsal mismatch: {field}")
    if arms["control"]["targets_sha256"] == arms["treatment"]["targets_sha256"]:
        raise ValueError("paired arms received the same targets")
    if sha256_file(base) != BASE_SHA:
        raise ValueError("accepted base changed during rehearsal")
    return {"schema": "function_window_rehearsal_v1", "checkpoint_sha256": BASE_SHA,
            "plan_sha256": PLAN_SHA, "epochs": EPOCHS, "batch_size": BATCH, "accumulation": ACCUMULATION,
            "planned_attempts_per_arm": PAIRS * EPOCHS // (BATCH * ACCUMULATION),
            "optimizer_updates": 0, "arms": arms, "torch": str(torch.__version__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "plan", "base", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new rehearsal report path")
    result = rehearse(args.data_dir, args.plan, args.base)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
