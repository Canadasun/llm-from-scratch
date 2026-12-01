"""Verify the frozen breadth schedules on the accepted checkpoint without updates."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from evals.evidence import file_sha256
from evals.format_probe_run import BASE_SHA, TOKENIZER_SHA, tokenizer_digest
from tokenization import from_dict
from training.breadth_pilot_plan import BATCH, CONTEXT, CONTROL_SHA, ROWS
from training.sampler_control import deterministic_runtime, tensor_digest, warm_start
from training.sft import encode_row

PLAN_SHA = "81ec74c9657911b1838fbf3fcaf646be3447992587cfddf98492db9c790d7d22"
DATA_SHA = "5d5a017906c8eca175dfd35528dc2a8a8c4bac0e839edb21a4ce651610bc165a"


def read(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"pinned artifact checksum mismatch: {path.name}")
    return json.loads(path.read_text())


def load(args):
    plan = read(args.plan, PLAN_SHA)
    control = read(args.control, CONTROL_SHA)
    breadth = read(args.new, DATA_SHA)
    state = json.loads(args.tokenizer.read_text())
    if tokenizer_digest(state) != TOKENIZER_SHA:
        raise ValueError("accepted tokenizer checksum mismatch")
    tokenizer = from_dict(state)
    rows = {row["family"]: row["response"] for row in control["rows"] + breadth["rows"]}
    encoded = {}
    for family, row in plan["records"].items():
        response = rows[family]
        if hashlib.sha256(response.encode()).hexdigest() != row["response_sha256"]:
            raise ValueError("response checksum mismatch")
        pair = encode_row({"prompt": row["prompt"], "response": response}, tokenizer, CONTEXT)
        if pair is None or int(pair[1].ne(-100).sum()) != row["targets"]:
            raise ValueError("response mask differs from frozen token count")
        x, y = pair
        valid = y[:-1].ne(-100)
        if not torch.equal(x[1:][valid], y[:-1][valid]):
            raise ValueError("shifted target mismatch")
        encoded[family] = pair

    output = {}
    for arm, rec in plan["arms"].items():
        order = rec["order"]
        if len(order) != ROWS or Counter(order) != rec["family_counts"]:
            raise ValueError("rehearsal family order differs")
        batches = []
        for start in range(0, ROWS, BATCH):
            x = torch.zeros((BATCH, CONTEXT), dtype=torch.long)
            y = torch.full_like(x, -100)
            for index, family in enumerate(order[start:start + BATCH]):
                prompt, target = encoded[family]
                x[index, :len(prompt)] = prompt
                y[index, :len(target)] = target
            batches.append((x, y))
        counts = [int(y.ne(-100).sum()) for _, y in batches]
        if counts != rec["targets_by_update"] or sum(counts) != plan["targets_per_arm"]:
            raise ValueError("training schedule does not match its pinned budget")
        output[arm] = batches
    return output, tokenizer


def rehearse(args):
    batches, tokenizer = load(args)
    arms = {}
    with deterministic_runtime():
        for arm, updates in batches.items():
            model, _, cfg = warm_start(args.base, BASE_SHA, tokenizer, "cpu", 1337)
            if cfg["block_size"] < CONTEXT:
                raise ValueError("accepted model context is too small")
            inputs, labels = hashlib.sha256(), hashlib.sha256()
            counts = []
            for x, y in updates:
                inputs.update(x.numpy().astype("<i8").tobytes())
                labels.update(y.numpy().astype("<i8").tobytes())
                counts.append(int(y.ne(-100).sum()))
            arms[arm] = {"initial_tensors_sha256": tensor_digest(model),
                         "initial_rng_sha256": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                         "inputs_sha256": inputs.hexdigest(), "targets_sha256": labels.hexdigest(),
                         "targets_by_update": counts, "targets": sum(counts), "planned_updates": len(updates)}
            del model
    for field in ("initial_tensors_sha256", "initial_rng_sha256", "targets", "planned_updates"):
        if arms["narrow"][field] != arms["broad"][field]:
            raise ValueError(f"rehearsal has incomparable arms: {field}")
    if arms["narrow"]["targets_sha256"] == arms["broad"]["targets_sha256"]:
        raise ValueError("breadth arms received identical labels")
    if file_sha256(args.base) != BASE_SHA:
        raise ValueError("accepted base changed")
    return {"schema": "python_breadth_rehearsal_v1", "plan_sha256": PLAN_SHA,
            "checkpoint_sha256": BASE_SHA, "torch": str(torch.__version__),
            "optimizer_updates": 0, "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "control", "new", "tokenizer", "base", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new rehearsal report path")
    result = rehearse(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
