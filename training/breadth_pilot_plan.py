"""Freeze a token-budget matched narrow-versus-broad Python curriculum."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random

from evals.evidence import file_sha256
from evals.format_probe_run import BASE_SHA, TOKENIZER_SHA, tokenizer_digest
from tokenization import from_dict

CONTROL_SHA = "ba5899785d77a2bb34bf643247ef8f8a9ee6c6e48b5ae089a1a983fcc7da558f"
ROWS = 96
CONTEXT = 512
BATCH = 8
SEED = 1341
VISITS = (4, 3, 5, 2, 6)


def match_counts(lengths, examples, tokens):
    suffix = [0]
    for length in reversed(lengths):
        suffix.append(suffix[-1] + length)
    suffix.reverse()

    @lru_cache(maxsize=None)
    def search(index, remaining, budget):
        if index == len(lengths):
            return () if remaining == budget == 0 else None
        left = len(lengths) - index
        if not 2 * left <= remaining <= 6 * left or not 2 * suffix[index] <= budget <= 6 * suffix[index]:
            return None
        for count in VISITS:
            tail = search(index + 1, remaining - count, budget - count * lengths[index])
            if tail is not None:
                return (count, *tail)
        return None

    counts = search(0, examples, tokens)
    if counts is None:
        raise ValueError("cannot match the frozen target budget without exceeding the repetition bounds")
    return counts


def build(control_path, new_path, tokenizer_path):
    if file_sha256(control_path) != CONTROL_SHA:
        raise ValueError("control data checksum mismatch")
    control = json.loads(control_path.read_text())["rows"]
    breadth = json.loads(new_path.read_text())
    if breadth["schema"] != "python_breadth_training_v1" or not breadth["sandbox"]["available"]:
        raise ValueError("verified breadth evidence required")
    fresh = breadth["rows"]
    rows = control + fresh
    families = [row["family"] for row in rows]
    if (len(control) != 12 or len(fresh) != 12 or len(set(families)) != 24
            or any(row["split"] != "train" for row in rows)
            or set(families) & set(breadth["excluded_evaluation_families"])):
        raise ValueError("unexpected training family membership")
    state = json.loads(tokenizer_path.read_text())
    if tokenizer_digest(state) != TOKENIZER_SHA:
        raise ValueError("accepted tokenizer checksum mismatch")
    tokenizer = from_dict(state)
    lengths = []
    for row in rows:
        original = row.get("solve", row.get("prompt"))
        spec, separator, _ = original.partition("\nReturn only")
        if not separator:
            raise ValueError("missing canonical instruction boundary")
        signature = row["response"].splitlines()[0]
        prompt = f"{spec}\nReturn only the complete Python function with this exact signature.\n{signature}\n"
        targets = len(tokenizer.encode(row["response"])) + 1
        if len(tokenizer.encode(prompt)) + 2 + targets - 1 > CONTEXT:
            raise ValueError("example exceeds the frozen context")
        lengths.append(targets)
        row["matched_prompt"] = prompt
    total = sum(lengths[:12]) * 8
    counts = match_counts(lengths, ROWS, total)
    arms = {}
    for arm, visits in (("narrow", (8,) * 12), ("broad", counts)):
        order = [index for index, count in enumerate(visits) for _ in range(count)]
        random.Random(SEED).shuffle(order)
        if len(order) != ROWS or sum(lengths[index] for index in order) != total:
            raise ValueError("arms do not match")
        arms[arm] = {"family_counts": dict(Counter(families[index] for index in order)),
                     "order": [families[index] for index in order],
                     "targets_by_update": [sum(lengths[index] for index in order[i:i + BATCH])
                                           for i in range(0, ROWS, BATCH)]}
    return {"schema": "python_breadth_pilot_v1", "base_checkpoint_sha256": BASE_SHA,
            "tokenizer_sha256": TOKENIZER_SHA, "control_sha256": CONTROL_SHA,
            "breadth_sha256": file_sha256(new_path), "examples_per_arm": ROWS,
            "targets_per_arm": total, "batch_size": BATCH, "context": CONTEXT,
            "order_seed": SEED, "model_seed": 1337, "attempts_per_arm": ROWS // BATCH,
            "records": {row["family"]: {"prompt": row["matched_prompt"], "response_sha256":
                        hashlib.sha256(row["response"].encode()).hexdigest(),
                        "targets": length} for row, length in zip(rows, lengths, strict=True)},
            "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "new", "tokenizer", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.control, args.new, args.tokenizer)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
