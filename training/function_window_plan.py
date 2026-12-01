"""Freeze paired training windows for a complete-function exposure experiment."""

import argparse
import ast
import hashlib
import json
import random
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np

from data.shards import load_manifest, sha256_file
from special_tokens import ENDOFTEXT

SHARD_SHA = "57af602d753c003ae446721d9ad25144c56a432e3b5daf52925a9b6ed9fafcfd"
BLOCK = 1024
PAIRS = 512
SEED = 1731


def verified_rows(path, expected):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for raw in stream:
            hasher.update(raw)
            yield json.loads(raw)
    if hasher.hexdigest() != expected:
        raise ValueError(f"{path.name} differs from the corpus manifest")


def documents(shards):
    for shard, tokens, starts in shards:
        for index, start in enumerate(starts):
            end = starts[index + 1] if index + 1 < len(starts) else len(tokens)
            yield shard, int(start), int(end)


def function_spans(text, encoded, tokenizer):
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return []
    line_bytes = [0]
    for line in text.encode("utf-8").splitlines(keepends=True):
        line_bytes.append(line_bytes[-1] + len(line))
    token_bytes = [0]
    for token in encoded:
        token_bytes.append(token_bytes[-1] + len(tokenizer.vocab[token]))
    spans = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = line_bytes[node.lineno - 1] + node.col_offset
            end = line_bytes[node.end_lineno - 1] + node.end_col_offset
            # Include entire tokens containing either endpoint.
            spans.add((bisect_right(token_bytes, start) - 1, bisect_left(token_bytes, end)))
    return sorted(spans)


def draw_pairs(candidates, arrays, tokenizer, rng):
    span = BLOCK + 1
    rows, groups, document_hashes, window_hashes = [], set(), set(), set()
    for row, (shard, doc_start, doc_end) in candidates:
        group = hashlib.sha256(row["group"].encode()).hexdigest()
        document_hash = hashlib.sha256(row["text"].encode()).hexdigest()
        if group in groups or document_hash in document_hashes:
            continue
        encoded = tokenizer.encode(row["text"])
        stored = arrays[shard][doc_start:doc_end]
        if not np.array_equal(encoded + [tokenizer.special_id(ENDOFTEXT)], stored):
            raise ValueError("sampled document does not match its pinned shard")
        spans = function_spans(row["text"], encoded, tokenizer)
        eligible = [(start, end) for start, end in spans if 1 <= start and end > span and end - start <= BLOCK]
        if not eligible:
            continue
        fn_start, fn_end = rng.choice(eligible)
        max_offset = len(encoded) - span
        control = rng.randrange(max_offset + 1)
        # Input position zero is preceding context, leaving every function token
        # in the model's shifted-target positions.
        treatment = rng.randint(max(0, fn_end - span), min(fn_start - 1, max_offset))
        def make_window(offset):
            window = stored[offset:offset + span]
            return {"start": doc_start + offset, "sha256": hashlib.sha256(window.tobytes()).hexdigest(),
                    "complete_target_functions": sum(offset < start and end <= offset + span
                                                     for start, end in spans)}
        control_window = make_window(control)
        treatment_window = make_window(treatment)
        hashes = {control_window["sha256"], treatment_window["sha256"]}
        if hashes & window_hashes:
            continue
        window_hashes.update(hashes)
        groups.add(group)
        document_hashes.add(document_hash)
        rows.append({"shard": shard, "doc_start": doc_start, "doc_end": doc_end, "group_sha256": group,
                     "document_sha256": document_hash, "function_start": doc_start + fn_start,
                     "function_end_exclusive": doc_start + fn_end,
                     "control": control_window, "treatment": treatment_window})
        if len(rows) == PAIRS:
            return rows
    raise ValueError(f"only {len(rows)} distinct eligible pairs")


def build(data_dir, corpus_dir):
    manifest, shard_digest, tokenizer = load_manifest(data_dir, verify=True, expect_sha256=SHARD_SHA)
    corpus_path = corpus_dir / "corpus-manifest.json"
    corpus = json.loads(corpus_path.read_text())
    manifest_hash = sha256_file(corpus_path)
    if manifest_hash != sha256_file(data_dir / "corpus-manifest.json"):
        raise ValueError("corpus manifest differs from the shard provenance copy")
    files = corpus["files"]
    val_groups = {row["group"] for row in verified_rows(corpus_dir / "val.jsonl", files["val.jsonl"]["sha256"])}
    val_hashes = {hashlib.sha256(row["text"].encode()).digest() for row in
                  verified_rows(corpus_dir / "val.jsonl", files["val.jsonl"]["sha256"])}
    shards = []
    for rec in manifest["splits"]["train"]["shards"]:
        starts = np.fromfile(data_dir / rec["index"], dtype="<u8")
        if not len(starts) or starts[0] != 0 or np.any(starts[1:] <= starts[:-1]) or starts[-1] >= rec["tokens"]:
            raise ValueError("invalid training document index")
        shards.append((rec["file"], np.memmap(data_dir / rec["file"], mode="r", dtype="<u2"), starts))
    rng = random.Random(SEED)
    pool, seen = [], 0
    train_rows = (row for row in verified_rows(corpus_dir / "train.jsonl", files["train.jsonl"]["sha256"])
                  if row["text"])
    for row, bounds in zip(train_rows, documents(shards), strict=True):
        if (row["source"] != "bigcode/the-stack-dedup" or not row["group"].startswith("stack:")
                or bounds[2] - bounds[1] < 2 * (BLOCK + 1) or row["group"] in val_groups):
            continue
        seen += 1
        pick = seen - 1 if len(pool) < 4096 else rng.randrange(seen)
        if pick < 4096 and hashlib.sha256(row["text"].encode()).digest() not in val_hashes:
            if len(pool) < 4096:
                pool.append((row, bounds))
            else:
                pool[pick] = (row, bounds)
    rng.shuffle(pool)
    rows = draw_pairs(pool, {name: tokens for name, tokens, _ in shards}, tokenizer, rng)
    hits = {arm: sum(row[arm]["start"] < row["function_start"]
                     and row["function_end_exclusive"] <= row[arm]["start"] + BLOCK + 1 for row in rows)
            for arm in ("control", "treatment")}
    if hits["treatment"] != PAIRS or hits["control"] > 3 * PAIRS // 4:
        raise ValueError("matched window plan fails the predeclared exposure contrast")
    return {"schema": "function_window_pairs_v1", "seed": SEED, "block_size": BLOCK,
            "shard_manifest_sha256": shard_digest, "tokenizer_sha256": manifest["tokenizer_sha256"],
            "corpus_manifest_sha256": manifest_hash, "training_json_sha256": files["train.jsonl"]["sha256"],
            "validation_json_sha256": files["val.jsonl"]["sha256"],
            "selected_function_target_hits": hits, "pairs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new output path for a frozen plan")
    plan = build(args.data_dir, args.corpus_dir)
    with args.out.open("x", encoding="utf-8") as dest:
        json.dump(plan, dest, indent=2, sort_keys=True)
        dest.write("\n")
    print(json.dumps({"sha256": sha256_file(args.out), "pairs": len(plan["pairs"]),
                      "hits": plan["selected_function_target_hits"]}))


if __name__ == "__main__":
    main()
