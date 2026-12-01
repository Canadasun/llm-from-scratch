"""Freeze matched Python-example ordering and training-only prose replay."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from evals.evidence import file_sha256
from evals.format_probe_run import BASE_SHA, TOKENIZER_SHA, tokenizer_digest
from tokenization import from_dict

TRAIN_SHA = "f006af75202045530aa3f24399839d10ded4da0d6e9febd7c8efb05657ba34f3"
EPOCHS = 8
BATCH = 8
SEED = 1338
CONTEXT = 512
REPLAY_PREFIX = 64


def schedule(rows, tokenizer):
    order, rng = [], random.Random(SEED)
    for epoch in range(EPOCHS):
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            row = rows[index]
            n = len(tokenizer.encode(row["response"])) + 1
            for mode in ("solve", "transfer"):
                if len(tokenizer.encode(row[mode])) + 2 + n - 1 > CONTEXT:
                    raise ValueError("training example exceeds the frozen context")
            order.append({"family": row["family"], "target_tokens": n,
                          "mixed_mode": "transfer" if (epoch + index) % 2 else "solve",
                          "replay": position % 4 == 0})
    return order


def replay_documents(path, tokenizer, maximum):
    hasher, groups, seen, documents = hashlib.sha256(), Counter(), set(), []
    with path.open("rb") as stream:
        for index, raw in enumerate(stream):
            hasher.update(raw)
            if len(documents) >= 24 or b'"rfc-nist-prose"' not in raw:
                continue
            row = json.loads(raw)
            if (row["source"] != "rfc-nist-prose" or groups[row["group"]] >= 12
                    or row["licences"] != ["IETF-RFC/NIST-public"]):
                continue
            doc_sha = hashlib.sha256(row["text"].encode()).hexdigest()
            if doc_sha in seen:
                continue
            tokens = tokenizer.encode(row["text"])
            if len(tokens) < REPLAY_PREFIX + maximum:
                continue
            groups[row["group"]] += 1
            seen.add(doc_sha)
            documents.append({"row": index, "group_sha256": hashlib.sha256(row["group"].encode()).hexdigest(),
                              "document_sha256": doc_sha,
                              "licences": row["licences"], "tokens": tokens[:REPLAY_PREFIX + maximum]})
    if hasher.hexdigest() != TRAIN_SHA or len(documents) != 24:
        raise ValueError("pinned training prose inputs could not be verified")
    return documents


def build(pairs_path, tokenizer_path, corpus_path):
    pairs = json.loads(pairs_path.read_text())
    state = json.loads(tokenizer_path.read_text())
    if tokenizer_digest(state) != TOKENIZER_SHA:
        raise ValueError("unexpected tokenizer")
    if pairs["schema"] != "interface_training_pairs_v1" or not pairs["sandbox"]["available"]:
        raise ValueError("expected isolated reference verification")
    rows = pairs["rows"]
    if len(rows) != 12 or len({row["family"] for row in rows}) != 12:
        raise ValueError("expected twelve distinct paired training families")
    if any(row["split"] != "train" or row["family"] in pairs["heldout_families_excluded"] for row in rows):
        raise ValueError("invalid training family membership")
    tokenizer = from_dict(state)
    order = schedule(rows, tokenizer)
    replay = [row for row in order if row["replay"]]
    if len(replay) != 24 or len(order) % BATCH:
        raise ValueError("schedule does not match frozen budget")
    prose = replay_documents(corpus_path, tokenizer, max(row["target_tokens"] for row in replay))
    for slot, document in zip(replay, prose, strict=True):
        tokens = document.pop("tokens")[:REPLAY_PREFIX + slot["target_tokens"]]
        document["prefix_tokens"] = REPLAY_PREFIX
        document["token_sha256"] = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        slot["prose"] = document
    return {
        "schema": "interface_replay_pilot_v1", "base_checkpoint_sha256": BASE_SHA,
        "training_pairs_sha256": file_sha256(pairs_path), "prose_training_corpus_sha256": TRAIN_SHA,
        "tokenizer_sha256": TOKENIZER_SHA, "epochs": EPOCHS, "examples_per_update": BATCH,
        "context": CONTEXT, "order_seed": SEED, "model_seed": 1337,
        "attempts_per_arm": len(order) // BATCH, "target_tokens_per_arm": sum(row["target_tokens"] for row in order),
        "prose_targets_in_replay_arm": sum(row["target_tokens"] for row in replay), "slots": order,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "tokenizer", "corpus", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    plan = build(args.pairs, args.tokenizer, args.corpus)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({key: plan[key] for key in ("attempts_per_arm", "target_tokens_per_arm",
                                                 "prose_targets_in_replay_arm")}))


if __name__ == "__main__":
    main()
