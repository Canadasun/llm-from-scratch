"""Load and rehearse the frozen three-arm interface pilot without weight updates."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from evals.evidence import file_sha256
from evals.format_probe_run import BASE_SHA, TOKENIZER_SHA, tokenizer_digest
from tokenization import from_dict
from training.interface_pilot_plan import BATCH, CONTEXT, EPOCHS, REPLAY_PREFIX, SEED, TRAIN_SHA
from training.interface_pilot_plan import replay_documents, schedule
from training.sampler_control import deterministic_runtime, tensor_digest, warm_start
from training.sft import encode_row

PLAN_SHA = "fb02ec41f0e0f5bbd19f62182858f6f9aed6c3a52142a086a2699f811306fefa"
PAIRS_SHA = "ba5899785d77a2bb34bf643247ef8f8a9ee6c6e48b5ae089a1a983fcc7da558f"
ARMS = ("solve", "mixed", "mixed_replay")
EXPECTED_TARGETS = 6920
EXPECTED_REPLAY_TARGETS = 1881
MODEL_SEED = 1337
ATTEMPTS = 12
FAMILIES = 12


def pack_prose(slots, tokenizer, corpus_path):
    selected = [slot for slot in slots if slot["replay"]]
    documents = replay_documents(corpus_path, tokenizer, max(slot["target_tokens"] for slot in selected))
    return [{**doc, "tokens": doc["tokens"][:REPLAY_PREFIX + slot["target_tokens"]]}
            for slot, doc in zip(selected, documents, strict=True)]


def load_batches(plan_path, pairs_path, tokenizer_path, corpus_path=None, *, packed_prose=None):
    if (corpus_path is None) == (packed_prose is None):
        raise ValueError("provide exactly one training corpus or packed replay artifact")
    if file_sha256(plan_path) != PLAN_SHA or file_sha256(pairs_path) != PAIRS_SHA:
        raise ValueError("training pairs or replay plan checksum mismatch")
    plan = json.loads(plan_path.read_text())
    pairs = json.loads(pairs_path.read_text())
    state = json.loads(tokenizer_path.read_text())
    if tokenizer_digest(state) != TOKENIZER_SHA:
        raise ValueError("unexpected accepted tokenizer")
    frozen = {
        "schema": "interface_replay_pilot_v1",
        "base_checkpoint_sha256": BASE_SHA,
        "training_pairs_sha256": PAIRS_SHA,
        "prose_training_corpus_sha256": TRAIN_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "epochs": EPOCHS,
        "examples_per_update": BATCH,
        "context": CONTEXT,
        "order_seed": SEED,
        "model_seed": MODEL_SEED,
        "attempts_per_arm": ATTEMPTS,
        "target_tokens_per_arm": EXPECTED_TARGETS,
        "prose_targets_in_replay_arm": EXPECTED_REPLAY_TARGETS,
    }
    if any(plan[key] != value for key, value in frozen.items()):
        raise ValueError("plan does not match the fixed training recipe")
    tokenizer = from_dict(state)
    slots = plan["slots"]
    if [{k: v for k, v in slot.items() if k != "prose"} for slot in slots] != schedule(pairs["rows"], tokenizer):
        raise ValueError("frozen slot order differs from the seeded schedule")
    selected = [slot for slot in slots if slot["replay"]]
    documents = (pack_prose(slots, tokenizer, corpus_path) if corpus_path is not None
                 else json.loads(packed_prose.read_text()))
    replay = {}
    for slot, document in zip(selected, documents, strict=True):
        tokens = document.pop("tokens")
        if (len(tokens) != REPLAY_PREFIX + slot["target_tokens"]
                or any(type(token) is not int or not 0 <= token < tokenizer.vocab_size for token in tokens)):
            raise ValueError("invalid replay token data")
        token_sha = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        if slot["prose"] != {**document, "prefix_tokens": REPLAY_PREFIX, "token_sha256": token_sha}:
            raise ValueError("replay document or token checksum mismatch")
        encoded = torch.tensor(tokens, dtype=torch.long)
        inputs, targets = encoded[:-1], encoded[1:].clone()
        targets[:REPLAY_PREFIX - 1] = -100
        replay[document["row"]] = (inputs, targets)

    examples = {}
    for row in pairs["rows"]:
        for mode in ("solve", "transfer"):
            pair = encode_row({"prompt": row[mode], "response": row["response"]}, tokenizer, CONTEXT)
            if pair is None:
                raise ValueError("supervised example exceeds the fixed context")
            examples[row["family"], mode] = pair

    batches = {}
    for arm in ARMS:
        arm_batches = []
        for begin in range(0, len(slots), BATCH):
            x = torch.zeros((BATCH, CONTEXT), dtype=torch.long)
            y = torch.full((BATCH, CONTEXT), -100, dtype=torch.long)
            for index, slot in enumerate(slots[begin:begin + BATCH]):
                if arm == "mixed_replay" and slot["replay"]:
                    inputs, targets = replay[slot["prose"]["row"]]
                else:
                    mode = "solve" if arm == "solve" else slot["mixed_mode"]
                    inputs, targets = examples[slot["family"], mode]
                if int(targets.ne(-100).sum()) != slot["target_tokens"]:
                    raise ValueError("unmasked targets do not match the frozen slot")
                visible = targets[:-1].ne(-100)
                if not torch.equal(inputs[1:][visible], targets[:-1][visible]):
                    raise ValueError("targets do not follow the input token stream")
                x[index, :len(inputs)] = inputs
                y[index, :len(targets)] = targets
            arm_batches.append((x, y))
        batches[arm] = arm_batches
    return batches, tokenizer


def summarize(batches):
    rows = {}
    for arm, updates in batches.items():
        x_hash, y_hash = hashlib.sha256(), hashlib.sha256()
        counts = []
        for x, y in updates:
            x_hash.update(x.numpy().astype("<i8").tobytes())
            y_hash.update(y.numpy().astype("<i8").tobytes())
            counts.append(int(y.ne(-100).sum()))
        if len(counts) != ATTEMPTS or sum(counts) != EXPECTED_TARGETS:
            raise ValueError("incorrect rehearsal update or target budget")
        rows[arm] = {"attempts": len(counts), "targets_by_attempt": counts,
                     "targets": sum(counts), "inputs_sha256": x_hash.hexdigest(),
                     "masked_targets_sha256": y_hash.hexdigest()}
    if any(rows[arm]["targets_by_attempt"] != rows["solve"]["targets_by_attempt"] for arm in ARMS[1:]):
        raise ValueError("target budgets differ between arms")
    if len({row["inputs_sha256"] for row in rows.values()}) != len(ARMS):
        raise ValueError("expected distinct prompts and replay inputs")
    for batch_index, ((_, solve_y), (_, mixed_y), (_, replay_y)) in enumerate(zip(
        batches["solve"], batches["mixed"], batches["mixed_replay"], strict=True
    )):
        for row, (solve, mixed, replay) in enumerate(zip(solve_y, mixed_y, replay_y, strict=True)):
            if not torch.equal(solve[solve != -100], mixed[mixed != -100]):
                raise ValueError("solve and mixed labels differ in a matched slot")
            position = (batch_index * BATCH + row) % FAMILIES
            if position % 4 == 0:
                if torch.equal(mixed[mixed != -100], replay[replay != -100]):
                    raise ValueError("replay slot did not replace supervised targets")
            elif not torch.equal(mixed, replay):
                raise ValueError("replay arm altered a retained supervised slot")
    return rows


def rehearse(args):
    batches, tokenizer = load_batches(args.plan, args.pairs, args.tokenizer, args.corpus)
    rows = summarize(batches)
    with deterministic_runtime():
        for arm in ARMS:
            model, _, cfg = warm_start(args.base, BASE_SHA, tokenizer, "cpu", MODEL_SEED)
            if cfg["block_size"] < CONTEXT:
                raise ValueError("model context cannot fit the planned batch")
            rows[arm]["initial_tensors_sha256"] = tensor_digest(model)
            rows[arm]["initial_rng_sha256"] = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
            del model
    for key in ("initial_tensors_sha256", "initial_rng_sha256"):
        if len({row[key] for row in rows.values()}) != 1:
            raise ValueError(f"arm initialization differs: {key}")
    if file_sha256(args.base) != BASE_SHA:
        raise ValueError("accepted base changed during rehearsal")
    return {"schema": "interface_replay_rehearsal_v1", "plan_sha256": PLAN_SHA,
            "checkpoint_sha256": BASE_SHA, "torch": str(torch.__version__),
            "optimizer_updates": 0, "prose_targets_in_replay_arm": EXPECTED_REPLAY_TARGETS, "arms": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "pairs", "tokenizer", "corpus", "base", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use an unused report path")
    result = rehearse(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
