from collections import Counter
import json
from pathlib import Path

from tokenization import from_dict
from training import interface_pilot_plan as pilot


def test_frozen_schedule_has_matched_targets_and_bounded_exposure():
    pairs = json.loads(Path("docs/training/interface-training-pairs.json").read_text())
    state = json.loads(Path("evals/results/format_probe/tokenizer.json").read_text())
    rows = pairs["rows"]
    tokenizer = from_dict(state)
    order = pilot.schedule(rows, tokenizer)
    assert order == pilot.schedule(rows, tokenizer)
    assert len(order) == 96
    assert sum(slot["replay"] for slot in order) == 24
    assert all(count == 4 for count in Counter(
        (slot["family"], slot["mixed_mode"]) for slot in order
    ).values())
    expected = {row["family"]: len(tokenizer.encode(row["response"])) + 1 for row in rows}
    assert all(slot["target_tokens"] == expected[slot["family"]] for slot in order)
    assert not (set(expected) & set(pairs["heldout_families_excluded"]))


def test_frozen_replay_uses_distinct_training_documents():
    plan = json.loads(Path("docs/training/interface-replay-pilot-plan.json").read_text())
    replay = [slot for slot in plan["slots"] if slot["replay"]]
    assert len({slot["prose"]["document_sha256"] for slot in replay}) == len(replay) == 24
    assert sorted(Counter(slot["prose"]["group_sha256"] for slot in replay).values()) == [12, 12]
    assert sum(slot["target_tokens"] for slot in replay) == plan["prose_targets_in_replay_arm"]
    assert sum(slot["target_tokens"] for slot in plan["slots"]) == plan["target_tokens_per_arm"]
