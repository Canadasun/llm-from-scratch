import json
from pathlib import Path

import pytest

from training.breadth_pilot_plan import build, match_counts


def test_exact_budget_search_and_unsatisfiable_plan():
    counts = match_counts([30, 40, 70], 12, 560)
    assert sum(counts) == 12
    assert sum(count * length for count, length in zip(counts, [30, 40, 70])) == 560
    assert all(2 <= count <= 6 for count in counts)
    with pytest.raises(ValueError, match="cannot match"):
        match_counts([30, 40, 70], 12, 561)


def test_reproduces_frozen_schedule():
    root = Path("docs/training")
    plan = build(root / "interface-training-pairs.json", root / "breadth-training-families.json",
                 Path("evals/results/format_probe/tokenizer.json"))
    assert plan == json.loads((root / "breadth-pilot-plan.json").read_text())
    assert len(plan["arms"]["narrow"]["family_counts"]) == 12
    assert len(plan["arms"]["broad"]["family_counts"]) == 24
    assert all(sum(arm["targets_by_update"]) == 6920 for arm in plan["arms"].values())


def test_rehearsal_rejects_a_modified_plan(tmp_path):
    from training.breadth_pilot_rehearsal import PLAN_SHA, read

    path = tmp_path / "modified.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="pinned artifact checksum mismatch"):
        read(path, PLAN_SHA)
