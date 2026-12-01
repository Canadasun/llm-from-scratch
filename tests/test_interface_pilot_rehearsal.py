import pytest
import torch

from training import interface_pilot_rehearsal as rehearsal


def test_rehearsal_rejects_changed_plan_before_loading_corpus(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="checksum mismatch"):
        rehearsal.load_batches(plan, missing, missing, missing)


def test_masked_targets_match_even_when_positions_shift(monkeypatch):
    monkeypatch.setattr(rehearsal, "BATCH", 4)
    monkeypatch.setattr(rehearsal, "FAMILIES", 4)
    monkeypatch.setattr(rehearsal, "ATTEMPTS", 1)
    monkeypatch.setattr(rehearsal, "EXPECTED_TARGETS", 4)
    solve = torch.tensor([[4, -100, -100]] * 4)
    mixed = torch.tensor([[-100, 4, -100]] * 4)
    replay = mixed.clone()
    replay[0, 1] = 5
    batches = {"solve": [(solve, solve)], "mixed": [(mixed, mixed)],
               "mixed_replay": [(replay, replay)]}
    assert all(row["targets"] == 4 for row in rehearsal.summarize(batches).values())
    replay[1, 1] = 6
    with pytest.raises(ValueError, match="retained supervised slot"):
        rehearsal.summarize(batches)
