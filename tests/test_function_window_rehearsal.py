import pytest
import torch

from training import function_window_rehearsal as rehearsal


def test_schedule_has_each_pair_once_per_epoch_and_rejects_overrun(monkeypatch):
    monkeypatch.setattr(rehearsal, "PAIRS", 8)
    monkeypatch.setattr(rehearsal, "BLOCK", 3)
    monkeypatch.setattr(rehearsal, "BATCH", 2)
    windows = torch.arange(32).reshape(8, 4)
    control = rehearsal.PairedBatches(windows)
    treatment = rehearsal.PairedBatches(windows + 100)
    assert control.order == treatment.order == rehearsal.pair_order()
    for epoch in range(rehearsal.EPOCHS):
        assert sorted(control.order[epoch * 8:(epoch + 1) * 8]) == list(range(8))
    for _ in range(16):
        x, y = control.sample(2, 3, None)
        tx, ty = treatment.sample(2, 3, None)
        assert torch.equal(x[:, 1:], y[:, :-1])
        assert torch.equal(tx - 100, x)
        assert torch.equal(ty - 100, y)
    with pytest.raises(ValueError, match="budget exhausted"):
        control.sample(2, 3, None)


def test_loader_rejects_modified_plan_before_opening_shards(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    with pytest.raises(ValueError, match="checksum mismatch"):
        rehearsal.load_windows(tmp_path / "missing", plan)
