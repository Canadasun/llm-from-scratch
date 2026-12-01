import pytest
import torch

from model import GPT, GPTConfig
from training import function_window_pilot as pilot
from training.sampler_control import tensor_digest


def test_real_update_consumes_one_frozen_attempt(monkeypatch):
    monkeypatch.setattr(pilot, "PAIRS", 8)
    monkeypatch.setattr(pilot, "BLOCK", 4)
    monkeypatch.setattr(pilot, "BATCH", 2)
    monkeypatch.setattr(pilot, "ACCUMULATION", 2)
    from training import function_window_rehearsal as rehearsal
    monkeypatch.setattr(rehearsal, "PAIRS", 8)
    monkeypatch.setattr(rehearsal, "BLOCK", 4)
    monkeypatch.setattr(rehearsal, "BATCH", 2)
    model = GPT(GPTConfig(vocab_size=64, block_size=4, n_layer=1, n_head=2, n_embd=16))
    cfg = pilot.recipe(model)
    batches = pilot.PairedBatches(torch.arange(40).reshape(8, 5))
    optimizer, autocast, scaler, _ = pilot.initialize_optimizer(model, cfg, "cpu")
    before = tensor_digest(model)
    assert pilot.checked_update(model, optimizer, scaler, batches, cfg, "cpu", autocast) > 0
    assert batches.position == 4
    assert optimizer.state and tensor_digest(model) != before


def test_preflight_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires an available CUDA worker"):
        pilot.runtime_preflight("cuda")


@pytest.mark.parametrize("loss,new_scale", [(float("nan"), 1024), (1.0, 512)])
def test_failed_update_stops_arm(monkeypatch, loss, new_scale):
    class Scaler:
        scale = 1024

        def get_scale(self):
            return self.scale

    scaler = Scaler()

    def update(*args):
        scaler.scale = new_scale
        return torch.tensor(loss)

    monkeypatch.setattr(pilot, "train_step", update)
    with pytest.raises(RuntimeError, match="nonfinite train loss or skipped optimizer update"):
        pilot.checked_update(None, None, scaler, None, None, "cuda", None)
