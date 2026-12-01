import math

import pytest
import torch

from model import GPT, GPTConfig
from training import interface_pilot_train as pilot
from train import lr_for


def test_update_weights_each_visible_target_once_and_finishes_at_lr_floor():
    torch.manual_seed(12)
    model = GPT(GPTConfig(vocab_size=16, block_size=4, n_layer=1,
                          n_head=2, n_embd=16, dropout=0))
    cfg = pilot.recipe(model)
    assert math.isclose(lr_for(0, cfg), 5e-6)
    assert math.isclose(lr_for(1, cfg), 1e-5)
    assert math.isclose(lr_for(pilot.ATTEMPTS - 1, cfg), 1e-6)
    optimizer, autocast, scaler, _ = pilot.initialize_optimizer(model, cfg, "cpu")
    x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    y = torch.tensor([[-100, -100, -100, 5], [-100, 7, 8, 9]])
    with torch.no_grad():
        logits, _ = model(x)
        selected = y.ne(-100)
        expected = -logits[selected].log_softmax(-1).gather(1, y[selected][:, None]).mean()
    got = pilot.checked_update(model, optimizer, scaler, autocast, x, y, grad_clip=1)
    assert math.isclose(got, expected.item(), rel_tol=1e-6)
    assert optimizer.state


def test_nonfinite_gradients_reject_before_optimizer_step():
    model = GPT(GPTConfig(vocab_size=16, block_size=4, n_layer=1,
                          n_head=2, n_embd=16, dropout=0))
    first = next(model.parameters())
    first.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
    original = first.detach().clone()
    optimizer, autocast, scaler, _ = pilot.initialize_optimizer(model, pilot.recipe(model), "cpu")
    x = torch.tensor([[1, 2, 3, 4]])
    with pytest.raises(RuntimeError, match="nonfinite pilot gradient"):
        pilot.checked_update(model, optimizer, scaler, autocast, x, x, grad_clip=1)
    assert torch.equal(first.detach(), original)
    assert not optimizer.state
