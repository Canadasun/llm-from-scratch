from contextlib import nullcontext

import pytest
import torch

from config import TrainConfig
from model import GPT, GPTConfig
from train import make_autocast, train_step
from training.track_b_rehearsal import same


def test_strict_training_rejects_nonfinite_gradient_before_update():
    model = GPT(GPTConfig(vocab_size=16, block_size=4, n_layer=1, n_head=2, n_embd=16))
    optimizer = torch.optim.AdamW(model.parameters())
    _, scaler, _ = make_autocast("cpu")
    parameter = next(model.parameters())
    original = parameter.detach().clone()
    parameter.register_hook(lambda value: torch.full_like(value, float("nan")))

    class Batch:
        def sample(self, *args, **kwargs):
            return torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 3, 4, 5]])

    cfg = TrainConfig(block_size=4, batch_size=1, strict_updates=True)
    with pytest.raises(RuntimeError, match="no completed update recorded"):
        train_step(model, optimizer, scaler, Batch(), cfg, "cpu", nullcontext, None)
    assert torch.equal(parameter.detach(), original)
    assert not optimizer.state


def test_resume_comparison_checks_nested_optimizer_tensors_and_dtypes():
    base = {"opt": [None, {"state": torch.tensor([1, 2])}]}
    assert same(base, {"opt": [None, {"state": torch.tensor([1, 2])}]})
    assert not same(base, {"opt": [None, {"state": torch.tensor([1, 3])}]})
    assert not same(base, {"opt": [None, {"state": torch.tensor([1, 2], dtype=torch.int32)}]})


def test_efficient_runtime_disallows_fallback_and_restores_flags():
    from training.track_b_rehearsal import rehearsal_runtime

    original = (torch.backends.cuda.math_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled())
    with rehearsal_runtime("efficient"):
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.backends.cuda.math_sdp_enabled()
        assert torch.backends.cuda.mem_efficient_sdp_enabled()
        assert not torch.backends.cuda.flash_sdp_enabled()
    assert (torch.backends.cuda.math_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled()) == original
