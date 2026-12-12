"""Tests for Exercise 2.

Run: uv run pytest exercises/phase2_rnn/test_ex2_gradients.py -v
"""

import math

import torch

from bsgpt.models.rnn import ManualRNN
from exercises._loader import load

ex = load("phase2_rnn", "ex2_gradients")


def test_step1_shape():
    torch.manual_seed(0)
    grads = ex.gradient_by_position(ManualRNN(4, 16), torch.randn(1, 12, 4))
    assert grads.shape == (12,), "one number per position"


def test_step1_does_not_change_the_input():
    x = torch.randn(1, 5, 4)
    ex.gradient_by_position(ManualRNN(4, 8), x)
    assert x.grad is None, "work on a detached copy of x"


def test_step1_gradients_vanish_for_early_positions():
    torch.manual_seed(0)
    grads = ex.gradient_by_position(ManualRNN(8, 32), torch.randn(1, 30, 8))
    assert grads[-1] > 1000 * grads[0], "the most recent input should matter far more"


def test_step1_works_with_nn_rnn_too():
    torch.manual_seed(0)

    class Wrapped(torch.nn.Module):  # nn.RNN's h_n has an extra layer dimension
        def __init__(self):
            super().__init__()
            self.rnn = torch.nn.RNN(4, 8, batch_first=True)

        def forward(self, x):
            out, h = self.rnn(x)
            return out, h[0]

    assert ex.gradient_by_position(Wrapped(), torch.randn(1, 6, 4)).shape == (6,)


def make_grads(scale):
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3)
    (model(torch.randn(5, 4)) * scale).pow(2).sum().backward()
    return model


def test_step2_returns_the_total_before_clipping():
    model = make_grads(100.0)
    expected = math.sqrt(sum((p.grad**2).sum().item() for p in model.parameters()))
    total = ex.clip_gradients(model.parameters(), max_norm=1.0)
    assert isinstance(total, float)
    assert math.isclose(total, expected, rel_tol=1e-5)


def test_step2_matches_pytorch():
    mine, theirs = make_grads(100.0), make_grads(100.0)
    ex.clip_gradients(mine.parameters(), max_norm=1.0)
    torch.nn.utils.clip_grad_norm_(theirs.parameters(), max_norm=1.0)
    for a, b in zip(mine.parameters(), theirs.parameters(), strict=True):
        assert torch.allclose(a.grad, b.grad, atol=1e-6)


def test_step2_total_after_clipping_is_max_norm():
    model = make_grads(100.0)
    ex.clip_gradients(model.parameters(), max_norm=2.0)
    after = math.sqrt(sum((p.grad**2).sum().item() for p in model.parameters()))
    assert math.isclose(after, 2.0, rel_tol=1e-4)


def test_step2_small_gradients_are_left_alone():
    model = make_grads(0.001)
    before = [p.grad.clone() for p in model.parameters()]
    ex.clip_gradients(model.parameters(), max_norm=1.0)
    for a, b in zip(before, model.parameters(), strict=True):
        assert torch.equal(a, b.grad), "only scale DOWN, and only when the total is too big"
