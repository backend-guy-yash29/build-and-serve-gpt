"""Tests for Exercise 1.

Run: uv run pytest exercises/phase2_rnn/test_ex1_rnn_from_scratch.py -v
"""

import math

import torch
import torch.nn as nn

from exercises._loader import load

ex = load("phase2_rnn", "ex1_rnn_from_scratch")


def random_weights(input_size=3, hidden_size=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(hidden_size, input_size, generator=g),
        torch.randn(hidden_size, hidden_size, generator=g) * 0.5,
        torch.randn(hidden_size, generator=g),
        torch.randn(hidden_size, generator=g),
    )


def test_step1_rnn_step_shape():
    W_xh, W_hh, b_xh, b_hh = random_weights()
    h = ex.rnn_step(torch.randn(2, 3), torch.zeros(2, 5), W_xh, W_hh, b_xh, b_hh)
    assert h.shape == (2, 5), "(B, hidden_size)"


def test_step1_rnn_step_matches_nn_rnncell():
    W_xh, W_hh, b_xh, b_hh = random_weights()
    cell = nn.RNNCell(3, 5)
    with torch.no_grad():
        cell.weight_ih.copy_(W_xh)
        cell.weight_hh.copy_(W_hh)
        cell.bias_ih.copy_(b_xh)
        cell.bias_hh.copy_(b_hh)
    x, h = torch.randn(4, 3), torch.randn(4, 5)
    assert torch.allclose(ex.rnn_step(x, h, W_xh, W_hh, b_xh, b_hh), cell(x, h), atol=1e-6)


def test_step2_unroll_shapes():
    W_xh, W_hh, b_xh, b_hh = random_weights()
    outputs, h_last = ex.rnn_unroll(torch.randn(2, 7, 3), torch.zeros(2, 5), W_xh, W_hh, b_xh, b_hh)
    assert outputs.shape == (2, 7, 5), "outputs: (B, T, hidden_size)"
    assert h_last.shape == (2, 5), "h_last: (B, hidden_size)"


def test_step2_last_output_is_h_last():
    W_xh, W_hh, b_xh, b_hh = random_weights()
    outputs, h_last = ex.rnn_unroll(torch.randn(2, 7, 3), torch.zeros(2, 5), W_xh, W_hh, b_xh, b_hh)
    assert torch.allclose(outputs[:, -1], h_last)


def test_step2_unroll_matches_nn_rnn():
    W_xh, W_hh, b_xh, b_hh = random_weights()
    rnn = nn.RNN(3, 5, batch_first=True)
    with torch.no_grad():
        rnn.weight_ih_l0.copy_(W_xh)
        rnn.weight_hh_l0.copy_(W_hh)
        rnn.bias_ih_l0.copy_(b_xh)
        rnn.bias_hh_l0.copy_(b_hh)
    x, h0 = torch.randn(2, 7, 3), torch.randn(2, 5)
    expected, _ = rnn(x, h0.unsqueeze(0))
    outputs, _ = ex.rnn_unroll(x, h0, W_xh, W_hh, b_xh, b_hh)
    assert torch.allclose(outputs, expected, atol=1e-6), "check the order: tanh(x W_xh.T + ...)"


def test_step3_parameters_have_the_right_names_and_shapes():
    rnn = ex.MyRNN(3, 5)
    shapes = {name: tuple(p.shape) for name, p in rnn.named_parameters()}
    assert shapes == {"W_xh": (5, 3), "W_hh": (5, 5), "b_xh": (5,), "b_hh": (5,)}


def test_step3_starting_values_are_small():
    torch.manual_seed(0)
    rnn = ex.MyRNN(3, 100)
    k = 1 / math.sqrt(100)
    for name, p in rnn.named_parameters():
        assert p.abs().max() <= k, f"{name} should be between -{k} and {k}"
        assert p.abs().max() > k / 2, f"{name} looks too small: did you multiply by k?"


def test_step3_forward_starts_from_zeros_by_default():
    torch.manual_seed(0)
    rnn = ex.MyRNN(3, 5)
    x = torch.randn(2, 4, 3)
    out_default, _ = rnn(x)
    out_zeros, _ = rnn(x, torch.zeros(2, 5))
    assert torch.allclose(out_default, out_zeros)


def test_step3_gradients_reach_every_weight():
    rnn = ex.MyRNN(3, 5)
    _, h = rnn(torch.randn(2, 4, 3))
    h.sum().backward()
    for name, p in rnn.named_parameters():
        assert p.grad is not None, f"{name} got no gradient: is it an nn.Parameter?"


def test_step4_language_model_shapes():
    model = ex.MyRNNLanguageModel(vocab_size=10, n_embd=4, hidden_size=8)
    logits, loss = model(torch.randint(10, (2, 6)))
    assert logits.shape == (2, 6, 10) and loss is None
    _, loss = model(torch.randint(10, (2, 6)), torch.randint(10, (2, 6)))
    assert loss.ndim == 0


def test_step4_language_model_uses_context():
    """After 'x', 'a' is followed by 'b'; after 'y', by 'c'. Only a model with memory gets this."""
    torch.manual_seed(0)
    seq = torch.tensor(([0, 1, 2] + [3, 1, 4]) * 30)  # "x a b y a c" repeated
    model = ex.MyRNNLanguageModel(vocab_size=5, n_embd=8, hidden_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=0.02)
    x, y = seq[:-1].unsqueeze(0), seq[1:].unsqueeze(0)
    for _ in range(150):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, f"loss {loss.item():.3f}: a bigram can't go below 0.23 here"
