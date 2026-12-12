import pytest
import torch
import torch.nn as nn

from bsgpt.models.rnn import ManualRNN, RNNCell, RNNLanguageModel, copy_manual_rnn_to_torch


def test_cell_shapes_and_range():
    cell = RNNCell(input_size=4, hidden_size=6)
    h = cell(torch.randn(3, 4), torch.zeros(3, 6))
    assert h.shape == (3, 6)
    assert h.abs().max() <= 1.0  # tanh keeps every number between -1 and 1


def test_cell_matches_the_equation():
    torch.manual_seed(0)
    cell = RNNCell(4, 6)
    x, h_prev = torch.randn(2, 4), torch.randn(2, 6)
    W_xh, b_xh = cell.input_to_hidden.weight, cell.input_to_hidden.bias
    W_hh, b_hh = cell.hidden_to_hidden.weight, cell.hidden_to_hidden.bias
    expected = torch.tanh(x @ W_xh.T + b_xh + h_prev @ W_hh.T + b_hh)
    assert torch.allclose(cell(x, h_prev), expected)


def test_manual_rnn_matches_pytorch_nn_rnn():
    """Our hand-written loop computes exactly what PyTorch's nn.RNN computes."""
    torch.manual_seed(0)
    manual = ManualRNN(input_size=5, hidden_size=7)
    builtin = nn.RNN(input_size=5, hidden_size=7, batch_first=True)
    copy_manual_rnn_to_torch(manual, builtin)

    x = torch.randn(3, 11, 5)
    out_manual, h_manual = manual(x)
    out_builtin, h_builtin = builtin(x)
    assert torch.allclose(out_manual, out_builtin, atol=1e-6)
    assert torch.allclose(h_manual, h_builtin[0], atol=1e-6)  # nn.RNN adds a layer dimension


def test_manual_rnn_carries_memory():
    """Changing the FIRST input must change the LAST output: information flows forward."""
    torch.manual_seed(0)
    rnn = ManualRNN(3, 8)
    x = torch.randn(1, 6, 3)
    x_changed = x.clone()
    x_changed[0, 0] += 1.0
    assert not torch.allclose(rnn(x)[0][:, -1], rnn(x_changed)[0][:, -1])


def test_manual_rnn_uses_the_starting_hidden_state():
    rnn = ManualRNN(3, 4)
    x = torch.randn(2, 5, 3)
    out_zero, _ = rnn(x)
    out_h0, _ = rnn(x, torch.ones(2, 4))
    assert not torch.allclose(out_zero, out_h0)


@pytest.mark.parametrize("impl", ["manual", "torch"])
def test_language_model_shapes(impl):
    model = RNNLanguageModel(vocab_size=10, n_embd=8, hidden_size=16, block_size=12, impl=impl)
    logits, loss = model(torch.randint(10, (2, 12)), torch.randint(10, (2, 12)))
    assert logits.shape == (2, 12, 10)
    assert loss.ndim == 0
    assert model.block_size == 12


def test_both_implementations_have_the_same_parameter_count():
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    manual = RNNLanguageModel(65, impl="manual")
    builtin = RNNLanguageModel(65, impl="torch")
    assert count(manual) == count(builtin)


def test_rnn_beats_bigram_where_context_matters():
    """'a' is followed by 'b' after 'x', and by 'c' after 'y'. A bigram can't tell; an RNN can."""
    torch.manual_seed(0)
    seq = torch.tensor(([0, 1, 2] + [3, 1, 4]) * 40)  # "x a b y a c" repeated
    model = RNNLanguageModel(vocab_size=5, n_embd=8, hidden_size=32, impl="torch")
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    x, y = seq[:-1].unsqueeze(0), seq[1:].unsqueeze(0)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    # A bigram's best loss here is about 0.23 (after 'a' it must guess b or c 50/50).
    assert loss.item() < 0.05


def test_unknown_impl_is_rejected():
    with pytest.raises(ValueError, match="impl"):
        RNNLanguageModel(10, impl="gpu")
