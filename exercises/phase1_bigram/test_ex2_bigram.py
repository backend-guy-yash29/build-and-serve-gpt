"""Tests for Exercise 2. Run: uv run pytest exercises/phase1_bigram/test_ex2_bigram.py -v"""

import math

import torch

from exercises._loader import load

ex = load("phase1_bigram", "ex2_bigram")

# "hello help hell" with vocabulary [' ', 'e', 'h', 'l', 'o', 'p']
TEXT = "hello help hell"
CHARS = sorted(set(TEXT))
IDS = torch.tensor([CHARS.index(c) for c in TEXT])
V = len(CHARS)
L = CHARS.index("l")


def test_step1_count_bigrams_shape_and_total():
    counts = ex.count_bigrams(IDS, V)
    assert counts.shape == (V, V)
    assert counts.sum().item() == len(TEXT) - 1, "one count per neighbouring pair"


def test_step1_count_bigrams_values():
    counts = ex.count_bigrams(IDS, V)
    # after 'l' comes: 'l' twice (heLLo, heLL), 'o' once, 'p' once
    assert counts[L, CHARS.index("l")] == 2
    assert counts[L, CHARS.index("o")] == 1
    assert counts[L, CHARS.index("p")] == 1


def test_step2_rows_sum_to_one():
    probs = ex.counts_to_probs(ex.count_bigrams(IDS, V))
    assert torch.allclose(probs.sum(dim=1), torch.ones(V)), "each ROW must sum to 1 (keepdim!)"


def test_step2_no_smoothing_gives_plain_frequencies():
    probs = ex.counts_to_probs(ex.count_bigrams(IDS, V), smoothing=0.0)
    assert torch.allclose(probs[L, CHARS.index("l")], torch.tensor(0.5))


def test_step2_smoothing_removes_zeros():
    probs = ex.counts_to_probs(ex.count_bigrams(IDS, V), smoothing=1.0)
    assert (probs > 0).all()


def test_step3_uniform_model_loss_is_log_vocab_size():
    uniform = torch.full((V, V), 1.0 / V)
    loss = ex.bigram_loss(uniform, IDS)
    assert isinstance(loss, float), "return a plain float: use .item()"
    assert math.isclose(loss, math.log(V), rel_tol=1e-5)


def test_step3_counted_model_beats_uniform():
    probs = ex.counts_to_probs(ex.count_bigrams(IDS, V), smoothing=0.0)
    assert ex.bigram_loss(probs, IDS) < math.log(V)


def test_step4_model_output_shapes():
    model = ex.BigramModel(V)
    idx = torch.randint(V, (2, 5))
    logits, loss = model(idx)
    assert logits.shape == (2, 5, V), f"logits should be (B, T, V) = (2, 5, {V})"
    assert loss is None, "loss must be None when no targets are given"


def test_step4_model_has_one_v_by_v_table():
    model = ex.BigramModel(V)
    assert sum(p.numel() for p in model.parameters()) == V * V


def test_step4_loss_matches_cross_entropy():
    torch.manual_seed(0)
    model = ex.BigramModel(V)
    idx, targets = torch.randint(V, (3, 4)), torch.randint(V, (3, 4))
    logits, loss = model(idx, targets)
    expected = torch.nn.functional.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
    assert torch.isclose(loss, expected)


def test_step4_learned_table_matches_counting():
    """Training the neural bigram should find the same probabilities as counting."""
    torch.manual_seed(0)
    model = ex.BigramModel(V)
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    x, y = IDS[:-1].unsqueeze(0), IDS[1:].unsqueeze(0)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    learned = torch.softmax(model(torch.tensor([[L]]))[0][0, 0], dim=-1)
    assert torch.allclose(learned[CHARS.index("l")], torch.tensor(0.5), atol=0.02)
