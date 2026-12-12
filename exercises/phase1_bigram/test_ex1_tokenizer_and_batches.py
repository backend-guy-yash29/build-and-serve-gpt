"""Tests for Exercise 1.

Run: uv run pytest exercises/phase1_bigram/test_ex1_tokenizer_and_batches.py -v
"""

import torch

from exercises._loader import load

ex = load("phase1_bigram", "ex1_tokenizer_and_batches")


def seeded():
    """A random-number generator that gives the same numbers every time."""
    return torch.Generator().manual_seed(0)


def test_step1_build_vocab_uses_sorted_characters():
    stoi, itos = ex.build_vocab("hello")
    assert stoi == {"e": 0, "h": 1, "l": 2, "o": 3}
    assert itos == {0: "e", 1: "h", 2: "l", 3: "o"}


def test_step1_build_vocab_includes_spaces_and_newlines():
    stoi, _ = ex.build_vocab("a b\na")
    assert list(stoi) == ["\n", " ", "a", "b"], "every distinct character, including ' ' and '\\n'"


def test_step2_encode():
    stoi, _ = ex.build_vocab("hello")
    assert ex.encode("hell", stoi) == [1, 0, 2, 2]


def test_step3_decode():
    _, itos = ex.build_vocab("hello")
    assert ex.decode([1, 0, 2, 2], itos) == "hell"


def test_step3_encode_then_decode_gives_back_the_text():
    text = "To be, or not to be:\nthat is the question."
    stoi, itos = ex.build_vocab(text)
    assert ex.decode(ex.encode(text, stoi), itos) == text


def test_step4_get_batch_shapes():
    data = torch.arange(100)
    x, y = ex.get_batch(data, block_size=8, batch_size=4, generator=seeded())
    assert x.shape == (4, 8), f"x should be (batch_size, block_size) = (4, 8), got {tuple(x.shape)}"
    assert y.shape == (4, 8), f"y should be (batch_size, block_size) = (4, 8), got {tuple(y.shape)}"


def test_step4_y_is_x_shifted_by_one():
    data = torch.arange(100)  # 0, 1, 2, ... so the "next token" is always current + 1
    x, y = ex.get_batch(data, block_size=8, batch_size=4, generator=seeded())
    assert torch.equal(y, x + 1), "y[b, t] must be the token right after x[b, t]"


def test_step4_chunks_are_consecutive_slices_of_data():
    data = torch.arange(100)
    x, _ = ex.get_batch(data, block_size=8, batch_size=4, generator=seeded())
    for row in x:
        assert torch.equal(row, torch.arange(row[0], row[0] + 8)), "each row must be one slice"


def test_step4_never_runs_off_the_end_of_data():
    data = torch.arange(10)
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        x, y = ex.get_batch(data, block_size=8, batch_size=4, generator=g)
        assert y.max() <= 9, "a chunk went past the end of data: check the largest start position"


def test_step4_uses_the_generator_so_results_repeat():
    data = torch.arange(1000)
    x1, _ = ex.get_batch(data, 8, 4, generator=torch.Generator().manual_seed(42))
    x2, _ = ex.get_batch(data, 8, 4, generator=torch.Generator().manual_seed(42))
    assert torch.equal(x1, x2), "pass generator=generator to torch.randint"
