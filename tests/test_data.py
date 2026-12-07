import pytest
import torch

from bsgpt.data import CharTokenizer, get_batch, train_val_split


def test_tokenizer_round_trip():
    tok = CharTokenizer.from_text("hello world\n")
    text = "hello\nworld"
    assert tok.decode(tok.encode(text)) == text


def test_tokenizer_vocab_is_sorted_unique_characters():
    tok = CharTokenizer.from_text("hello")
    assert tok.chars == ["e", "h", "l", "o"]
    assert tok.vocab_size == 4
    assert tok.encode("hello") == [1, 0, 2, 2, 3]


def test_tokenizer_rejects_unknown_characters():
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="not in the vocabulary"):
        tok.encode("abz")


def test_tokenizer_json_round_trip():
    tok = CharTokenizer.from_text("some text!")
    again = CharTokenizer.from_json(tok.to_json())
    assert again.chars == tok.chars


def test_train_val_split_sizes():
    data = torch.arange(100)
    train, val = train_val_split(data)
    assert len(train) == 90 and len(val) == 10
    assert torch.equal(torch.cat([train, val]), data)


def test_get_batch_shapes_and_shift():
    data = torch.arange(1000)
    g = torch.Generator().manual_seed(0)
    x, y = get_batch(data, block_size=8, batch_size=4, generator=g)
    assert x.shape == (4, 8) and y.shape == (4, 8)
    # Because data is 0, 1, 2, ..., the next token is always the current one plus 1.
    assert torch.equal(y, x + 1)
