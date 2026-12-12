"""Exercise 1: turn text into numbers, and cut training batches out of it.

Read first: docs/dl-concepts/01-what-is-a-language-model.md, docs/pytorch/02 and 03.
Check your work: uv run pytest exercises/phase1_bigram/test_ex1_tokenizer_and_batches.py

Replace each `raise NotImplementedError(...)` with your code.
"""

import torch


def build_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    """Step 1. Build the vocabulary of a text.

    Return two dictionaries:
        stoi: character -> id   ("string to integer")
        itos: id -> character   ("integer to string")

    The ids must follow the SORTED order of the distinct characters, so for "hello":
        stoi == {"e": 0, "h": 1, "l": 2, "o": 3}
        itos == {0: "e", 1: "h", 2: "l", 3: "o"}

    Hint: set(text) gives the distinct characters; sorted(...) puts them in order;
          enumerate(...) gives (index, item) pairs.
    """
    raise NotImplementedError("Step 1: build stoi and itos")


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    """Step 2. Text -> list of ids.   encode("hell", stoi) == [1, 0, 2, 2]"""
    raise NotImplementedError("Step 2: look up each character in stoi")


def decode(ids: list[int], itos: dict[int, str]) -> str:
    """Step 3. List of ids -> text.   decode([1, 0, 2, 2], itos) == "hell"

    Hint: "".join(...) glues a list of strings together.
    """
    raise NotImplementedError("Step 3: look up each id in itos and join")


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Step 4. Cut `batch_size` random chunks of length `block_size` out of `data`.

    data: a 1-D tensor of token ids (dtype long), e.g. the whole of Shakespeare encoded.

    Return (x, y), both of shape (batch_size, block_size), where for each chunk
    starting at position s:
        x = data[s : s + block_size]
        y = data[s + 1 : s + block_size + 1]     (x shifted left by one)

    Rules:
      - pick the start positions with torch.randint(..., generator=generator), so tests
        can make it repeatable
      - every chunk must fit inside data: y needs one more token after x, so the largest
        allowed start is len(data) - block_size - 1
      - use torch.stack to turn the list of chunks into one tensor (docs/pytorch/03)
    """
    raise NotImplementedError("Step 4: pick random starts, slice x and y, stack them")
