"""Getting text into the model.

Three steps, used by every model in this project:

1. Download the text (TinyShakespeare: about 1 MB of Shakespeare plays).
2. Turn characters into integers with a tokenizer, and back again.
3. Cut random training examples ("batches") out of the long list of integers.

Read docs/dl-concepts/01-what-is-a-language-model.md first.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import torch

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def load_tiny_shakespeare(data_dir: str | Path = "data") -> str:
    """Return the TinyShakespeare text, downloading it the first time."""
    path = Path(data_dir) / "tinyshakespeare.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading TinyShakespeare to {path} ...")
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, path)
    return path.read_text(encoding="utf-8")


class CharTokenizer:
    """Maps each distinct character to an integer id, and back.

    The "vocabulary" is just the sorted list of characters that appear in the text.
    For TinyShakespeare that is 65 characters: letters, digits, punctuation, space, newline.

    Example:
        >>> tok = CharTokenizer.from_text("hello")
        >>> tok.chars
        ['e', 'h', 'l', 'o']
        >>> tok.encode("hello")
        [1, 0, 2, 2, 3]
        >>> tok.decode([1, 0, 2, 2, 3])
        'hello'
    """

    def __init__(self, chars: list[str]):
        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}  # "string to integer"
        self.itos = dict(enumerate(chars))  # "integer to string"

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        unknown = set(text) - self.stoi.keys()
        if unknown:
            raise ValueError(f"Characters not in the vocabulary: {sorted(unknown)!r}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def to_json(self) -> str:
        return json.dumps({"type": "char", "chars": self.chars})

    @classmethod
    def from_json(cls, data: str) -> CharTokenizer:
        return cls(json.loads(data)["chars"])


def train_val_split(data: torch.Tensor, train_fraction: float = 0.9):
    """First 90% of the text for training, last 10% to check the model on unseen text."""
    n = int(train_fraction * len(data))
    return data[:n], data[n:]


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut `batch_size` random chunks of `block_size` tokens out of `data`.

    Returns (x, y), both shaped (batch_size, block_size).
    y is x shifted one position to the left: y[b, t] is the token that comes after x[b, t].
    So each chunk holds `block_size` "given this, predict the next one" examples.

        data: ... F  i  r  s  t     C  i ...
        x:       [F, i, r, s, t]
        y:          [i, r, s, t, ' ']
    """
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)
