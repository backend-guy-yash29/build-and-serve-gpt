"""Exercise 2: the bigram model, first by counting, then as a neural network.

Read first: docs/dl-concepts/02-the-bigram-model.md, docs/pytorch/05 and 06.
Check your work: uv run pytest exercises/phase1_bigram/test_ex2_bigram.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: F401  (you will need this)


def count_bigrams(ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Step 1. Count every neighbouring pair of tokens.

    ids: 1-D long tensor of token ids.
    Return a float tensor `counts` of shape (vocab_size, vocab_size) where
    counts[a, b] = how many times token b comes right after token a.

    Hint: start from torch.zeros(vocab_size, vocab_size) and loop over
          zip(ids[:-1].tolist(), ids[1:].tolist()). (A loop is fine here.)
    """
    raise NotImplementedError("Step 1: fill a (V, V) table of pair counts")


def counts_to_probs(counts: torch.Tensor, smoothing: float = 1.0) -> torch.Tensor:
    """Step 2. Turn counts into probabilities, row by row.

    Add `smoothing` to every count first (so no pair has probability exactly 0),
    then divide each row by its total, so every row sums to 1.

    Hint: .sum(dim=1, keepdim=True), and watch out for broadcasting (docs/pytorch/03).
    """
    raise NotImplementedError("Step 2: add smoothing, divide each row by its sum")


def bigram_loss(probs: torch.Tensor, ids: torch.Tensor) -> float:
    """Step 3. The average cross-entropy of a count-based model on some text.

    For every neighbouring pair (a, b) in ids, take -log(probs[a, b]),
    and return the mean as a plain Python float.

    Hint: probs[ids[:-1], ids[1:]] picks probs[a, b] for every pair at once.
    """
    raise NotImplementedError("Step 3: mean of -log(probability of each actual next token)")


class BigramModel(nn.Module):
    """Step 4. The same model, as a neural network that LEARNS the table.

    __init__: create one learnable table, nn.Embedding(vocab_size, vocab_size).
    forward(idx, targets=None):
        idx:     (B, T) token ids
        targets: (B, T) the correct next tokens, or None
        returns (logits, loss):
            logits: (B, T, vocab_size), the table rows for each token in idx
            loss:   F.cross_entropy on logits flattened to (B*T, V) and targets
                    flattened to (B*T,), or None when targets is None
    """

    def __init__(self, vocab_size: int):
        super().__init__()
        raise NotImplementedError("Step 4a: create self.token_embedding_table")

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        raise NotImplementedError("Step 4b: look up logits, compute the loss if targets given")
