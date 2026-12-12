"""Reference solution for Exercise 2. Try it yourself first!"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_bigrams(ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    counts = torch.zeros(vocab_size, vocab_size)
    for a, b in zip(ids[:-1].tolist(), ids[1:].tolist(), strict=True):
        counts[a, b] += 1
    return counts


def counts_to_probs(counts: torch.Tensor, smoothing: float = 1.0) -> torch.Tensor:
    smoothed = counts + smoothing
    return smoothed / smoothed.sum(dim=1, keepdim=True)  # (V, V) / (V, 1)


def bigram_loss(probs: torch.Tensor, ids: torch.Tensor) -> float:
    return -torch.log(probs[ids[:-1], ids[1:]]).mean().item()


class BigramModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)  # (B, T, V)
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss
