"""Phase 1: the bigram language model.

The simplest possible language model: it predicts the next character by looking
at ONLY the current character. It has no memory of anything earlier.

It is a single lookup table of shape (vocab_size, vocab_size). Row i holds the
scores ("logits") for which character comes after character i.

Read docs/dl-concepts/02-the-bigram-model.md for the full explanation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):
    # The bigram model only ever looks at the last token, so it has no context limit.
    block_size = None

    def __init__(self, vocab_size: int):
        super().__init__()
        # nn.Embedding(vocab_size, vocab_size) is a learnable table:
        # give it token ids, get back one row of vocab_size numbers per id.
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """
        idx:     (B, T) token ids. B = batch size, T = time steps (sequence length).
        targets: (B, T) the correct next token for each position, or None.

        Returns (logits, loss):
            logits: (B, T, vocab_size) a score for every possible next token
            loss:   a single number (cross-entropy), or None if no targets were given
        """
        logits = self.token_embedding_table(idx)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            # F.cross_entropy wants (N, V) scores and (N,) answers,
            # so flatten the batch and time dimensions together.
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss
