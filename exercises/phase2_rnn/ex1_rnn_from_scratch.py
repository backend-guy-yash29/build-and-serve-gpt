"""Exercise 1: build an RNN from raw tensors, then a language model around it.

Read first: docs/dl-concepts/03-recurrent-neural-networks.md, docs/pytorch/09 and 10.
Check your work: uv run pytest exercises/phase2_rnn/test_ex1_rnn_from_scratch.py -v

No nn.Linear or nn.RNN allowed for the RNN itself: you write the maths.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: F401  (you will need this in step 4)


def rnn_step(x_t, h_prev, W_xh, W_hh, b_xh, b_hh):
    """Step 1. One time step of an RNN.

        h_t = tanh( x_t @ W_xh.T + b_xh  +  h_prev @ W_hh.T + b_hh )

    Shapes:
        x_t:    (B, input_size)        W_xh: (hidden_size, input_size)    b_xh: (hidden_size,)
        h_prev: (B, hidden_size)       W_hh: (hidden_size, hidden_size)   b_hh: (hidden_size,)
        returns (B, hidden_size)

    (The .T is there because the weights are stored as (out, in), like nn.Linear and nn.RNN.)
    """
    raise NotImplementedError("Step 1: one line with torch.tanh")


def rnn_unroll(x, h0, W_xh, W_hh, b_xh, b_hh):
    """Step 2. Run rnn_step over every time step.

    x:  (B, T, input_size)
    h0: (B, hidden_size) the starting memory
    returns (outputs, h_last):
        outputs: (B, T, hidden_size), the memory after every step (torch.stack them on dim=1)
        h_last:  (B, hidden_size), the memory after the last step

    Hint: x[:, t, :] is time step t for the whole batch.
    """
    raise NotImplementedError("Step 2: a for-loop over t, collecting each h")


class MyRNN(nn.Module):
    """Step 3. Wrap the RNN in an nn.Module with learnable weights.

    __init__: create four nn.Parameter tensors named exactly
        self.W_xh (hidden_size, input_size), self.W_hh (hidden_size, hidden_size),
        self.b_xh (hidden_size,),            self.b_hh (hidden_size,)
      and fill them with random numbers uniformly between -k and k, where
      k = 1 / sqrt(hidden_size) (the same starting values nn.RNN uses).
      Hint: (torch.rand(shape) * 2 - 1) * k gives uniform numbers in [-k, k].

    forward(x, h0=None): like nn.RNN(batch_first=True), but return h_last as (B, hidden_size).
      If h0 is None, start from zeros: torch.zeros(B, hidden_size).
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        k = 1 / math.sqrt(hidden_size)  # noqa: F841  (use this for the starting values)
        raise NotImplementedError("Step 3a: create the four nn.Parameter weights")

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None):
        raise NotImplementedError("Step 3b: call rnn_unroll with your weights")


class MyRNNLanguageModel(nn.Module):
    """Step 4. A complete language model: embedding -> MyRNN -> linear head.

    __init__(vocab_size, n_embd, hidden_size):
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.rnn = MyRNN(n_embd, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    forward(idx, targets=None) -> (logits, loss), the same contract as every project model:
        idx (B, T) -> embeddings (B, T, n_embd) -> rnn outputs (B, T, hidden) -> logits (B, T, V)
        loss = cross-entropy on the flattened logits and targets, or None.
    """

    def __init__(self, vocab_size: int, n_embd: int, hidden_size: int):
        super().__init__()
        raise NotImplementedError("Step 4a: create the three layers")

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        raise NotImplementedError("Step 4b: embedding -> rnn -> head, then the loss")
