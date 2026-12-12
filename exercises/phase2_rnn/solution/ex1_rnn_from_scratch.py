"""Reference solution for Exercise 1. Try it yourself first!"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def rnn_step(x_t, h_prev, W_xh, W_hh, b_xh, b_hh):
    return torch.tanh(x_t @ W_xh.T + b_xh + h_prev @ W_hh.T + b_hh)


def rnn_unroll(x, h0, W_xh, W_hh, b_xh, b_hh):
    h = h0
    outputs = []
    for t in range(x.shape[1]):
        h = rnn_step(x[:, t, :], h, W_xh, W_hh, b_xh, b_hh)
        outputs.append(h)
    return torch.stack(outputs, dim=1), h


class MyRNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        k = 1 / math.sqrt(hidden_size)

        def uniform(*shape):
            return nn.Parameter((torch.rand(*shape) * 2 - 1) * k)

        self.W_xh = uniform(hidden_size, input_size)
        self.W_hh = uniform(hidden_size, hidden_size)
        self.b_xh = uniform(hidden_size)
        self.b_hh = uniform(hidden_size)

    def forward(self, x, h0=None):
        if h0 is None:
            h0 = torch.zeros(x.shape[0], self.hidden_size)
        return rnn_unroll(x, h0, self.W_xh, self.W_hh, self.b_xh, self.b_hh)


class MyRNNLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, n_embd: int, hidden_size: int):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.rnn = MyRNN(n_embd, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def forward(self, idx, targets=None):
        out, _ = self.rnn(self.token_embedding(idx))
        logits = self.lm_head(out)
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss
