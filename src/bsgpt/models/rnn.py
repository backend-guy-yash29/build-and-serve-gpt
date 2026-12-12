"""Phase 2: the recurrent neural network (RNN) language model.

The bigram model sees one character. An RNN reads the text left to right and
carries a HIDDEN STATE h: a vector of numbers that summarises everything read so far.

At every time step t:

    h_t = tanh( W_xh · x_t  +  W_hh · h_{t-1}  +  b )
              (the new input)  (the memory so far)

and the next-character scores come from h_t:

    logits_t = W_hy · h_t + b_y

This file has two versions of the same RNN:
    - ManualRNN: written by hand with a Python loop, so you can see every step
    - nn.RNN:    PyTorch's built-in version (much faster), chosen with impl="torch"

They use the same weights in the same layout, and tests/test_rnn.py checks that they
give identical outputs.

Read docs/dl-concepts/03-recurrent-neural-networks.md for the full explanation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RNNCell(nn.Module):
    """One time step: (x_t, h_prev) -> h_t.

    x_t:    (B, input_size)   the input at this time step (a character's embedding)
    h_prev: (B, hidden_size)  the hidden state from the previous step
    returns (B, hidden_size)  the new hidden state
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        # Two linear layers = the two weight matrices (and biases) of the RNN equation.
        # (PyTorch's nn.RNN also has two biases, so the weights can be copied 1-to-1.)
        self.input_to_hidden = nn.Linear(input_size, hidden_size)  # W_xh, b_xh
        self.hidden_to_hidden = nn.Linear(hidden_size, hidden_size)  # W_hh, b_hh

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.input_to_hidden(x_t) + self.hidden_to_hidden(h_prev))


class ManualRNN(nn.Module):
    """Runs an RNNCell over every time step of a sequence ("unrolling" it).

    Same inputs and outputs as nn.RNN(input_size, hidden_size, batch_first=True):
        x:  (B, T, input_size)
        h0: (B, hidden_size) starting hidden state, or None for zeros
        returns (outputs, h_last):
            outputs: (B, T, hidden_size)  the hidden state after every step
            h_last:  (B, hidden_size)     the hidden state after the last step
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = RNNCell(input_size, hidden_size)

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None):
        B, T, _ = x.shape
        h = h0 if h0 is not None else x.new_zeros(B, self.hidden_size)
        outputs = []
        for t in range(T):  # one step at a time: this loop is why RNNs are slow
            h = self.cell(x[:, t, :], h)  # (B, hidden_size)
            outputs.append(h)
        return torch.stack(outputs, dim=1), h  # (B, T, hidden_size), (B, hidden_size)


class RNNLanguageModel(nn.Module):
    """characters -> embeddings -> RNN -> scores for the next character.

        idx (B, T)
          -> token_embedding  -> (B, T, n_embd)        each character becomes a vector
          -> rnn              -> (B, T, hidden_size)   the memory after each character
          -> lm_head          -> (B, T, vocab_size)    scores for the next character

    impl:       "manual" (our ManualRNN) or "torch" (nn.RNN). Same maths, torch is faster.
    block_size: how many recent characters generate() feeds back in. The RNN itself can read
                any length; this just keeps generation the same length as training.
    """

    def __init__(
        self,
        vocab_size: int,
        n_embd: int = 64,
        hidden_size: int = 256,
        block_size: int = 64,
        impl: str = "manual",
    ):
        super().__init__()
        if impl not in ("manual", "torch"):
            raise ValueError(f"impl must be 'manual' or 'torch', got {impl!r}")
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        if impl == "manual":
            self.rnn = ManualRNN(n_embd, hidden_size)
        else:
            self.rnn = nn.RNN(n_embd, hidden_size, batch_first=True)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.token_embedding(idx)  # (B, T, n_embd)
        out, _ = self.rnn(x)  # (B, T, hidden_size)
        logits = self.lm_head(out)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss


def copy_manual_rnn_to_torch(manual: ManualRNN, torch_rnn: nn.RNN) -> None:
    """Copy ManualRNN's weights into an nn.RNN, to show they compute the same thing."""
    with torch.no_grad():
        torch_rnn.weight_ih_l0.copy_(manual.cell.input_to_hidden.weight)
        torch_rnn.bias_ih_l0.copy_(manual.cell.input_to_hidden.bias)
        torch_rnn.weight_hh_l0.copy_(manual.cell.hidden_to_hidden.weight)
        torch_rnn.bias_hh_l0.copy_(manual.cell.hidden_to_hidden.bias)
