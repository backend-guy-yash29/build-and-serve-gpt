# 10 · RNN, LSTM and GRU layers

> **Goal of this page:** use PyTorch's built-in recurrent layers (`nn.RNN`, `nn.RNNCell`, `nn.LSTM`, `nn.GRU`) correctly: their input and output shapes, the settings that matter, and the traps.
>
> **Time:** about 30 minutes. **Before this:** [Concepts 03 · RNNs](../dl-concepts/03-recurrent-neural-networks.md), [PyTorch 05](05-nn-module-building-models.md).

## The idea in plain English

In [Concepts 03](../dl-concepts/03-recurrent-neural-networks.md) we wrote the RNN loop by hand. PyTorch ships the same thing as ready-made layers. They run the loop in fast C++ (and cuDNN on NVIDIA GPUs), and they support stacking several layers. You give them a whole sequence; they give you back the hidden state at every step.

| Layer | What it is | Phase |
|---|---|---|
| `nn.RNN` | The plain RNN: `h_t = tanh(W_ih x_t + b_ih + W_hh h_{t-1} + b_hh)` | 2 |
| `nn.RNNCell` | **One step** of that, for when you want to write the loop yourself | 2 |
| `nn.LSTM` | RNN with gates and a separate cell state: remembers much longer | 3 |
| `nn.GRU` | A simpler gated RNN, between the two | 3 |

## An analogy

Writing the loop yourself is like doing long multiplication by hand: you understand every step. The built-in layer is a calculator: same answer, much faster. Do it by hand once (we did), then use the calculator.

## `nn.RNN`: shapes are everything

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
rnn = nn.RNN(input_size=8, hidden_size=16, batch_first=True)

x = torch.randn(4, 10, 8)  # (B=4 sequences, T=10 steps, 8 numbers per step)
output, h_n = rnn(x)
print("output:", output.shape)  # the hidden state at EVERY step
print("h_n:   ", h_n.shape)  # the hidden state after the LAST step
```

```text
output: torch.Size([4, 10, 16])
h_n:    torch.Size([1, 4, 16])
```

Two outputs:

- **`output`**, shape `(B, T, hidden_size)`: the hidden state after every step. **A language model uses this one**, because it needs a prediction at every position.
- **`h_n`**, shape `(num_layers, B, hidden_size)`: just the final hidden state, for each layer. Note the extra first dimension for layers. You'd use this to continue a sequence later, or for "read a whole sentence, then classify it" tasks.

For a one-layer RNN, the last step of `output` is the same as `h_n`:

```python
print(torch.allclose(output[:, -1, :], h_n[0]))
```

```text
True
```

## The `batch_first` trap

By default, PyTorch's recurrent layers expect **time first**: `(T, B, input_size)`. That's a historical choice, and it trips up almost everyone. Our project always passes `batch_first=True` so shapes are `(B, T, ...)` like everywhere else.

```python
# no-run
rnn_default = nn.RNN(input_size=8, hidden_size=16)  # batch_first=False!
output, _ = rnn_default(torch.randn(4, 10, 8))
# No error, but PyTorch read this as T=4 steps of a batch of 10 sequences.
# Silently wrong: always check batch_first.
```

`batch_first` only changes `output`. **`h_n` is always `(num_layers, B, hidden)`**, whatever `batch_first` says.

## Passing a starting hidden state

By default the memory starts at zeros. You can pass your own, for example to **continue** from where an earlier chunk left off:

```python
first_half, second_half = x[:, :5], x[:, 5:]
out1, h_mid = rnn(first_half)  # read the first 5 steps
out2, h_end = rnn(second_half, h_mid)  # continue from that memory

print(torch.allclose(torch.cat([out1, out2], dim=1), output, atol=1e-6))
```

```text
True
```

Reading in two pieces and carrying the hidden state over gives exactly the same result as reading it all at once. (In Part 2, the server uses this idea to generate text without re-reading the whole prompt every time.)

## The weights inside

```python
for name, p in rnn.named_parameters():
    print(f"{name:14s} {tuple(p.shape)}")
```

```text
weight_ih_l0   (16, 8)
weight_hh_l0   (16, 16)
bias_ih_l0     (16,)
bias_hh_l0     (16,)
```

`ih` = input-to-hidden, `hh` = hidden-to-hidden, `l0` = layer 0. These are exactly `W_xh`, `W_hh` and the two biases from our hand-written `RNNCell`, which is why [`copy_manual_rnn_to_torch`](../../src/bsgpt/models/rnn.py) can copy them across one-to-one.

## Stacking layers: `num_layers`

With `num_layers=2`, the hidden states of layer 1 become the inputs of layer 2. More layers can learn more complex patterns (at a cost in speed).

```python
deep = nn.RNN(input_size=8, hidden_size=16, num_layers=2, batch_first=True)
output, h_n = deep(x)
print("output:", output.shape)  # from the TOP layer only
print("h_n:   ", h_n.shape)  # one final state per layer
```

```text
output: torch.Size([4, 10, 16])
h_n:    torch.Size([2, 4, 16])
```

## `nn.RNNCell`: one step at a time

`nn.RNNCell` does a single step, and you write the loop. It's what our `ManualRNN` does with its own `RNNCell`:

```python
cell = nn.RNNCell(input_size=8, hidden_size=16)
h = torch.zeros(4, 16)  # (B, hidden): no time dimension, no layer dimension
outputs = []
for t in range(x.shape[1]):
    h = cell(x[:, t, :], h)  # one step for the whole batch
    outputs.append(h)
print(torch.stack(outputs, dim=1).shape)
```

```text
torch.Size([4, 10, 16])
```

Use the full `nn.RNN` when you can (it's much faster); use a cell when you need to do something custom at every step.

## A sneak peek: `nn.LSTM` and `nn.GRU`

Phase 3 uses these. They take the same arguments; the difference you'll notice first is what they return:

```python
lstm = nn.LSTM(input_size=8, hidden_size=16, batch_first=True)
output, (h_n, c_n) = lstm(x)  # LSTM returns TWO states: hidden h and cell c
print("LSTM:", output.shape, h_n.shape, c_n.shape)

gru = nn.GRU(input_size=8, hidden_size=16, batch_first=True)
output, h_n = gru(x)  # GRU returns one, like nn.RNN
print("GRU: ", output.shape, h_n.shape)

count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
print("parameters  RNN:", count(rnn), " GRU:", count(gru), " LSTM:", count(lstm))
```

```text
LSTM: torch.Size([4, 10, 16]) torch.Size([1, 4, 16]) torch.Size([1, 4, 16])
GRU:  torch.Size([4, 10, 16]) torch.Size([1, 4, 16])
parameters  RNN: 416  GRU: 1248  LSTM: 1664
```

The GRU has 3 times and the LSTM 4 times the RNN's parameters: one set of weights for each of their gates. Concepts 05 explains what those gates do.

## Don't use `bidirectional=True` for language models

Recurrent layers have a `bidirectional=True` option that runs a second RNN from right to left. That's great for reading a complete sentence (for example, to classify it). But for **predicting the next character**, it would let the model see the future, which is the answer it's meant to predict. Training loss would look amazing and generation would be garbage. Language models must only look backwards.

## Common beginner mistakes

| Mistake | What happens | Fix |
|---|---|---|
| Forgetting `batch_first=True` | **Silently wrong**: batch and time swapped | Always pass `batch_first=True` (or keep time first everywhere) |
| Using `h_n` for a language model | Only one prediction per sequence instead of one per position | Use `output` |
| Expecting `h_n` to be `(B, H)` | Shape errors | It's `(num_layers, B, H)`; take `h_n[-1]` for the top layer |
| Unpacking LSTM like RNN: `out, h = lstm(x)` | `h` is a tuple `(h_n, c_n)`, so you get confusing errors later | `out, (h_n, c_n) = lstm(x)` |
| `bidirectional=True` in a language model | The model sees the future | Never for next-token prediction |

## Exercise

1. Create `nn.RNN(input_size=64, hidden_size=256, batch_first=True)`. How many parameters does it have? Compare with the RNN part of our `RNNLanguageModel` (see [Concepts 03](../dl-concepts/03-recurrent-neural-networks.md)).
2. Pass a `(2, 7, 64)` input through a 3-layer version. Predict the shapes of `output` and `h_n` before running it.
3. Show that the last step of the top layer's `output` equals `h_n[-1]` for the 3-layer RNN.

<details>
<summary>Answers</summary>

1. `256 × 64 + 256 × 256 + 256 + 256 = 82,432`. Exactly the same as our `ManualRNN` (`16,384 + 256 + 65,536 + 256`).
2. `output`: `(2, 7, 256)`; `h_n`: `(3, 2, 256)`.
3. `torch.allclose(output[:, -1], h_n[-1])` is `True`.

</details>

## Where this is used in our project

- [`src/bsgpt/models/rnn.py`](../../src/bsgpt/models/rnn.py): `nn.RNN(n_embd, hidden_size, batch_first=True)` when `impl="torch"`, and `copy_manual_rnn_to_torch` maps our weights onto `weight_ih_l0` and friends.
- [`tests/test_rnn.py`](../../tests/test_rnn.py): `test_manual_rnn_matches_pytorch_nn_rnn`.

**Next:** 11 · Attention and masking *(coming with Phase 4)*
