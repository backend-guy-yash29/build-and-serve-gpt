# Phase 2 exercises: an RNN from scratch

You'll build a recurrent network from raw tensors (no `nn.RNN`), prove it matches PyTorch's, wrap it in a language model, then measure vanishing gradients and write gradient clipping yourself.

## Exercise 1: the RNN → [`ex1_rnn_from_scratch.py`](ex1_rnn_from_scratch.py)

**Read first:** [Concepts 03](../../docs/dl-concepts/03-recurrent-neural-networks.md), [PyTorch 09](../../docs/pytorch/09-embeddings.md), [PyTorch 10](../../docs/pytorch/10-rnn-lstm-gru-layers.md)

| Step | What | The test checks |
|---|---|---|
| 1 | `rnn_step`: one step, `tanh(x W_xh.T + b_xh + h W_hh.T + b_hh)` | It matches `nn.RNNCell` exactly |
| 2 | `rnn_unroll`: the loop over time | It matches `nn.RNN` exactly |
| 3 | `MyRNN`: an `nn.Module` with four `nn.Parameter` weights | Names, shapes, starting values, gradients reach every weight |
| 4 | `MyRNNLanguageModel`: embedding → `MyRNN` → linear head | It learns a pattern a bigram can't (`x a b y a c ...`) |

```bash
uv run pytest exercises/phase2_rnn/test_ex1_rnn_from_scratch.py -v
```

## Exercise 2: gradients → [`ex2_gradients.py`](ex2_gradients.py)

**Read first:** [Concepts 04](../../docs/dl-concepts/04-bptt-and-vanishing-gradients.md)

| Step | What | The test checks |
|---|---|---|
| 1 | `gradient_by_position`: how much each input affects the final memory | Early positions get over 1,000× less gradient than the last one |
| 2 | `clip_gradients`: your own `clip_grad_norm_` | Gives exactly the same gradients as PyTorch's version |

```bash
uv run pytest exercises/phase2_rnn/test_ex2_gradients.py -v
```

## Bonus: train your RNN on Shakespeare

```python
# no-run
import torch

from bsgpt.data import CharTokenizer, get_batch, load_tiny_shakespeare, train_val_split
from exercises.phase2_rnn.ex1_rnn_from_scratch import MyRNNLanguageModel
from exercises.phase2_rnn.ex2_gradients import clip_gradients

text = load_tiny_shakespeare()
tok = CharTokenizer.from_text(text)
train_data, val_data = train_val_split(torch.tensor(tok.encode(text)))
model = MyRNNLanguageModel(tok.vocab_size, n_embd=64, hidden_size=256)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(2000):
    x, y = get_batch(train_data, block_size=64, batch_size=32)
    _, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    clip_gradients(model.parameters(), 1.0)
    optimizer.step()
    if step % 200 == 0:
        print(step, round(loss.item(), 3))
```

After 2,000 steps the printed loss should be around 1.4–1.6. It jumps around because each number comes from a single batch (that's why the project's `estimate_loss` averages many). Your RNN, your clipping, real Shakespeare-ish text.
