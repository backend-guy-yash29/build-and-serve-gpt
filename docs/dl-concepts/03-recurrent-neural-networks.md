# 03 · Recurrent neural networks (RNN)

> **Goal of this page:** understand how an RNN gives a language model **memory**: the hidden state, the one equation behind it, how it's "unrolled" over a sentence, and how our Phase 2 model is built from it.
>
> **Time:** about 40 minutes (two sessions is fine). **Before this:** [02 · The bigram model](02-the-bigram-model.md), [PyTorch 05](../pytorch/05-nn-module-building-models.md). Helpful: [PyTorch 09 · Embeddings](../pytorch/09-embeddings.md).

## The idea in plain English

The bigram model was stuck because it only sees **the current character**. To guess what comes after `h`, it needs to know whether the text so far was `"t"` or `"w"` or `"s"`.

An RNN reads the text **one character at a time, left to right**, and keeps a **hidden state**: a list of numbers (for us, 256 of them) that acts as a running summary of everything it has read so far. At every step it does two things:

1. **Update the memory:** combine the new character with the old memory to make a new memory.
2. **Predict:** use the new memory to score every possible next character.

```text
                    "T"        "h"        "e"        " "
                     │          │          │          │
                     ▼          ▼          ▼          ▼
  h₀ = zeros ──► [ cell ] ──► [ cell ] ──► [ cell ] ──► [ cell ] ──► ...
                     │   h₁     │   h₂     │   h₃     │   h₄
                     ▼          ▼          ▼          ▼
                 guess "h"  guess "e"  guess " "  guess "c"
```

The **same cell, with the same weights**, is used at every step. That's the "recurrent" part: the output of one step feeds back in as the input of the next.

## An analogy

Reading a mystery novel, you don't remember every word. You keep a **running summary in your head**: who's suspicious, where the story is, what just happened. Each new sentence updates that summary, and the summary is what you use to guess what happens next.

The hidden state is that summary. It's a fixed size (256 numbers) no matter how long the text, so the RNN has to decide what to keep and what to let fade. That limitation is the theme of the next three phases.

## The one equation

At every time step `t`:

```text
h_t = tanh( W_xh · x_t  +  W_hh · h_{t-1}  +  b )
            └─ new input ┘  └─ old memory ─┘
```

| Symbol | What it is | Shape in our model |
|---|---|---|
| `x_t` | The current character, as an embedding vector | `(64,)` |
| `h_{t-1}` | The memory from the previous step (zeros at the start) | `(256,)` |
| `W_xh` | Learned: how the input changes the memory | `(256, 64)` |
| `W_hh` | Learned: how the old memory carries into the new one | `(256, 256)` |
| `b` | Learned bias | `(256,)` |
| `tanh` | Squashes every number into the range -1 to 1 | — |
| `h_t` | The new memory | `(256,)` |

Then a separate layer turns the memory into next-character scores: `logits_t = W_hy · h_t + b_y`, with shape `(65,)`.

**Why `tanh`?** Two reasons. Without a non-linear function, stacking steps would collapse into one big linear calculation, which can't learn interesting patterns. And squashing into -1 to 1 stops the memory's numbers from growing without limit as they're fed back in again and again.

## One step, by hand

Tiny sizes so you can see everything: 3 numbers per input, a memory of 4 numbers.

```python
import torch

torch.manual_seed(0)
input_size, hidden_size = 3, 4

W_xh = torch.randn(hidden_size, input_size) * 0.5
W_hh = torch.randn(hidden_size, hidden_size) * 0.3
b = torch.zeros(hidden_size)

x_1 = torch.tensor([1.0, 0.0, -1.0])  # the first character's embedding
h_0 = torch.zeros(hidden_size)  # empty memory at the start

h_1 = torch.tanh(W_xh @ x_1 + W_hh @ h_0 + b)
print("h_1 =", h_1)
print("every value is between -1 and 1:", bool(h_1.abs().max() <= 1))
```

```text
h_1 = tensor([ 0.9527,  0.7546,  0.5089, -0.2846])
every value is between -1 and 1: True
```

## Unrolling over a sequence

"Unrolling" just means running the same step in a loop, feeding each new memory into the next step:

```python
xs = torch.randn(12, input_size)  # 12 characters' embeddings


def memories(xs):
    """Run the RNN over xs and return the memory after every character."""
    h = torch.zeros(hidden_size)
    result = []
    for x_t in xs:
        h = torch.tanh(W_xh @ x_t + W_hh @ h + b)  # the same weights at every step
        result.append(h)
    return result


for t, h in enumerate(memories(xs)[:4]):
    print(f"after character {t + 1}: h = {[round(v, 2) for v in h.tolist()]}")
```

```text
after character 1: h = [-0.59, -0.05, -0.51, 0.31]
after character 2: h = [0.6, 0.55, -0.25, -0.24]
after character 3: h = [-0.62, -0.57, 0.18, 0.05]
after character 4: h = [0.26, 0.45, -0.65, 0.21]
```

### Does it remember? And for how long?

Change **only the first** character, then compare the memory after each later character. A bigram model would only ever be affected at step 1. With an RNN, the first character's influence carries forward:

```python
changed = xs.clone()
changed[0] = torch.tensor([5.0, 5.0, 5.0])  # a very different first character

original, altered = memories(xs), memories(changed)
for t in [0, 1, 2, 4, 8, 11]:
    difference = (original[t] - altered[t]).abs().max().item()
    print(f"after character {t + 1:2d}: memories differ by up to {difference:.4f}")
```

```text
after character  1: memories differ by up to 1.3689
after character  2: memories differ by up to 0.5663
after character  3: memories differ by up to 0.3918
after character  5: memories differ by up to 0.1705
after character  9: memories differ by up to 0.0243
after character 12: memories differ by up to 0.0040
```

Two things to notice:

- **It remembers.** Five characters later, the first character still changes the memory.
- **But the memory fades.** Each step mixes in new input and multiplies the old memory by `W_hh`, so the first character's effect shrinks step after step, here to almost nothing by character 12.

**That fading is the RNN's big weakness**, and the subject of the [next doc](04-bptt-and-vanishing-gradients.md). Training can learn a `W_hh` that holds on to information for longer (exercise 3 below), but only up to a point.

## Our Phase 2 model

[`src/bsgpt/models/rnn.py`](../../src/bsgpt/models/rnn.py) builds the language model in three layers:

```text
idx (B, T)                       character ids
  │  token_embedding: nn.Embedding(65, 64)
  ▼
(B, T, 64)                       each character becomes a vector of 64 learned numbers
  │  rnn: the loop above, over all T steps
  ▼
(B, T, 256)                      the memory after each character
  │  lm_head: nn.Linear(256, 65)
  ▼
(B, T, 65)                       scores for the next character, at every position
```

The cell is the equation from above, written with two `nn.Linear` layers (each holds a weight matrix and a bias):

```python
import torch.nn as nn

from bsgpt.models.rnn import ManualRNN, RNNCell

cell = RNNCell(input_size=3, hidden_size=4)
print(cell)

rnn = ManualRNN(input_size=3, hidden_size=4)
x = torch.randn(2, 6, 3)  # (B=2 sequences, T=6 characters, 3 numbers each)
outputs, h_last = rnn(x)
print(outputs.shape, h_last.shape)  # the memory after every step, and after the last one
```

```text
RNNCell(
  (input_to_hidden): Linear(in_features=3, out_features=4, bias=True)
  (hidden_to_hidden): Linear(in_features=4, out_features=4, bias=True)
)
torch.Size([2, 6, 4]) torch.Size([2, 4])
```

Notice the **batch** dimension: the loop goes over time, but each step processes all `B` sequences at once. That's what `x[:, t, :]` in `ManualRNN.forward` does.

### Where the parameters are

```python
from bsgpt.models.rnn import RNNLanguageModel

model = RNNLanguageModel(vocab_size=65)  # defaults: n_embd=64, hidden_size=256
for name, p in model.named_parameters():
    print(f"{name:40s} {str(tuple(p.shape)):12s} {p.numel():>6,}")
print(f"{'total':53s} {sum(p.numel() for p in model.parameters()):>6,}")
```

```text
token_embedding.weight                   (65, 64)      4,160
rnn.cell.input_to_hidden.weight          (256, 64)    16,384
rnn.cell.input_to_hidden.bias            (256,)          256
rnn.cell.hidden_to_hidden.weight         (256, 256)   65,536
rnn.cell.hidden_to_hidden.bias           (256,)          256
lm_head.weight                           (65, 256)    16,640
lm_head.bias                             (65,)            65
total                                                 103,297
```

Most of the parameters are in `W_hh` (65,536): the matrix that decides how memory carries forward.

### Hand-written vs PyTorch's `nn.RNN`

PyTorch has this built in as `nn.RNN`. It computes **exactly the same thing**, just faster (the loop runs in optimised C++ instead of Python). Copy our weights into it and the outputs match:

```python
from bsgpt.models.rnn import copy_manual_rnn_to_torch

torch.manual_seed(0)
manual = ManualRNN(input_size=5, hidden_size=7)
builtin = nn.RNN(input_size=5, hidden_size=7, batch_first=True)
copy_manual_rnn_to_torch(manual, builtin)

x = torch.randn(3, 11, 5)
print("same outputs:", torch.allclose(manual(x)[0], builtin(x)[0], atol=1e-6))
```

```text
same outputs: True
```

Our model can use either one: `--set impl=manual` (the default, for learning) or `--set impl=torch`. [PyTorch 10](../pytorch/10-rnn-lstm-gru-layers.md) covers `nn.RNN` in detail.

## How training works: every position is a lesson

One forward pass over a chunk of 64 characters gives 64 predictions, because the memory after character `t` is used to guess character `t + 1`. The loss averages all 64, exactly like the bigram model. **The training loop doesn't change at all**; only the model does.

And there's no cheating: the memory after character `t` has only seen characters `0` to `t`. The RNN reads left to right, so it can never peek at the answer.

## Results

```bash
uv run python -m bsgpt.train --model rnn --block-size 64 --lr 3e-3 --steps 5000 --grad-clip 1.0
```

| Model | Parameters | Val loss | Perplexity | Train time (laptop CPU) |
|---|---|---|---|---|
| Random guessing | — | 4.17 | 65 | — |
| Bigram | 4,225 | 2.49 | 12.1 | 3 s |
| **RNN** (hand-written loop) | 103,297 | **1.66** | **5.3** | 90 s |
| RNN (`nn.RNN`) | 103,297 | 1.67 | 5.3 | 67 s |

The RNN narrows the choice of next character from about 12 to about 5. Both implementations land in the same place, as they should: same maths. On a small CPU model, PyTorch's built-in version is only about 1.3× faster; on a GPU the gap is much larger.

A sample from the trained RNN:

```text
Of the propty arm's fair unfeasure
Of his red; we just as must wall turns on the hour whrmanst
Dust good so tear ibsing sig; and took
these you juchollow 'reseenence, God are no, we feeling they governed for he world:
Delin beain this trickle company: alas!
What's mocks, here's'r you.
LEONTES:
```

Compare with the bigram's `"N tiel, serhe hill: h wous sal ayolf"`. The RNN spells many real words (`good`, `took`, `company`, `alas`, `governed`), uses apostrophes (`What's`), and knows that a name in capitals ends with `:`. But the sentences don't make sense: it can't keep track of meaning over more than a few words.

One more thing to notice in the training log: the training loss ends at 1.45 but validation at 1.66. That gap means the model fits the training text better than unseen text. Some of that is ordinary overfitting, and some is because the validation text (the last 10% of the file) comes from different plays, with different names and words.

## What the RNN can't do well (yet)

1. **Memory fades.** As the "Does it remember?" example showed, the effect of a character shrinks with every step. Over 20–30 characters it's mostly gone, so the RNN can't keep track of, say, who is speaking in a long passage. Training also struggles to fix this, for reasons explained in [the next doc](04-bptt-and-vanishing-gradients.md).
2. **It's slow.** Step `t` needs the result of step `t − 1`, so the 64 steps of a chunk must run one after another. A GPU can't run them in parallel. Transformers (Phase 5) fix this.
3. **Everything goes through one small vector.** All of the past is squeezed into 256 numbers. Attention (Phase 4) lets the model look back at earlier positions directly instead.

## Common beginner misunderstandings

- **"Each time step has its own weights."** No. The same `W_xh`, `W_hh` and `b` are used at every step. That's why an RNN can read sequences of any length.
- **"The hidden state is learned like a weight."** No. The weights are learned; the hidden state is *computed* fresh for every sequence, starting from zeros.
- **"`block_size` limits what the RNN can remember."** During training, yes: memory starts from zeros at the start of each chunk, and gradients only flow back within the chunk. The model itself could read any length.

## Exercise

1. In the "one step, by hand" example, what's the shape of `W_xh @ x_1`? Of `W_hh @ h_0`? Why must they be the same?
2. Work out the number of parameters for `RNNLanguageModel(vocab_size=65, n_embd=32, hidden_size=128)` by hand, then check it with code.
3. Where `W_hh` is created, change `* 0.3` to `* 1.0`, then rerun the examples. How much does the first character matter after 12 characters now? (The next doc explains why.)

<details>
<summary>Answers</summary>

1. Both are `(4,)`, the size of the memory. They're added together, so they must match. That's why `W_xh` is `(hidden_size, input_size)` and `W_hh` is `(hidden_size, hidden_size)`.
2. Embedding `65 × 32 = 2,080`; input-to-hidden `128 × 32 + 128 = 4,224`; hidden-to-hidden `128 × 128 + 128 = 16,512`; head `65 × 128 + 65 = 8,385`. Total **31,201**.
3. Much more: the difference stays around 1.9 instead of fading to 0.004. A bigger `W_hh` carries the past forward more strongly. But that comes at a price: with large weights the memory values get pushed to the edges of `tanh` (near -1 and 1) and training becomes unstable. That trade-off is the subject of the next doc.

</details>

## Where this is used in our project

- [`src/bsgpt/models/rnn.py`](../../src/bsgpt/models/rnn.py): `RNNCell`, `ManualRNN`, `RNNLanguageModel`.
- [`tests/test_rnn.py`](../../tests/test_rnn.py): checks the hand-written RNN matches `nn.RNN`, that it carries memory, and that it beats a bigram when context matters.
- [`exercises/phase2_rnn/`](../../exercises/phase2_rnn/README.md): write the cell, the loop and the model yourself.

**Next:** [04 · Backpropagation through time and vanishing gradients](04-bptt-and-vanishing-gradients.md)
