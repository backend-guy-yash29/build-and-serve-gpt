# 07 · The training loop

> **Goal of this page:** put docs 01–06 together into a complete training loop. Understand batches, steps, train vs validation loss and overfitting, and be able to read every line of [`train.py`](../../src/bsgpt/train.py).
>
> **Time:** about 40 minutes. **Before this:** [06 · Loss functions and optimizers](06-loss-functions-and-optimizers.md)

## The idea in plain English

A training loop repeats four steps thousands of times:

```text
┌─────────────────────────────────────────────────────────────┐
│ 1. BATCH    take a handful of random examples (x, y)        │
│ 2. FORWARD  logits, loss = model(x, y)                      │
│ 3. BACKWARD optimizer.zero_grad(); loss.backward()          │
│ 4. UPDATE   optimizer.step()                                │
└──────────────────────── repeat ─────────────────────────────┘
        every so often: measure loss on train AND validation data
```

Two words you'll hear a lot:

- **Step** (or iteration): one pass through those four steps, on one batch.
- **Epoch**: enough steps to have seen the whole dataset once. With language models we usually count **steps**, because we sample random chunks rather than walking through the text in order.

## An analogy

Learning for an exam with a pile of practice questions:

- A **batch** is a handful of questions you do in one sitting, then check the answers and adjust your understanding.
- **Training loss** is your score on the questions you practise with.
- **Validation loss** is your score on a **mock exam** with questions you've never seen. It's the honest measure.
- **Overfitting** is memorising the practice answers: your practice score keeps improving, but your mock-exam score stops improving or gets worse. You learned the questions, not the subject.

## Why batches?

- **Why not one example at a time?** Each step would follow the quirks of a single example, so the updates would be very noisy. Also, computers, and GPUs especially, are far faster at processing many examples at once.
- **Why not the whole dataset at once?** It wouldn't fit in memory for real datasets, and one step would take forever.
- **A batch of 32 examples** gives a reasonable estimate of the true gradient, cheaply. The randomness from picking different batches even helps a little against overfitting.

In our project, one batch is `batch_size` random chunks of text, each `block_size` characters long. That's `get_batch()` in [`data.py`](../../src/bsgpt/data.py):

```python
import torch

from bsgpt.data import CharTokenizer, get_batch

text = "First Citizen: Before we proceed any further, hear me speak."
tok = CharTokenizer.from_text(text)
data = torch.tensor(tok.encode(text), dtype=torch.long)

torch.manual_seed(1)
x, y = get_batch(data, block_size=8, batch_size=2)
print(x.shape, y.shape)
for b in range(2):
    print(repr(tok.decode(x[b].tolist())), "->", repr(tok.decode(y[b].tolist())))
```

```text
torch.Size([2, 8]) torch.Size([2, 8])
' hear me' -> 'hear me '
'y furthe' -> ' further'
```

`y` is `x` moved one character to the right. Every position is one "given this, predict the next character" question, so one chunk of 8 characters holds 8 training examples, and this batch holds 16.

## Train and validation data

Before training, we split the text: **the first 90% for training, the last 10% for validation.** The model never trains on the validation part; we only measure loss on it.

```python
from bsgpt.data import train_val_split

full = torch.arange(100)
train_part, val_part = train_val_split(full)
print(len(train_part), len(val_part))
```

```text
90 10
```

### Reading the two curves

| What you see | What it means | What to do |
|---|---|---|
| Both falling | Learning, all good | Keep going |
| Both flat and high | Not learning (the model is too small, or the learning rate is wrong) | Check the learning rate; try a bigger model |
| Train falling, val flat or **rising** | **Overfitting**: memorising the training text | Stop earlier, use a smaller model, or add dropout or more data |
| Train and val about equal and flat | The model has learned all it **can** | Need a better model, which is the whole story of this project |

Our bigram run ends in the last row: train `2.46`, val `2.49`, flat. It hasn't memorised anything (with a 65×65 table it can't), but it's hit its ceiling. A model that can look further back is needed, and that's the RNN in Phase 2.

## A complete loop, small enough to read in one go

This uses our real `BigramLanguageModel`. Every line maps to the boxes above.

```python
from bsgpt.models.bigram import BigramLanguageModel

torch.manual_seed(1337)
text = "to be or not to be, that is the question. " * 20
tok = CharTokenizer.from_text(text)
data = torch.tensor(tok.encode(text), dtype=torch.long)
train_data, val_data = train_val_split(data)

model = BigramLanguageModel(tok.vocab_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)

for step in range(301):
    x, y = get_batch(train_data, block_size=8, batch_size=16)  # 1. batch
    logits, loss = model(x, y)  # 2. forward
    optimizer.zero_grad()  # 3. backward
    loss.backward()
    optimizer.step()  # 4. update
    if step % 100 == 0:
        print(f"step {step:3d}  train loss {loss.item():.3f}")
```

```text
step   0  train loss 3.365
step 100  train loss 1.160
step 200  train loss 1.088
step 300  train loss 1.027
```

The loss starts near `ln(15) = 2.71`, the random-guess loss for this text's 15 different characters (a bit above it, from the random starting weights), and falls fast. But it never reaches 0. Why? After `'t'`, the next character could be `'o'`, `' '`, `'h'` or `'i'`. Looking at one character isn't enough to know which. The loss stops at the best a bigram can do.

## Measuring loss properly: `estimate_loss`

The loss on a single batch is noisy: one batch might be easy and the next hard. So when we report progress, we **average over many batches**, and do it for both splits. From [`train.py`](../../src/bsgpt/train.py):

```python
@torch.no_grad()  # not training: no gradients needed (doc 04)
def estimate_loss(model, splits, block_size, batch_size, eval_iters):
    model.eval()  # evaluation mode (doc 05)
    results = {}
    for name, split in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split, block_size, batch_size)
            _, loss = model(x, y)
            losses[k] = loss.item()
        results[name] = losses.mean().item()
    model.train()  # back to training mode
    return results


losses = estimate_loss(model, {"train": train_data, "val": val_data}, 8, 16, eval_iters=50)
print({name: round(value, 2) for name, value in losses.items()})
```

```text
{'train': 1.01, 'val': 1.02}
```

Train and validation are close: no overfitting, because the text just repeats.

## Walking through `train.py`

Open [`src/bsgpt/train.py`](../../src/bsgpt/train.py) next to this page. Its `train()` function has five parts:

| Part | Code | Doc |
|---|---|---|
| 0. Setup | `set_seed(seed)`, `get_device(device)` | 02 |
| 1. Data | load text → `CharTokenizer` → `torch.tensor(..., dtype=torch.long)` → `train_val_split` | 02, 03 |
| 2. Model + optimizer | `build_model(...)`, `.to(dev)`, `AdamW(model.parameters(), lr=lr)` | 05, 06 |
| 3. Loop | `get_batch` → `model(x, y)` → `zero_grad` → `backward` → `step`; `estimate_loss` every `eval_every` steps | 04, 06, this page |
| 4. Sample | `generate(model, start, 300)` to see what it learned | [dl-concepts 01](../dl-concepts/01-what-is-a-language-model.md) |
| 5. Save | `torch.save({...})` for weights and tokenizer; a `metrics.json` with the loss history | 13 |

### The settings (hyperparameters)

Numbers you choose, rather than numbers the model learns, are called **hyperparameters**:

| Setting | Bigram default | What it controls |
|---|---|---|
| `--steps` | 3000 | How long to train |
| `--batch-size` | 32 | Chunks per step |
| `--block-size` | 8 | Characters per chunk (for later models: how far back they can look) |
| `--lr` | 1e-2 | Learning rate |
| `--eval-every` | 300 | How often to print train and val loss |
| `--eval-iters` | 200 | How many batches to average for that report |

Run it:

```bash
uv run python -m bsgpt.train --model bigram
```

```text
1,115,394 characters, vocabulary of 65, device cpu
Model 'bigram' with 4,225 parameters
step     0 | train loss 4.7305 | val loss 4.7241
step   300 | train loss 2.8110 | val loss 2.8249
...
step  3000 | train loss 2.4613 | val loss 2.4897
```

## Common beginner mistakes

| Mistake | What happens | Fix |
|---|---|---|
| Only looking at training loss | You don't notice overfitting | Always track validation loss too |
| Judging progress from single-batch losses | Numbers jump around and mislead | Average over many batches (`estimate_loss`) |
| Validation data overlapping training data | Validation loss looks great but means nothing | Split *before* training and keep them separate |
| Forgetting `model.train()` after evaluating | Dropout stays off during training (Phase 5 onwards) | `estimate_loss` switches back for you |
| Changing several settings at once | You can't tell which change helped | Change one thing per run |

## Exercise

Run each of these and note the final validation loss:

1. `uv run python -m bsgpt.train --model bigram --steps 300`
2. `uv run python -m bsgpt.train --model bigram --lr 1e-4`
3. `uv run python -m bsgpt.train --model bigram --block-size 32`

Questions:
- Which runs ended worse than the default `2.49`, and why?
- Why did a bigger `block-size` **not** help the bigram model? (Think about how many characters it actually looks at.)

<details>
<summary>Answers</summary>

1. Worse (about `2.82`): it stopped while still improving.
2. Much worse (about `4.38`, barely below where it started): the learning rate is so small the weights hardly move in 3,000 steps.
3. About the same as the default (`2.489`). A bigram model only looks at **one** character to predict the next, whatever `block_size` is. A longer chunk just gives it more examples per batch of the same kind. Using that longer context is exactly what the RNN in Phase 2 adds.

</details>

## Where this is used in our project

- [`train.py`](../../src/bsgpt/train.py): the loop on this page, for every model from bigram to GPT. Later phases only change the model and the settings, not the loop.

**Next:** [08 · Datasets and DataLoaders](08-datasets-and-dataloaders.md)
