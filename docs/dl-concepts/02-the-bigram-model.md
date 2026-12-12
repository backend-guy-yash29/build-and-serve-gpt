# 02 · The bigram model

> **Goal of this page:** understand Phase 1's model completely, in two ways. First by **counting** (no neural network at all), then as a **neural network** that learns the same thing with gradient descent. Then see exactly why it's not enough, which is what motivates the RNN.
>
> **Time:** about 40 minutes. **Before this:** [01 · What is a language model?](01-what-is-a-language-model.md) and [PyTorch 05](../pytorch/05-nn-module-building-models.md)–[06](../pytorch/06-loss-functions-and-optimizers.md).

## The idea in plain English

"Bigram" means "pair of two". The bigram model predicts the next character **using only the current character**:

```text
P(next character | current character)
```

So it learns things like:

- after `q` almost always comes `u`
- after `.` usually comes a space or a newline
- after a space, letters like `t`, `a` and `s` are common

It knows nothing about the character before the current one. To it, `"th"` and `"wh"` look the same: in both, the current character is `h`.

## An analogy

Imagine predicting the next word in a sentence when you're only allowed to see **the previous word**. After "the", you'd guess a noun. Reasonable, but you'd never know *which* noun, because the topic of the sentence is hidden from you. That's the bigram model's whole world.

## Way 1: just count

The simplest way to build it: go through the text, and for every pair of neighbouring characters, add 1 to a table.

```python
import torch

text = "hello help hell"
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)
print("vocabulary:", chars)

counts = torch.zeros(V, V)
for a, b in zip(text, text[1:]):  # every neighbouring pair
    counts[stoi[a], stoi[b]] += 1

# Which characters followed 'l', and how often?
row = counts[stoi["l"]]
print({chars[j]: int(row[j]) for j in range(V) if row[j] > 0})
```

```text
vocabulary: [' ', 'e', 'h', 'l', 'o', 'p']
{'l': 2, 'o': 1, 'p': 1}
```

Turn counts into probabilities by dividing each row by its total (the broadcasting trick from [PyTorch 03](../pytorch/03-tensor-shapes-indexing-broadcasting.md)):

```python
probs = counts / counts.sum(dim=1, keepdim=True)


def show_row(table, char):
    """The probabilities of each next character after `char` (skipping the near-zero ones)."""
    row = table[stoi[char]]
    return {chars[j]: round(row[j].item(), 2) for j in range(V) if row[j] > 0.01}


print("after 'l':", show_row(probs, "l"))
```

```text
after 'l': {'l': 0.5, 'o': 0.25, 'p': 0.25}
```

**That's a complete language model.** To generate text: start with a character, look up its row, pick the next character at random using those probabilities, and repeat.

On all of TinyShakespeare, the counting approach learns, for example, that after `q` comes `u` **90%** of the time. Its validation loss is **2.48**.

## Way 2: a neural network that learns the table

Now the version in [`bigram.py`](../../src/bsgpt/models/bigram.py). Instead of counting, we give the model a **table of learnable numbers** (`nn.Embedding(V, V)`, see [PyTorch 05](../pytorch/05-nn-module-building-models.md)) and let gradient descent fill it in.

```text
             next character ->
              ' '   'e'   'h'   'l'   'o'   'p'
current  ' ' [ .     .     .     .     .     . ]     row i = the LOGITS (scores) for
   |     'e' [ .     .     .     .     .     . ]     "what comes after character i"
   v     'h' [ .     .     .     .     .     . ]
         'l' [ .     .     .     .     .     . ]     softmax(row i) = probabilities
         'o' [ .     .     .     .     .     . ]
         'p' [ .     .     .     .     .     . ]
```

- **Forward pass:** for each input character, look up its row. Those are the 6 logits for the next character.
- **Loss:** cross-entropy with the real next character.
- **Training:** gradients push up the logit of the correct next character and push down the others.

```python
import torch.nn.functional as F

from bsgpt.models.bigram import BigramLanguageModel

torch.manual_seed(0)
model = BigramLanguageModel(V)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)

ids = torch.tensor([stoi[c] for c in text])
x = ids[:-1].unsqueeze(0)  # (1, T): every character except the last
y = ids[1:].unsqueeze(0)  # (1, T): every character except the first

for step in range(300):
    logits, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

learned = F.softmax(model.token_embedding_table.weight, dim=-1)  # logits -> probabilities
print("after 'l' (learned):", show_row(learned, "l"))
```

```text
after 'l' (learned): {'l': 0.5, 'o': 0.25, 'p': 0.25}
```

**The neural network found the same probabilities as counting.** That's not a coincidence: minimising cross-entropy on this data *is* the counting answer, mathematically. The neural network is just a more general way to get there.

So why bother with the neural version, if counting gives the same answer?

1. **Counting doesn't scale to more context.** A table for "the last 2 characters" has `65² = 4,225` rows; for the last 10 characters it'd have `65¹⁰`, about a hundred million billion rows. Most of those combinations never appear in the text, so you'd have nothing to count. Neural networks **generalise**: they can share what they learned across similar contexts.
2. **The neural version plugs into the same machinery as every later model:** the same `forward(idx, targets)`, loss, optimizer, training loop and `generate()`. Phase 2 changes just the model.

## Results on TinyShakespeare

```bash
uv run python -m bsgpt.train --model bigram
```

| | Value |
|---|---|
| Parameters | 4,225 (65 × 65) |
| Training time | about 3 seconds on a laptop CPU |
| Loss at start | 4.72 (about random guessing, `ln 65 = 4.17`) |
| **Final validation loss** | **2.49** (perplexity about 12) |
| Counting approach | 2.48 |

The trained network matches the counting answer. **This is the best any bigram model can do**, no matter how long you train.

A sample from the trained model:

```text
LIZAntaitoupis!
BENIngt,
N tiel, serhe hill: h wous sal ayolf sthereeyowoulour: horgonof m
```

It learned real things: names in capitals followed by `:` and a newline, spaces between word-like chunks, common pairs like `th`, `he` and `ou`. But there are no real words, because to spell `"hill"` you have to remember you've already written `"hi"`, and the bigram model remembers nothing.

## Why it's stuck: the missing piece is memory

Look at what the model sees when predicting the character after `h`:

```text
"t h ?"   -> sees only 'h'   -> could be 'e' (the), 'a' (that), ...
"w h ?"   -> sees only 'h'   -> could be 'e' (when), 'i' (which), ...
"s h ?"   -> sees only 'h'   -> could be 'a' (shall), 'e' (she), ...
```

The right answer depends on what came **before** `h`, and the model can't see it. To do better, a model needs to **carry information forward** as it reads. That's exactly what a **Recurrent Neural Network** does: it reads one character at a time and keeps a **hidden state**, a vector of numbers summarising everything it has read so far.

```text
Bigram:   'h' ──────────────────────> guess

RNN:      'T' → [memory] → 'h' → [memory] → 'e' → [memory] → guess
                    └── carries what came before ──┘
```

That's Phase 2.

## Common beginner misunderstandings

- **"`block_size = 8` means the bigram model uses 8 characters."** No. It gets 8 positions per chunk, but each prediction uses only the character at that position. `block_size` only matters for models with memory.
- **"The embedding here is a word vector."** In the bigram model, the embedding row directly holds the **logits** for the next character (`V` numbers). In later models, embeddings are smaller learned vectors that **describe** a token, and other layers turn them into logits.
- **"Training longer will fix it."** It won't. 2.48 is the bigram ceiling; we're already there.

## Exercise

1. In the counting example, what are the probabilities after `'h'`? Work them out from the text `"hello help hell"` by hand, then check with code.
2. Using the trained checkpoint, generate text starting from `"ROMEO:"`:
   ```bash
   uv run python -m bsgpt.sample checkpoints/bigram.pt --prompt "ROMEO:" --tokens 200 --seed 1
   ```
   Does the model "know" it's continuing Romeo's speech? Why or why not?
3. **Challenge:** count bigrams over the whole of TinyShakespeare and find the 5 most common character pairs. (Hint: use `load_tiny_shakespeare()` from `bsgpt.data` and a Python `collections.Counter` over `zip(text, text[1:])`.)

<details>
<summary>Answers</summary>

1. In `"hello help hell"`, `h` is followed by `e` all 3 times, so `'e'` is `1.0` and everything else is `0.0`.
2. No. By the time it's written one character after the prompt, it only sees that character. `ROMEO:` has no effect beyond the first prediction (which is "after `:`", usually a newline).
3. `"e "` (27,643 times), `" t"` (23,837), `"th"` (22,739), `"he"` (18,203) and `"t "` (16,508).

</details>

## Where this is used in our project

- [`src/bsgpt/models/bigram.py`](../../src/bsgpt/models/bigram.py): the model (one `nn.Embedding(vocab_size, vocab_size)` plus cross-entropy).
- `checkpoints/bigram.metrics.json`: created when you train it, holding the loss history for the comparison chart at the end of Part 1.

**Next:** [03 · Recurrent neural networks](03-recurrent-neural-networks.md)
