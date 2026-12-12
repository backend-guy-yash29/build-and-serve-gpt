# Phase 1 exercises: from text to a trained bigram model

You'll rebuild everything Phase 1 does, from scratch: about 60 lines of code in total. Do the three exercises in order. Each one takes about one or two 40-minute sessions.

## Exercise 1: tokenizer and batches → [`ex1_tokenizer_and_batches.py`](ex1_tokenizer_and_batches.py)

**Read first:** [Concepts 01](../../docs/dl-concepts/01-what-is-a-language-model.md), [PyTorch 02](../../docs/pytorch/02-tensors-basics.md), [PyTorch 03](../../docs/pytorch/03-tensor-shapes-indexing-broadcasting.md)

| Step | Function | What it does |
|---|---|---|
| 1 | `build_vocab` | text → the `stoi` and `itos` dictionaries |
| 2 | `encode` | text → list of ids |
| 3 | `decode` | list of ids → text |
| 4 | `get_batch` | random `(x, y)` chunks, `y` shifted by one |

```bash
uv run pytest exercises/phase1_bigram/test_ex1_tokenizer_and_batches.py -v
```

## Exercise 2: the bigram model → [`ex2_bigram.py`](ex2_bigram.py)

**Read first:** [Concepts 02](../../docs/dl-concepts/02-the-bigram-model.md), [PyTorch 05](../../docs/pytorch/05-nn-module-building-models.md), [PyTorch 06](../../docs/pytorch/06-loss-functions-and-optimizers.md)

| Step | Function | What it does |
|---|---|---|
| 1 | `count_bigrams` | a `(V, V)` table of pair counts |
| 2 | `counts_to_probs` | counts → probabilities per row |
| 3 | `bigram_loss` | the counting model's cross-entropy |
| 4 | `BigramModel` | the same model as an `nn.Module` that learns the table |

```bash
uv run pytest exercises/phase1_bigram/test_ex2_bigram.py -v
```

The last test trains your `BigramModel` and checks it finds the **same probabilities as counting**. When it passes, you've reproduced the key result of Concepts 02.

## Exercise 3: the training loop → [`ex3_training_loop.py`](ex3_training_loop.py)

**Read first:** [PyTorch 04](../../docs/pytorch/04-autograd-how-gradients-work.md), [PyTorch 07](../../docs/pytorch/07-the-training-loop.md)

| Step | Function | What it does |
|---|---|---|
| 1 | `train` | the four-step loop: batch → forward → backward → update |
| 2 | `estimate_loss` | the average loss over several batches |
| 3 | `generate` | the text-generation loop |

```bash
uv run pytest exercises/phase1_bigram/test_ex3_training_loop.py -v
```

The last test trains a model on the pattern `0, 1, 2, ..., 14, 0, 1, ...` and checks your `generate` continues it correctly.

## Bonus: run your own code on Shakespeare

When all three pass, put your pieces together in a scratch file:

```python
# no-run
import torch

from exercises.phase1_bigram.ex1_tokenizer_and_batches import build_vocab, decode, encode
from exercises.phase1_bigram.ex2_bigram import BigramModel
from exercises.phase1_bigram.ex3_training_loop import estimate_loss, generate, train
from bsgpt.data import load_tiny_shakespeare

text = load_tiny_shakespeare()
stoi, itos = build_vocab(text)
data = torch.tensor(encode(text, stoi), dtype=torch.long)
model = BigramModel(len(stoi))
train(model, data, steps=3000, block_size=8, batch_size=32, lr=1e-2)
print("loss:", estimate_loss(model, data, 8, 32, iters=200))  # should be about 2.47
print(decode(generate(model, torch.zeros((1, 1), dtype=torch.long), 300)[0].tolist(), itos))
```

If your loss lands near 2.47, your code matches the project's model. You've built a language model from scratch.
