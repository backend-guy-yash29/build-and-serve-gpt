# Study plan

**40 minutes a session.** The code is built ahead of you; you learn behind it at your own pace. If a session runs out before you finish, carry on next time. There's no deadline on learning.

Each session follows the same pattern:

| Time | What |
|---|---|
| 10 min | Read the doc |
| 20 min | Run the code examples, then the exercise |
| 10 min | Write down anything confusing, and ask about it |

Tick off each session as you finish it.

## Session 0: setup (one-off)

- [ ] Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/), then in the repo folder run `uv sync`
- [ ] Run the tests: `uv run --group dev pytest` (all should pass)
- [ ] Read [`README.md`](README.md) and [`docs/README.md`](docs/README.md)

## Part 1, Phase 1: foundations and the bigram model

| # | Read | Then do |
|---|---|---|
| 1 | [PyTorch 01 · What is PyTorch?](docs/pytorch/01-what-is-pytorch.md) | Run the `y = 2x + 1` example; do the exercise |
| 2 | [PyTorch 02 · Tensors basics](docs/pytorch/02-tensors-basics.md) | Exercises 1–4 |
| 3 | [PyTorch 03 · Shapes, indexing and broadcasting](docs/pytorch/03-tensor-shapes-indexing-broadcasting.md), first half (up to "Combining tensors") | Try each example, changing the numbers |
| 4 | PyTorch 03, second half | Exercises 1–4 |
| 5 | [PyTorch 04 · Autograd](docs/pytorch/04-autograd-how-gradients-work.md) | Run "Training by hand"; exercise 2 |
| 6 | [Concepts 01 · What is a language model?](docs/dl-concepts/01-what-is-a-language-model.md) | Exercises 1–2 |
| 7 | [PyTorch 05 · `nn.Module`](docs/pytorch/05-nn-module-building-models.md) | Exercise 3: write `TwoLayer` yourself before looking |
| 8 | [PyTorch 06 · Loss and optimizers](docs/pytorch/06-loss-functions-and-optimizers.md) | Exercises 1–2 |
| 9 | [PyTorch 07 · The training loop](docs/pytorch/07-the-training-loop.md) | Train the bigram: `uv run python -m bsgpt.train --model bigram` |
| 10 | [Concepts 02 · The bigram model](docs/dl-concepts/02-the-bigram-model.md) | Read [`bigram.py`](src/bsgpt/models/bigram.py) line by line |
| 11 | Review: read [`data.py`](src/bsgpt/data.py), [`sampling.py`](src/bsgpt/sampling.py) and [`train.py`](src/bsgpt/train.py) | Concepts 01 exercise 3 (temperature); PyTorch 07 exercise |

### Phase 1 exercises: write it yourself

See [`exercises/README.md`](exercises/README.md) for how exercises work.

| # | Do | Check |
|---|---|---|
| 12 | [Exercise 1](exercises/phase1_bigram/README.md), steps 1–3 (vocabulary, encode, decode) | `uv run pytest exercises/phase1_bigram/test_ex1_tokenizer_and_batches.py -v -k "step1 or step2 or step3"` |
| 13 | Exercise 1, step 4 (`get_batch`) | all of `test_ex1_*` green |
| 14 | [Exercise 2](exercises/phase1_bigram/README.md), steps 1–3 (counting) | `-k "step1 or step2 or step3"` |
| 15 | Exercise 2, step 4 (`BigramModel`) | all of `test_ex2_*` green |
| 16 | [Exercise 3](exercises/phase1_bigram/README.md) (`train`, `estimate_loss`, `generate`) | all of `test_ex3_*` green |
| 17 | Bonus: run your own code on Shakespeare | loss about 2.47 |

**Checkpoint:** you can explain, in your own words, what `get_batch` returns, what the loss number means, and why the bigram model can't get below 2.48. And you've written all of it yourself.

## Part 1, Phase 2: the RNN

| # | Read | Then do |
|---|---|---|
| 18 | [PyTorch 08 · Datasets and DataLoaders](docs/pytorch/08-datasets-and-dataloaders.md) | Exercises 1–2 |
| 19 | [PyTorch 09 · Embeddings in depth](docs/pytorch/09-embeddings.md) | Exercises 1–3 |
| 20 | [Concepts 03 · RNNs](docs/dl-concepts/03-recurrent-neural-networks.md), up to "Our Phase 2 model" | Run the examples; exercise 1 |
| 21 | Concepts 03, from "Our Phase 2 model" to the end | Train it: `uv run python -m bsgpt.train --model rnn --block-size 64 --lr 3e-3 --steps 5000 --grad-clip 1.0` (about 2 minutes), then exercises 2–3 |
| 22 | [PyTorch 10 · RNN, LSTM and GRU layers](docs/pytorch/10-rnn-lstm-gru-layers.md) | Exercises 1–3 |
| 23 | [Concepts 04 · BPTT and vanishing gradients](docs/dl-concepts/04-bptt-and-vanishing-gradients.md) | Exercises 1 and 3; run `uv run python -m bsgpt.compare` |

### Phase 2 exercises

| # | Do | Check |
|---|---|---|
| 24 | [Exercise 1](exercises/phase2_rnn/README.md), steps 1–2 (`rnn_step`, `rnn_unroll`) | `uv run pytest exercises/phase2_rnn/test_ex1_rnn_from_scratch.py -v -k "step1 or step2"` |
| 25 | Exercise 1, steps 3–4 (`MyRNN`, `MyRNNLanguageModel`) | all of `test_ex1_*` green |
| 26 | [Exercise 2](exercises/phase2_rnn/README.md) (gradients by position, clipping) | all of `test_ex2_*` green |
| 27 | Bonus: train your own RNN on Shakespeare | loss about 1.4–1.6 |

**Checkpoint:** you can draw the unrolled RNN, write its equation from memory, explain why its validation loss (1.66) beats the bigram's (2.49), and explain why it still forgets things from 30 characters ago.

## Coming next (sessions are added as each phase is built)

- **Phase 3: LSTM.** Concepts 05
- **Phase 4: LSTM + attention.** Concepts 06, PyTorch 11
- **Phase 5: GPT.** Concepts 07–09
- **Phase 6: BPE and a bigger GPT.** Concepts 10–11, PyTorch 12–14
- **Part 2: serving.** Async Python 01–10, FastAPI 01–12, Concepts 12–13
