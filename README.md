# build-and-serve-gpt

Language models built from scratch in PyTorch, from a bigram model through RNN, LSTM and attention to GPT, all trained on the same data and compared. Then the trained GPT is served through an async FastAPI server with token streaming, a KV cache and request batching.

It's also a learning project: every concept and tool used has a [beginner-friendly doc](docs/README.md), written alongside the code.

## The ladder

```text
Bigram → RNN → LSTM → LSTM + Attention → Transformer (GPT) → GPT + BPE → served over HTTP
  ✅
```

Every model solves the same task, **predicting the next character**, on TinyShakespeare. Only the architecture changes, so the results compare fairly.

## Results

| Phase | Model | Parameters | Val loss | Perplexity | Train time (CPU) |
|---|---|---|---|---|---|
| — | Random guessing | — | 4.17 | 65 | — |
| 1 | Bigram | 4,225 | **2.49** | 12.1 | 3 s |
| 2 | RNN | | | | |
| 3 | LSTM | | | | |
| 4 | LSTM + attention | | | | |
| 5 | GPT | | | | |

Sample from the bigram model, which only ever sees one character:

```text
LIZAntaitoupis!
BENIngt,
N tiel, serhe hill: h wous sal ayolf sthereeyowoulour: horgonof m
```

## Quick start

Needs [`uv`](https://docs.astral.sh/uv/getting-started/installation/). Runs on a normal laptop CPU.

```bash
uv sync                                         # install PyTorch and friends
uv run python -m bsgpt.train --model bigram     # train (downloads TinyShakespeare the first time)
uv run python -m bsgpt.sample checkpoints/bigram.pt --prompt "ROMEO:" --tokens 300
uv run --group dev pytest                       # tests, including every docs example
```

## Docs

| Folder | Topics |
|---|---|
| [`docs/dl-concepts/`](docs/dl-concepts/README.md) | Language models, bigram, RNN, LSTM, attention, Transformers, tokenization, KV cache |
| [`docs/pytorch/`](docs/pytorch/README.md) | Tensors, shapes, autograd, `nn.Module`, losses, optimizers, training loops |
| [`docs/async-python/`](docs/async-python/README.md) | Event loop, `async`/`await`, tasks, queues, streaming (Part 2) |
| [`docs/fastapi/`](docs/fastapi/README.md) | Building, streaming and testing a model API (Part 2) |
| [`docs/design.md`](docs/design.md) | How the code is organised |

New to all this? Follow [`STUDY_PLAN.md`](STUDY_PLAN.md): 40-minute sessions, in order.

## Exercises

Each phase has an [`exercises/`](exercises/README.md) folder where you write the key parts yourself (tokenizer, training loop, RNN cell, attention, ...), and tests tell you when they're right.

## Project layout

```text
src/bsgpt/
├── data.py        tokenizer, dataset download, batches
├── models/        one file per architecture, all sharing one interface
├── sampling.py    text generation (temperature, top-k)
├── train.py       one training loop for every model
└── sample.py      generate text from a saved checkpoint
tests/             unit tests + a test that runs every docs example
exercises/         build-it-yourself versions of each phase, with tests
docs/              beginner docs
```
