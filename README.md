# build-and-serve-gpt

Language models built from scratch in PyTorch, from a bigram model through RNN, LSTM and attention to GPT, all trained on the same data and compared. Then the trained GPT is served through an async FastAPI server with token streaming, a KV cache and request batching.

It's also a learning project: every concept and tool used has a [beginner-friendly doc](docs/README.md), written alongside the code.

## The ladder

```text
Bigram → RNN → LSTM → LSTM + Attention → Transformer (GPT) → GPT + BPE → served over HTTP
  ✅      ✅
```

Every model solves the same task, **predicting the next character**, on TinyShakespeare. Only the architecture changes, so the results compare fairly.

## Results

| Phase | Model | Parameters | Val loss | Perplexity | Train time (CPU) |
|---|---|---|---|---|---|
| — | Random guessing | — | 4.17 | 65 | — |
| 1 | Bigram | 4,225 | **2.49** | 12.1 | 3 s |
| 2 | RNN | 103,297 | **1.66** | 5.3 | 90 s |
| 3 | LSTM | | | | |
| 4 | LSTM + attention | | | | |
| 5 | GPT | | | | |

Samples, each model starting from a newline:

```text
Bigram (sees one character):
N tiel, serhe hill: h wous sal ayolf sthereeyowoulour: horgonof m

RNN (remembers the last ~10-20 characters):
these you juchollow 'reseenence, God are no, we feeling they governed for he world:
Delin beain this trickle company: alas!
```

## Quick start

Needs [`uv`](https://docs.astral.sh/uv/getting-started/installation/). Runs on a normal laptop CPU.

```bash
uv sync                                         # install PyTorch and friends
uv run python -m bsgpt.train --model bigram     # train (downloads TinyShakespeare the first time)
uv run python -m bsgpt.train --model rnn --block-size 64 --lr 3e-3 --steps 5000 --grad-clip 1.0
uv run python -m bsgpt.sample checkpoints/rnn.pt --prompt "ROMEO:" --tokens 300
uv run python -m bsgpt.compare                  # results table of everything you've trained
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
scripts/           doc-output and link checkers
```

## Working on this repo with Claude Code

[`CLAUDE.md`](CLAUDE.md) holds the plan, the rules and the step-by-step "definition of done" for each phase, so Claude Code builds every phase the same way. Two commands are included:

| Command | What it does |
|---|---|
| `/next-phase` | Builds the next phase: model, tests, real training results, docs, exercises and study-plan sessions, on its own branch |
| `/study 24` | Tutor mode for a study session or exercise: hints and explanations, never the solution unless you ask |
