# Design

How this project is organised, and the reasons behind each choice.

## Goal

Build every important step from the simplest language model to GPT, **train them all on the same data and compare them**, then serve the trained GPT through a real async API. Along the way, write beginner docs for the concepts and tools used.

## Plan

| Part | Phase | Model / feature | Target |
|---|---|---|---|
| 1 | 1 | Bigram | ✅ val loss 2.49 |
| 1 | 2 | RNN, written by hand, then `nn.RNN` | ✅ val loss 1.66 |
| 1 | 3 | LSTM, written by hand, then `nn.LSTM` | |
| 1 | 4 | LSTM + attention | |
| 1 | 5 | Transformer (GPT) | |
| 1 | 6 | BPE tokenizer + a bigger GPT trained on TinyStories (Kaggle GPU) | |
| 2 | 7 | FastAPI server: `/generate`, token streaming (SSE) | |
| 2 | 8 | KV cache (benchmarked before and after) | |
| 2 | 9 | Async request batching, timeouts, tests, Docker | |

Part 1 ends with a comparison table and chart of every model's validation loss on TinyShakespeare.

## Code layout

```text
src/bsgpt/
├── data.py          text download, CharTokenizer, train/val split, get_batch
├── models/
│   ├── __init__.py  MODELS registry + build_model()
│   ├── bigram.py    one file per model
│   └── rnn.py       (lstm.py, gpt.py, ... to come)
├── sampling.py      generate(): the text-generation loop, temperature, top-k
├── train.py         one training loop for every model; saves checkpoint + metrics
├── compare.py       results table from every saved metrics file
├── sample.py        CLI: generate text from a checkpoint
└── utils.py         get_device(), set_seed()
tests/               unit tests, plus test_docs.py, which runs every doc example
exercises/           build-it-yourself versions of each phase, with tests and solutions
scripts/             show_doc_outputs.py (real doc outputs), check_links.py
docs/                the beginner docs
```

## The model contract

Every model follows one interface:

```text
logits, loss = model(idx, targets=None)
    idx, targets: (B, T) token ids (long)
    logits:       (B, T, vocab_size)
    loss:         cross-entropy scalar, or None without targets
model.block_size: max context length, or None if unlimited
```

**Why:** one training loop, one `generate()`, one test suite (the tests in `test_models.py` run on every registered model) and, in Part 2, one server work for every model. Adding a phase means adding one file to `models/` and one line to the registry.

## Data

- **TinyShakespeare** (1.1 M characters, 65-character vocabulary) for phases 1–5. It's small enough to train every model on a laptop CPU in minutes, so the comparison is fair and quick to rerun.
- **Character-level tokens** first: nothing to train, and you can read exactly what the model sees. Phase 6 adds a **BPE tokenizer** written from scratch, with the same `encode`/`decode`/`to_json` interface, so nothing else has to change.
- **Batches** are random chunks (`get_batch`), not a fixed pass over the text. That's simpler, and standard for language-model training.
- The text is downloaded on first use into `data/` (git-ignored).

## Training

- **AdamW** for every model (see [PyTorch 06](pytorch/06-loss-functions-and-optimizers.md)).
- Optional **gradient clipping** (`--grad-clip`), and model settings with `--set key=value`. Models that take a `block_size` get the training block size automatically.
- `--name` saves a run under its own name, so variants (`rnn`, `rnn-torch`, ...) don't overwrite each other.
- Loss is reported as an **average over `eval_iters` batches** on both train and validation splits.
- **Outputs**, both git-ignored under `checkpoints/`:
  - `<model>.pt`: `{model_name, model_config, tokenizer, state_dict}`, everything needed to rebuild the model, used by `sample.py` and later by the server.
  - `<model>.metrics.json`: settings, final losses, loss history and a text sample. These feed the comparison chart.
- **Reproducible:** a fixed seed by default.

## Part 2: serving (planned)

```text
client ──HTTP──> FastAPI ──> request queue ──> batching worker ──> model (in a worker thread)
   ^                                                  │
   └──────────── tokens streamed back (SSE) ──────────┘
```

- **Load the model once** at startup (FastAPI lifespan), not per request.
- **Don't block the event loop:** PyTorch runs in a worker thread, so the server keeps accepting requests while it generates.
- **Streaming:** tokens are sent as they're produced (server-sent events), like ChatGPT.
- **KV cache:** each step reuses the previous steps' attention keys and values instead of recomputing them. Benchmarked before and after.
- **Batching:** requests arriving close together are generated together, sharing one forward pass. Kept deliberately simple here. The next project (`nano-vllm`) does continuous batching and a paged KV cache.

## Tooling

- `uv` for Python and dependencies; `pytest`; `ruff` for linting and formatting.
- **GitHub Actions** runs lint, format check and tests on every push, with a CPU-only PyTorch so CI stays fast.
- **Compute:** CPU for phases 1–5; a free Kaggle GPU for the Phase 6 training run.
