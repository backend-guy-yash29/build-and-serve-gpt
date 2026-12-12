# CLAUDE.md

Instructions for Claude Code working in this repository. Read this fully before changing anything.

## What this project is

**build-and-serve-gpt**: language models built from scratch in PyTorch, one step at a time (bigram → RNN → LSTM → LSTM + attention → GPT → GPT with BPE), all trained on TinyShakespeare and compared fairly. Then the trained GPT is served by an async FastAPI server with streaming, a KV cache and request batching.

It's also a **learning project**. The owner is a backend engineer who is **new to deep learning**: started with RNNs/LSTMs, learning PyTorch, FastAPI and async Python through this repo, about **40 minutes a day**. The approach is **"build ahead, learn behind"**: Claude builds each phase completely (code, docs, exercises, study plan); the owner studies it at their own pace and writes the key parts themselves in `exercises/`.

So every phase has two audiences: a resume-quality project, and a beginner learning from it. Both matter equally.

A second, separate project, **`nano-vllm`** (a small LLM inference engine: Llama architecture, real SmolLM weights, paged KV cache, continuous batching), comes after this one in its **own repo with its own docs**. Don't start it here.

## Status and plan

| Phase | What | Status | Branch |
|---|---|---|---|
| 1 | Bigram model, data pipeline, training loop, sampling | ✅ val loss 2.49 | `main` |
| 1 | Phase 1 exercises | ✅ | `phase-1-exercises` |
| 2 | RNN (hand-written + `nn.RNN`) | ✅ val loss 1.66 | `phase-2-rnn` |
| 3 | LSTM (hand-written + `nn.LSTM`), GRU mention | Next | |
| 4 | LSTM + attention | | |
| 5 | Transformer / GPT | | |
| 6 | BPE tokenizer from scratch + bigger GPT on TinyStories (Kaggle GPU) | | |
| 7–9 | Part 2: FastAPI server, SSE streaming, KV cache, request batching, Docker | | |

**Update this table** when a phase is done. Full specs for the remaining phases are at the end of this file. The architecture is in [`docs/design.md`](docs/design.md).

## Commands

```bash
uv sync --group dev                                     # install everything
uv run --group dev pytest                               # project tests + every docs example
EXERCISES_USE_SOLUTION=1 uv run --group dev pytest exercises   # reference solutions pass their tests
uv run --group dev pytest exercises/phase2_rnn          # the owner's own exercise attempts
uv run --group dev ruff check . && uv run --group dev ruff format --check .
uv run python scripts/check_links.py                    # no broken relative links in markdown
uv run python scripts/show_doc_outputs.py docs/<doc>.md # REAL outputs of a doc's examples

uv run python -m bsgpt.train --model rnn --block-size 64 --lr 3e-3 --steps 5000 --grad-clip 1.0
uv run python -m bsgpt.sample checkpoints/rnn.pt --prompt "ROMEO:" --tokens 300
uv run python -m bsgpt.compare                          # results table of all saved runs
```

Training options: `--set key=value` (model settings, repeatable), `--grad-clip`, `--name` (save a run under its own name). Models whose constructor takes `block_size` get the training block size automatically.

## Layout

```text
src/bsgpt/
├── data.py          CharTokenizer, TinyShakespeare download, train/val split, get_batch
├── models/          one file per architecture + MODELS registry in __init__.py
├── sampling.py      generate(): the generation loop, temperature, top-k
├── train.py         one training loop for every model; saves checkpoint + metrics JSON
├── sample.py        generate from a checkpoint
├── compare.py       results table from checkpoints/*.metrics.json
└── utils.py         get_device, set_seed
tests/               unit tests; test_docs.py runs every ```python block in docs/
exercises/           phaseN_<name>/: stubs the owner fills in, tests, solution/
docs/                dl-concepts/, pytorch/, async-python/, fastapi/, design.md
scripts/             show_doc_outputs.py, check_links.py
STUDY_PLAN.md        numbered 40-minute sessions, in order
```

`data/` and `checkpoints/` are git-ignored.

## The model contract (never break it)

```text
logits, loss = model(idx, targets=None)   # idx, targets: (B, T) long; logits: (B, T, vocab_size)
model.block_size                           # max context, or None
```

One training loop, one `generate()`, one test suite and (later) one server serve every model. `tests/test_models.py` runs shared contract tests on every model in `MODELS`, so registering a model automatically tests it.

## Git workflow

- **Never commit or push to `main`.** The owner merges into `main` themselves.
- **One branch per phase**: `phase-3-lstm`, `phase-4-attention`, `phase-5-gpt`, ... Branch from the previous phase's branch if it isn't merged yet, otherwise from `main`. Tell the owner which branch it's based on.
- Don't open a pull request unless the owner asks.
- Commit messages: a short title (`Phase 3: LSTM language model, ...`), then a bullet list of what changed and the key results.

## How to build a phase (definition of done)

Work through these in order. A phase isn't done until every box is ticked.

1. **Branch:** `git checkout -b phase-N-<name>` (see Git workflow).
2. **Model** in `src/bsgpt/models/<name>.py`, registered in `MODELS`:
   - Teaching-first code: a module docstring with the core equations and a link to the concept doc; shapes as comments on every line (`# (B, T, C)`).
   - Where PyTorch has a built-in (`nn.LSTM`, `nn.MultiheadAttention`, ...), write the **hand-written version first**, offer the built-in via `--set impl=torch`, and keep the weights in the built-in's layout so they can be copied across.
3. **Tests** in `tests/test_<name>.py`:
   - shapes and the contract (the shared tests in `test_models.py` run automatically);
   - **hand-written == built-in**: copy weights, outputs match (`allclose`, `atol=1e-6`);
   - a test showing what this model can do that the previous one couldn't (e.g. the RNN learns `x a b y a c`, which a bigram can't).
4. **Train and record real results** on TinyShakespeare with the same data and evaluation as earlier phases. Save with `--name`, run `bsgpt.compare`. Put the **measured** numbers (val loss, perplexity, parameters, time) and a real sample into: `README.md` (results table and samples), the phase's concept doc, `docs/design.md` and the status table above. **Never invent or estimate a number.** If a run surprises you, report it as it is (see "Lessons so far").
5. **Docs** (see "Writing docs"): the concept doc(s) and PyTorch doc(s) the phase needs, as listed in the phase spec below. Update the folder's `README.md` index (✅ + link) and the previous doc's **Next:** link.
6. **Exercises** in `exercises/phaseN_<name>/` (see "Writing exercises"), plus a row in `exercises/README.md`.
7. **Study plan:** add numbered 40-minute sessions to `STUDY_PLAN.md` (read → do), then the exercise sessions, then a **Checkpoint** line. Continue the numbering.
8. **Verify everything:**
   ```bash
   uv run --group dev ruff check . && uv run --group dev ruff format --check .
   uv run --group dev pytest
   EXERCISES_USE_SOLUTION=1 uv run --group dev pytest exercises
   uv run --group dev pytest exercises/phaseN_<name>   # stubs: every test must FAIL
   uv run python scripts/check_links.py
   ```
9. **Commit, push the branch**, check CI is green, then report to the owner: what was built, the results, anything that didn't go as expected, and what's next.

## Writing docs

The reader is a beginner. Never assume knowledge that an earlier doc didn't teach.

Every doc follows this layout:

1. Title `# NN · Title`, then a quote block with **Goal of this page**, **Time** (≤ 40 minutes, or say "two sessions") and **Before this** (links).
2. `## The idea in plain English`
3. `## An analogy`
4. Sections with small, runnable code examples (tiny sizes so they run in seconds), each followed by its output in a ```text block.
5. `## Common beginner mistakes` (a table: mistake / what happens / fix) or `## Common beginner misunderstandings`.
6. `## Exercise`, with answers in `<details><summary>Answers</summary> ... </details>`.
7. `## Where this is used in our project` (links into `src/`, `tests/`, `exercises/`).
8. `**Next:** [link]`, or `**Next:** NN · Title *(coming with Phase N)*` if it doesn't exist yet. Never link to a file that doesn't exist.

Rules:

- **Every output shown must come from actually running the code.** Write the example, run `scripts/show_doc_outputs.py`, paste the output. Don't type outputs from memory. This has caught many mistakes already.
- **Check exercise answers by running them too.**
- `tests/test_docs.py` runs every ```python block (blocks in one doc share variables, in order). Start a block with `# no-run` if it needs a trained checkpoint, shows an error on purpose, or is slow; show its real output from a manual run.
- Use seeds (`torch.manual_seed`) wherever an output depends on randomness.
- Plain, friendly English; short sentences; explain every new term the first time; ASCII diagrams for architectures.
- Code in docs must pass `ruff format` (keep lines ≤ 100 characters).
- Docs are written **just before the code that needs them** and match what the code really does.

## Writing exercises

```text
exercises/phaseN_<name>/
├── README.md            steps table per exercise, "Read first" links, the pytest command, a bonus
├── __init__.py
├── exN_<topic>.py       stubs the owner edits
├── test_exN_<topic>.py  tests (the owner doesn't edit these)
└── solution/            __init__.py, README.md ("try it yourself first"), exN_<topic>.py
```

- The owner should write the **parts interviewers ask about**: the core equation, the loop, the module, the loss, and a measurement that proves the concept (e.g. gradients by position).
- Stubs: a module docstring with "Read first" and "Check your work"; each function's docstring explains the step, the shapes and a hint; the body is `raise NotImplementedError("Step K: <what to do>")`.
- Tests: named `test_stepK_<what>` so the owner can run `-k stepK`; load the module via `exercises._loader.load(...)`; give helpful assertion messages (expected shape, a hint); where possible compare against the PyTorch built-in or the project's implementation.
- Verify both ways: solutions pass (`EXERCISES_USE_SOLUTION=1`), stubs fail.

## Environment notes

- Python ≥ 3.11, managed by `uv`. CPU is enough for phases 1–5 (each run takes minutes); Phase 6 trains on a free Kaggle GPU.
- CI (`.github/workflows/ci.yml`) installs the CPU-only torch from `download.pytorch.org` to stay fast. Locally, `uv sync` installs torch from PyPI.
- TinyShakespeare is downloaded to `data/` on first use.

## Lessons so far (keep these in mind)

- Guessed doc outputs were wrong several times. Always run the code.
- Gradient clipping made **no difference** with AdamW at lr 3e-3 (1.660 vs 1.662), and at 10× lr it didn't rescue training. The docs say so honestly; keep reporting surprises like that rather than the expected story.
- On CPU, the hand-written RNN was only about 1.3× slower than `nn.RNN` (90 s vs 67 s).
- In the trained RNN, a character 25 positions back gets about 2,400× less gradient than the newest one. Phase 3 should **measure the same thing for the LSTM** and compare.
- Train loss vs val loss gap for the RNN: 1.45 vs 1.66.

## Specs for the remaining phases

### Phase 3: LSTM (`phase-3-lstm`)
- `models/lstm.py`: `LSTMCell` written by hand (input, forget and output gates, candidate, cell state `c` and hidden state `h`), `ManualLSTM`, and `LSTMLanguageModel` with `impl="manual" | "torch"` (`nn.LSTM`, gate order i, f, g, o, weights in `weight_ih_l0` / `weight_hh_l0` layout). Test: manual == `nn.LSTM`.
- Same training setup as the RNN (`--block-size 64 --lr 3e-3 --steps 5000 --grad-clip 1.0`), similar parameter budget, then compare. Optionally a `--set num_layers=2` run.
- **Measure gradient size by distance** for the trained LSTM vs the trained RNN (the key result of the phase).
- Docs: **Concepts 05 · LSTM and GRU: memory with gates** (why addition in the cell state helps gradients, each gate's job, a GRU as the simpler alternative). Update PyTorch 10 if needed.
- Exercises: the LSTM cell from raw tensors (matches `nn.LSTMCell`), the unrolled LSTM, and the gradient comparison with the RNN.

### Phase 4: LSTM + attention (`phase-4-attention`)
- The LSTM's outputs at every position attend over all **earlier** positions' outputs (causal: never the future), dot-product attention, combined with the hidden state before the head.
- Docs: **Concepts 06 · Attention: looking back at everything**; **PyTorch 11 · Attention and masking** (`masked_fill`, causal masks, softmax over masked scores, `torch.tril`).
- Exercises: attention weights by hand, a causal mask, an attention layer.

### Phase 5: GPT (`phase-5-gpt`)
- `models/gpt.py`: token + position embeddings, causal self-attention (one head by hand, then multi-head), feed-forward, residual connections, LayerNorm, dropout, Transformer blocks, weight-tied head (optional). Compare with `nn.MultiheadAttention` / `F.scaled_dot_product_attention` where useful.
- Docs: **Concepts 07** (self-attention and multi-head attention), **08** (the Transformer block: residuals, LayerNorm, feed-forward), **09** (positional information).
- Exercises: scaled dot-product attention, a causal self-attention head, multi-head attention, a Transformer block.

### Phase 6: BPE and a bigger GPT (`phase-6-bpe`)
- A BPE tokenizer written from scratch, with the same `encode` / `decode` / `to_json` interface as `CharTokenizer`; train it; GPT on TinyStories on a Kaggle GPU (provide a ready-to-run notebook or script plus instructions); checkpoints usable by `sample.py`.
- Docs: **Concepts 10** (tokenization and BPE), **11** (training a small GPT at scale); **PyTorch 12** (GPUs, mixed precision, `torch.compile`), **13** (checkpoints), **14** (debugging shapes, NaNs, exploding gradients).
- Exercises: BPE merges by hand, encoding and decoding.

### Part 2, phases 7–9: serving the GPT
- FastAPI app: load the model once at startup (lifespan), `/generate` plus streaming over SSE, run PyTorch in a worker thread so the event loop never blocks, timeouts, Pydantic request and response models, tests (`httpx` / `TestClient`), Docker.
- A **KV cache** in the GPT, benchmarked before and after (tokens/second, time to first token).
- **Simple request batching**: an asyncio queue, plus a worker that groups requests arriving within a few milliseconds. Keep it simple: continuous batching belongs to `nano-vllm`.
- Docs: **Async Python 01–10** and **FastAPI 01–12** (titles in their `README.md` indexes), **Concepts 12** (KV cache), **13** (batching).
- Exercises: an async producer/consumer, a streaming endpoint, a KV cache.
