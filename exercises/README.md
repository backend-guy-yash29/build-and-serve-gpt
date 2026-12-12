# Exercises: build it yourself

Reading code is not the same as being able to write it. Each phase has a folder where **you** write the key parts, and tests tell you when you've got them right.

## How it works

Each phase folder has:

| File | What it is |
|---|---|
| `README.md` | What to build, in order, with hints |
| `exN_*.py` | **The files you edit.** Function names, shapes and step-by-step hints are given; the bodies say `raise NotImplementedError` |
| `test_exN_*.py` | Tests that check your code. Don't edit these |
| `solution/` | Reference answers. **Only look after a real attempt** |

## The loop

```bash
uv run pytest exercises/phase1_bigram/test_ex1_tokenizer_and_batches.py -v
```

1. Run the tests: everything fails with `NotImplementedError: Step 1: ...`. That's the starting point.
2. Open the exercise file, read the docstring of the first function, and write it.
3. Run the tests again. The `test_step1_...` tests turn green when Step 1 is right.
4. Move on to the next step.

Useful flags: `-v` lists every test with pass/fail, `-x` stops at the first failure, and `-k step2` runs only the tests whose names contain `step2`.

**Stuck?** In this order: re-read the doc linked at the top of the file, `print()` the shapes of your tensors, read the test that fails (it shows exactly what's expected), and only then peek at `solution/`.

## Phases

| Phase | Folder | You build |
|---|---|---|
| 1 | [`phase1_bigram/`](phase1_bigram/README.md) | Tokenizer, `get_batch`, the bigram model (counting and neural), the training loop, generation |
| 2 | [`phase2_rnn/`](phase2_rnn/README.md) | An RNN from raw tensors, an RNN language model, gradient measurement, gradient clipping |

## For maintainers

CI checks that every reference solution passes its tests:

```bash
EXERCISES_USE_SOLUTION=1 uv run pytest exercises
```
