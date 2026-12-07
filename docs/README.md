# Docs

Beginner-friendly notes, written alongside the code. Each doc is written **just before the code that needs it**, so you read a concept and then see it used for real in the project.

| Folder | What it teaches | Used in |
|---|---|---|
| [`dl-concepts/`](dl-concepts/README.md) | How language models work, from bigram to GPT | Part 1: the models |
| [`pytorch/`](pytorch/README.md) | PyTorch from zero: tensors, autograd, modules, training | Part 1: the models |
| [`async-python/`](async-python/README.md) | `async`/`await`, the event loop, queues, streaming | Part 2: serving |
| [`fastapi/`](fastapi/README.md) | Building and testing an API that serves a model | Part 2: serving |
| [`design.md`](design.md) | How this project's code is organised, and why | Everything |

## How every doc is laid out

1. **Goal, time, and what to read first**
2. **The idea in plain English**
3. **An analogy**
4. **Small runnable code examples**, with their real output
5. **Common beginner mistakes**
6. **An exercise**, with hidden answers
7. **Where this is used in our project**: links into `src/`

Every `python` example in these docs is run by the test suite (`tests/test_docs.py`), so the code and outputs you see actually work.

For the order to read things in, follow [`STUDY_PLAN.md`](../STUDY_PLAN.md).
