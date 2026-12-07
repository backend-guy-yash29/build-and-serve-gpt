# 01 · What is PyTorch?

> **Goal of this page:** know what PyTorch is, why every model in this project uses it, and what a PyTorch program looks like from start to finish.
>
> **Time:** about 25 minutes. **Before this:** basic Python (lists, functions, classes).

## The idea in plain English

A neural network is a big pile of numbers (called **weights**) and some arithmetic that combines them with your input. Training means nudging those numbers again and again until the output becomes good.

To do that, you need three things:

1. **A fast way to do arithmetic on big grids of numbers.** A language model does millions of multiplications for every prediction.
2. **A way to work out which direction to nudge each weight.** Doing this by hand for millions of weights is impossible.
3. **Ready-made building blocks:** layers, loss functions and optimizers, so you don't write everything from zero.

**PyTorch gives you all three:**

| Need | What PyTorch calls it | Doc |
|---|---|---|
| Fast arithmetic on grids of numbers, on CPU or GPU | **Tensors** | [02](02-tensors-basics.md), [03](03-tensor-shapes-indexing-broadcasting.md) |
| Working out the nudges automatically | **Autograd** (automatic gradients) | [04](04-autograd-how-gradients-work.md) |
| Building blocks | **`torch.nn`** (layers), **`torch.optim`** (optimizers) | [05](05-nn-module-building-models.md), [06](06-loss-functions-and-optimizers.md) |

## An analogy

Think of a recording studio's **mixing desk** with thousands of knobs. The song coming out is the model's prediction. You want it to sound like a reference track (the correct answer).

- The **knobs** are the weights.
- **How different** your song sounds from the reference is the **loss**: one number, and lower is better.
- **Autograd** is an assistant who listens and tells you, for *every* knob at once, "turn this one slightly left, that one slightly right, and it will sound closer."
- The **optimizer** is the hand that actually turns the knobs a tiny bit.
- **Training** is repeating this thousands of times.

## Installing and checking

This project uses [`uv`](https://docs.astral.sh/uv/) to manage Python and packages. From the repo folder:

```bash
uv sync          # creates .venv and installs torch, numpy, etc.
uv run python -c "import torch; print(torch.__version__)"
```

Check what hardware PyTorch can see:

```python
import torch

print("PyTorch version:", torch.__version__)
print("NVIDIA GPU (CUDA) available:", torch.cuda.is_available())
print("Apple Silicon GPU (MPS) available:", torch.backends.mps.is_available())
```

If both say `False`, that's fine. Everything in Part 1 of this project trains on a normal laptop CPU. We'll use a free Kaggle GPU only for the bigger GPT later.

## What a PyTorch program looks like

Every training program in this project, from the bigram model to GPT, has the same five parts. Here they all are in a tiny example that **learns the rule `y = 2x + 1` from examples**. Don't worry about understanding each line yet. Docs 02–07 explain every piece. Just notice the shape of it.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)  # make the random numbers repeatable

# 1. DATA: inputs x and the correct answers y
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y = 2 * x + 1  # [[3.], [5.], [7.], [9.]]

# 2. MODEL: one "Linear" layer computes  weight * x + bias.
#    It starts with random weight and bias.
model = nn.Linear(1, 1)

# 3. LOSS: how wrong are we? (mean squared error)
loss_fn = nn.MSELoss()

# 4. OPTIMIZER: the thing that nudges weight and bias
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

# 5. TRAINING LOOP
for step in range(500):
    prediction = model(x)  # forward: make a guess
    loss = loss_fn(prediction, y)  # measure how wrong it is
    optimizer.zero_grad()  # clear old nudges
    loss.backward()  # autograd: compute the nudges
    optimizer.step()  # apply the nudges

print(f"learned weight = {model.weight.item():.3f}  (true value 2)")
print(f"learned bias   = {model.bias.item():.3f}  (true value 1)")
print(f"final loss     = {loss.item():.6f}")
```

Output:

```text
learned weight = 2.000  (true value 2)
learned bias   = 1.000  (true value 1)
final loss     = 0.000000
```

The model started with random numbers and **discovered** `2` and `1` from four examples. A language model does exactly the same thing, with a few million weights instead of two, and "predict the next character" instead of `2x + 1`.

## Common beginner mistakes

- **Thinking you need a GPU to start.** You don't. Small models train on a CPU in seconds or minutes.
- **Trying to understand every line before running anything.** Run the code first, see it work, then take it apart. That's how these docs are written.
- **Mixing up PyTorch and other libraries.** NumPy also has grids of numbers, but no GPU support and no autograd. TensorFlow/Keras and JAX are alternatives to PyTorch; most current research and LLM code uses PyTorch.

## Exercise

1. Run the example above with `uv run python` (paste it into a file, for example `scratch.py`).
2. Change the rule to `y = 3 * x - 2`. Does the model find `3` and `-2`?
3. Change `range(500)` to `range(20)`. What happens to the learned values and the loss? Why do you think that is?

<details>
<summary>Answer to 3</summary>

With only 20 steps you get roughly `weight = 1.95` and `bias = 1.15`: close, but not there yet, and the loss is still above zero (about `0.004`). Training is gradual: each step only makes a small nudge, so you need enough steps to arrive.

</details>

## Where this is used in our project

- [`src/bsgpt/train.py`](../../src/bsgpt/train.py) is the same five-part program, scaled up: data → model → loss → optimizer → loop.

**Next:** [02 · Tensors basics](02-tensors-basics.md)
