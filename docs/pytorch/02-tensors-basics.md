# 02 · Tensors basics

> **Goal of this page:** create tensors, read their shape, type and device, and do basic arithmetic with them.
>
> **Time:** about 35 minutes. **Before this:** [01 · What is PyTorch?](01-what-is-pytorch.md)

## The idea in plain English

A **tensor** is a grid of numbers. That's all. The only question is how many directions the grid goes in:

```text
scalar (0-D)     vector (1-D)       matrix (2-D)          3-D tensor
                                                         (a stack of matrices)
   7            [1, 2, 3]          [[1, 2, 3],           [[[1, 2],  [[5, 6],
                                    [4, 5, 6]]             [3, 4]],  [7, 8]]]

shape: ()       shape: (3,)        shape: (2, 3)         shape: (2, 2, 2)
```

- The number of directions is called the number of **dimensions** (or "axes", or `ndim`).
- The **shape** says how long the grid is in each direction. `(2, 3)` means 2 rows and 3 columns.

In this project you'll mostly see shapes like `(B, T)` and `(B, T, C)`:

- `B` = **batch**: how many examples we process at once
- `T` = **time**: how many tokens are in each example
- `C` = **channels**: how many numbers describe each token (for example, the vocabulary size)

## An analogy

A tensor is like a **spreadsheet**:

- 1-D: one row of cells.
- 2-D: a sheet with rows and columns.
- 3-D: a workbook with several sheets, all the same size.

The difference from a spreadsheet: every cell must hold the **same type** of number, and PyTorch can do arithmetic on *all* the cells at once, very fast, even on a GPU.

## Creating tensors

```python
import torch

# From a Python list
a = torch.tensor([1, 2, 3])
m = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(a)
print(m)
```

```text
tensor([1, 2, 3])
tensor([[1., 2., 3.],
        [4., 5., 6.]])
```

Common ways to create tensors of a given shape:

```python
print(torch.zeros(2, 3))  # all zeros, shape (2, 3)
print(torch.ones(2))  # all ones, shape (2,)
print(torch.arange(5))  # 0, 1, 2, 3, 4 (like Python's range)
print(torch.full((2, 2), 7))  # filled with 7
```

```text
tensor([[0., 0., 0.],
        [0., 0., 0.]])
tensor([1., 1.])
tensor([0, 1, 2, 3, 4])
tensor([[7, 7],
        [7, 7]])
```

Random tensors. You'll use these all the time: weights start random, and training batches are picked at random.

```python
torch.manual_seed(42)  # same seed -> same "random" numbers every run

r = torch.rand(2, 3)  # uniform between 0 and 1
n = torch.randn(2, 3)  # "normal" distribution: mostly between -2 and 2, centred on 0
i = torch.randint(0, 10, (4,))  # 4 random whole numbers from 0 to 9

print(r.shape, n.shape, i.shape)
```

```text
torch.Size([2, 3]) torch.Size([2, 3]) torch.Size([4])
```

## The three things every tensor carries: shape, dtype, device

```python
x = torch.zeros(4, 8)
print("shape: ", x.shape)  # torch.Size([4, 8])
print("ndim:  ", x.ndim)  # 2 dimensions
print("numel: ", x.numel())  # 32 numbers in total (4 * 8)
print("dtype: ", x.dtype)  # torch.float32
print("device:", x.device)  # cpu
```

```text
shape:  torch.Size([4, 8])
ndim:   2
numel:  32
dtype:  torch.float32
device: cpu
```

### dtype: what kind of number is in each cell

| dtype | What it holds | Used for |
|---|---|---|
| `torch.float32` (the default for decimals) | decimal numbers | weights, activations, losses |
| `torch.long` (= `torch.int64`) | whole numbers | **token ids**, class labels, indexes |
| `torch.bool` | `True` / `False` | masks (you'll meet these in attention) |
| `torch.float16`, `torch.bfloat16` | smaller decimals | faster training on GPUs (doc 12) |

PyTorch guesses the dtype from your data: `torch.tensor([1, 2])` gives `long`, while `torch.tensor([1.0, 2.0])` gives `float32`. You can also set it yourself:

```python
ids = torch.tensor([3, 1, 4], dtype=torch.long)
weights = torch.tensor([3, 1, 4], dtype=torch.float32)
print(ids.dtype, weights.dtype)

# Convert between types
print(ids.float())  # long -> float32
print(weights.long())  # float32 -> long (drops the decimal part)
```

```text
torch.int64 torch.float32
tensor([3., 1., 4.])
tensor([3, 1, 4])
```

> **Rule for this project:** token ids are always `torch.long`. Layers like `nn.Embedding` refuse anything else.

### device: where the numbers live

A tensor lives either in normal memory (`cpu`) or on a GPU (`cuda` for NVIDIA, `mps` for Apple Silicon). **Tensors must be on the same device to be combined.**

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.ones(3).to(device)  # move (copy) to the device
y = torch.ones(3, device=device)  # or create it there directly
print((x + y).device.type)
```

Our project has a helper for picking the device: `get_device()` in [`src/bsgpt/utils.py`](../../src/bsgpt/utils.py).

## Getting numbers back out

```python
t = torch.tensor([[1, 2], [3, 4]])
print(t.tolist())  # back to a Python list: [[1, 2], [3, 4]]

loss = torch.tensor(2.4897)
print(loss.item())  # a one-number tensor -> plain Python float
```

```text
[[1, 2], [3, 4]]
2.4897000789642334
```

(The `2.4897` comes back as `2.4897000789...` because `float32` can't store every decimal exactly. This is normal and harmless.)

You'll use `.item()` for printing losses and `.tolist()` for turning generated token ids back into text.

## Arithmetic: everything happens element by element

Operators like `+`, `-`, `*`, `/` and `**` work **cell by cell**, on all cells at once. There's no Python loop.

```python
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([10.0, 20.0, 30.0])

print(a + b)  # [11, 22, 33]
print(a * b)  # [10, 40, 90]   <- cell by cell, NOT matrix multiplication
print(a * 2)  # [2, 4, 6]      <- a single number applies to every cell
print(a**2)  # [1, 4, 9]
print(torch.exp(a))  # e^1, e^2, e^3
print(a.sum(), a.mean(), a.max())
```

```text
tensor([11., 22., 33.])
tensor([10., 40., 90.])
tensor([2., 4., 6.])
tensor([1., 4., 9.])
tensor([ 2.7183,  7.3891, 20.0855])
tensor(6.) tensor(2.) tensor(3.)
```

### Matrix multiplication: `@`

Matrix multiplication is a different operation from `*`, and it's **the most important operation in deep learning**. Almost all of a neural network's work is matrix multiplications.

For `A @ B`: each output cell is "row of A" combined with "column of B" (multiply pairs, then add them up). The inner sizes must match: `(2, 3) @ (3, 4)` gives `(2, 4)`.

```text
     A (2, 3)        B (3, 2)         A @ B (2, 2)
  [[1, 2, 3],     [[1, 0],        [[1*1 + 2*0 + 3*1,  1*0 + 2*1 + 3*1],     [[4, 5],
   [4, 5, 6]]  @   [0, 1],    =    [4*1 + 5*0 + 6*1,  4*0 + 5*1 + 6*1]]  =   [10, 11]]
                   [1, 1]]
```

```python
A = torch.tensor([[1, 2, 3], [4, 5, 6]])
B = torch.tensor([[1, 0], [0, 1], [1, 1]])
print(A @ B)
print((A @ B).shape)
```

```text
tensor([[ 4,  5],
        [10, 11]])
torch.Size([2, 2])
```

```python
# no-run
torch.zeros(2, 3) @ torch.zeros(2, 3)
# RuntimeError: mat1 and mat2 shapes cannot be multiplied (2x3 and 2x3)
# The inner sizes (3 and 2) don't match.
```

## Tensors and NumPy

If you know NumPy, tensors will feel familiar, and you can convert between them:

```python
import numpy as np

arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)  # NumPy -> tensor (shares the same memory!)
back = t.numpy()  # tensor -> NumPy
print(t, back)
```

```text
tensor([1., 2., 3.], dtype=torch.float64) [1. 2. 3.]
```

Note the `float64`: NumPy's default decimal type is bigger than PyTorch's `float32`. Models expect `float32`, so you'd call `.float()` before using it.

## Common beginner mistakes

| Mistake | What happens | Fix |
|---|---|---|
| Token ids stored as floats | `nn.Embedding` raises an error about `Long` | `torch.tensor(ids, dtype=torch.long)` |
| Using `*` when you meant matrix multiplication | Wrong numbers, or a shape error | Use `@` for matrix multiplication |
| Model on GPU, data on CPU | `Expected all tensors to be on the same device` | `.to(device)` on both |
| Printing a tensor when you wanted the number | You see `tensor(2.48)` | Use `.item()` |
| Forgetting the seed | Different results every run | `torch.manual_seed(...)` |

## Exercise

1. Create a tensor holding the numbers 0 to 11, then print its `shape`, `dtype` and `numel()`.
2. Create two random `(3, 4)` tensors. Add them, and multiply them cell by cell. What shapes come out?
3. Can you matrix-multiply two `(3, 4)` tensors with `@`? Why not? What shape would the second one need to be?
4. Encode the word `"hello"` as token ids using `{"e": 0, "h": 1, "l": 2, "o": 3}` and store them as a `long` tensor.

<details>
<summary>Answers</summary>

1. `torch.arange(12)`: shape `(12,)`, dtype `torch.int64`, numel 12.
2. Both give `(3, 4)`.
3. No. The inner sizes are 4 and 3, which don't match. The second one would need shape `(4, something)`, for example `(4, 2)`, giving a `(3, 2)` result.
4. `torch.tensor([1, 0, 2, 2, 3], dtype=torch.long)`. This is exactly what our tokenizer does.

</details>

## Where this is used in our project

- [`src/bsgpt/train.py`](../../src/bsgpt/train.py): `torch.tensor(tokenizer.encode(text), dtype=torch.long)` turns the whole of Shakespeare into one long 1-D tensor of 1,115,394 token ids.
- [`src/bsgpt/utils.py`](../../src/bsgpt/utils.py): `get_device()` picks `cuda`, `mps` or `cpu`.
- `loss.item()` is used everywhere we print a loss.

**Next:** [03 · Shapes, indexing and broadcasting](03-tensor-shapes-indexing-broadcasting.md)
