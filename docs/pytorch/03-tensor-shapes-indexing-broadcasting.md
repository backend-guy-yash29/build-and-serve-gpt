# 03 · Shapes, indexing and broadcasting

> **Goal of this page:** slice tensors, reshape them, combine them and understand broadcasting. Most bugs in deep-learning code are **shape bugs**, and this page is how you avoid them.
>
> **Time:** about 40 minutes (this is the most important PyTorch page; take two sessions if needed). **Before this:** [02 · Tensors basics](02-tensors-basics.md)

## The idea in plain English

Models pass tensors from layer to layer, and each layer expects a particular shape. A lot of the code you'll read is **rearranging** tensors so they fit: picking out parts, flattening, adding a dimension, gluing tensors together. This page covers the handful of operations that do almost all of it.

The habit to build: **write the shape next to every line**, like this:

```text
logits = model(idx)          # (B, T, V)
last = logits[:, -1, :]      # (B, V)
```

Every file in this project does this.

## Indexing and slicing: picking out parts

Works like Python list slicing, with one `[...]` position per dimension.

```python
import torch

data = torch.arange(10)  # tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
print(data[0])  # first element
print(data[-1])  # last element
print(data[2:5])  # elements 2, 3, 4 (the end is NOT included)
print(data[:3])  # first three
print(data[7:])  # from 7 to the end
```

```text
tensor(0)
tensor(9)
tensor([2, 3, 4])
tensor([0, 1, 2])
tensor([7, 8, 9])
```

With more dimensions, separate the positions with commas. `:` alone means "everything along this dimension".

```python
m = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(m[0])  # row 0           -> [1, 2, 3]
print(m[:, 0])  # column 0        -> [1, 4, 7]
print(m[1, 2])  # row 1, column 2 -> 6
print(m[:2, 1:])  # rows 0-1, columns 1-2
```

```text
tensor([1, 2, 3])
tensor([1, 4, 7])
tensor(6)
tensor([[2, 3],
        [5, 6]])
```

### The slice you'll see most in this project

Language models output a score for every position: shape `(B, T, V)`. To generate the next token we only want the scores at the **last position**:

```python
B, T, V = 2, 5, 65  # 2 examples, 5 tokens each, 65 possible next characters
logits = torch.randn(B, T, V)
last = logits[:, -1, :]  # every example, last time step, every vocabulary entry
print(logits.shape, "->", last.shape)
```

```text
torch.Size([2, 5, 65]) -> torch.Size([2, 65])
```

Notice the `T` dimension **disappeared**: indexing with a single number removes that dimension. Slicing with a range like `-1:` keeps it:

```python
print(logits[:, -1:, :].shape)  # (2, 1, 65): the dimension stays, with length 1
```

```text
torch.Size([2, 1, 65])
```

### Indexing with a tensor of indexes

You can pass a tensor (or list) of positions to pick several rows at once. This is exactly how an **embedding lookup** works (doc 05):

```python
table = torch.tensor([[0.0, 0.1], [1.0, 1.1], [2.0, 2.1], [3.0, 3.1]])  # 4 rows
ids = torch.tensor([3, 0, 3])
print(table[ids])  # rows 3, 0, 3
```

```text
tensor([[3.0000, 3.1000],
        [0.0000, 0.1000],
        [3.0000, 3.1000]])
```

## Reshaping: same numbers, different shape

`view` and `reshape` rearrange the same numbers into a different shape. The total count must stay the same.

```python
x = torch.arange(12)
print(x.view(3, 4))  # 3 rows of 4
print(x.view(2, 6).shape)
print(x.view(2, -1).shape)  # -1 means "work this one out for me" -> 6
```

```text
tensor([[ 0,  1,  2,  3],
        [ 4,  5,  6,  7],
        [ 8,  9, 10, 11]])
torch.Size([2, 6])
torch.Size([2, 6])
```

### Why we flatten `(B, T, V)` into `(B*T, V)`

The loss function `F.cross_entropy` wants a plain list of predictions, shape `(N, V)`, and a plain list of answers, shape `(N,)`. Our model gives `(B, T, V)`. But every position in every example is just one more prediction, so we flatten batch and time together. This exact code is in [`bigram.py`](../../src/bsgpt/models/bigram.py):

```python
B, T, V = 4, 8, 65
logits = torch.randn(B, T, V)
targets = torch.randint(0, V, (B, T))

flat_logits = logits.view(B * T, V)  # (32, 65): 32 predictions
flat_targets = targets.view(B * T)  # (32,):    32 answers
print(flat_logits.shape, flat_targets.shape)
```

```text
torch.Size([32, 65]) torch.Size([32])
```

> **`view` vs `reshape`:** `view` only works when the numbers are laid out in memory in a compatible order and raises an error otherwise. `reshape` always works, copying if it must. Use `view` when you know it's safe (like above), and `reshape` when you're unsure. You'll meet the memory-layout issue properly with `.transpose()` in the attention phase.

### Adding and removing a dimension of size 1

```python
v = torch.tensor([1, 2, 3])  # (3,)
print(v.unsqueeze(0).shape)  # (1, 3): add a dimension at the front -> "a batch of one"
print(v.unsqueeze(1).shape)  # (3, 1): add one at the end
print(v.unsqueeze(0).squeeze(0).shape)  # back to (3,)
```

```text
torch.Size([1, 3])
torch.Size([3, 1])
torch.Size([3])
```

A model always expects a batch dimension. To run it on one single example, you `unsqueeze(0)` to make a batch of one.

## Combining tensors: `stack` vs `cat`

These two are easy to mix up:

- **`torch.stack`** puts tensors on top of each other along a **new** dimension. All inputs must have the same shape.
- **`torch.cat`** glues tensors end to end along an **existing** dimension.

```python
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

print(torch.stack([a, b]))  # new dimension: shape (2, 3)
print(torch.cat([a, b]))  # same dimension, longer: shape (6,)
```

```text
tensor([[1, 2, 3],
        [4, 5, 6]])
tensor([1, 2, 3, 4, 5, 6])
```

Both are used in our project:

```python
# get_batch (data.py) STACKS several chunks into one batch:
data = torch.arange(100)
chunks = [data[s : s + 4] for s in [10, 50, 90]]  # three chunks of shape (4,)
x = torch.stack(chunks)
print(x.shape)  # (3, 4): batch of 3, each 4 tokens long

# generate (sampling.py) CONCATENATES one new token onto each sequence:
idx = torch.tensor([[1, 2], [3, 4]])  # (B=2, T=2)
next_id = torch.tensor([[9], [8]])  # (B=2, 1)
idx = torch.cat([idx, next_id], dim=1)  # glue along the time dimension
print(idx)  # (2, 3)
```

```text
torch.Size([3, 4])
tensor([[1, 2, 9],
        [3, 4, 8]])
```

## The `dim` argument: "along which direction?"

Operations like `sum`, `mean`, `max` and `softmax` take `dim=`, which says **which dimension to collapse or work along**.

```python
m = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # (2, 3)

print(m.sum())  # everything:              21
print(m.sum(dim=0))  # down the rows (per column): [5, 7, 9]   shape (3,)
print(m.sum(dim=1))  # across the columns (per row): [6, 15]   shape (2,)
print(m.sum(dim=1, keepdim=True))  # keep the collapsed dim with size 1: shape (2, 1)
```

```text
tensor(21.)
tensor([5., 7., 9.])
tensor([ 6., 15.])
tensor([[ 6.],
        [15.]])
```

A way to remember it: **`dim=k` is the dimension that disappears.** `(2, 3).sum(dim=0)` gives `(3,)`, and `(2, 3).sum(dim=1)` gives `(2,)`.

`dim=-1` means "the last dimension". For us that's almost always the vocabulary, so `softmax(logits, dim=-1)` turns each position's 65 scores into 65 probabilities that sum to 1.

## Broadcasting: when shapes don't match, but it still works

Earlier you saw `a * 2` multiply every cell by 2. PyTorch "stretched" the single number to the tensor's shape. That's **broadcasting**, and it works between tensors too.

**The rule:** compare shapes from the **right**. Two sizes are compatible if they're **equal**, or **one of them is 1** (or missing). A size-1 dimension gets stretched (repeated) to match.

```text
   (2, 3)          (2, 3)          (2, 3)
 + (3,)          + (2, 1)        + (2,)
 = (2, 3) ✅     = (2, 3) ✅     ✗ error: 3 vs 2
```

```python
m = torch.tensor([[1, 2, 3], [4, 5, 6]])  # (2, 3)
row = torch.tensor([10, 20, 30])  # (3,)   -> stretched down the rows
col = torch.tensor([[100], [200]])  # (2, 1) -> stretched across the columns

print(m + row)
print(m + col)
```

```text
tensor([[11, 22, 33],
        [14, 25, 36]])
tensor([[101, 102, 103],
        [204, 205, 206]])
```

### A real use: turning counts into probabilities per row

In the bigram doc we divide each row of a count table by that row's total. `keepdim=True` makes that work:

```python
counts = torch.tensor([[1.0, 3.0], [2.0, 6.0]])  # (2, 2), row totals 4 and 8
row_totals = counts.sum(dim=1, keepdim=True)  # (2, 1)
probs = counts / row_totals  # (2, 2) / (2, 1) -> broadcast across columns
print(probs)
```

```text
tensor([[0.2500, 0.7500],
        [0.2500, 0.7500]])
```

```python
# no-run
# The classic bug: forgetting keepdim=True
row_totals = counts.sum(dim=1)  # (2,) instead of (2, 1)
probs = counts / row_totals  # (2, 2) / (2,): NO error, but it divides COLUMNS by the totals!
# tensor([[0.2500, 0.3750],
#         [0.5000, 0.7500]])   <- rows no longer sum to 1
# Silent wrong answers are worse than errors. Always check shapes.
```

## Common beginner mistakes

| Mistake | Symptom | Fix |
|---|---|---|
| Not tracking shapes | Confusing errors deep inside a layer | Write `# (B, T, C)` comments; `print(x.shape)` when stuck |
| Forgetting the batch dimension | Model complains about shapes when given one example | `x.unsqueeze(0)` |
| `stack` vs `cat` mixed up | Wrong shape, or "sizes must match" | `stack` = new dimension, `cat` = existing dimension |
| Missing `keepdim=True` | **Silently wrong** numbers due to broadcasting | Use `keepdim=True` when you'll divide or subtract the result |
| Wrong `dim` in softmax | Probabilities that don't sum to 1 per position | `dim=-1` over the vocabulary |

## Exercise

1. Create `x = torch.arange(24).view(2, 3, 4)`. Predict the shape of each, then check: `x[0]`, `x[:, 0]`, `x[:, :, -1]`, `x[:, -1:, :]`, `x.sum(dim=1)`.
2. You have logits of shape `(B=3, T=10, V=65)`. Write one line that gives the scores for the **last** position of each example, shape `(3, 65)`.
3. You have 5 token ids, `torch.tensor([4, 1, 7, 7, 2])`. Turn it into a batch of one example, shape `(1, 5)`, in two different ways.
4. Will `torch.ones(4, 1) + torch.ones(3)` work? If yes, what shape comes out?

<details>
<summary>Answers</summary>

1. `(3, 4)`, `(2, 4)`, `(2, 3)`, `(2, 1, 4)`, `(2, 4)`.
2. `logits[:, -1, :]` (or `logits[:, -1]`).
3. `ids.unsqueeze(0)`, or `ids.view(1, -1)` (also `ids[None]`).
4. Yes. Comparing from the right: 1 vs 3 (stretch the 1), then 4 vs nothing (fine). Result: `(4, 3)`.

</details>

## Where this is used in our project

- [`data.py`](../../src/bsgpt/data.py) `get_batch`: slicing `data[s : s + block_size]` and `torch.stack`.
- [`bigram.py`](../../src/bsgpt/models/bigram.py): `logits.view(B * T, V)` before the loss.
- [`sampling.py`](../../src/bsgpt/sampling.py): `logits[:, -1, :]`, `softmax(dim=-1)`, `torch.cat(..., dim=1)`, and `idx[:, -block_size:]` to keep only the most recent tokens.

**Next:** [04 · Autograd: how gradients work](04-autograd-how-gradients-work.md)
