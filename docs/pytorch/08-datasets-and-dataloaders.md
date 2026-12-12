# 08 · Datasets and DataLoaders

> **Goal of this page:** know PyTorch's standard way of feeding data to a model (`Dataset` + `DataLoader`), how it compares with our simpler `get_batch`, and when to use which.
>
> **Time:** about 30 minutes. **Before this:** [07 · The training loop](07-the-training-loop.md).

## The idea in plain English

So far we've fed data with [`get_batch`](../../src/bsgpt/data.py): pick random starting points and slice. That's perfect for one long text. But most PyTorch code you'll read uses two standard classes instead:

- **`Dataset`**: answers two questions: "how many examples are there?" (`__len__`) and "give me example number `i`" (`__getitem__`).
- **`DataLoader`**: wraps a `Dataset` and handles the boring parts: grouping examples into batches, shuffling, and optionally loading in parallel.

## An analogy

A `Dataset` is a **library catalogue**: it knows how many books there are and can fetch book number `i`. A `DataLoader` is the **librarian** who brings you books in stacks of 32, in a shuffled order, and starts fetching the next stack while you read.

## A `Dataset` for language modelling

For next-character prediction, example `i` is the chunk starting at position `i`, plus the same chunk shifted by one:

```python
import torch
from torch.utils.data import DataLoader, Dataset


class CharChunks(Dataset):
    """Example i: x = data[i : i + block_size], y = data[i + 1 : i + block_size + 1]."""

    def __init__(self, data: torch.Tensor, block_size: int):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        # Every start position whose chunk (plus one extra token for y) fits in the data
        return len(self.data) - self.block_size

    def __getitem__(self, i):
        x = self.data[i : i + self.block_size]
        y = self.data[i + 1 : i + self.block_size + 1]
        return x, y


data = torch.arange(20)  # stand-in for an encoded text: 0, 1, 2, ..., 19
dataset = CharChunks(data, block_size=4)
print("number of examples:", len(dataset))
print("example 0:", dataset[0])
print("example 7:", dataset[7])
```

```text
number of examples: 16
example 0: (tensor([0, 1, 2, 3]), tensor([1, 2, 3, 4]))
example 7: (tensor([ 7,  8,  9, 10]), tensor([ 8,  9, 10, 11]))
```

## A `DataLoader` makes batches

```python
seeded = torch.Generator().manual_seed(0)  # makes the shuffle repeatable
loader = DataLoader(dataset, batch_size=4, shuffle=True, generator=seeded)

for batch_number, (x, y) in enumerate(loader):
    print(f"batch {batch_number}: x shape {tuple(x.shape)}, first row {x[0].tolist()}")
```

```text
batch 0: x shape (4, 4), first row [5, 6, 7, 8]
batch 1: x shape (4, 4), first row [11, 12, 13, 14]
batch 2: x shape (4, 4), first row [6, 7, 8, 9]
batch 3: x shape (4, 4), first row [14, 15, 16, 17]
```

The `DataLoader` called `dataset[i]` for each example and **stacked** them into `(batch_size, block_size)` tensors for you: the same `torch.stack` we do by hand in `get_batch`. One pass through the loader (4 batches here) is one **epoch**: every example seen exactly once, in a shuffled order.

Useful settings:

| Setting | What it does |
|---|---|
| `batch_size=32` | Examples per batch |
| `shuffle=True` | New random order every epoch (do it for training data; not needed for validation) |
| `drop_last=True` | Drop a final, smaller batch if the examples don't divide evenly |
| `num_workers=4` | Prepare batches in 4 background processes (useful when loading is slow, like images from disk) |

## `get_batch` vs `DataLoader`

| | Our `get_batch` | `Dataset` + `DataLoader` |
|---|---|---|
| How examples are picked | Random start positions, with replacement | Every example once per epoch, shuffled |
| Counts progress in | Steps | Epochs (and steps within them) |
| Code | 3 lines | A class + a loader |
| Best for | One long text, quick experiments | Many separate examples (images, sentences), big datasets, parallel loading |

For one long text with a million overlapping chunks, "one epoch" doesn't mean much: chunk 0 and chunk 1 share 63 of their 64 characters. Random sampling is simpler and works just as well, so the project keeps `get_batch`. You'll meet `DataLoader` in almost every other PyTorch codebase, so it's worth recognising.

## Common beginner mistakes

| Mistake | What happens | Fix |
|---|---|---|
| `__len__` too big by one | `IndexError`, or a short last chunk breaks `torch.stack` | Leave room for `block_size + 1` tokens |
| Forgetting `shuffle=True` for training | The model sees examples in the same order every epoch, which can hurt learning | Shuffle training data |
| Doing slow work (tokenizing) inside `__getitem__` | Training is slow, because it repeats every epoch | Tokenize once up front, like we do |
| `num_workers > 0` in a notebook on Windows/macOS | Hangs or errors | Start with `num_workers=0` |

## Exercise

1. Change `CharChunks` so it only creates **non-overlapping** chunks: example `i` starts at `i * block_size`. What does `__len__` become for 20 tokens and `block_size=4`?
2. With the original dataset and `batch_size=5`, how many batches are in one epoch? What's the shape of the last one? What changes with `drop_last=True`?

<details>
<summary>Answers</summary>

1. `__getitem__` uses `start = i * self.block_size`, and `__len__` returns `(len(self.data) - 1) // self.block_size`. With 20 tokens and `block_size=4` that's `19 // 4 = 4` chunks (the `- 1` leaves room for the shifted `y`).
2. 16 examples in batches of 5 gives 4 batches, the last with 1 example: shape `(1, 4)`. With `drop_last=True` you get 3 full batches.

</details>

## Where this is used in our project

- [`src/bsgpt/data.py`](../../src/bsgpt/data.py): `get_batch`, the random-sampling alternative described above. The `Dataset` approach is shown here so you'll recognise it elsewhere.

**Next:** [09 · Embeddings in depth](09-embeddings.md)
