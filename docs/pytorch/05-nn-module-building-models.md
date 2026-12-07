# 05 · `nn.Module`: building models

> **Goal of this page:** write a model as a class, use the two layers Phase 1 needs (`nn.Linear` and `nn.Embedding`), and understand parameters, `train()`/`eval()` and `state_dict`.
>
> **Time:** about 35 minutes. **Before this:** [04 · Autograd](04-autograd-how-gradients-work.md)

## The idea in plain English

In doc 04 we kept track of `w` and `b` ourselves. A real model has dozens of weight tensors, and keeping track by hand doesn't scale. **`nn.Module`** is PyTorch's base class for models and layers. You subclass it, and it:

- **finds all your weights automatically** (`model.parameters()`), so the optimizer can update them,
- moves them all to a device at once (`model.to("cuda")`),
- saves and loads them (`model.state_dict()`),
- lets you nest modules inside modules: a GPT is a module made of blocks, which are made of layers, which are modules too.

Every model has two parts:

1. **`__init__`**: create the layers (the weights live here).
2. **`forward`**: describe how input flows through the layers to make the output.

## An analogy

An `nn.Module` is like **LEGO**. Small bricks (`nn.Linear`, `nn.Embedding`) snap together into a bigger piece (a Transformer block), and those snap together into the full model. Each piece, big or small, has the same interface: you call it on an input and get an output. And you can always ask any piece: "list every brick inside you" (`parameters()`).

## Your first module

```python
import torch
import torch.nn as nn


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()  # always call this first
        self.layer1 = nn.Linear(4, 8)  # 4 numbers in, 8 numbers out
        self.layer2 = nn.Linear(8, 2)  # 8 numbers in, 2 numbers out

    def forward(self, x):  # x: (B, 4)
        x = self.layer1(x)  # (B, 8)
        x = torch.relu(x)  # (B, 8)  set negative numbers to 0
        x = self.layer2(x)  # (B, 2)
        return x


model = TinyModel()
x = torch.randn(3, 4)  # a batch of 3 examples, 4 numbers each
out = model(x)  # call the model, NOT model.forward(x)
print(out.shape)
```

```text
torch.Size([3, 2])
```

> **Always call `model(x)`, never `model.forward(x)`.** Calling the model runs `forward` *plus* some PyTorch bookkeeping (hooks) that `.forward()` skips.

(`torch.relu` is an **activation function**. Without something non-linear between layers, two `Linear` layers would collapse into one. You'll see these properly in the RNN phase.)

## Parameters: the model finds its own weights

```python
for name, p in model.named_parameters():
    print(f"{name:15s} {tuple(p.shape)}  requires_grad={p.requires_grad}")

total = sum(p.numel() for p in model.parameters())
print("total parameters:", total)
```

```text
layer1.weight   (8, 4)  requires_grad=True
layer1.bias     (8,)  requires_grad=True
layer2.weight   (2, 8)  requires_grad=True
layer2.bias     (2,)  requires_grad=True
total parameters: 58
```

Because the layers were assigned as attributes (`self.layer1 = ...`) in `__init__`, the module found them. `requires_grad` is already `True`: these are the knobs training will turn. `train.py` prints this same count: "Model 'bigram' with 4,225 parameters".

## `nn.Linear`: the workhorse layer

`nn.Linear(in_features, out_features)` computes `x @ W.T + b`. Every output number is a weighted sum of all input numbers, plus a bias. It's the matrix multiplication from doc 02, with learnable weights.

```python
lin = nn.Linear(3, 2)
print(lin.weight.shape, lin.bias.shape)  # W: (out, in), b: (out,)

x = torch.randn(5, 3)
manual = x @ lin.weight.T + lin.bias  # exactly what the layer does
print(torch.allclose(lin(x), manual))
```

```text
torch.Size([2, 3]) torch.Size([2])
True
```

It works on any number of leading dimensions and only changes the **last** one: `(B, T, 3)` in gives `(B, T, 2)` out. That's why it's used everywhere in Transformers.

## `nn.Embedding`: a lookup table

Token ids like `42` are labels, not amounts: character 42 isn't "twice" character 21. So we can't feed ids straight into arithmetic. Instead, every token id gets **its own row of learnable numbers**. That's an embedding.

`nn.Embedding(num_embeddings, embedding_dim)` is a table with one row per token. Give it ids; get back their rows.

```python
torch.manual_seed(0)
emb = nn.Embedding(5, 3)  # 5 possible tokens, 3 numbers per token
print(emb.weight.shape)  # (5, 3): the table itself

ids = torch.tensor([[0, 4, 4]])  # (B=1, T=3)
vectors = emb(ids)  # (1, 3, 3): one row of 3 numbers per id
print(vectors.shape)
print(torch.equal(vectors[0, 1], emb.weight[4]))  # row for id 4 is just row 4 of the table
```

```text
torch.Size([5, 3])
torch.Size([1, 3, 3])
True
```

It's the "indexing with a tensor of indexes" trick from doc 03 (`table[ids]`), wrapped as a layer whose table is learnable. Shapes: **ids `(B, T)` in, `(B, T, embedding_dim)` out.**

> **Why it matters:** in the bigram model, the embedding table **is** the whole model: row `i` holds the scores for which character follows character `i`. In GPT, embeddings turn token ids into the vectors the Transformer works with.

## `train()` and `eval()` modes

Some layers behave differently while training and while being used. Dropout (Phase 5) randomly switches off parts of the network during training, but must not do that when generating text. So modules have a mode switch:

```python
model.train()  # training mode (the default)
print(model.training)
model.eval()  # evaluation mode: for measuring loss and generating text
print(model.training)
```

```text
True
False
```

`eval()` does **not** turn off gradient tracking. That's `torch.no_grad()`'s job (doc 04). When evaluating, you normally want both: `model.eval()` *and* `torch.no_grad()`. Our bigram model has no dropout yet, but the code already switches modes so it's correct for later models.

## Saving and loading weights: `state_dict`

```python
state = model.state_dict()  # a dict: parameter name -> tensor
print(list(state.keys()))

fresh = TinyModel()  # new model with different random weights
fresh.load_state_dict(state)  # copy the saved weights in
x = torch.randn(2, 4)
print(torch.equal(fresh(x), model(x)))  # same weights -> same output
```

```text
['layer1.weight', 'layer1.bias', 'layer2.weight', 'layer2.bias']
True
```

To write it to disk you'd use `torch.save(state, "model.pt")` and later `torch.load("model.pt")`. Doc 13 covers checkpoints in more detail.

## The bigram model, line by line

Here's our real Phase 1 model from [`src/bsgpt/models/bigram.py`](../../src/bsgpt/models/bigram.py), with the loss part left out for now (it's covered in doc 06):

```python
class BigramSketch(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # One row per character. Each row has vocab_size numbers:
        # the scores for every possible NEXT character.
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx):  # idx: (B, T) character ids
        logits = self.token_embedding_table(idx)  # (B, T, vocab_size)
        return logits


m = BigramSketch(vocab_size=65)
idx = torch.randint(0, 65, (4, 8))  # 4 examples of 8 characters
print(m(idx).shape)
print("parameters:", sum(p.numel() for p in m.parameters()))
```

```text
torch.Size([4, 8, 65])
parameters: 4225
```

For every one of the `4 × 8` input characters, the model outputs 65 scores, one per possible next character. And `65 × 65 = 4,225` parameters, the number `train.py` prints.

## Common beginner mistakes

| Mistake | What happens | Fix |
|---|---|---|
| Forgetting `super().__init__()` | `AttributeError: cannot assign module before Module.__init__() call` | Make it the first line of `__init__` |
| Storing layers in a plain Python list | The layers' weights are **not** found by `parameters()`, so they never train | Use `nn.ModuleList([...])` |
| Calling `model.forward(x)` | Works, but skips hooks | Call `model(x)` |
| Passing float ids to `nn.Embedding` | `Expected tensor for argument #1 'indices' to have ... Long` | Use `dtype=torch.long` |
| Forgetting `model.eval()` when evaluating | Dropout stays on, so results are noisy and worse | `model.eval()` + `torch.no_grad()` |

## Exercise

1. How many parameters does `nn.Linear(10, 5)` have? Work it out, then check with code.
2. Create `nn.Embedding(65, 16)` and pass it a `(4, 8)` tensor of ids. What shape comes out?
3. Write a module `TwoLayer` with an embedding `nn.Embedding(65, 32)` followed by `nn.Linear(32, 65)`. Its `forward` takes ids of shape `(B, T)` and returns `(B, T, 65)`. How many parameters does it have? (Hint: this is a slightly bigger bigram model.)

<details>
<summary>Answers</summary>

1. `10 × 5` weights + `5` biases = `55`.
2. `(4, 8, 16)`.
3. `65 × 32 = 2,080` for the embedding, plus `32 × 65 + 65 = 2,145` for the linear layer, totalling `4,225`. Funny coincidence: the same as the bigram model.

```python
class TwoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(65, 32)
        self.out = nn.Linear(32, 65)

    def forward(self, idx):  # (B, T)
        return self.out(self.emb(idx))  # (B, T, 32) -> (B, T, 65)


print(sum(p.numel() for p in TwoLayer().parameters()))
```

```text
4225
```

</details>

## Where this is used in our project

- [`bigram.py`](../../src/bsgpt/models/bigram.py): `BigramLanguageModel(nn.Module)` with one `nn.Embedding`.
- [`train.py`](../../src/bsgpt/train.py): `model.parameters()` goes to the optimizer, and `model.state_dict()` goes into the checkpoint.
- [`sample.py`](../../src/bsgpt/sample.py): `load_state_dict()` rebuilds the trained model, and `eval()` switches it to generation mode.

**Next:** [06 · Loss functions and optimizers](06-loss-functions-and-optimizers.md)
