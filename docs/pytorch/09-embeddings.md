# 09 · Embeddings in depth

> **Goal of this page:** understand what an embedding really is (a one-hot vector times a matrix, done efficiently), why models use them instead of raw ids, how to choose their size, and what they learn.
>
> **Time:** about 30 minutes. **Before this:** [PyTorch 05 · `nn.Module`](05-nn-module-building-models.md) (the section on `nn.Embedding`).

## The idea in plain English

A token id like `42` is just a **label**. Character 42 isn't "bigger" than character 21, and it isn't "between" 41 and 43. If we fed raw ids into arithmetic, the model would treat those meaningless relationships as real.

So every token gets **its own vector of learned numbers**: its embedding. The model starts with random vectors and, during training, nudges them so that tokens that behave similarly end up with similar vectors. The embedding is the model's learned description of each token.

In Phase 1, the bigram model's embedding *was* the whole model (each row held the next-character scores directly). From Phase 2 on, embeddings are a **first step**: they turn ids into vectors of size `n_embd` (64 for our RNN), which the rest of the network then works with.

## An analogy

Think of describing people with a few scores: height, age, how musical, how sporty. Two people with similar scores are similar in those ways, even though their names (the ids) tell you nothing. An embedding gives each token such a list of scores, except the model invents what each score means, and the meanings usually aren't anything we'd name.

## An embedding is a one-hot vector times a matrix

A **one-hot vector** for id `i` is all zeros except a 1 at position `i`. Multiplying a one-hot vector by a matrix just **picks out row `i`**:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
vocab_size, n_embd = 5, 3
emb = nn.Embedding(vocab_size, n_embd)

token_id = torch.tensor(2)
one_hot = F.one_hot(token_id, vocab_size).float()  # [0, 0, 1, 0, 0]
print("one-hot:          ", one_hot)
print("one-hot @ weights:", one_hot @ emb.weight)
print("embedding lookup: ", emb(token_id))
```

```text
one-hot:           tensor([0., 0., 1., 0., 0.])
one-hot @ weights: tensor([ 0.4033,  0.8380, -0.7193], grad_fn=<SqueezeBackward4>)
embedding lookup:  tensor([ 0.4033,  0.8380, -0.7193], grad_fn=<EmbeddingBackward0>)
```

Same numbers. So an embedding layer is mathematically a **linear layer whose input is one-hot**. `nn.Embedding` just skips the wasteful multiplication by all those zeros and looks the row up directly. That matters when the vocabulary is 50,000 tokens.

(The `grad_fn=...` part means PyTorch is tracking these for autograd: the embedding table is a learnable weight.)

## Only the rows you use get updated

Because the lookup just picks rows, a training step only produces gradients for the tokens that actually appeared in the batch:

```python
ids = torch.tensor([[0, 2, 2]])  # only tokens 0 and 2 appear
emb(ids).sum().backward()
print(emb.weight.grad)
```

```text
tensor([[1., 1., 1.],
        [0., 0., 0.],
        [2., 2., 2.],
        [0., 0., 0.],
        [0., 0., 0.]])
```

Rows 1, 3 and 4 get no gradient: they weren't used. Row 2 gets twice the gradient because token 2 appeared twice. This is why **rare tokens learn slowly**: their rows are updated less often. It's one reason real LLMs use subword tokens (Phase 6) rather than whole words, many of which are rare.

## Choosing the size: `n_embd`

| Size | Effect |
|---|---|
| Too small | Can't describe tokens in enough detail; similar-but-different tokens get squeezed together |
| Too big | More parameters to learn, slower, and little gain for a small vocabulary |
| Typical | 16–64 for characters (65 tokens); 768 for GPT-2 (50,257 tokens); 4,096+ for large LLMs |

The parameter cost is `vocab_size × n_embd`. For our RNN, that's `65 × 64 = 4,160`, under 5% of the model. For GPT-2 it's `50,257 × 768 ≈ 38.6 million`, a big chunk of the model.

## What do embeddings learn?

After training, tokens used in similar ways end up with similar vectors. We can measure "similar" with **cosine similarity**, which compares directions: 1 means pointing the same way, 0 means unrelated.

```python
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([2.0, 4.0, 6.0])  # same direction, twice as long
c = torch.tensor([-3.0, 0.0, 1.0])  # roughly perpendicular to a
print(round(F.cosine_similarity(a, b, dim=0).item(), 4))  # 1.0
print(round(F.cosine_similarity(a, c, dim=0).item(), 4))  # 0.0
```

```text
1.0
0.0
```

Here are the closest characters to a few others, in the embedding table of our **trained Phase 2 RNN**:

```python
# no-run  (needs the trained checkpoint: uv run python -m bsgpt.train --model rnn ...)
from bsgpt.sample import load_checkpoint

model, tok, _ = load_checkpoint("checkpoints/rnn.pt", device="cpu")
vectors = F.normalize(model.token_embedding.weight.detach(), dim=1)  # make each length 1
similarity = vectors @ vectors.T  # cosine similarity of every pair: (65, 65)
for ch in [".", "!", "T", "e"]:
    nearest = similarity[tok.stoi[ch]].topk(5).indices.tolist()[1:]  # [0] is itself
    print(repr(ch), "->", [tok.itos[j] for j in nearest])
```

```text
'.' -> ['?', '!', ':', ';']
'!' -> ['.', '?', ';', ',']
'T' -> ['t', 'F', 'o', '?']
'e' -> ['E', 'S', ':', 'X']
```

Nobody told the model about punctuation, but it learned that `.`, `?`, `!`, `:` and `;` behave alike: they end phrases and are followed by a space or a newline. It also put some capitals next to their lowercase versions (`T`/`t`, `e`/`E`). Other neighbours are noisier: this is a small model with 64 numbers per character, and it only needed the distinctions that help predict the next character.

## Common beginner mistakes

| Mistake | What happens | Fix |
|---|---|---|
| Feeding raw ids into `nn.Linear` | The model treats id 42 as "twice" id 21 | Use `nn.Embedding` first |
| Token ids as floats | `nn.Embedding` raises an error | `dtype=torch.long` |
| An id ≥ `vocab_size` | `IndexError: index out of range in self` | Check the tokenizer and the model use the same vocabulary size |
| Expecting the embedding size to equal the vocabulary size | Only true for the bigram model | From Phase 2 on, `n_embd` is a separate choice |

## Exercise

1. Create `nn.Embedding(65, 16)`. How many parameters? What shape comes out for ids of shape `(4, 10)`?
2. Check the one-hot equivalence yourself for a **batch** of ids: `F.one_hot(ids, V).float() @ emb.weight` versus `emb(ids)`, with `ids = torch.tensor([[1, 4], [0, 0]])`.
3. Why might two characters that look similar to us (say `l` and `I`) end up far apart in the embedding space of a character-level model?

<details>
<summary>Answers</summary>

1. `65 × 16 = 1,040` parameters. Output `(4, 10, 16)`.
2. `torch.allclose(F.one_hot(ids, 5).float() @ emb.weight, emb(ids))` is `True`. Shapes: `(2, 2, 5) @ (5, 3)` gives `(2, 2, 3)`.
3. The model has no idea what characters look like. It only sees how they're *used*: what comes before and after them. Lowercase `l` appears inside words (`all`, `will`), while capital `I` usually stands alone as a word or starts a name. Different usage gives different embeddings.

</details>

## Where this is used in our project

- [`src/bsgpt/models/rnn.py`](../../src/bsgpt/models/rnn.py): `self.token_embedding = nn.Embedding(vocab_size, n_embd)` turns characters into 64-number vectors before the RNN.
- [`src/bsgpt/models/bigram.py`](../../src/bsgpt/models/bigram.py): the special case where the embedding size equals the vocabulary size, so each row is directly a set of next-character scores.

**Next:** [10 · RNN, LSTM and GRU layers](10-rnn-lstm-gru-layers.md)
