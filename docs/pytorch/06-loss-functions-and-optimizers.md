# 06 · Loss functions and optimizers

> **Goal of this page:** understand logits, softmax and cross-entropy (the loss every language model uses), and what an optimizer like AdamW does.
>
> **Time:** about 40 minutes. **Before this:** [05 · `nn.Module`](05-nn-module-building-models.md)

## The idea in plain English

**A loss function** turns "how wrong is the model?" into **one number**. Lower is better. Training is just "make this number smaller".

**An optimizer** is the thing that, after `loss.backward()` has filled in the gradients, actually changes the weights. In doc 04 we did `w -= lr * w.grad` by hand; an optimizer does that for every parameter, usually in a smarter way.

For predicting the next character, the right loss is **cross-entropy**. To understand it we need two words first: **logits** and **softmax**.

## Logits: raw scores

Our model outputs, for each position, **65 numbers**, one per possible next character. These raw numbers are called **logits**. They can be anything: negative, positive, big, small. Higher means "the model thinks this character is more likely".

```text
character:    'a'    'b'    'c'
logits:       2.0    1.0    0.1      <- raw scores, not probabilities
```

## Softmax: scores → probabilities

We want **probabilities**: all positive, summing to 1. **Softmax** does that in two steps:

1. `exp()` every score, which makes them all positive (and exaggerates differences).
2. Divide by the total, so they sum to 1.

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([2.0, 1.0, 0.1])

# By hand
exps = torch.exp(logits)
probs_by_hand = exps / exps.sum()

# With PyTorch
probs = F.softmax(logits, dim=-1)

print(probs_by_hand)
print(probs)
print(probs.sum())
```

```text
tensor([0.6590, 0.2424, 0.0986])
tensor([0.6590, 0.2424, 0.0986])
tensor(1.0000)
```

So the model says: 66% `'a'`, 24% `'b'`, 10% `'c'`. Our `generate()` function does exactly this before picking a character.

## Cross-entropy: how surprised was the model?

Suppose the correct next character was `'a'`. The model gave it probability `0.659`. **Cross-entropy is minus the log of the probability given to the correct answer:**

```text
loss = -log(probability of the correct answer)
```

Why that formula? Look at how it behaves:

| Probability given to the correct answer | `-log(p)` | Meaning |
|---|---|---|
| 1.0 | 0.00 | Perfect: certain and right |
| 0.659 | 0.42 | Fairly confident and right |
| 0.5 | 0.69 | A coin flip |
| 0.1 | 2.30 | Mostly expected something else |
| 0.01 | 4.61 | Very surprised |
| → 0 | → ∞ | Certain it *couldn't* be this, and wrong: huge penalty |

It's a **surprise meter**. The model is punished for giving the right answer low probability, and punished *a lot* for being confidently wrong.

```python
target = torch.tensor(0)  # the correct answer is index 0, 'a'

by_hand = -torch.log(probs[target])
with_pytorch = F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
print(by_hand, with_pytorch)

# If the correct answer had been 'c' (index 2), the model would be far more surprised:
print(F.cross_entropy(logits.unsqueeze(0), torch.tensor([2])))
```

```text
tensor(0.4170) tensor(0.4170)
tensor(2.3170)
```

### Important details about `F.cross_entropy`

1. **Give it logits, not probabilities.** It applies softmax internally, in a way that's more numerically stable than doing it yourself.
2. **Shapes:** logits `(N, C)` and targets `(N,)`, where `N` is the number of predictions and `C` is the number of classes (our vocabulary size). Targets are **class indexes** (`long`), not one-hot vectors.
3. **It averages** over the `N` predictions, so you get one number.

That's why the bigram model flattens `(B, T, V)` to `(B*T, V)` (doc 03):

```python
B, T, V = 4, 8, 65
logits = torch.randn(B, T, V)
targets = torch.randint(0, V, (B, T))
loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
print(loss.shape, loss.item() > 0)
```

```text
torch.Size([]) True
```

### The magic number: what loss to expect before training

A model that knows nothing gives every one of the 65 characters equal probability, `1/65`. Its loss is:

```python
import math

print(-math.log(1 / 65))  # same as math.log(65)
```

```text
4.174387269895637
```

**Remember 4.17.** It's the "random guessing" loss for our 65-character vocabulary, and the first thing to check when you start training. Our bigram model starts at about `4.7`, a little worse than uniform, because its random starting weights make it confidently wrong about some characters. If the starting loss were, say, 30, something would be broken. Training then pushes the loss down from there.

## Optimizers: how weights get updated

After `loss.backward()`, every parameter has a `.grad`. The optimizer uses those gradients to update the weights.

```python
model = torch.nn.Linear(3, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)  # hand it the parameters to manage

x, y = torch.randn(8, 3), torch.randn(8, 1)
loss = F.mse_loss(model(x), y)

optimizer.zero_grad()  # 1. clear old gradients (doc 04: they add up!)
loss.backward()  # 2. compute new gradients
optimizer.step()  # 3. update every parameter it manages
print("updated")
```

```text
updated
```

Those three lines, **`zero_grad` → `backward` → `step`**, are in every training loop you'll ever write.

### SGD: the plain version

`torch.optim.SGD` does exactly what we did by hand: `weight -= lr * grad`. Simple, but it can be slow: every weight gets the same step size, whether its gradient is consistently large, tiny or noisy.

### Adam and AdamW: the version everyone uses

**Adam** adds two ideas:

1. **Momentum:** keep a running average of recent gradients and move in *that* direction. Like a ball rolling downhill, it keeps going in a consistent direction and isn't thrown off by one noisy batch.
2. **A step size for each weight:** weights whose gradients are usually tiny get relatively bigger steps, and weights with big, jumpy gradients get smaller ones.

**AdamW** is Adam with a better version of **weight decay**, a gentle pull of all weights towards zero that helps against overfitting. **AdamW is the standard optimizer for Transformers and LLMs**, and the one our project uses for every model.

```python
model = torch.nn.Linear(3, 1)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
print(type(optimizer).__name__, optimizer.defaults["lr"])
```

```text
AdamW 0.001
```

### Comparing them on the same problem

Here's a small problem where the three input features have very different sizes (one is about 100 times bigger than another). That's common in real networks, where different weights get gradients of very different sizes. We train the same model with SGD and with AdamW at several learning rates:

```python
def fit(optimizer_name, lr, steps=200):
    torch.manual_seed(0)
    x = torch.randn(64, 3) * torch.tensor([10.0, 1.0, 0.1])  # features of very different sizes
    y = x @ torch.tensor([[1.0], [-2.0], [0.5]]) + 3.0  # a hidden rule to discover
    model = torch.nn.Linear(3, 1)
    if optimizer_name == "SGD":
        opt = torch.optim.SGD(model.parameters(), lr=lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item()


for lr in [0.001, 0.01, 0.1, 0.3]:
    print(f"lr {lr:<6} SGD {fit('SGD', lr):10.4f}   AdamW {fit('AdamW', lr):10.4f}")
```

```text
lr 0.001  SGD     7.0054   AdamW   131.8130
lr 0.01   SGD     0.0084   AdamW     4.8514
lr 0.1    SGD        nan   AdamW     0.0011
lr 0.3    SGD        nan   AdamW     0.0005
```

What this shows:

- **SGD's step is `lr × gradient`.** The big feature makes some gradients big, so at `lr=0.1` the steps are huge, the loss explodes, and it ends up as `nan` ("not a number": the values overflowed). SGD works well here, but only in a narrow range of learning rates.
- **AdamW's step size is roughly `lr`, whatever the size of the gradient.** It never explodes. If the learning rate is too small it's just slow (`lr=0.001` hasn't got far after 200 steps).

Neither is "always better": a well-tuned SGD does fine on this easy problem. But in a deep network with millions of weights whose gradients differ wildly, AdamW's robustness is a big deal. That's why it's the default for Transformers, and why every model in this project uses it.

## The learning rate: the most important setting

| Learning rate | What you see |
|---|---|
| Too high | Loss jumps around, goes **up**, or becomes `nan` |
| About right | Loss falls quickly at first, then more slowly |
| Too low | Loss falls, but painfully slowly |

Good starting points: about `1e-2` for tiny models like the bigram, `1e-3` for medium ones, and `3e-4` for Transformers. When in doubt, try values 3× and 10× bigger and smaller, and watch the loss.

## Common beginner mistakes

| Mistake | What happens | Fix |
|---|---|---|
| Passing probabilities (after softmax) to `F.cross_entropy` | Training is slow or stuck: softmax gets applied twice | Pass raw **logits** |
| Targets as floats or one-hot | Shape or dtype error | Targets are `long` class indexes, shape `(N,)` |
| Logits shaped `(B, T, V)` | Error, or a wrong result | Flatten to `(B*T, V)` and targets to `(B*T,)` |
| Creating the optimizer before moving the model to the GPU | Can cause device errors in some setups | `model.to(device)` first, then create the optimizer |
| Forgetting `optimizer.zero_grad()` | Gradients pile up | Call it every step |

## Exercise

1. Compute the softmax of `[1.0, 1.0, 1.0, 1.0]` by hand, then with code. What's the cross-entropy if the correct answer is index 2?
2. Using `F.cross_entropy`, find the loss when the model gives logits `[10.0, 0.0, 0.0]` and the answer is index 0. Then when the answer is index 1. Explain the difference with the surprise meter.
3. In `fit()`, remove the `* torch.tensor([10.0, 1.0, 0.1])` so all features have the same size, and run the comparison again. Does SGD at `lr=0.1` still explode? Why might that be?

<details>
<summary>Answers</summary>

1. All four are `0.25`. The loss is `-log(0.25) = log(4) ≈ 1.386`. Equal scores mean "no idea", so the loss is the random-guessing loss for 4 classes.
2. About `0.0001` (confident and right), then about `10.0001` (confident and **wrong**: a huge penalty).
3. No. With features of similar size the gradients are smaller and more even, so SGD at `lr=0.1` reaches a loss of about 0 and actually beats AdamW. SGD's trouble was the uneven gradient sizes; AdamW adapts its step for each weight, so it copes with both versions of the problem.

</details>

## Where this is used in our project

- [`bigram.py`](../../src/bsgpt/models/bigram.py): `F.cross_entropy(logits.view(B * T, V), targets.view(B * T))`.
- [`sampling.py`](../../src/bsgpt/sampling.py): `F.softmax(logits, dim=-1)` before picking the next character.
- [`train.py`](../../src/bsgpt/train.py): `torch.optim.AdamW(model.parameters(), lr=lr)` and the `zero_grad` → `backward` → `step` sequence.

**Next:** [07 · The training loop](07-the-training-loop.md)
