# 04 · Autograd: how gradients work

> **Goal of this page:** understand what a gradient is, how PyTorch computes it with `.backward()`, and how gradients are used to train a model. Then train a model "by hand", with no `nn` and no optimizer, so nothing is hidden.
>
> **Time:** about 40 minutes. **Before this:** [03 · Shapes, indexing and broadcasting](03-tensor-shapes-indexing-broadcasting.md). No calculus needed; the intuition is enough.

## The idea in plain English

Training is: "change the weights so the loss goes down". For that we need to know, for each weight:

> **If I increase this weight a tiny bit, does the loss go up or down, and by how much?**

That number is the weight's **gradient**.

- Gradient **positive**: increasing the weight **increases** the loss. So **decrease** the weight.
- Gradient **negative**: increasing the weight **decreases** the loss. So **increase** the weight.
- Gradient **large**: the loss is very sensitive to this weight. Gradient **near zero**: the weight barely matters right now.

So the update rule, called **gradient descent**, is always the same:

```text
new_weight = weight - learning_rate * gradient
```

The minus sign moves *against* the gradient, which is downhill. The **learning rate** (`lr`, for example `0.01`) controls how big a step to take.

**Autograd** is the part of PyTorch that calculates every weight's gradient automatically, no matter how complicated the model is.

## An analogy

You're standing on a hillside in thick fog and want to reach the bottom of the valley (the lowest loss). You can't see the valley, but you can feel the **slope under your feet**. The gradient is that slope. Step downhill a little, feel the slope again, step again. Eventually you reach the bottom.

- The **learning rate** is your step size. Too big and you overshoot and bounce around the valley; too small and you take forever.
- A model with a million weights is a hill in a million dimensions. You can't picture it, but feeling the slope works exactly the same way.

## Your first gradient

Take `y = x²`. At `x = 3`, how does `y` change if `x` grows slightly? (The answer from school calculus is `2x = 6`. If you don't remember calculus, just watch PyTorch work it out.)

```python
import torch

x = torch.tensor(3.0, requires_grad=True)  # "track everything done to x"
y = x**2  # y = 9

y.backward()  # compute dy/dx: how y changes when x changes
print(x.grad)  # 2 * 3 = 6
```

```text
tensor(6.)
```

Two new things:

- **`requires_grad=True`** tells PyTorch "I'll want gradients for this tensor, so remember every operation done to it." Weights inside `nn` layers have this turned on automatically.
- **`y.backward()`** works backwards from `y` through every operation and fills in `.grad` for each tracked tensor.

You can check `6` without calculus: nudge `x` from `3` to `3.001`. Then `y` goes from `9` to `9.006001`, a change of about `0.006`, which is 6 times the nudge.

```python
for nudge in [0.1, 0.01, 0.001]:
    change = (3.0 + nudge) ** 2 - 3.0**2
    print(f"nudge {nudge}: y changes by {change:.6f}, ratio {change / nudge:.3f}")
```

```text
nudge 0.1: y changes by 0.610000, ratio 6.100
nudge 0.01: y changes by 0.060100, ratio 6.010
nudge 0.001: y changes by 0.006001, ratio 6.001
```

The ratio gets closer to 6 as the nudge gets smaller. **That limit is the gradient.**

## The computation graph: how autograd keeps track

When tensors with `requires_grad=True` take part in calculations, PyTorch quietly records each step in a **graph**:

```text
  w ──┐
      ├──(*)── p ──┐
  x ──┘            ├──(+)── q ──(**2)── loss
  b ───────────────┘
```

`loss.backward()` walks this graph from right to left. At each step it applies the **chain rule**: "how much does the loss change per change in `q`", times "how much does `q` change per change in `p`", and so on, back to each weight. This right-to-left pass is **backpropagation**. You don't have to do it yourself; you only need to know it's what `.backward()` does.

```python
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(4.0)  # input data: no gradient needed

p = w * x  # 8
q = p + b  # 9
loss = q**2  # 81

loss.backward()
print("dloss/dw =", w.grad)  # how the loss reacts to w
print("dloss/db =", b.grad)  # how the loss reacts to b
print("x.grad   =", x.grad)  # None: we didn't ask for it
```

```text
dloss/dw = tensor(72.)
dloss/db = tensor(18.)
x.grad   = None
```

(If you're curious: `dloss/dq = 2q = 18`; `q` changes one-for-one with `b`, so `dloss/db = 18`; `q` changes by `x = 4` per unit of `w`, so `dloss/dw = 18 × 4 = 72`.)

## Gradients ADD UP: why `zero_grad()` exists

Calling `.backward()` again **adds** to `.grad` instead of replacing it:

```python
x = torch.tensor(3.0, requires_grad=True)
for i in range(3):
    y = x**2
    y.backward()
    print(f"after backward #{i + 1}: x.grad = {x.grad}")
```

```text
after backward #1: x.grad = 6.0
after backward #2: x.grad = 12.0
after backward #3: x.grad = 18.0
```

That's on purpose (it's useful for some advanced tricks), but in a normal training loop it's a bug. So **every training step clears the old gradients first**:

```python
x.grad = None  # by hand; with an optimizer you call optimizer.zero_grad()
y = x**2
y.backward()
print(x.grad)
```

```text
tensor(6.)
```

## Turning tracking off: `torch.no_grad()`

Recording the graph costs memory and time. When you're **not training** (evaluating, or generating text), switch it off:

```python
w = torch.tensor(2.0, requires_grad=True)

with torch.no_grad():
    y = w * 5
print(y.requires_grad)  # False: nothing was recorded
```

```text
False
```

Our `generate()` and `estimate_loss()` functions use the decorator form, `@torch.no_grad()`, which does the same for a whole function.

You'll also see **`.detach()`**, which gives a copy of a tensor that's cut off from the graph. **Updating weights must also happen without tracking**, otherwise the update itself would be recorded as part of the model. Optimizers handle this for you; in the next example we do it by hand.

## Training by hand: gradient descent from scratch

Here's the `y = 2x + 1` example from doc 01, but **without `nn` and without an optimizer**: just tensors, `.backward()` and the update rule. This is what every optimizer does under the hood.

```python
torch.manual_seed(0)

# Data: the rule we hope to discover is y = 2x + 1
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
y_true = 2 * x + 1

# The model's two weights, starting at random values
w = torch.randn(1, requires_grad=True)
b = torch.randn(1, requires_grad=True)
lr = 0.05

for step in range(301):
    # 1. forward: make predictions and measure the error
    y_pred = w * x + b
    loss = ((y_pred - y_true) ** 2).mean()  # mean squared error

    # 2. backward: fill in w.grad and b.grad
    loss.backward()

    # 3. update: step downhill (without recording this in the graph)
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad

    # 4. clear the gradients for the next step
    w.grad = None
    b.grad = None

    if step % 100 == 0:
        print(f"step {step:3d}: loss {loss.item():.4f}  w {w.item():.3f}  b {b.item():.3f}")
```

```text
step   0: loss 6.2215  w 2.209  b -0.049
step 100: loss 0.0085  w 2.076  b 0.778
step 200: loss 0.0004  w 2.017  b 0.951
step 300: loss 0.0000  w 2.004  b 0.989
```

The loss drops from about 6 to almost 0, and `w` and `b` move towards `2` and `1`. **Every model in this project, including GPT, trains with exactly these four steps.** The only differences are that the model is bigger, and an optimizer does step 3 more cleverly ([doc 06](06-loss-functions-and-optimizers.md)).

## Common beginner mistakes

| Mistake | What happens | Fix |
|---|---|---|
| Forgetting to clear gradients | Gradients pile up; training goes wild | `optimizer.zero_grad()` every step |
| Updating weights while tracking | Error: "a leaf Variable that requires grad is being used in an in-place operation" | Do the update inside `torch.no_grad()` (optimizers already do) |
| Calling `.backward()` on a tensor with many numbers | Error: "grad can be implicitly created only for scalar outputs" | The loss must be **one number**: use `.mean()` or `.sum()` |
| Generating text without `no_grad` | Memory slowly fills up, everything is slower | `with torch.no_grad():` or `@torch.no_grad()` |
| Learning rate too big | Loss jumps around or becomes `nan` | Try a learning rate 10 times smaller |

## Exercise

1. Compute the gradient of `y = x³` at `x = 2` with PyTorch. (The calculus answer is `3x² = 12`.)
2. In the training-by-hand example, change `lr` to `0.2`. What happens to the loss? Then try `0.001`. Explain both results with the foggy-hill analogy.
3. Remove the lines that set `w.grad = None` and `b.grad = None`. What happens, and why?

<details>
<summary>Answers</summary>

1. `x = torch.tensor(2.0, requires_grad=True); (x**3).backward(); x.grad` gives `tensor(12.)`.
2. With `0.2` the loss **explodes** (it grows to huge numbers and then `nan`): the steps are so big they jump over the valley and land higher each time. With `0.001` the loss goes down, but very slowly: tiny steps, so after 300 steps the loss is still about `0.15` and `b` is still near `0.07` instead of `1`.
3. Gradients accumulate, so each step uses the sum of all past gradients, not the current slope. The loss first goes down, then starts going back **up** (from about 0.25 at step 150 to about 4.5 at step 300): you keep walking in old directions that are no longer downhill.

</details>

## Where this is used in our project

- [`train.py`](../../src/bsgpt/train.py): `loss.backward()`, `optimizer.zero_grad()` and `optimizer.step()` are steps 2, 4 and 3 above.
- [`sampling.py`](../../src/bsgpt/sampling.py) and `estimate_loss` in `train.py`: `@torch.no_grad()`, because they never train.

**Next:** [05 · `nn.Module`: building models](05-nn-module-building-models.md)
