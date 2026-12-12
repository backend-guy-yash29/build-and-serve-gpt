# 04 · Backpropagation through time and vanishing gradients

> **Goal of this page:** understand how an RNN is trained (backpropagation through time), why its gradients **vanish** or **explode** over long distances, what gradient clipping does, and why this problem leads directly to the LSTM.
>
> **Time:** about 40 minutes. **Before this:** [03 · Recurrent neural networks](03-recurrent-neural-networks.md), [PyTorch 04 · Autograd](../pytorch/04-autograd-how-gradients-work.md).

## The idea in plain English

To train any model, `loss.backward()` works out how each weight should change ([PyTorch 04](../pytorch/04-autograd-how-gradients-work.md)). For an RNN, the computation is a **chain**: step 1 feeds step 2, which feeds step 3, and so on. So the gradient has to travel **backwards along that chain**, from the prediction at step 64 all the way back to the character at step 1. This is called **backpropagation through time (BPTT)**. It's ordinary backpropagation; the graph just happens to be long.

The problem: at every step backwards, the gradient gets **multiplied** by roughly the same factor (from `W_hh` and from `tanh`). Multiply by something smaller than 1 again and again, and it shrinks towards zero. Bigger than 1, and it blows up:

```python
for factor in [0.5, 0.9, 1.1, 1.5]:
    print(f"factor {factor}: after 10 steps {factor**10:9.4f}   after 50 steps {factor**50:16.4f}")
```

```text
factor 0.5: after 10 steps    0.0010   after 50 steps           0.0000
factor 0.9: after 10 steps    0.3487   after 50 steps           0.0052
factor 1.1: after 10 steps    2.5937   after 50 steps         117.3909
factor 1.5: after 10 steps   57.6650   after 50 steps   637621500.2140
```

- **Vanishing gradients** (factor below 1): the learning signal from early characters fades to nothing, so the RNN **can't learn long-range patterns**. Training doesn't crash; it just quietly never learns them.
- **Exploding gradients** (factor above 1): the gradient becomes huge, one update wrecks the weights, and the loss jumps up or becomes `nan`.

## An analogy

The game of **telephone (Chinese whispers)**: a message is whispered down a line of 30 people. Each person passes it on slightly quieter and slightly garbled. By the end, the message from the first person is lost. That's a vanishing gradient: the "correction" from the final prediction can't reach the early characters intact.

Now imagine each person instead *shouts* a bit louder than they heard it. By person 30, it's deafening noise. That's an exploding gradient.

## Seeing BPTT in the graph

Unrolled over 4 steps, the RNN is just a deep network where every layer shares the same weights:

```text
 x₁        x₂        x₃        x₄
 │         │         │         │
 ▼         ▼         ▼         ▼
[cell]─h₁─►[cell]─h₂─►[cell]─h₃─►[cell]─h₄─► logits ─► loss
           (same W_xh, W_hh at every step)

backward:  ◄─────────◄─────────◄─────────◄────────────── gradient
           × W_hh, tanh'  × W_hh, tanh'  × W_hh, tanh'
```

To find out how `x₁` affects the loss, the gradient passes back through **every** cell in between, picking up one more multiplication each time. A chunk of 64 characters means up to 63 multiplications.

## Measuring it: how much does each character get to learn?

We can ask PyTorch directly: **"How strongly does the final memory depend on each input?"** Make the inputs require gradients, backpropagate from the final memory, and look at the size of each input's gradient.

```python
import torch

from bsgpt.models.rnn import ManualRNN

torch.manual_seed(0)
rnn = ManualRNN(input_size=8, hidden_size=32)  # untrained, random weights
x = torch.randn(1, 30, 8, requires_grad=True)  # 30 characters

_, h_last = rnn(x)
h_last.sum().backward()  # how does the final memory depend on every input?

grad_size = x.grad[0].norm(dim=1)  # one number per position: how big its gradient is
for steps_back in [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]:
    position = 29 - steps_back
    print(f"{steps_back:2d} steps back: gradient size {grad_size[position].item():.1e}")
```

```text
 0 steps back: gradient size 3.6e+00
 3 steps back: gradient size 4.5e-01
 6 steps back: gradient size 3.2e-02
 9 steps back: gradient size 2.4e-03
12 steps back: gradient size 2.2e-04
15 steps back: gradient size 2.2e-05
18 steps back: gradient size 4.2e-06
21 steps back: gradient size 4.4e-07
24 steps back: gradient size 3.0e-08
27 steps back: gradient size 2.3e-09
```

(`3.6e+00` means 3.6; `2.3e-09` means 0.0000000023.)

The gradient shrinks about **10 times every 3 steps**. A character 27 steps back gets a learning signal about a billion times weaker than the most recent one. In practice, it learns nothing from it.

### Does training fix it?

Somewhat, but not enough. Here's the same measurement on our **trained** Phase 2 model, reading a line of Shakespeare:

```python
# no-run  (needs the trained checkpoint: uv run python -m bsgpt.train --model rnn ...)
from bsgpt.sample import load_checkpoint

model, tok, _ = load_checkpoint("checkpoints/rnn.pt", device="cpu")
text = "First Citizen:\nBefore we proceed any further, hear me speak.\n"
x = model.token_embedding(torch.tensor([tok.encode(text)])).detach().requires_grad_(True)
_, h_last = model.rnn(x)
h_last.sum().backward()
grad_size = x.grad[0].norm(dim=1).flip(0)  # flip: position 0 = the most recent character
for steps_back in [0, 5, 10, 25, 50]:
    print(f"{steps_back:2d} steps back: gradient size {grad_size[steps_back].item():.1e}")
```

```text
 0 steps back: gradient size 3.4e+00
 5 steps back: gradient size 1.1e+00
10 steps back: gradient size 1.4e-01
25 steps back: gradient size 1.4e-03
50 steps back: gradient size 4.4e-08
```

Training has stretched the memory a little (5 steps back is still strong). But 25 characters back the signal is about 2,400 times weaker, and by 50 it's effectively zero. **A plain RNN, even trained, mostly learns from the last 10–20 characters.** Enough to spell words, not enough to follow a conversation.

## Why does it shrink? (Optional, a little maths)

Each step backwards multiplies the gradient by two things:

1. **`W_hh`**: if its "size" (technically, its largest eigenvalue's magnitude) is below 1, repeated multiplication shrinks the gradient; above 1, it grows.
2. **The slope of `tanh`**, which is at most 1, and close to 0 when `tanh`'s output is near -1 or 1 ("saturated").

```python
h = torch.linspace(-3, 3, 7, requires_grad=True)
torch.tanh(h).sum().backward()
for value, slope in zip(h.tolist(), h.grad.tolist(), strict=True):
    print(f"tanh slope at {value:+.0f}: {slope:.3f}")
```

```text
tanh slope at -3: 0.010
tanh slope at -2: 0.071
tanh slope at -1: 0.420
tanh slope at +0: 1.000
tanh slope at +1: 0.420
tanh slope at +2: 0.071
tanh slope at +3: 0.010
```

So `tanh` can only ever shrink the gradient or leave it unchanged, never grow it. That's the trap: making `W_hh` bigger to fight the shrinking pushes values towards ±1, where the `tanh` slope becomes tiny and kills the gradient anyway. Or, if you get past that, gradients explode instead. A plain RNN has no comfortable middle ground.

## Fixing explosions: gradient clipping

Exploding gradients have a simple, standard fix. Before each update, **measure the total size of all gradients, and if it's above a limit, scale them all down** so the total equals the limit. The *direction* of the update stays the same; only its length is capped.

```python
model = torch.nn.Linear(4, 1)
loss = (model(torch.randn(8, 4)) * 1000).pow(2).mean()  # a deliberately huge loss
loss.backward()

total_before = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
total_after = torch.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters()))
print(f"gradient size before clipping: {total_before:.1f}")
print(f"gradient size after clipping:  {total_after:.1f}")
```

```text
gradient size before clipping: 1006842.3
gradient size after clipping:  1.0
```

In our training loop it's one line, switched on with `--grad-clip 1.0` ([`train.py`](../../src/bsgpt/train.py)):

```python
# no-run
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)  # cap the size
optimizer.step()
```

Our Phase 2 runs (5,000 steps, or 1,000 for the high learning rate), with and without clipping:

| Learning rate | Clipping | Final val loss |
|---|---|---|
| 3e-3 | 1.0 | 1.662 |
| 3e-3 | none | 1.660 |
| 3e-2 (10× higher) | none | 2.277 |
| 3e-2 (10× higher) | 1.0 | 2.622 |

An honest result: **clipping made no difference here.** At the normal learning rate the gradients never got big enough to be clipped. At the 10× learning rate both runs did badly, and clipping didn't rescue it (it ended worse). Two reasons:

1. **AdamW already protects against big gradients.** It scales every step to roughly the learning rate, whatever the gradient's size ([PyTorch 06](../pytorch/06-loss-functions-and-optimizers.md)). With plain SGD, where the step is `lr × gradient`, an exploding gradient goes straight into the weights and clipping is essential.
2. **A learning rate that's too high is a different problem.** Clipping caps the *gradient*, but AdamW's step size is set by the learning rate, so too high stays too high.

So why keep `--grad-clip 1.0`? It's a cheap safety net for rare spikes (one unusual batch producing an enormous gradient), which become more likely in bigger models and longer runs. GPT-style models are almost always trained with it, and so will ours be.

**Clipping caps exploding gradients, but does nothing for vanishing ones.** You can't scale up a signal that's already zero.

## Truncated BPTT: why `block_size` matters

We train on chunks of `block_size = 64` characters, starting each chunk with an empty memory. So gradients only ever flow back at most 63 steps. That's called **truncated BPTT**, and it's normal practice: it keeps training fast and memory use bounded. Given the measurements above, the plain RNN couldn't use longer chunks much anyway.

## Where this leads: the LSTM

The root problem is that the memory passes through `W_hh` and `tanh` at **every** step, getting multiplied each time. What if the memory had a path where, by default, it's just **copied forward unchanged**, unless the network decides to change it?

That's the **LSTM** (Phase 3). It adds a separate **cell state** that flows forward mostly by addition rather than multiplication, controlled by **gates** that learn when to keep, forget and write information. Gradients can travel along that path for far longer without vanishing. We'll measure exactly how much longer.

## Common beginner misunderstandings

- **"Vanishing gradients make the loss go to zero."** No. The *gradients* for distant inputs go to zero, so the model just never learns long-range patterns. The loss stays stuck above where it could be.
- **"Gradient clipping fixes vanishing gradients."** No, it only caps gradients that are too *big*.
- **"More training steps will eventually learn long-range patterns."** Not really. If the learning signal is a billion times weaker, no realistic amount of training compensates. The architecture has to change.

## Exercise

1. In the "Measuring it" example, multiply `W_hh` by 3 before running it. Add this line right after creating `rnn`:
   ```python
   # no-run
   with torch.no_grad():
       rnn.cell.hidden_to_hidden.weight.mul_(3.0)
   ```
   What happens to the gradient sizes? Does that mean the problem is solved?
2. Train the RNN with a much higher learning rate, with and without clipping. Compare the loss curves:
   ```bash
   uv run python -m bsgpt.train --model rnn --set impl=torch --block-size 64 --lr 3e-2 --steps 1000 --name hot
   uv run python -m bsgpt.train --model rnn --set impl=torch --block-size 64 --lr 3e-2 --steps 1000 --grad-clip 1.0 --name hot-clip
   ```
3. In your own words: why can't clipping help with vanishing gradients?

<details>
<summary>Answers</summary>

1. The gradients stop vanishing: they stay between about 1 and 5 for all 30 positions, even the oldest. But it's not a real fix. With `W_hh` that large, the RNN becomes **chaotic**: tiny changes in early inputs cause big changes later, the memory values pile up near ±1, and training becomes unstable and prone to exploding gradients. You've traded one problem for another.
2. Both runs end far worse than the normal learning rate (about 2.3 and 2.6, against 1.66), and clipping doesn't rescue it. In our run it actually ended worse, with the loss going back *up* between steps 500 and 750. Lesson: clipping is a safety net, not a fix for a learning rate that's too high. (See the table in the clipping section.)
3. Clipping only scales gradients **down** when they're too big. A vanishing gradient is already tiny, and scaling it up would also amplify noise, so the information it would need simply isn't there.

</details>

## Where this is used in our project

- [`train.py`](../../src/bsgpt/train.py): `--grad-clip` and `torch.nn.utils.clip_grad_norm_`.
- [`exercises/phase2_rnn/`](../../exercises/phase2_rnn/README.md): Exercise 2 measures gradients by distance, and has you write clipping yourself.

**Next:** 05 · LSTM and GRU: memory with gates *(coming with Phase 3)*
