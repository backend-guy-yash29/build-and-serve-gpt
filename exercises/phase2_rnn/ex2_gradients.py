"""Exercise 2: see vanishing gradients for yourself, and write gradient clipping.

Read first: docs/dl-concepts/04-bptt-and-vanishing-gradients.md
Check your work: uv run pytest exercises/phase2_rnn/test_ex2_gradients.py -v
"""

import torch


def gradient_by_position(rnn: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Step 1. How strongly does the final memory depend on each input position?

    rnn: a ManualRNN or nn.RNN-like module, called as  outputs, h_last = rnn(x)
    x:   (1, T, input_size)

    Return a tensor of shape (T,) where entry t is the size (norm) of the gradient of
    h_last.sum() with respect to x[0, t].

    Recipe:
        1. x = x.detach().clone().requires_grad_(True)   # a fresh copy that tracks gradients
        2. _, h_last = rnn(x)
        3. h_last.sum().backward()
        4. x.grad[0] has shape (T, input_size): take .norm(dim=1)
    """
    raise NotImplementedError("Step 1: backward from the final memory, measure x.grad")


def clip_gradients(parameters, max_norm: float) -> float:
    """Step 2. Write torch.nn.utils.clip_grad_norm_ yourself.

    1. Collect the parameters that have a gradient: [p for p in parameters if p.grad is not None]
    2. total = sqrt( sum over those parameters of (p.grad ** 2).sum() )   <- one number for all
    3. If total > max_norm, multiply EVERY gradient by (max_norm / total), in place:
           p.grad.mul_(max_norm / total)
       so the new total is exactly max_norm. The direction doesn't change, only the size.
    4. Return the total from step 2 (before clipping) as a float.

    Note: `parameters` may be a generator (like model.parameters()), which can only be
    looped over once, so turn it into a list first.
    """
    raise NotImplementedError("Step 2: measure the total gradient size, scale down if too big")
