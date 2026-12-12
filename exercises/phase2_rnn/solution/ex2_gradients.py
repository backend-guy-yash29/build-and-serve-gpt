"""Reference solution for Exercise 2. Try it yourself first!"""

import math


def gradient_by_position(rnn, x):
    x = x.detach().clone().requires_grad_(True)
    _, h_last = rnn(x)
    h_last.sum().backward()
    return x.grad[0].norm(dim=1)


def clip_gradients(parameters, max_norm):
    params = [p for p in parameters if p.grad is not None]
    total = math.sqrt(sum((p.grad**2).sum().item() for p in params))
    if total > max_norm:
        for p in params:
            p.grad.mul_(max_norm / total)
    return total
