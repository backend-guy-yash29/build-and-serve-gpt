"""Reference solution for Exercise 3. Try it yourself first!"""

import torch
import torch.nn.functional as F

from bsgpt.data import get_batch


def train(model, data, steps, block_size, batch_size, lr, generator=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        x, y = get_batch(data, block_size, batch_size, generator=generator)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, iters, generator=None):
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(data, block_size, batch_size, generator=generator)
        _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / iters


@torch.no_grad()
def generate(model, idx, max_new_tokens, generator=None):
    for _ in range(max_new_tokens):
        logits, _ = model(idx)
        probs = F.softmax(logits[:, -1, :], dim=-1)
        next_token = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat([idx, next_token], dim=1)
    return idx
