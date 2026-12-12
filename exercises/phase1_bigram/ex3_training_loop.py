"""Exercise 3: the training loop, loss estimation and text generation.

Read first: docs/pytorch/04, 06 and 07, and docs/dl-concepts/01 (section "Generating text").
Check your work: uv run pytest exercises/phase1_bigram/test_ex3_training_loop.py

These functions work with ANY model that follows the project contract:
    logits, loss = model(idx, targets)    # idx, targets: (B, T); logits: (B, T, V)
The tests use the project's BigramLanguageModel, so your Exercise 2 doesn't need to be done.
"""

import torch
import torch.nn.functional as F  # noqa: F401  (you will need this)

from bsgpt.data import get_batch  # noqa: F401  (the project's version; yours works too)


def train(
    model: torch.nn.Module,
    data: torch.Tensor,
    steps: int,
    block_size: int,
    batch_size: int,
    lr: float,
    generator: torch.Generator | None = None,
) -> list[float]:
    """Step 1. Train `model` on `data` for `steps` steps. Return the loss of every step.

    Create a torch.optim.AdamW optimizer for model.parameters() with learning rate lr,
    then repeat `steps` times:
        1. x, y = get_batch(data, block_size, batch_size, generator=generator)
        2. forward:  _, loss = model(x, y)
        3. backward: optimizer.zero_grad(), then loss.backward()
        4. update:   optimizer.step()
        and append loss.item() to a list.
    """
    raise NotImplementedError("Step 1: the four-step training loop")


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    iters: int,
    generator: torch.Generator | None = None,
) -> float:
    """Step 2. The average loss over `iters` random batches, as a float.

    Put the model in evaluation mode (model.eval()) while measuring, and put it back
    in training mode (model.train()) before returning.
    The @torch.no_grad() above already switches off gradient tracking (docs/pytorch/04).
    """
    raise NotImplementedError("Step 2: average the loss of several batches")


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Step 3. Extend idx, shape (B, T), by max_new_tokens tokens. Return (B, T + max_new_tokens).

    Repeat max_new_tokens times:
        1. logits, _ = model(idx)
        2. keep only the last position: logits[:, -1, :]           -> (B, V)
        3. probabilities: F.softmax(..., dim=-1)
        4. pick one token per row: torch.multinomial(probs, num_samples=1, generator=generator)
                                                                  -> (B, 1)
        5. append it: idx = torch.cat([idx, next_token], dim=1)
    """
    raise NotImplementedError("Step 3: the generation loop")
