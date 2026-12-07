"""Generating text from any model in the project, one token at a time.

The loop is the same for every language model, from bigram to GPT:

    1. Run the model on the tokens so far.
    2. Take the scores (logits) for the LAST position only: that is the guess for the next token.
    3. Turn scores into probabilities with softmax.
    4. Draw one token at random according to those probabilities.
    5. Append it and repeat.

Read docs/dl-concepts/01-what-is-a-language-model.md, section "Generating text".
"""

import torch
import torch.nn.functional as F


@torch.no_grad()  # no gradients needed: we are not training here
def generate(
    model: torch.nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Extend `idx` (shape (B, T)) by `max_new_tokens` tokens.

    Returns shape (B, T + max_new_tokens).

    temperature: below 1.0 makes the model more confident and repetitive,
                 above 1.0 makes it more random.
    top_k:       if set, only the k most likely tokens can be picked.
    """
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0")
    was_training = model.training
    model.eval()
    block_size = getattr(model, "block_size", None)

    for _ in range(max_new_tokens):
        # A model with a context limit can only read its last `block_size` tokens.
        context = idx if block_size is None else idx[:, -block_size:]
        logits, _ = model(context)  # (B, T, vocab_size)
        logits = logits[:, -1, :] / temperature  # (B, vocab_size): the last position only
        if top_k is not None:
            kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
            logits = logits.masked_fill(logits < kth_best, float("-inf"))
        probs = F.softmax(logits, dim=-1)  # scores -> probabilities that sum to 1
        next_id = torch.multinomial(probs, num_samples=1, generator=generator)  # (B, 1)
        idx = torch.cat([idx, next_id], dim=1)

    model.train(was_training)
    return idx
