"""Every model in the project, registered by name.

All models share one contract, so the same training loop, sampling code and
server work for all of them:

    logits, loss = model(idx, targets)   # idx, targets: (B, T)  logits: (B, T, vocab_size)
    model.block_size                      # longest context the model can read, or None
"""

from bsgpt.models.bigram import BigramLanguageModel

MODELS = {
    "bigram": BigramLanguageModel,
}


def build_model(name: str, vocab_size: int, **config):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Choose from: {', '.join(MODELS)}")
    return MODELS[name](vocab_size=vocab_size, **config)
