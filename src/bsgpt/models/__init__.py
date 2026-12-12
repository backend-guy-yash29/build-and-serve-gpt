"""Every model in the project, registered by name.

All models share one contract, so the same training loop, sampling code and
server work for all of them:

    logits, loss = model(idx, targets)   # idx, targets: (B, T)  logits: (B, T, vocab_size)
    model.block_size                      # longest context the model can read, or None
"""

import inspect

from bsgpt.models.bigram import BigramLanguageModel
from bsgpt.models.rnn import RNNLanguageModel

MODELS = {
    "bigram": BigramLanguageModel,
    "rnn": RNNLanguageModel,
}


def build_model(name: str, vocab_size: int, **config):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Choose from: {', '.join(MODELS)}")
    return MODELS[name](vocab_size=vocab_size, **config)


def accepts(name: str, option: str) -> bool:
    """Does model `name` take a setting called `option` (for example "block_size")?"""
    return option in inspect.signature(MODELS[name]).parameters
