"""Generate text from a saved checkpoint.

uv run python -m bsgpt.sample checkpoints/bigram.pt --prompt "ROMEO:" --tokens 300
"""

import argparse

import torch

from bsgpt.data import CharTokenizer
from bsgpt.models import build_model
from bsgpt.sampling import generate
from bsgpt.utils import get_device, set_seed


def load_checkpoint(path: str, device: str = "auto"):
    """Rebuild a trained model and its tokenizer from a file saved by bsgpt.train."""
    dev = get_device(device)
    ckpt = torch.load(path, map_location=dev)
    tokenizer = CharTokenizer.from_json(ckpt["tokenizer"])
    model = build_model(ckpt["model_name"], tokenizer.vocab_size, **ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(dev).eval(), tokenizer, dev


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text from a trained model.")
    p.add_argument("checkpoint")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    if a.seed is not None:
        set_seed(a.seed)
    model, tokenizer, dev = load_checkpoint(a.checkpoint, a.device)
    idx = torch.tensor([tokenizer.encode(a.prompt)], device=dev)
    out = generate(model, idx, a.tokens, temperature=a.temperature, top_k=a.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
