"""Small helpers shared by every phase: picking a device and seeding randomness."""

import random

import torch


def get_device(name: str = "auto") -> torch.device:
    """Return the best available device, or the one you ask for.

    "auto" picks a CUDA GPU if there is one, then Apple Silicon (MPS), then the CPU.
    See docs/pytorch/02-tensors-basics.md for what a device is.
    """
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Make runs repeatable: the same seed gives the same random numbers."""
    random.seed(seed)
    torch.manual_seed(seed)
