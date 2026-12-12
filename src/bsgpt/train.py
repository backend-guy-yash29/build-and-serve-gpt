"""Train any model in the project on TinyShakespeare.

    uv run python -m bsgpt.train --model bigram

What happens, step by step (read docs/pytorch/07-the-training-loop.md):

    repeat `steps` times:
        1. take a random batch of (x, y) examples
        2. forward:  logits, loss = model(x, y)
        3. backward: loss.backward() works out how to nudge every weight
        4. update:   optimizer.step() nudges the weights a little
    every `eval_every` steps, measure the loss on training AND validation text.

At the end it saves a checkpoint (weights + tokenizer + settings) and a metrics
file, so later phases can compare every model on the same chart.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from bsgpt.data import CharTokenizer, get_batch, load_tiny_shakespeare, train_val_split
from bsgpt.models import MODELS, accepts, build_model
from bsgpt.sampling import generate
from bsgpt.utils import get_device, set_seed


@torch.no_grad()
def estimate_loss(model, splits: dict, block_size: int, batch_size: int, eval_iters: int, device):
    """Average the loss over several batches, so one lucky or unlucky batch does not mislead us."""
    model.eval()  # some layers (like dropout) behave differently when evaluating
    results = {}
    for name, data in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        results[name] = losses.mean().item()
    model.train()
    return results


def train(
    model_name: str = "bigram",
    steps: int = 3000,
    batch_size: int = 32,
    block_size: int = 8,
    lr: float = 1e-2,
    eval_every: int = 300,
    eval_iters: int = 200,
    device: str = "auto",
    seed: int = 1337,
    out_dir: str = "checkpoints",
    data_dir: str = "data",
    text: str | None = None,
    model_config: dict | None = None,
    grad_clip: float | None = None,
    run_name: str | None = None,
) -> dict:
    set_seed(seed)
    dev = get_device(device)
    run_name = run_name or model_name
    model_config = dict(model_config or {})
    # Models with a context limit (RNN, GPT, ...) should use the same block size as training.
    if accepts(model_name, "block_size"):
        model_config.setdefault("block_size", block_size)

    # 1. Data: text -> integers -> one long tensor -> train / validation parts.
    text = text if text is not None else load_tiny_shakespeare(data_dir)
    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_data, val_data = train_val_split(data)
    print(f"{len(text):,} characters, vocabulary of {tokenizer.vocab_size}, device {dev}")

    # 2. Model and optimizer.
    model = build_model(model_name, tokenizer.vocab_size, **model_config).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model {model_name!r} with {n_params:,} parameters, settings {model_config}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # 3. The training loop.
    history = []
    started = time.time()
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            splits = {"train": train_data, "val": val_data}
            losses = estimate_loss(model, splits, block_size, batch_size, eval_iters, dev)
            history.append({"step": step, **losses})
            train_loss, val_loss = losses["train"], losses["val"]
            print(f"step {step:5d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")
        if step == steps:
            break

        x, y = get_batch(train_data, block_size, batch_size, dev)
        _, loss = model(x, y)  # forward
        optimizer.zero_grad(set_to_none=True)  # forget the gradients from the previous step
        loss.backward()  # backward: compute new gradients
        if grad_clip is not None:
            # Cap the size of the gradients so one bad step can't blow up the weights.
            # Recurrent models need this: see docs/dl-concepts/04.
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()  # update the weights

    seconds = time.time() - started

    # 4. A sample, so you can see (and read!) what the model learned.
    first = "\n" if "\n" in tokenizer.stoi else text[0]  # start from a newline if there is one
    start = torch.tensor([tokenizer.encode(first)], device=dev)
    sample = tokenizer.decode(generate(model, start, max_new_tokens=300)[0].tolist())
    print("\n--- sample ---\n" + sample + "\n--------------")

    # 5. Save everything needed to use this model later (sampling, serving).
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "model_config": model_config,
            "tokenizer": tokenizer.to_json(),
            "state_dict": model.state_dict(),
        },
        out / f"{run_name}.pt",
    )
    metrics = {
        "run": run_name,
        "model": model_name,
        "model_config": model_config,
        "parameters": n_params,
        "steps": steps,
        "batch_size": batch_size,
        "block_size": block_size,
        "lr": lr,
        "grad_clip": grad_clip,
        "seconds": round(seconds, 1),
        "final_train_loss": history[-1]["train"],
        "final_val_loss": history[-1]["val"],
        "history": history,
        "sample": sample,
    }
    (out / f"{run_name}.metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved {out / (run_name + '.pt')} in {seconds:.0f}s")
    return metrics


def parse_setting(text: str) -> tuple[str, object]:
    """Turn "hidden_size=256" into ("hidden_size", 256). Numbers become int or float."""
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    key, value = text.split("=", 1)
    for convert in (int, float):
        try:
            return key, convert(value)
        except ValueError:
            pass
    return key, value


def main() -> None:
    p = argparse.ArgumentParser(description="Train a language model on TinyShakespeare.")
    p.add_argument("--model", default="bigram", choices=list(MODELS))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--eval-iters", type=int, default=200)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--grad-clip", type=float, default=None, help="max gradient norm, e.g. 1.0")
    p.add_argument("--name", default=None, help="name for the saved files (default: the model)")
    p.add_argument(
        "--set",
        dest="settings",
        type=parse_setting,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="a model setting, e.g. --set hidden_size=256 --set impl=torch",
    )
    a = p.parse_args()
    train(
        model_name=a.model,
        steps=a.steps,
        batch_size=a.batch_size,
        block_size=a.block_size,
        lr=a.lr,
        eval_every=a.eval_every,
        eval_iters=a.eval_iters,
        device=a.device,
        seed=a.seed,
        out_dir=a.out_dir,
        model_config=dict(a.settings),
        grad_clip=a.grad_clip,
        run_name=a.name,
    )


if __name__ == "__main__":
    main()
