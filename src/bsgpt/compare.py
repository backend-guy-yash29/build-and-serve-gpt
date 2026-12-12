"""Compare every trained model: a table of results from checkpoints/*.metrics.json.

uv run python -m bsgpt.compare
"""

import argparse
import json
import math
from pathlib import Path


def load_runs(out_dir: str = "checkpoints") -> list[dict]:
    runs = [json.loads(p.read_text()) for p in sorted(Path(out_dir).glob("*.metrics.json"))]
    return sorted(runs, key=lambda r: r["final_val_loss"], reverse=True)


def results_table(runs: list[dict]) -> str:
    lines = [
        "| Run | Model | Parameters | Val loss | Perplexity | Train time |",
        "|---|---|---|---|---|---|",
    ]
    for r in runs:
        val = r["final_val_loss"]
        name = r.get("run", r["model"])
        lines.append(
            f"| {name} | {r['model']} | {r['parameters']:,} | {val:.3f} "
            f"| {math.exp(val):.1f} | {r['seconds']:.0f} s |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Compare trained models.")
    p.add_argument("--out-dir", default="checkpoints")
    a = p.parse_args()
    runs = load_runs(a.out_dir)
    if not runs:
        print(f"No results in {a.out_dir}/ yet. Train a model first.")
        return
    print(results_table(runs))


if __name__ == "__main__":
    main()
