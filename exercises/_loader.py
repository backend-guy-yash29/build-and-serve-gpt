"""Lets the exercise tests check either YOUR code or the reference solution.

uv run pytest exercises/phase1_bigram          # tests your code (the files you edit)
EXERCISES_USE_SOLUTION=1 uv run pytest exercises   # tests the reference solutions (used by CI)
"""

import importlib
import os


def load(phase: str, module: str):
    if os.environ.get("EXERCISES_USE_SOLUTION") == "1":
        return importlib.import_module(f"exercises.{phase}.solution.{module}")
    return importlib.import_module(f"exercises.{phase}.{module}")
