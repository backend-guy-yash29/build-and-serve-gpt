"""Run every ```python example in docs/ so the docs never go stale.

The examples in one doc run in order, sharing variables, like cells in a notebook.
Put `# no-run` on the first line of an example that should not be run
(for example one that shows an error on purpose).
"""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"
BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def doc_files():
    return sorted(p for p in DOCS.rglob("*.md") if BLOCK.search(p.read_text(encoding="utf-8")))


@pytest.mark.parametrize("path", doc_files(), ids=lambda p: str(p.relative_to(DOCS)))
def test_doc_examples_run(path, capsys):
    namespace: dict = {"__name__": "__doc_example__"}
    for i, code in enumerate(BLOCK.findall(path.read_text(encoding="utf-8")), start=1):
        if code.lstrip().startswith("# no-run"):
            continue
        try:
            exec(compile(code, f"{path.name} example {i}", "exec"), namespace)
        except Exception as e:  # pragma: no cover - the message is what matters
            pytest.fail(f"{path.name}, example {i} failed: {type(e).__name__}: {e}\n\n{code}")
