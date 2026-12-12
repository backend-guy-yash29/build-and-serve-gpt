"""Run a doc's python examples and print what each one outputs.

Use it to paste REAL outputs into a doc (never guess them), or to check existing ones:

    uv run python scripts/show_doc_outputs.py docs/pytorch/02-tensors-basics.md

Examples in one doc share variables, in order, like notebook cells.
Examples whose first line is `# no-run` are skipped (as in tests/test_docs.py).
"""

import contextlib
import io
import re
import sys
from pathlib import Path

BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/show_doc_outputs.py <doc.md>")
    namespace: dict = {"__name__": "__doc_example__"}
    for i, code in enumerate(BLOCK.findall(Path(sys.argv[1]).read_text(encoding="utf-8")), 1):
        if code.lstrip().startswith("# no-run"):
            print(f"--- example {i}: skipped (# no-run)\n")
            continue
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(code, f"example {i}", "exec"), namespace)
        print(f"--- example {i} output:\n{buffer.getvalue()}")


if __name__ == "__main__":
    main()
