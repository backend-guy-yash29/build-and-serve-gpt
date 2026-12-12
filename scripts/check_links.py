"""Check that every relative link in the repo's markdown files points to a file that exists.

uv run python scripts/check_links.py
"""

import re
import sys
from pathlib import Path

LINK = re.compile(r"\]\(([^)]+)\)")
SKIP_DIRS = {".venv", ".git", "node_modules"}


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    broken = []
    for md in root.rglob("*.md"):
        if SKIP_DIRS & set(md.relative_to(root).parts):
            continue
        for link in LINK.findall(md.read_text(encoding="utf-8")):
            if link.startswith(("http://", "https://", "#", "mailto:")):
                continue
            if not (md.parent / link.split("#")[0]).exists():
                broken.append(f"{md.relative_to(root)} -> {link}")
    print("\n".join(broken) or "All links OK")
    sys.exit(1 if broken else 0)


if __name__ == "__main__":
    main()
