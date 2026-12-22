#!/usr/bin/env python
"""Write the measured results into README.md, so no number is typed by hand.

python scripts/update_readme_results.py
"""

from __future__ import annotations

import sys

from medqa import config, summary, variance


def replace_block(text: str, name: str, block: str) -> str:
    """Swap what is between `<!-- NAME:BEGIN -->` and `<!-- NAME:END -->`."""
    begin, end = f"<!-- {name}:BEGIN -->", f"<!-- {name}:END -->"
    if begin not in text or end not in text:
        raise ValueError(f"README.md has no {name} block")
    head, rest = text.split(begin, 1)
    return f"{head}{begin}\n{block}\n{end}{rest.split(end, 1)[1]}"


def main() -> int:
    if not config.METRICS_PATH.exists():
        print("no results yet: run the notebook first")
        return 1
    readme = config.ROOT / "README.md"
    text = replace_block(readme.read_text(), "RESULTS", summary.markdown_table())
    text = replace_block(text, "VARIANCE", variance.markdown_table())
    readme.write_text(text)
    print(f"updated {readme}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
