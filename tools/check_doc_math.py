"""Catch Markdown transformations seen in GitHub's math renderer."""

import re
from pathlib import Path

# Skip code samples (including shell variables). Match display math first.
SPANS = re.compile(r"```.*?```|`[^`\n]*`|\$\$.*?\$\$|\$[^$\n]+\$", re.DOTALL)
# GitHub double-escapes inline comparisons and strips backslashes from
# punctuation before math rendering, even in display equations.
ESCAPES = re.compile(r"\\[|,#{}]")


def check(path):
    text = path.read_text(encoding="utf-8")
    for match in SPANS.finditer(text):
        span = match.group()
        if not span.startswith("$"):
            continue
        if ESCAPES.search(span) or (not span.startswith("$$") and re.search("[<>]", span)):
            line = text.count("\n", 0, match.start()) + 1
            yield f"{path}:{line} GitHub rewrites math punctuation in {span}"


if __name__ == "__main__":
    errors = [error for path in sorted(Path("docs").rglob("*.md")) for error in check(path)]
    if errors:
        raise SystemExit("\n".join(errors))
