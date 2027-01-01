"""Check for Markdown rewrites and macros rejected by GitHub's math renderer."""

import re
from pathlib import Path

# Skip code samples (including shell variables). Match display math first.
SPANS = re.compile(r"```.*?```|`[^`\n]*`|\$\$.*?\$\$|\$[^$\n]+\$", re.DOTALL)
# GitHub double-escapes inline comparisons and strips backslashes from
# punctuation before math rendering, even in display equations.
ESCAPES = re.compile(r"\\[|,#{}]")
# GitHub's math-renderer element rejects these before TeX parsing.
BLOCKED_MACROS = (
    "DeclareMathOperator", "DeclarePairedDelimiters", "renewtagform", "newtagform",
    "colorbox", "fcolorbox", "hphantom", "vphantom", "phantom", "operatorname",
    "Newextarrow", "definecolor", "mathchoice", "unicode", "mmlToken",
)


def check(path):
    text = path.read_text(encoding="utf-8")
    for match in SPANS.finditer(text):
        span = match.group()
        if not span.startswith("$"):
            continue
        line = text.count("\n", 0, match.start()) + 1
        for macro in BLOCKED_MACROS:
            if f"\\{macro}" in span:
                yield f"{path}:{line} GitHub does not allow \\{macro}"
        if ESCAPES.search(span) or (not span.startswith("$$") and re.search("[<>]", span)):
            yield f"{path}:{line} GitHub rewrites math punctuation in {span}"


if __name__ == "__main__":
    errors = [error for path in sorted(Path("docs").rglob("*.md")) for error in check(path)]
    if errors:
        raise SystemExit("\n".join(errors))
