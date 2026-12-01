"""Fail when a Python file gains a comment.

The code in ``ob_analytics/``, ``scripts/`` and ``tests/`` carries no comments.
A name, a docstring or a test says what the code does; an ADR in ``adr/`` says
why a decision was made.

Comments written before the rule are counted per file in
``scripts/comment_baseline.json``. The check fails when a file holds more
comments than its count, and also when it holds fewer, so the count is lowered
in the same change that removes a comment and can never rise again.

A directive is not a comment: ``noqa``, ``type:``, ``ty:``, ``pragma:``,
``fmt:``, ``ruff:`` and a ``#!`` first line pass, with any reason written
after them. The tutorial sources under ``docs/`` are notebooks whose comments
are the text of the page, so they are not checked.

Usage::

    python scripts/check_comments.py            # check
    python scripts/check_comments.py --update   # lower the counts
    python scripts/check_comments.py --list ob_analytics/depth.py
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("comment_baseline.json")
CHECKED = ("ob_analytics/*.py", "scripts/*.py", "tests/*.py")
DIRECTIVE = re.compile(r"#\s*(noqa\b|type:|ty:|pragma:|fmt:|ruff:)")


def is_directive(text: str, line: int) -> bool:
    """Return whether the comment *text* on *line* is an instruction to a tool."""
    return bool(DIRECTIVE.match(text)) or (line == 1 and text.startswith("#!"))


def comments(source: str) -> list[tuple[int, str]]:
    """Return ``(line, text)`` of each comment in *source* that is not a directive."""
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [
        (token.start[0], token.string)
        for token in tokens
        if token.type == tokenize.COMMENT
        and not is_directive(token.string, token.start[0])
    ]


def tracked_files(root: Path) -> list[str]:
    """Return the checked Python files git tracks under *root*, as posix paths."""
    listed = subprocess.run(
        ["git", "ls-files", "--", *CHECKED],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return sorted(name for name in listed.stdout.splitlines() if (root / name).exists())


def count_comments(root: Path) -> dict[str, int]:
    """Return the number of comments in each checked file that has any."""
    counts: dict[str, int] = {}
    for name in tracked_files(root):
        found = len(comments((root / name).read_text(encoding="utf-8")))
        if found:
            counts[name] = found
    return counts


def compare(
    counts: dict[str, int], baseline: dict[str, int]
) -> tuple[list[str], list[str]]:
    """Return the messages for files over their count, and for files under it."""
    over = [
        f"{name}: {counts[name]} comments, {baseline.get(name, 0)} allowed"
        for name in sorted(counts)
        if counts[name] > baseline.get(name, 0)
    ]
    under = [
        f"{name}: {counts.get(name, 0)} comments, {baseline[name]} recorded"
        for name in sorted(baseline)
        if counts.get(name, 0) < baseline[name]
    ]
    return over, under


def load_baseline(path: Path) -> dict[str, int]:
    """Return the recorded counts, or none when *path* does not exist."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_baseline(path: Path, counts: dict[str, int]) -> None:
    """Write *counts* to *path*, sorted by file name."""
    text = json.dumps(dict(sorted(counts.items())), indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--update",
        action="store_true",
        help="lower the recorded counts to the current ones; never raises one",
    )
    parser.add_argument(
        "--init",
        action="store_true",
        help="record the current counts as they are; for the first run only",
    )
    parser.add_argument(
        "--list",
        metavar="FILE",
        help="print each comment in FILE with its line number, and stop",
    )
    args = parser.parse_args(argv)

    if args.list:
        source = (ROOT / args.list).read_text(encoding="utf-8")
        for line, text in comments(source):
            print(f"{args.list}:{line}: {text}")
        return 0

    counts = count_comments(ROOT)
    if args.init:
        write_baseline(BASELINE, counts)
        print(f"Recorded {sum(counts.values())} comments in {len(counts)} files.")
        return 0

    baseline = load_baseline(BASELINE)
    over, under = compare(counts, baseline)
    if over:
        print("Comments were added. Code in this repository has no comments:")
        print("\n".join(f"  {message}" for message in over))
        print(
            "Say it with a name, a docstring or a test, or record the decision "
            "in adr/.\nRun `python scripts/check_comments.py --list FILE` to "
            "see a file's comments."
        )
        return 1
    if args.update:
        write_baseline(BASELINE, counts)
        print(f"{sum(counts.values())} comments left in {len(counts)} files.")
        return 0
    if under:
        print("Comments were removed. Lower the recorded counts to match:")
        print("\n".join(f"  {message}" for message in under))
        print("Run `python scripts/check_comments.py --update` and commit the file.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
