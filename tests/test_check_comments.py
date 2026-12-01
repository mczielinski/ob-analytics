"""The comment check counts comments, passes directives, and only ratchets down."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import check_comments


def test_a_comment_on_its_own_line_and_one_after_code_are_both_counted() -> None:
    source = "# why\nx = 1  # what\n"
    assert check_comments.comments(source) == [(1, "# why"), (2, "# what")]


def test_a_hash_inside_a_string_is_not_a_comment() -> None:
    assert check_comments.comments('x = "# not one"\n') == []


@pytest.mark.parametrize(
    "line",
    [
        "x = f()  # noqa: BLE001 -- the reason it is safe",
        "x = f()  # type: ignore[arg-type]",
        "x = f()  # ty: ignore[unknown-argument]",
        "x = f()  # pragma: no cover",
        "# fmt: off",
        "# ruff: noqa: E402",
    ],
)
def test_a_directive_to_a_tool_is_not_counted(line: str) -> None:
    assert check_comments.comments(line + "\n") == []


def test_a_shebang_passes_on_the_first_line_only() -> None:
    assert check_comments.comments("#!/usr/bin/env python\n") == []
    assert check_comments.comments("x = 1\n#!/usr/bin/env python\n") == [
        (2, "#!/usr/bin/env python")
    ]


def test_a_file_over_its_count_and_a_new_file_with_a_comment_are_reported() -> None:
    over, under = check_comments.compare({"a.py": 3, "new.py": 1}, {"a.py": 2})
    assert over == ["a.py: 3 comments, 2 allowed", "new.py: 1 comments, 0 allowed"]
    assert under == []


def test_a_file_under_its_count_must_have_the_count_lowered() -> None:
    over, under = check_comments.compare({"a.py": 1}, {"a.py": 2, "gone.py": 4})
    assert over == []
    assert under == [
        "a.py: 1 comments, 2 recorded",
        "gone.py: 0 comments, 4 recorded",
    ]


def test_update_refuses_to_raise_a_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = tmp_path / "baseline.json"
    check_comments.write_baseline(baseline, {"a.py": 1})
    monkeypatch.setattr(check_comments, "BASELINE", baseline)
    monkeypatch.setattr(check_comments, "count_comments", lambda root: {"a.py": 2})
    assert check_comments.main(["--update"]) == 1
    assert check_comments.load_baseline(baseline) == {"a.py": 1}


def test_update_lowers_a_count_and_drops_a_file_with_no_comments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = tmp_path / "baseline.json"
    check_comments.write_baseline(baseline, {"a.py": 3, "b.py": 2})
    monkeypatch.setattr(check_comments, "BASELINE", baseline)
    monkeypatch.setattr(check_comments, "count_comments", lambda root: {"a.py": 1})
    assert check_comments.main([]) == 1
    assert check_comments.main(["--update"]) == 0
    assert check_comments.load_baseline(baseline) == {"a.py": 1}
    assert check_comments.main([]) == 0


def test_the_repository_matches_its_recorded_counts() -> None:
    counts = check_comments.count_comments(check_comments.ROOT)
    baseline = check_comments.load_baseline(check_comments.BASELINE)
    assert check_comments.compare(counts, baseline) == ([], [])
