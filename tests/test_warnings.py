"""A warning from inside the package names the caller's file."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

from ob_analytics import _warnings
from ob_analytics._warnings import warn_at_caller
from ob_analytics.data import checked_version

THIS_FILE = str(Path(__file__).resolve())

pytestmark = pytest.mark.filterwarnings("default")


class Python311Sys:
    version_info = (3, 11, 0)

    def __getattr__(self, name: str):
        return getattr(sys, name)


def force_python_311(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_warnings, "sys", Python311Sys())


def caught(call) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        call()
    return record


def wrapped_once(path: Path) -> None:
    checked_version({}, path)


def wrapped_twice(path: Path) -> None:
    wrapped_once(path)


def test_warning_names_the_caller_through_package_helpers():
    record = caught(lambda: checked_version({}, Path("legacy.parquet")))
    assert [w.filename for w in record] == [THIS_FILE]


def test_warning_names_the_caller_through_wrapper_functions():
    record = caught(lambda: wrapped_twice(Path("legacy.parquet")))
    assert [w.filename for w in record] == [THIS_FILE]


def test_fallback_for_python_311_names_the_caller(monkeypatch):
    force_python_311(monkeypatch)
    record = caught(lambda: wrapped_twice(Path("legacy.parquet")))
    assert [w.filename for w in record] == [THIS_FILE]


def test_fallback_for_python_311_does_not_use_skip_file_prefixes(monkeypatch):
    force_python_311(monkeypatch)
    monkeypatch.setattr(
        _warnings,
        "_warn_by_prefix",
        lambda *args: pytest.fail("the prefix path ran on Python 3.11"),
    )
    record = caught(lambda: warn_at_caller("careful"))
    assert [w.filename for w in record] == [THIS_FILE]


@pytest.mark.skipif(sys.version_info < (3, 12), reason="needs skip_file_prefixes")
def test_prefix_path_names_the_caller():
    record = caught(lambda: _warnings._warn_by_prefix("careful", UserWarning))
    assert [w.filename for w in record] == [THIS_FILE]


def test_category_and_message_pass_through():
    record = caught(lambda: warn_at_caller("careful", DeprecationWarning))
    assert [(w.category, str(w.message)) for w in record] == [
        (DeprecationWarning, "careful")
    ]


def test_fallback_for_python_311_does_not_resolve_pseudo_filenames(monkeypatch):
    force_python_311(monkeypatch)
    monkeypatch.chdir(Path(_warnings.__file__).parent)
    code = compile("warn_at_caller('careful')", "<string>", "exec")
    record = caught(
        lambda: exec(code, {"warn_at_caller": warn_at_caller})  # noqa: S102
    )
    assert [w.filename for w in record] == ["<string>"]
