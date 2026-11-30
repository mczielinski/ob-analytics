"""How the engine compiles its loops (#138, #580).

The depth replay and the queue replay share one helper, so both follow the
same rule for numba's disk cache.  The depth summary's tests
(``test_depth_engine.py``) and the queue tests (``test_queue.py``) check what
the loops compute.
"""

from __future__ import annotations

import ast
import pathlib
from typing import Any

import pytest

from ob_analytics import engine
from ob_analytics.engine import _compiled

_ENGINE_DIR = pathlib.Path(engine.__file__).parent


def test_compiles_without_the_disk_cache_when_it_cannot_write_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # numba raises RuntimeError at decoration when no cache folder can be
    # written, as in a read-only install with a read-only home folder.
    def njit(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("cache"):
            raise RuntimeError("cannot cache function: no locator available")
        (func,) = args
        return func

    monkeypatch.setattr(_compiled, "njit", njit)

    def add_one(x: int) -> int:
        return x + 1

    assert _compiled.compiled(add_one)(1) == 2


def test_both_replay_loops_are_in_the_engine_and_share_the_helper() -> None:
    # Only the shared helper calls numba itself; every module that compiles a
    # loop does it through that helper.
    callers = []
    for path in sorted(_ENGINE_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        imports = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        } | {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        if "numba" in imports:
            callers.append(path.name)
        if "ob_analytics.engine._compiled" in imports:
            callers.append(f"{path.name} via helper")
    assert callers == [
        "_compiled.py",
        "_depth_replay.py via helper",
        "_queue_replay.py via helper",
    ]
    assert not (_ENGINE_DIR.parent / "_depth_replay.py").exists()


def test_the_depth_replay_uncrosses_with_the_one_rule() -> None:
    # The crossed-touch rule is written once, in crossed_prefix_counts; the
    # depth replay calls it rather than walking the touch itself.  It sits in
    # the depth replay's own file, because numba's disk cache checks only the
    # file of the function it compiled for changes.
    path = _ENGINE_DIR / "_depth_replay.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    assert "crossed_prefix_counts" in {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    apply_row = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "apply_row"
    )
    called = {
        node.func.id
        for node in ast.walk(apply_row)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "crossed_prefix_counts" in called
    assert not [node for node in ast.walk(apply_row) if isinstance(node, ast.While)]
