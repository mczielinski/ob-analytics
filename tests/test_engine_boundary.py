"""The order-book engine's boundary holds (issue #136).

Issue #136 asks for three things, and this module checks each one:

* the engine is **its own module** with a clear input and output, and imports
  no pandas;
* the layers above it reach it only through that interface, never into its
  internals;
* what crosses the boundary is the shared schema (issue #112) in array form —
  events in, book states, lifecycles, and queue positions out.

The import checks are static: they parse the engine's source rather than
importing it, because ``ob_analytics.engine`` cannot be imported without
``ob_analytics/__init__.py`` running first and pulling pandas in for the rest of
the library.  Parsing answers the question that actually matters — *what does
the engine's own code depend on* — and answers it for every module in the
package, not just the ones a given test happens to exercise.
"""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from ob_analytics import engine
from ob_analytics.engine import Action, Direction, OrderEvents, Outcome

_ENGINE_DIR = pathlib.Path(engine.__file__).parent
_PACKAGE_DIR = _ENGINE_DIR.parent

# Everything the engine is allowed to import.  numpy is its one third-party
# dependency for arrays, and numba compiles its rebuild loops (ADR 0003); the
# rest is the standard library plus the engine's own modules.
_ALLOWED_ROOTS = frozenset(
    {
        "__future__",
        "collections",
        "dataclasses",
        "enum",
        "heapq",
        "math",
        "numba",
        "numpy",
        "typing",
    }
)


def _imported_modules(path: pathlib.Path) -> set[str]:
    """Every module name *path* imports, absolute and relative alike."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # a relative import stays inside the package
                names.add("ob_analytics.engine")
            elif node.module:
                names.add(node.module)
    return names


def _engine_sources() -> list[pathlib.Path]:
    return sorted(_ENGINE_DIR.glob("*.py"))


class TestEngineIsSelfContained:
    """The engine depends on numpy, numba and itself, and on nothing else."""

    def test_the_package_has_sources_to_check(self) -> None:
        # Guard the gate: a glob that matched nothing would pass vacuously.
        assert len(_engine_sources()) >= 2

    @pytest.mark.parametrize("source", _engine_sources(), ids=lambda p: p.name)
    def test_imports_no_pandas(self, source: pathlib.Path) -> None:
        assert not [
            name
            for name in _imported_modules(source)
            if name == "pandas" or name.startswith("pandas.")
        ], f"{source.name} imports pandas; the engine must stay pandas-free"

    @pytest.mark.parametrize("source", _engine_sources(), ids=lambda p: p.name)
    def test_imports_only_numpy_numba_and_itself(self, source: pathlib.Path) -> None:
        for name in _imported_modules(source):
            root = name.split(".")[0]
            if name.startswith("ob_analytics"):
                assert name.startswith("ob_analytics.engine"), (
                    f"{source.name} imports {name}: the engine must not depend "
                    "on the layers above it"
                )
            else:
                assert root in _ALLOWED_ROOTS, (
                    f"{source.name} imports {name}, which is not on the "
                    f"engine's allowed list {sorted(_ALLOWED_ROOTS)}"
                )


class TestCallersUseTheInterface:
    """The layers above reach the engine only through its public interface."""

    @pytest.mark.parametrize(
        "module",
        [
            "book.py",
            "queue.py",
            "depth.py",
            "_engine_frames.py",
            "visualization/_data.py",
            "visualization/_data_common.py",
            "visualization/_data_depth.py",
            "visualization/_data_book.py",
            "visualization/_data_quotes.py",
            "visualization/_data_trades.py",
            "visualization/_data_measures.py",
            "visualization/_data_orders.py",
            "visualization/_data_events.py",
        ],
    )
    def test_no_reach_into_engine_internals(self, module: str) -> None:
        private = [
            name
            for name in _imported_modules(_PACKAGE_DIR / module)
            if name.startswith("ob_analytics.engine.")
        ]
        assert not private, (
            f"{module} imports {private}: use the ob_analytics.engine "
            "interface, not its private submodules"
        )

    def test_only_the_frame_faces_import_the_engine(self) -> None:
        # The rest of the library reaches the engine through the adapter, the
        # frame faces built on it, and the depth module, which drives the L2
        # book (#580); never directly.
        def imports_engine(path: pathlib.Path) -> bool:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif (
                    isinstance(node, ast.ImportFrom) and node.module and not node.level
                ):
                    names = [node.module]
                    names += [f"{node.module}.{alias.name}" for alias in node.names]
                else:
                    continue
                if any(
                    name == "ob_analytics.engine"
                    or name.startswith("ob_analytics.engine.")
                    for name in names
                ):
                    return True
            return False

        importers = sorted(
            path.relative_to(_PACKAGE_DIR).as_posix()
            for path in _PACKAGE_DIR.rglob("*.py")
            if _ENGINE_DIR not in path.parents and imports_engine(path)
        )
        assert importers == ["_engine_frames.py", "book.py", "depth.py", "queue.py"]

    def test_only_the_adapter_builds_engine_input(self) -> None:
        # One place in the library turns DataFrames into engine arrays.  If a
        # second appears, the conversion has started to spread and the
        # boundary will drift.
        builders = [
            path.name
            for path in sorted(_PACKAGE_DIR.rglob("*.py"))
            if _ENGINE_DIR not in path.parents
            and "OrderEvents(" in path.read_text(encoding="utf-8")
        ]
        assert builders == ["_engine_frames.py"]


def _stream() -> OrderEvents:
    """Two bids and an ask: one filled, one cancelled, one still resting."""
    second = 1_000_000_000
    return OrderEvents(
        #        A join  B join  A fill  C join  B cancel
        order_id=np.array([1, 2, 1, 3, 2], dtype=np.int64),
        timestamp=np.array([0, 1, 2, 3, 4], dtype=np.int64) * second,
        price=np.array([100, 100, 100, 101, 100], dtype=np.int64),
        volume=np.array([5.0, 3.0, 0.0, 7.0, 3.0], dtype=np.float64),
        direction=np.array(
            [Direction.BID, Direction.BID, Direction.BID, Direction.ASK, Direction.BID],
            dtype=np.int8,
        ),
        action=np.array(
            [
                Action.CREATED,
                Action.CREATED,
                Action.CHANGED,
                Action.CREATED,
                Action.DELETED,
            ],
            np.int8,
        ),
        fill=np.array([0.0, 0.0, 5.0, 0.0, 0.0], dtype=np.float64),
    )


class TestEngineInterface:
    """Arrays in, arrays out — no pandas object crosses the boundary."""

    def test_order_book_reports_rows_and_derived_columns(self) -> None:
        events = _stream()
        book = engine.order_book(events, at=events.timestamp[-1])

        # A filled and a cancelled order have left; only C is still resting.
        assert len(book.bids) == 0
        assert list(book.asks.row) == [3]
        assert events.order_id[book.asks.row].tolist() == [3]
        for array in (book.asks.row, book.asks.liquidity, book.asks.bps):
            assert isinstance(array, np.ndarray)
        assert book.asks.liquidity.tolist() == [7.0]
        assert book.asks.bps.tolist() == [0.0]  # the touch is its own reference

    def test_order_book_is_a_point_in_time(self) -> None:
        events = _stream()
        early = engine.order_book(events, at=events.timestamp[1])
        assert events.order_id[early.bids.row].tolist() == [1, 2]
        assert early.bids.liquidity.tolist() == [5.0, 8.0]

    def test_lifecycles_report_one_row_per_order(self) -> None:
        life = engine.order_lifecycles(_stream())
        assert life.order_id.tolist() == [1, 2, 3]
        assert life.created_row.tolist() == [0, 1, 3]
        assert life.filled_vol.tolist() == [5.0, 0.0, 0.0]
        assert life.outcome.tolist() == [
            Outcome.FILLED,
            Outcome.CANCELLED,
            Outcome.RESTING,
        ]

    def test_queue_positions_report_fifo_rank(self) -> None:
        positions = engine.queue_positions(_stream(), touch_only=False)
        # B joins behind A, then reaches the front once A fills.
        b_rows = positions.rank[np.isin(positions.row, [1, 4])]
        assert b_rows.tolist() == [2, 1]
        assert positions.action[-1] == Action.DELETED

    def test_queue_age_grid_snapshots_the_touch(self) -> None:
        events = _stream()
        grid = engine.queue_age_grid(
            events, side=Direction.BID, at=events.timestamp[[0, 1, 2]]
        )
        assert grid.max_rank == 2
        assert grid.ages.shape == (2, 3)
        assert grid.ages[0, 1] == 1.0  # A is a second old when B joins
        assert np.isnan(grid.ages[1, 0])  # nothing behind A yet

    def test_events_reject_ragged_columns(self) -> None:
        with pytest.raises(ValueError, match="unequal lengths"):
            OrderEvents(
                order_id=np.array([1, 2], dtype=np.int64),
                timestamp=np.array([0], dtype=np.int64),
                price=np.array([100], dtype=np.int64),
                volume=np.array([1.0], dtype=np.float64),
                direction=np.array([Direction.BID], dtype=np.int8),
                action=np.array([Action.CREATED], dtype=np.int8),
            )

    def test_filled_volume_is_exact_over_many_small_fills(self) -> None:
        # A large placement followed by many small fills is where a float
        # running total drifts in the last bits.  Sizes are integer lots
        # (issue #226), so the executed total is exact and the outcome derived
        # from it cannot wobble.  This test used to assert that the engine
        # reproduced a Kahan-compensated float sum; there is now nothing to
        # compensate, so it asserts the stronger property instead.
        second = 1_000_000_000
        n = 400
        small = np.full(n, 100_000, dtype=np.int64)  # 1e-3 on a 1e-8 lot grid
        placed = 100_000_000_000
        events = OrderEvents(
            order_id=np.full(n + 1, 1, dtype=np.int64),
            timestamp=np.arange(n + 1, dtype=np.int64) * second,
            price=np.full(n + 1, 100, dtype=np.int64),
            volume=np.r_[placed, placed - np.cumsum(small)],
            direction=np.full(n + 1, Direction.BID, dtype=np.int8),
            action=np.array([Action.CREATED] + [Action.CHANGED] * n, dtype=np.int8),
            fill=np.r_[0, small],
        )
        life = engine.order_lifecycles(events)

        assert life.filled_vol[0] == n * 100_000
        assert life.filled_vol.dtype == np.int64

    def test_fill_tolerance_no_longer_changes_an_integer_outcome(self) -> None:
        # The tolerance existed because a float fill could land a hair short of
        # the placed size.  On integer lots (issue #226) two distinct sizes
        # differ by at least one lot, so the default and a strict zero agree —
        # a short fill is short, and an exact one is filled.
        second = 1_000_000_000

        def lifecycle(fill_lots: int, **kwargs):
            events = OrderEvents(
                order_id=np.array([9, 9], dtype=np.int64),
                timestamp=np.array([0, 1], dtype=np.int64) * second,
                price=np.array([100, 100], dtype=np.int64),
                volume=np.array([1000, 0], dtype=np.int64),
                direction=np.full(2, Direction.BID, dtype=np.int8),
                action=np.array([Action.CREATED, Action.DELETED], dtype=np.int8),
                fill=np.array([0, fill_lots], dtype=np.int64),
            )
            return engine.order_lifecycles(events, **kwargs)

        one_lot_short = 999
        assert lifecycle(one_lot_short).outcome.tolist() == [Outcome.PARTIAL]
        assert lifecycle(one_lot_short, fill_tolerance=0.0).outcome.tolist() == [
            Outcome.PARTIAL
        ]
        assert lifecycle(1000).outcome.tolist() == [Outcome.FILLED]
        assert lifecycle(1000, fill_tolerance=0.0).outcome.tolist() == [Outcome.FILLED]

    def test_visible_rows_skip_hidden_orders(self) -> None:
        # The hidden-order rule lives on the input type, so the engine and any
        # caller sizing a window over the same stream cannot disagree.
        second = 1_000_000_000
        events = OrderEvents(
            order_id=np.array([7, 4, 7, 5], dtype=np.int64),
            timestamp=np.arange(4, dtype=np.int64) * second,
            price=np.full(4, 100, dtype=np.int64),
            volume=np.ones(4, dtype=np.float64),
            direction=np.array(
                [Direction.BID, Direction.BID, Direction.ASK, Direction.ASK], np.int8
            ),
            action=np.full(4, Action.CREATED, dtype=np.int8),
            is_hidden=np.array([True, False, True, False]),
        )
        assert events.visible().tolist() == [1, 3]
        assert events.visible(side=Direction.BID).tolist() == [1]
        assert events.visible(side=Direction.ASK).tolist() == [3]

    def test_the_adapter_marks_the_hidden_order_id(self) -> None:
        # The engine does not know which id is hidden; the frame adapter tells
        # it, from the schema's HIDDEN_ORDER_ID.
        import pandas as pd

        from ob_analytics._engine_frames import to_order_events
        from ob_analytics.schemas import HIDDEN_ORDER_ID

        frame = pd.DataFrame(
            {
                "id": [HIDDEN_ORDER_ID, 4, HIDDEN_ORDER_ID, 5],
                "timestamp": pd.date_range("2026-01-01", periods=4, freq="s", tz="UTC"),
                "price": [100, 100, 101, 101],
                "volume": [1, 1, 1, 1],
                "fill": [0, 0, 0, 0],
                "direction": ["bid", "bid", "ask", "ask"],
                "action": ["created"] * 4,
            }
        )
        events = to_order_events(frame)
        assert events.is_hidden is not None
        assert events.is_hidden.tolist() == [True, False, True, False]
        assert events.visible().tolist() == [1, 3]

    def test_visible_rows_skip_market_orders(self) -> None:
        # A market order never rests, so it never joins a queue.
        second = 1_000_000_000
        events = OrderEvents(
            order_id=np.array([4, 5, 6], dtype=np.int64),
            timestamp=np.arange(3, dtype=np.int64) * second,
            price=np.full(3, 100, dtype=np.int64),
            volume=np.ones(3, dtype=np.float64),
            direction=np.full(3, Direction.BID, dtype=np.int8),
            action=np.full(3, Action.CREATED, dtype=np.int8),
            is_market=np.array([False, True, False]),
        )
        assert events.visible().tolist() == [0, 2]
        assert events.visible(side=Direction.BID).tolist() == [0, 2]

    def test_codes_and_labels_cannot_drift(self) -> None:
        # The schema strings are derived from the code names, so there is no
        # second list to fall out of step.
        assert engine.DIRECTIONS == ("bid", "ask")
        assert engine.ACTIONS == ("created", "changed", "deleted")
        assert engine.OUTCOMES == ("resting", "filled", "partial", "cancelled")
        for vocabulary in (Direction, Action, Outcome):
            labels = vocabulary.labels()
            assert [labels[int(m)] for m in vocabulary] == [m.label for m in vocabulary]

    def test_lifecycles_need_the_fill_column(self) -> None:
        events = _stream()
        without_fill = OrderEvents(
            order_id=events.order_id,
            timestamp=events.timestamp,
            price=events.price,
            volume=events.volume,
            direction=events.direction,
            action=events.action,
        )
        with pytest.raises(ValueError, match="fill is required"):
            engine.order_lifecycles(without_fill)
