"""The table contracts match the frames the package returns (issue #499).

:data:`ob_analytics.schemas.TABLES` holds one contract per table.  These tests
run the bundled sample and check each table against its contract, and check
the two things built on the contracts: :func:`~ob_analytics.schemas.depth_bins`
and :func:`~ob_analytics.display.display_result`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ob_analytics import BookSnapshot, PipelineConfig, display_result
from ob_analytics.cost import transaction_costs
from ob_analytics.exceptions import ConfigError, UnknownNameError
from ob_analytics.schemas import (
    PRICE,
    SIZE,
    TABLES,
    TURNOVER,
    DepthBin,
    depth_bin_name,
    depth_bins,
)


@pytest.fixture(scope="module")
def tables(bundled_sample_result) -> dict[str, pd.DataFrame]:
    result = bundled_sample_result
    at = result.events["timestamp"].iloc[len(result.events) // 2]
    return {
        "events": result.events,
        "trades": result.trades,
        "depth": result.depth,
        "depth_summary": result.depth_summary,
        "lifecycles": result.lifecycles(),
        "queue": result.queue(),
        "book": result.book(at=at).bids,
        "bars": result.bars(),
        "costs": transaction_costs(result.trades, result.depth_summary),
    }


def test_every_table_has_a_contract(tables) -> None:
    assert set(tables) == set(TABLES)


@pytest.mark.parametrize("name", sorted(TABLES))
def test_table_matches_its_contract(tables, name: str) -> None:
    table = TABLES[name]
    frame = tables[name]
    unknown = [c for c in frame.columns if table.column(c) is None]
    assert not unknown, f"{name}: columns with no contract: {unknown}"
    missing = set(table.required) - set(frame.columns)
    assert not missing, f"{name}: required columns missing: {missing}"
    for column_name in frame.columns:
        column = table.column(column_name)
        assert column is not None
        if column.dtype != "object":
            assert frame[column_name].dtype == column.dtype, f"{name}.{column_name}"


@pytest.mark.parametrize("name", ["bars", "costs", "queue", "book"])
def test_fixed_tables_keep_the_contract_order(tables, name: str) -> None:
    assert tuple(tables[name].columns) == TABLES[name].names


def test_depth_bins_reads_side_and_distance() -> None:
    names = ["timestamp", "ask_vol50bps", "bid_vol100bps", "bid_vol25bps", "x_vol5bps"]
    assert depth_bins(names) == [
        DepthBin("bid_vol25bps", "bid", 25),
        DepthBin("bid_vol100bps", "bid", 100),
        DepthBin("ask_vol50bps", "ask", 50),
    ]
    assert depth_bins(names, "ask") == [DepthBin("ask_vol50bps", "ask", 50)]


def test_depth_bins_reads_back_the_engine_names(bundled_sample_result) -> None:
    summary = bundled_sample_result.depth_summary
    bins = depth_bins(summary.columns)
    assert [depth_bin_name(b.side, b.bps) for b in bins] == [b.column for b in bins]
    bid = [b.bps for b in bins if b.side == "bid"]
    assert bid == [b.bps for b in bins if b.side == "ask"]
    assert bid == sorted(bid) and len(bid) > 0


def test_display_result_converts_every_tagged_column(bundled_sample_result) -> None:
    raw = bundled_sample_result
    shown = display_result(raw)
    tick, lot = raw.config.tick_size, raw.config.lot_size
    for name in ("events", "trades", "depth", "depth_summary"):
        table = TABLES[name]
        before, after = getattr(raw, name), getattr(shown, name)
        for kind, step in ((PRICE, tick), (SIZE, lot)):
            for column in table.columns_of(before.columns, kind):
                assert after[column].dtype == np.float64, f"{name}.{column}"
                np.testing.assert_allclose(
                    after[column].to_numpy(), before[column].to_numpy() * step
                )
        others = [
            c
            for c in before.columns
            if c not in table.columns_of(before.columns, PRICE)
            and c not in table.columns_of(before.columns, SIZE)
        ]
        pd.testing.assert_frame_equal(after[others], before[others])


def test_display_result_is_idempotent(bundled_sample_result) -> None:
    shown = display_result(bundled_sample_result)
    again = display_result(shown)
    pd.testing.assert_frame_equal(again.depth_summary, shown.depth_summary)
    pd.testing.assert_frame_equal(again.events, shown.events)


def test_display_result_refuses_a_plain_object() -> None:
    with pytest.raises(TypeError, match="pipeline result"):
        display_result(object())


# ── One table at a time (#577) ───────────────────────────────────────


def _assert_converted(name: str, before: pd.DataFrame, after: pd.DataFrame, config):
    """Each price and size column of *before* scaled by its step in *after*."""
    table = TABLES[name]
    in_steps = {
        kind: any(
            pd.api.types.is_integer_dtype(before[c])
            for c in table.columns_of(before.columns, kind)
        )
        for kind in (PRICE, SIZE)
    }
    steps = {PRICE: config.tick_size, SIZE: config.lot_size}
    for kind, step in steps.items():
        for column in table.columns_of(before.columns, kind):
            assert after[column].dtype == np.float64, f"{name}.{column}"
            scale = step if in_steps[kind] else 1.0
            np.testing.assert_allclose(
                after[column].to_numpy(dtype=float),
                before[column].to_numpy(dtype=float) * scale,
                err_msg=f"{name}.{column}",
            )
    turnover = 1.0
    for kind, step in steps.items():
        turnover *= step if in_steps[kind] else 1.0
    for column in table.columns_of(before.columns, TURNOVER):
        np.testing.assert_allclose(
            after[column].to_numpy(), before[column].to_numpy() * turnover
        )
    tagged = {
        c
        for kind in (PRICE, SIZE, TURNOVER)
        for c in table.columns_of(before.columns, kind)
    }
    others = [c for c in before.columns if c not in tagged]
    pd.testing.assert_frame_equal(after[others], before[others])


@pytest.mark.parametrize("name", ["lifecycles", "queue", "bars", "costs"])
def test_display_result_converts_a_table_by_its_contract(
    tables, bundled_sample_result, name: str
) -> None:
    config = bundled_sample_result.config
    before = tables[name]
    after = display_result(before, table=name, config=config)
    _assert_converted(name, before, after, config)


def test_display_result_converts_the_vwap_of_bars_in_ticks(
    tables, bundled_sample_result
) -> None:
    # vwap is a float, but a float number of ticks while open and close are
    # integer ticks; it must move with them.
    config = bundled_sample_result.config
    bars = tables["bars"]
    assert bars["vwap"].dtype == np.float64
    shown = display_result(bars, table="bars", config=config)
    assert (shown["vwap"] >= shown["low"]).all()
    assert (shown["vwap"] <= shown["high"]).all()
    # turnover is a price times a size, so it moves with both steps.
    np.testing.assert_allclose(shown["turnover"] / shown["volume"], shown["vwap"])
    # The fraction of a tick in vwap survives the display rounding.
    np.testing.assert_allclose(
        shown["vwap"], bars["vwap"] * config.tick_size, rtol=1e-12
    )


def test_display_result_keeps_the_fraction_of_a_tick_in_vwap() -> None:
    # A low-priced instrument: rounding vwap to two decimals would be a large
    # relative error here.
    bars = pd.DataFrame(
        {"open": [100], "close": [101], "vwap": [100.37], "volume": [3]}
    )
    config = PipelineConfig(tick_size=0.01, lot_size=1.0)
    assert config.price_decimals == 2
    shown = display_result(bars, table="bars", config=config)
    assert shown["close"].iloc[0] == 1.01
    assert shown["vwap"].iloc[0] == pytest.approx(1.0037)


def test_bars_carry_the_steps_of_their_trades(tables) -> None:
    bars = tables["bars"]
    assert display_result(bars, table="bars")["close"].dtype == np.float64


def test_display_result_leaves_the_costs_unchanged(tables, bundled_sample_result):
    # The transaction costs are always in display units.
    costs = tables["costs"]
    shown = display_result(costs, table="costs", config=bundled_sample_result.config)
    assert shown is costs


def test_display_result_converts_a_book_snapshot(bundled_sample_result) -> None:
    result = bundled_sample_result
    at = result.events["timestamp"].iloc[len(result.events) // 2]
    book = result.book(at=at)
    shown = display_result(book, config=result.config)
    assert isinstance(shown, BookSnapshot)
    assert shown.timestamp == book.timestamp
    _assert_converted("book", book.bids, shown.bids, result.config)
    _assert_converted("book", book.asks, shown.asks, result.config)


def test_display_result_reads_the_steps_off_the_attrs() -> None:
    frame = pd.DataFrame({"price": [101, 102], "ahead_volume": [3, 4]})
    frame.attrs.update(tick_size=0.5, lot_size=0.25)
    shown = display_result(frame, table="queue")
    assert shown["price"].tolist() == [50.5, 51.0]
    assert shown["ahead_volume"].tolist() == [0.75, 1.0]


def test_display_result_needs_a_step_for_integer_columns() -> None:
    frame = pd.DataFrame({"price": [101, 102]})
    with pytest.raises(ConfigError, match="tick_size"):
        display_result(frame, table="queue")


def test_display_result_needs_the_table_name_for_a_frame() -> None:
    with pytest.raises(TypeError, match="table="):
        display_result(pd.DataFrame({"price": [1]}))
    with pytest.raises(UnknownNameError):
        display_result(pd.DataFrame({"price": [1]}), table="lifecycle")


def test_display_result_takes_no_table_name_for_a_result(bundled_sample_result):
    with pytest.raises(TypeError, match="table="):
        display_result(bundled_sample_result, table="events")


def test_result_display_is_display_result(bundled_sample_result) -> None:
    shown = bundled_sample_result.display()
    pd.testing.assert_frame_equal(
        shown.trades, display_result(bundled_sample_result).trades
    )
    assert bundled_sample_result.display() is shown
