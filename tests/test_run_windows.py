"""Tests for ``Pipeline.run_windows``: one input, cut into time windows.

The claim under test is that a windowed run with the book carried across each
cut writes the same tables a single run gives, so cutting an input to bound
memory costs nothing in the output.  Each test compares against a single run
saved with ``save_data`` and read back with ``load_data``, because that is the
folder a windowed run is meant to be interchangeable with.
"""

from __future__ import annotations

import importlib.util
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from ob_analytics import Pipeline
from ob_analytics._windows import window_bounds
from ob_analytics.data import load_data, save_data
from ob_analytics.datasets import toy_l2_depth, toy_l2_trades
from ob_analytics.depth import DepthSummaryEngine, summarize_depth
from ob_analytics.depth_csv import DepthCsvWriter
from ob_analytics.exceptions import ConfigError
from ob_analytics.synth import SynthLoader, SynthTradeReader, generate_session


def _cuts(timestamps: pd.Series, *quantiles: float) -> list[pd.Timestamp]:
    """Cut times at the given quantiles of *timestamps*, on whole seconds."""
    ordered = timestamps.sort_values().reset_index(drop=True)
    return [ordered.iloc[int(q * (len(ordered) - 1))].floor("s") for q in quantiles]


def _saved_single_run(pipeline: Pipeline, path, dest) -> dict[str, pd.DataFrame]:
    result = pipeline.run(path)
    save_data(result.tables(), dest, config=result.config)
    return load_data(dest)


def _assert_tables_equal(
    single: dict[str, pd.DataFrame],
    windowed: dict[str, pd.DataFrame],
    *,
    skip_event_columns: tuple[str, ...] = (),
) -> None:
    assert sorted(windowed) == ["depth", "depth_summary", "events", "trades"]
    for name in ("trades", "depth", "depth_summary"):
        pd.testing.assert_frame_equal(windowed[name], single[name], obj=name)
    # A windowed run writes its events window by window, so compare them in
    # event_id order.
    a, b = (
        frame.drop(columns=list(skip_event_columns))
        .sort_values("event_id")
        .reset_index(drop=True)
        for frame in (single["events"], windowed["events"])
    )
    pd.testing.assert_frame_equal(b, a, obj="events")


@pytest.fixture(scope="module")
def synth_session():
    return generate_session(seed=7, duration=900.0)


def _synth_pipeline(session) -> Pipeline:
    return Pipeline(
        loader=SynthLoader(session),
        trade_reader=SynthTradeReader(session),
    )


def test_windowed_run_matches_a_single_run(synth_session, tmp_path):
    single = _saved_single_run(
        _synth_pipeline(synth_session), None, tmp_path / "single"
    )
    cuts = _cuts(single["events"]["timestamp"], 0.2, 0.5, 0.8)

    out = _synth_pipeline(synth_session).run_windows(None, cuts, tmp_path / "w")

    assert out == tmp_path / "w"
    _assert_tables_equal(single, load_data(out))


@pytest.fixture
def bitstamp_head(tmp_path, bitstamp_sample_dir):
    """The first minute of the bundled Bitstamp sample, as a capture."""
    orders = pd.read_csv(bitstamp_sample_dir / "orders.csv.gz")
    trades = pd.read_csv(bitstamp_sample_dir / "trades.csv")
    end = orders["timestamp"].min() + 60_000
    folder = tmp_path / "head"
    folder.mkdir()
    orders[orders["timestamp"] < end].to_csv(folder / "orders.csv", index=False)
    trades[trades["timestamp"] < end].to_csv(folder / "trades.csv", index=False)
    return folder / "orders.csv"


def test_bitstamp_windowed_run_matches_except_aggressiveness(tmp_path, bitstamp_head):
    # Bitstamp numbers its events by order, not by time, and aggressiveness
    # looks up the standing quote by event_id, so that one column can read a
    # quote from another window.  Everything else must match.
    single = _saved_single_run(Pipeline(), bitstamp_head, tmp_path / "single")
    assert len(single["trades"]) > 0
    cuts = _cuts(single["events"]["timestamp"], 0.5)

    out = Pipeline().run_windows(bitstamp_head, cuts, tmp_path / "w")

    _assert_tables_equal(
        single, load_data(out), skip_event_columns=("aggressiveness_bps",)
    )


def _refuse_whole_reads(monkeypatch, loader_cls) -> None:
    """Make *loader_cls* fail if a run reads its whole input."""

    def refuse(self, path):
        raise AssertionError("read the whole input")

    monkeypatch.setattr(loader_cls, "load", refuse)


def _only_the_tables(folder) -> None:
    """Check that a windowed run left only its four tables in *folder*."""
    assert sorted(p.name for p in folder.iterdir()) == [
        f"{name}.parquet" for name in ("depth", "depth_summary", "events", "trades")
    ]


def test_a_bitstamp_capture_read_a_window_at_a_time_matches_a_single_run(
    tmp_path, bitstamp_head, monkeypatch
):
    # Issue #569: the Bitstamp loader reads its file in parts, sorts the rows
    # by order and then by window on disk, and numbers each window's events
    # as a whole read does.  Small parts and groups make each step cut across
    # orders and windows.
    from ob_analytics.bitstamp import BitstampLoader

    single = _saved_single_run(Pipeline(), bitstamp_head, tmp_path / "single")
    cuts = _cuts(single["events"]["timestamp"], 0.2, 0.5, 0.8)
    monkeypatch.setattr(BitstampLoader, "read_size", 997)
    monkeypatch.setattr(BitstampLoader, "rows_per_group", 3000)
    _refuse_whole_reads(monkeypatch, BitstampLoader)

    out = Pipeline().run_windows(bitstamp_head, cuts, tmp_path / "w")

    _assert_tables_equal(
        single, load_data(out), skip_event_columns=("aggressiveness_bps",)
    )
    _only_the_tables(out)


def test_a_bitstamp_file_out_of_time_order_with_text_ids_matches(
    tmp_path, bitstamp_head, monkeypatch
):
    # The file need not be in time order: the loader sorts its rows on disk.
    # Text order ids (Independent Reserve and Kraken write UUID-like ids) go
    # through the order-type files as a hash of their text.
    from ob_analytics import PipelineConfig
    from ob_analytics.bitstamp import BitstampLoader

    orders = pd.read_csv(bitstamp_head)
    trades = pd.read_csv(bitstamp_head.parent / "trades.csv")
    orders["id"] = "o-" + orders["id"].astype(str)
    for column in ("buy_order_id", "sell_order_id"):
        trades[column] = "o-" + trades[column].astype(str)
    # The second half of the file first.  A full shuffle would also reorder
    # the rows of one instant, which sends some price levels below zero, and
    # a windowed run cannot match a single run's clamp at zero.
    half = len(orders) // 2
    orders = pd.concat([orders.iloc[half:], orders.iloc[:half]])
    folder = tmp_path / "text"
    folder.mkdir()
    orders.to_csv(folder / "orders.csv", index=False)
    trades.to_csv(folder / "trades.csv", index=False)
    path = folder / "orders.csv"
    config = PipelineConfig(track_sequence=True)

    single = _saved_single_run(Pipeline(config), path, tmp_path / "single")
    assert pd.api.types.is_string_dtype(single["events"]["id"])
    cuts = _cuts(single["events"]["timestamp"], 0.3, 0.6)
    monkeypatch.setattr(BitstampLoader, "read_size", 1500)
    monkeypatch.setattr(BitstampLoader, "rows_per_group", 4000)
    _refuse_whole_reads(monkeypatch, BitstampLoader)

    out = Pipeline(config).run_windows(path, cuts, tmp_path / "w")

    _assert_tables_equal(
        single, load_data(out), skip_event_columns=("aggressiveness_bps",)
    )


def test_two_text_ids_that_share_a_hash_stop_the_run(tmp_path, monkeypatch):
    # The order-type files key a text id by a 64-bit hash of its text.  Two
    # ids with one hash would merge two orders' facts and give wrong types,
    # so the run must stop instead.  Here two orders' ids share a hash, and
    # each order is in a different window.
    from ob_analytics import _windows
    from ob_analytics.analytics import _OrderFacts

    real = _windows._text_hash

    def colliding(texts):
        hashed = real(texts)
        hashed[texts == "B-2"] = real(np.array(["A-1"], dtype=object))[0]
        return hashed

    monkeypatch.setattr(_windows, "_text_hash", colliding)
    t0 = pd.Timestamp("2026-01-05", tz="UTC")
    events = pd.DataFrame(
        {
            "id": ["A-1", "A-1", "B-2", "B-2"],
            "timestamp": [t0 + pd.Timedelta(seconds=s) for s in (0, 1, 10, 11)],
            "price": [100, 100, 101, 101],
            "volume": [5, 5, 3, 3],
            "action": ["created", "deleted", "created", "deleted"],
            "direction": ["bid", "bid", "ask", "ask"],
            "event_id": [1, 2, 3, 4],
        }
    )
    files = _windows.OrderTypeFiles(tmp_path)
    for rows in (events.iloc[:2], events.iloc[2:]):
        files.add(_OrderFacts.of(rows, []))
    trades = pd.DataFrame({"maker_event_id": [], "taker_event_id": []})

    with pytest.raises(ConfigError, match="share one 64-bit hash"):
        files.decide(trades)


def test_text_ids_with_distinct_hashes_get_their_own_types(tmp_path):
    from ob_analytics import _windows
    from ob_analytics.analytics import _OrderFacts, set_order_types

    t0 = pd.Timestamp("2026-01-05", tz="UTC")
    events = pd.DataFrame(
        {
            "id": ["A-1", "A-1", "B-2", "B-2", "C-3"],
            "timestamp": [t0 + pd.Timedelta(seconds=s) for s in (0, 1, 10, 11, 12)],
            "price": [100, 100, 101, 101, 99],
            "volume": [5, 5, 3, 1, 2],
            "action": ["created", "deleted", "created", "deleted", "created"],
            "direction": ["bid", "bid", "ask", "ask", "bid"],
            "event_id": [1, 2, 3, 4, 5],
        }
    )
    trades = pd.DataFrame(
        {
            "maker_event_id": pd.array([], "Int64"),
            "taker_event_id": pd.array([], "Int64"),
        }
    )
    with pytest.warns(UserWarning, match="Could not classify"):
        expected = set_order_types(events, trades)["type"]
    files = _windows.OrderTypeFiles(tmp_path)
    parts = (events.iloc[:2], events.iloc[2:])
    for rows in parts:
        files.add(_OrderFacts.of(rows, []))
    with pytest.warns(UserWarning, match="Could not classify"):
        files.decide(trades)
    got = pd.concat([files.with_types(rows)["type"] for rows in parts])

    pd.testing.assert_series_equal(got, expected)


def test_without_carry_each_window_starts_from_an_empty_book(synth_session, tmp_path):
    single = _saved_single_run(
        _synth_pipeline(synth_session), None, tmp_path / "single"
    )
    cut = _cuts(single["events"]["timestamp"], 0.5)[0]

    out = _synth_pipeline(synth_session).run_windows(
        None, [cut], tmp_path / "w", carry=False
    )
    windowed = load_data(out)

    # Nothing changes before the cut.  After it the orders resting at the cut
    # are missing: their later changes reach no price level, and the book is
    # thinner than a single run's.
    single_summary, windowed_summary = (
        tables["depth_summary"] for tables in (single, windowed)
    )
    single_after = single_summary["timestamp"] >= cut
    windowed_after = windowed_summary["timestamp"] >= cut
    pd.testing.assert_frame_equal(
        windowed_summary.loc[~windowed_after], single_summary.loc[~single_after]
    )
    assert windowed_after.sum() < single_after.sum()
    volume = [c for c in single_summary.columns if "_vol" in c]
    assert (
        windowed_summary.loc[windowed_after, volume].iloc[0].sum()
        < single_summary.loc[single_after, volume].iloc[0].sum()
    )
    # Every row is still written once.
    assert len(windowed["events"]) == len(single["events"])
    assert len(windowed["trades"]) == len(single["trades"])


def test_order_type_files_give_the_types_a_single_run_gives(
    synth_session, tmp_path, monkeypatch
):
    # Issue #569: a windowed run decides the order types from files, one group
    # of orders at a time, so the values per order are not held for the whole
    # input.  Many small groups, and windows that cut across orders, must give
    # each row the type set_order_types gives over the whole input.
    from ob_analytics._windows import OrderTypeFiles
    from ob_analytics.analytics import (
        _named_event_ids,
        _OrderFacts,
        set_order_types,
    )

    result = _synth_pipeline(synth_session).run(None)
    events, trades = result.events.drop(columns="type"), result.trades
    # One order that left with less than it came with and was never changed:
    # the rule cannot tell its type.
    odd = events[events["action"] == "created"].iloc[[0]].copy()
    odd["id"], odd["event_id"] = -1, events["event_id"].max() + 1
    gone = odd.assign(action="deleted", volume=odd["volume"] - 1)
    gone["event_id"] += 1
    events = pd.concat([events, odd, gone], ignore_index=True)
    with pytest.warns(UserWarning, match="Could not classify") as whole_warnings:
        expected = set_order_types(events, trades)["type"]

    monkeypatch.setattr(OrderTypeFiles, "rows_per_group", 200)
    files = OrderTypeFiles(tmp_path)
    named = _named_event_ids(trades)
    chunks = [events.iloc[i : i + 1000] for i in range(0, len(events), 1000)]
    for chunk in chunks:
        files.add(_OrderFacts.of(chunk, named))
    with pytest.warns(UserWarning, match="Could not classify") as windowed_warnings:
        files.decide(trades)
    got = pd.concat([files.with_types(chunk)["type"] for chunk in chunks])

    assert len(list(tmp_path.glob("types-*.key"))) > 8
    assert len(windowed_warnings) == 1
    assert str(windowed_warnings[0].message) == str(whole_warnings[0].message)
    assert (got == "unknown").sum() == 2
    pd.testing.assert_series_equal(got, expected)


def test_a_window_with_no_rows_is_skipped(synth_session, tmp_path):
    single = _saved_single_run(
        _synth_pipeline(synth_session), None, tmp_path / "single"
    )
    first = single["events"]["timestamp"].min()
    # Two cuts before the data starts: the first two windows are empty.
    cuts = [first - pd.Timedelta(hours=2), first - pd.Timedelta(hours=1)]

    out = _synth_pipeline(synth_session).run_windows(None, cuts, tmp_path / "w")

    _assert_tables_equal(single, load_data(out))


@pytest.fixture
def toy_l2_dir(tmp_path):
    """The bundled toy L2 fixture, with the trades' sides left out.

    No sides, so the run has to classify every trade and the test covers the
    trade signs too.
    """
    trades = toy_l2_trades()
    trades["direction"] = pd.NA
    DepthCsvWriter().write({"depth": toy_l2_depth(), "trades": trades}, tmp_path)
    return tmp_path


def test_l2_windowed_run_matches_a_single_run(toy_l2_dir, tmp_path):
    single = _saved_single_run(
        Pipeline.from_source("depth_csv"), toy_l2_dir, tmp_path / "single"
    )
    assert single["trades"]["direction"].notna().all()
    cuts = _cuts(single["depth"]["timestamp"], 0.3, 0.7)

    out = Pipeline.from_source("depth_csv").run_windows(
        toy_l2_dir, cuts, tmp_path / "w"
    )

    _assert_tables_equal(single, load_data(out))


def test_an_l2_file_read_a_window_at_a_time_matches_a_single_run(
    tmp_path, bitstamp_head, monkeypatch
):
    # Issue #569: the L2 CSV loader reads its file in parts and sorts the rows
    # into one file per window, so a run holds one window of depth rows.  The
    # depth of a Bitstamp run makes a long L2 file; its rows are shuffled, so
    # the parts are not in time order, and the trades carry no side.
    from ob_analytics import PipelineConfig
    from ob_analytics.depth_csv import DepthCsvLoader, DepthCsvSource

    l3 = Pipeline().run(bitstamp_head)
    trades = l3.trades.assign(direction=pd.Series(pd.NA, index=l3.trades.index))
    folder = tmp_path / "l2"
    DepthCsvWriter().write({"depth": l3.depth, "trades": trades}, folder)
    rows = pd.read_csv(folder / "depth.csv")
    rows.sample(frac=1, random_state=3).to_csv(folder / "depth.csv", index=False)
    config = PipelineConfig(track_sequence=True)

    single = _saved_single_run(
        Pipeline(config, source=DepthCsvSource()), folder, tmp_path / "single"
    )
    cuts = _cuts(single["depth"]["timestamp"], 0.25, 0.5, 0.75)
    monkeypatch.setattr(DepthCsvLoader, "read_size", 499)
    _refuse_whole_reads(monkeypatch, DepthCsvLoader)

    out = Pipeline(config, source=DepthCsvSource()).run_windows(
        folder, cuts, tmp_path / "w"
    )

    _assert_tables_equal(single, load_data(out))
    _only_the_tables(out)


def test_l2_trades_at_a_book_instant_read_the_quote_before_it(tmp_path):
    # Each trade shares its instant with a depth row, which is the book after
    # it, and one cut falls on a trade's instant: its quote is the last row
    # of the window before.  The windowed run must read the same quotes.
    trades = toy_l2_trades()
    trades["timestamp"] = toy_l2_depth()["timestamp"].to_numpy()[[4, 5, 7, 8]]
    trades["direction"] = pd.NA
    DepthCsvWriter().write({"depth": toy_l2_depth(), "trades": trades}, tmp_path)
    single = _saved_single_run(
        Pipeline.from_source("depth_csv"), tmp_path, tmp_path / "single"
    )
    cuts = [trades["timestamp"].iloc[1]]

    out = Pipeline.from_source("depth_csv").run_windows(tmp_path, cuts, tmp_path / "w")

    _assert_tables_equal(single, load_data(out))


def test_without_carry_a_trade_reads_no_quote_from_an_earlier_window(tmp_path):
    # The book 98/100 (mid 99) stands from t=0.  Trades at 101 (t=1s), a buy
    # against that mid, and 100 (t=3s).  The second window starts at t=2s from
    # an empty book and has no quote until t=4s, so its trade has no quote and
    # takes the tick rule: a down-tick, a sell.  Read against the first
    # window's mid of 99, it would be a buy.
    t0 = toy_l2_depth()["timestamp"].iloc[0]
    depth = toy_l2_depth().iloc[:4].reset_index(drop=True)
    depth["timestamp"] = [t0, t0, t0 + pd.Timedelta(seconds=4), t0]
    depth["price"] = [98, 100, 98, 100]
    depth["direction"] = pd.Categorical(
        ["bid", "ask", "bid", "ask"], categories=["bid", "ask"], ordered=True
    )
    depth = depth.sort_values("timestamp", kind="stable").reset_index(drop=True)
    trades = toy_l2_trades().iloc[:2].reset_index(drop=True)
    trades["timestamp"] = [t0 + pd.Timedelta(seconds=s) for s in (1, 3)]
    trades["price"] = [101, 100]
    trades["direction"] = pd.NA
    DepthCsvWriter().write({"depth": depth, "trades": trades}, tmp_path)

    out = Pipeline.from_source("depth_csv").run_windows(
        tmp_path, [t0 + pd.Timedelta(seconds=2)], tmp_path / "w", carry=False
    )

    assert load_data(out)["trades"]["direction"].tolist() == ["buy", "sell"]


def test_summary_engine_carries_on_from_its_own_book():
    depth = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-05", periods=6, freq="s", tz="UTC"),
            "price": [100, 102, 99, 101, 100, 103],
            "volume": [5, 4, 3, 2, 0, 1],
            "direction": ["bid", "ask", "bid", "ask", "bid", "ask"],
        }
    )
    whole = summarize_depth(depth)

    engine = DepthSummaryEngine()
    parts = pd.concat(
        [engine.compute(depth.iloc[:3]), engine.compute(depth.iloc[3:])],
        ignore_index=True,
    )

    pd.testing.assert_frame_equal(parts, whole)


def test_bounds_cover_the_whole_input():
    bounds = window_bounds(["2026-01-05 10:00", "2026-01-05 11:00"])

    start = pd.Timestamp("2026-01-05 10:00", tz="UTC")
    end = pd.Timestamp("2026-01-05 11:00", tz="UTC")
    assert bounds == [(None, start), (start, end), (end, None)]


def test_bounds_keep_a_zone_they_are_given():
    (_, cut), _ = window_bounds(
        [pd.Timestamp("2026-01-05 10:00", tz="America/New_York")]
    )

    assert cut == pd.Timestamp("2026-01-05 15:00", tz="UTC")


@pytest.mark.parametrize(
    "boundaries",
    [[], ["2026-01-05 11:00", "2026-01-05 10:00"], ["2026-01-05", "2026-01-05"]],
)
def test_bounds_must_be_given_and_strictly_increase(boundaries):
    with pytest.raises(ConfigError):
        window_bounds(boundaries)


def test_databento_windowed_run_matches_a_single_run(tmp_path):
    from ob_analytics.databento import DatabentoSource
    from tests.test_databento import T0, mbo_frame, px

    records = [
        (10, "A", "B", px(100.00), 100),
        (11, "A", "B", px(100.10), 50),
        (20, "A", "A", px(100.30), 70),
        (21, "A", "A", px(100.40), 40),
        (10, "C", "B", px(100.00), 30),  # partial cancel -> 70 left
        # cut 1: orders 10, 11, 20 and 21 are carried
        (11, "C", "B", px(100.10), 20),  # partial cancel of a carried order
        (0, "T", "B", px(100.30), 25),
        (20, "F", "A", px(100.30), 25),
        (20, "M", "A", px(100.30), 45),  # the fill's book record
        (21, "M", "A", px(100.50), 40),  # a carried order moves
        (12, "A", "B", px(100.20), 60),
        (0, "T", "A", px(100.20), 60),
        (12, "F", "B", px(100.20), 60),
        (12, "C", "B", px(100.20), 60),
        (10, "C", "B", px(100.00), 70),  # a carried order leaves
        (0, "R", "N", 0, 0),  # clear: every resting order goes
        (11, "A", "A", px(100.60), 10),  # id 11 again, now on the ask side
        # cut 3: the new order 11 is carried, on its own side and price
        (13, "A", "B", px(100.15), 5),
        (11, "C", "A", px(100.60), 4),
        (14, "A", "B", px(100.10), 8),
        (0, "T", "A", px(100.15), 5),
        (13, "F", "B", px(100.15), 5),
        (13, "C", "B", px(100.15), 5),
    ]
    frame = mbo_frame(records)
    cuts = [pd.Timestamp(T0 + k * 1_000_000, tz="UTC") for k in (5, 11, 17)]

    single = _saved_single_run(
        Pipeline(source=DatabentoSource()), frame, tmp_path / "single"
    )
    out = Pipeline(source=DatabentoSource()).run_windows(frame, cuts, tmp_path / "w")

    _assert_tables_equal(single, load_data(out))


def test_a_loader_the_caller_passes_reads_the_whole_input(tmp_path, monkeypatch):
    # The source's trade reader may not read what such a loader keeps, so the
    # run cannot rely on it to build the trades of a windowed read.
    from ob_analytics.databento import DatabentoLoader, DatabentoSource
    from tests.test_databento import LIFECYCLE, T0, mbo_frame

    def refuse(self, path, windows, *, working=None):
        raise AssertionError("read one window at a time")

    monkeypatch.setattr(DatabentoLoader, "load_windows", refuse)
    frame = mbo_frame(LIFECYCLE)
    cut = pd.Timestamp(T0 + 3 * 1_000_000, tz="UTC")
    pipeline = Pipeline(source=DatabentoSource(), loader=DatabentoLoader())

    single = _saved_single_run(pipeline, frame, tmp_path / "single")
    out = pipeline.run_windows(frame, [cut], tmp_path / "w")

    _assert_tables_equal(single, load_data(out))


def _flagged_windows():
    """A Databento frame with one flagged record in each of its two windows."""
    from tests.test_databento import LIFECYCLE, T0, flag_one_record, mbo_frame

    frame = flag_one_record(flag_one_record(mbo_frame(LIFECYCLE), 1), 7)
    return frame, [pd.Timestamp(T0 + 3 * 1_000_000, tz="UTC")]


@pytest.mark.parametrize("caller_loader", [False, True], ids=["windowed", "whole"])
def test_the_audit_of_a_windowed_run_counts_flagged_records(tmp_path, caller_loader):
    # Issue #503: the count of records Databento flagged after a gap must
    # cover the whole run, whether the loader reads one window at a time or
    # the whole input.
    from ob_analytics.data import load_result
    from ob_analytics.databento import DatabentoLoader, DatabentoSource

    frame, cuts = _flagged_windows()
    loader = DatabentoLoader() if caller_loader else None
    pipeline = Pipeline(source=DatabentoSource(), loader=loader)
    with pytest.warns(UserWarning, match="F_MAYBE_BAD_BOOK"):
        out = pipeline.run_windows(frame, cuts, tmp_path / "w")

    summary = load_result(out).audit()

    assert summary.maybe_bad_book_records == 2
    assert [check.name for check in summary.warnings] == ["maybe_bad_book"]


requires_databento = pytest.mark.skipif(
    importlib.util.find_spec("databento") is None,
    reason="databento is an optional extra",
)


def _dbn_file(duration: float, path):
    """A synthetic session of *duration* seconds, written as a DBN MBO file."""
    from ob_analytics import PipelineConfig
    from ob_analytics.databento import DatabentoWriter
    from ob_analytics.synth import SynthConfig

    session = generate_session(
        SynthConfig(
            seed=11,
            duration=duration,
            lot_size=1.0,
            min_size=1.0,
            mean_size=5.0,
            volume_decimals=0,
        )
    )
    config = PipelineConfig(
        tick_size=0.01, lot_size=1.0, price_decimals=2, volume_decimals=0
    )
    result = Pipeline(
        config,
        loader=SynthLoader(session),
        trade_reader=SynthTradeReader(session),
    ).run(None)
    tables = {"events": result.events, "trades": result.trades}
    return DatabentoWriter(config).write(tables, path), result.events


@requires_databento
def test_a_databento_file_read_a_window_at_a_time_matches_a_single_run(
    tmp_path, monkeypatch
):
    from ob_analytics._windows import OrderTypeFiles
    from ob_analytics.databento import DatabentoLoader, DatabentoSource

    path, events = _dbn_file(300.0, tmp_path / "session.dbn")
    single = _saved_single_run(
        Pipeline(source=DatabentoSource()), path, tmp_path / "single"
    )
    # Read the file in parts much smaller than a window, so the windows cut
    # across parts as well as across orders, and decide the order types in
    # many groups of orders.
    monkeypatch.setattr(DatabentoLoader, "read_size", 997)
    monkeypatch.setattr(OrderTypeFiles, "rows_per_group", 500)
    cuts = _cuts(events["timestamp"], *(k / 10 for k in range(1, 10)))

    out = Pipeline(source=DatabentoSource()).run_windows(path, cuts, tmp_path / "w")

    _assert_tables_equal(single, load_data(out))


def _peak_mib(run) -> float:
    """The most memory Python held while *run* ran, in MiB."""
    tracemalloc.start()
    try:
        run()
        return tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()


@requires_databento
def test_a_databento_run_holds_one_window_of_events(tmp_path, monkeypatch):
    # A file four times as long, same window length: the whole-file run holds
    # four times as much, the windowed run grows by under half of that.  It
    # grows by its trade records and by what databento decodes at once: from
    # 0.92 that is 65,536 records however few are asked for, so all of a file.
    from ob_analytics import PipelineConfig
    from ob_analytics.databento import (
        DatabentoLoader,
        DatabentoSource,
        DatabentoTradeReader,
    )

    monkeypatch.setattr(DatabentoLoader, "read_size", 2500)
    config = PipelineConfig(tick_size=0.01, lot_size=1.0)

    def windowed(path, cuts):
        Pipeline(source=DatabentoSource()).run_windows(path, cuts, tmp_path / "w")

    def whole(path, cuts):
        # A loader the caller passes reads the whole file.
        loader = DatabentoLoader(config)
        trade_reader = DatabentoTradeReader(config, loader=loader)
        Pipeline(config, loader=loader, trade_reader=trade_reader).run_windows(
            path, cuts, tmp_path / "w"
        )

    # Memory tracing slows each run several times over, and the long file
    # costs the most.  Shorter files than these leave too little between the
    # windowed and the whole peak.
    short, long = 150.0, 600.0
    inputs = {}
    for duration in (short, long):
        path, events = _dbn_file(duration, tmp_path / f"{duration:.0f}.dbn")
        start = events["timestamp"].min()
        cuts = [start + pd.Timedelta(seconds=s) for s in range(75, int(duration), 75)]
        inputs[duration] = path, cuts
    # Once each first, so imports and caches are not counted.
    windowed(*inputs[short])
    whole(*inputs[short])
    peaks = {
        (name, duration): _peak_mib(lambda: run(*inputs[duration]))  # noqa: B023
        for duration in (short, long)
        for name, run in (("windowed", windowed), ("whole", whole))
    }

    whole_growth = peaks["whole", long] - peaks["whole", short]
    windowed_growth = peaks["windowed", long] - peaks["windowed", short]
    assert peaks["whole", long] > 3 * peaks["whole", short], peaks
    assert windowed_growth < whole_growth / 2, peaks


@requires_databento
def test_a_failed_databento_run_leaves_the_folder_as_it_was(tmp_path, monkeypatch):
    import ob_analytics.pipeline as pipeline_module
    from ob_analytics.databento import DatabentoSource

    path, events = _dbn_file(60.0, tmp_path / "session.dbn")
    out = tmp_path / "w"
    out.mkdir()
    (out / "events.parquet").write_bytes(b"earlier run")
    calls = []

    def fail_on_second_window(window, quotes):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("stopped part-way")
        return window.assign(aggressiveness_bps=0.0)

    monkeypatch.setattr(pipeline_module, "order_aggressiveness", fail_on_second_window)

    with pytest.raises(RuntimeError, match="part-way"):
        Pipeline(source=DatabentoSource()).run_windows(
            path, [events["timestamp"].median()], out
        )

    # The windows saved on the way are gone too.
    assert sorted(p.name for p in out.iterdir()) == ["events.parquet"]
    assert (out / "events.parquet").read_bytes() == b"earlier run"


def test_a_failed_run_leaves_the_folder_as_it_was(synth_session, tmp_path, monkeypatch):
    import ob_analytics.pipeline as pipeline_module

    out = tmp_path / "w"
    out.mkdir()
    (out / "events.parquet").write_bytes(b"earlier run")
    calls = []

    def fail_on_second_window(window, quotes):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("stopped part-way")
        return window.assign(aggressiveness_bps=0.0)

    monkeypatch.setattr(pipeline_module, "order_aggressiveness", fail_on_second_window)
    cut = synth_session.events["timestamp"].median()

    with pytest.raises(RuntimeError, match="part-way"):
        _synth_pipeline(synth_session).run_windows(None, [cut], out)

    assert sorted(p.name for p in out.iterdir()) == ["events.parquet"]
    assert (out / "events.parquet").read_bytes() == b"earlier run"


def test_a_run_deletes_the_working_folders_an_earlier_run_left(synth_session, tmp_path):
    out = tmp_path / "w"
    stale = out / ".run_windows-killed"
    stale.mkdir(parents=True)
    (stale / "events-0.parquet").write_bytes(b"left by a run stopped hard")
    keep = out / "notes"
    keep.mkdir()
    cut = synth_session.events["timestamp"].median()

    _synth_pipeline(synth_session).run_windows(None, [cut], out)

    assert sorted(p.name for p in out.iterdir()) == [
        "depth.parquet",
        "depth_summary.parquet",
        "events.parquet",
        "notes",
        "trades.parquet",
    ]


def test_a_failed_replace_leaves_the_folder_as_it_was(
    synth_session, tmp_path, monkeypatch
):
    # Issue #503: the windowed files are moved into place all or none.
    from pathlib import Path

    out = tmp_path / "w"
    out.mkdir()
    earlier = {
        name: f"earlier {name}".encode() for name in ("events", "depth", "trades")
    }
    for name, content in earlier.items():
        (out / f"{name}.parquet").write_bytes(content)
    replace = Path.replace

    def fail_on_trades(self, target):
        # ``trades`` is the last table the run writes, so the other three are
        # in place, one of them new, when its move fails.
        if Path(target).name == "trades.parquet":
            raise OSError("disk full")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_on_trades)
    cut = synth_session.events["timestamp"].median()

    with pytest.raises(OSError, match="disk full"):
        _synth_pipeline(synth_session).run_windows(None, [cut], out)

    assert sorted(p.name for p in out.iterdir()) == sorted(
        f"{name}.parquet" for name in earlier
    )
    for name, content in earlier.items():
        assert (out / f"{name}.parquet").read_bytes() == content


def test_every_table_must_be_written(tmp_path):
    from ob_analytics._windows import ParquetAppender

    with ParquetAppender(tmp_path, None) as out:
        out.write("events", pd.DataFrame({"a": [1]}))
        with pytest.raises(ConfigError, match="depth"):
            out.finish(("events", "depth"))

    assert list(tmp_path.iterdir()) == []


def test_a_column_empty_in_the_first_window_takes_its_type_from_the_run(tmp_path):
    from ob_analytics._windows import ParquetAppender

    whole = pd.DataFrame({"n": [1, 2], "code": [None, "A"]})
    with ParquetAppender(tmp_path, None) as out:
        out.write("events", whole.iloc[:1], like=whole)
        out.write("events", whole.iloc[1:], like=whole)
        out.finish(("events",))

    code = load_data(tmp_path)["events"]["code"]
    assert code.isna().tolist() == [True, False]
    assert code.iloc[1] == "A"


def test_one_boundary_can_be_given_on_its_own():
    assert len(window_bounds("2026-01-05 10:00")) == 2


def test_rows_with_no_time_fall_in_the_first_window():
    from ob_analytics._windows import window_positions

    times = pd.Series(
        [
            pd.Timestamp("2026-01-05 11:30", tz="UTC"),
            pd.NaT,
            pd.Timestamp("2026-01-05 09:00", tz="UTC"),
            pd.Timestamp("2026-01-05 10:00", tz="UTC"),
        ],
        dtype="datetime64[ns, UTC]",
    )
    windows = window_bounds(["2026-01-05 10:00", "2026-01-05 11:00"])

    positions = window_positions(times, windows)

    assert [p.tolist() for p in positions] == [[1, 2], [3], [0]]
