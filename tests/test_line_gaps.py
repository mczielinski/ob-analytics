"""Lines break at long gaps, and the hidden-liquidity marks cover the whole face."""

from __future__ import annotations

import warnings
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ob_analytics.flow_toxicity import trade_imbalance, vpin
from ob_analytics.visualization import _data, plot, prepare
from ob_analytics.visualization._thinning import (
    GAP_MIN_SHARE,
    GAP_MIN_TIME,
    GAP_STEPS,
    break_at_gaps,
    long_gaps,
)

DAY = pd.Timestamp("2026-11-10", tz="UTC")
CLOSE = DAY + pd.Timedelta(hours=1)
OPEN = DAY + pd.Timedelta(hours=9)


def _session_times(step: str = "20s") -> pd.DatetimeIndex:
    """Times of a market open 00:00 to 01:00 and 09:00 to 15:00, closed between."""
    early = pd.date_range(DAY, CLOSE, freq=step)
    late = pd.date_range(OPEN, DAY + pd.Timedelta(hours=15), freq=step)
    return pd.DatetimeIndex(early.append(late))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def trades() -> pd.DataFrame:
    times = _session_times()
    n = len(times)
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "timestamp": times,
            "price": 350.0 + np.cumsum(rng.normal(0, 0.02, n)).round(2),
            "volume": rng.integers(1, 200, n).astype(float),
            "direction": pd.Categorical(
                rng.choice(["buy", "sell"], n), categories=["buy", "sell"]
            ),
            "maker_event_id": np.arange(n),
            "taker_event_id": np.arange(n) + n,
        }
    )


@pytest.fixture
def depth_summary(trades: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": trades["timestamp"],
            "best_bid_price": trades["price"] - 0.01,
            "best_bid_vol": 100.0,
            "best_ask_price": trades["price"] + 0.01,
            "best_ask_vol": 100.0,
        }
    )


@pytest.fixture
def depth(trades: pd.DataFrame) -> pd.DataFrame:
    levels = [350.0, 350.5, 351.0]
    rows = [
        {"timestamp": t, "price": levels[i % 3], "volume": 10.0 + i % 7}
        for i, t in enumerate(trades["timestamp"])
    ]
    return pd.DataFrame(rows).assign(direction="bid")


@pytest.fixture
def events(trades: pd.DataFrame) -> pd.DataFrame:
    """One maker order per trade, placed five seconds before it filled."""
    n = len(trades)
    return pd.DataFrame(
        {
            "event_id": np.arange(n),
            "id": np.arange(n),
            "timestamp": trades["timestamp"] - pd.Timedelta(seconds=5),
            "price": trades["price"],
            "volume": trades["volume"],
            "direction": pd.Categorical(["bid"] * n, categories=["bid", "ask"]),
            "action": pd.Categorical(
                ["created"] * n,
                categories=["created", "changed", "deleted"],
                ordered=True,
            ),
        }
    )


def _crosses_the_night(times: Any, values: Any) -> bool:
    """Whether a line through the points is drawn between 01:00 and 09:00.

    It is when it joins a point before the night to one after it, or has a
    point in the night.
    """
    stamps = pd.DatetimeIndex(pd.to_datetime(np.asarray(times), utc=True))
    y = pd.to_numeric(pd.Series(np.asarray(values)), errors="coerce").to_numpy()
    drawn = ~np.isnan(y) & ~np.asarray(stamps.isna())
    edge = pd.Timedelta(minutes=5)
    before = np.asarray(stamps <= CLOSE + edge)
    after = np.asarray(stamps >= OPEN - edge)
    joined = drawn[:-1] & drawn[1:] & before[:-1] & after[1:]
    inside = drawn & ~before & ~after
    return bool(joined.any() or inside.any())


def _on_both_sides(times: Any, values: Any) -> bool:
    stamps = pd.DatetimeIndex(pd.to_datetime(np.asarray(times), utc=True))
    y = pd.to_numeric(pd.Series(np.asarray(values)), errors="coerce").to_numpy()
    drawn = ~np.isnan(y) & ~np.asarray(stamps.isna())
    return bool((drawn & (stamps <= CLOSE)).any() and (drawn & (stamps >= OPEN)).any())


class TestLongGaps:
    def test_a_closed_night_is_a_long_gap(self) -> None:
        gaps = long_gaps(_session_times())
        assert gaps == [(CLOSE, OPEN)]

    def test_the_times_need_not_be_in_order_or_whole(self) -> None:
        times = pd.Series(_session_times()).sample(frac=1.0, random_state=1)
        times = pd.concat([times, pd.Series([pd.NaT]).dt.tz_localize("UTC")])
        assert long_gaps(times) == [(CLOSE, OPEN)]

    def test_naive_times_give_naive_gaps(self) -> None:
        gaps = long_gaps(_session_times().tz_localize(None))
        assert gaps == [(CLOSE.tz_localize(None), OPEN.tz_localize(None))]

    def test_each_night_of_a_run_of_several_days_is_a_long_gap(self) -> None:
        days = [DAY + pd.Timedelta(days=d) for d in range(5)]
        times = pd.DatetimeIndex([])
        for day in days:
            times = times.append(
                pd.date_range(
                    day + pd.Timedelta(hours=14),
                    day + pd.Timedelta(hours=21),
                    freq="1h",
                )
            )
        assert len(long_gaps(pd.DatetimeIndex(times))) == 4

    def test_a_pause_under_ten_usual_gaps_is_not_long(self) -> None:
        """A window each 30 minutes: a pause of 8 windows stays, one of 12 breaks."""
        hours = [
            *np.arange(0, 20, 0.5),
            *np.arange(24, 44, 0.5),
            *np.arange(50, 70, 0.5),
        ]
        times = DAY + pd.to_timedelta(hours, unit="h")
        gaps = long_gaps(times)
        assert [(end - start) for start, end in gaps] == [pd.Timedelta(hours=6.5)]

    def test_a_market_that_trades_in_bursts_has_no_long_gap(self) -> None:
        """Ten bursts of eight fills, minutes apart: a thin market, open all the time."""
        rng = np.random.default_rng(3)
        starts = DAY + pd.to_timedelta(np.cumsum(rng.uniform(120, 240, 10)), unit="s")
        times = pd.DatetimeIndex(
            [s + pd.Timedelta(microseconds=20 * k) for s in starts for k in range(8)]
        )
        assert long_gaps(times) == []

    def test_a_gap_under_the_least_share_of_the_span_is_not_long(self) -> None:
        span = pd.Timedelta(minutes=GAP_STEPS)
        dense = pd.date_range(DAY, DAY + span, freq="1min")
        short = pd.Timedelta(minutes=GAP_MIN_SHARE * GAP_STEPS - 1)
        long = pd.Timedelta(minutes=GAP_MIN_SHARE * GAP_STEPS + 2)

        def with_hole(width: pd.Timedelta) -> pd.DatetimeIndex:
            start = DAY + pd.Timedelta(minutes=300)
            return dense[(dense <= start) | (dense >= start + width)]

        assert long_gaps(with_hole(short)) == []
        assert len(long_gaps(with_hole(long))) == 1

    def test_a_quote_that_stands_for_a_minute_is_not_a_gap(self) -> None:
        """A thin book: a change each second, then none for most of a minute."""
        busy = pd.date_range(DAY, DAY + pd.Timedelta(minutes=20), freq="1s")
        start = DAY + pd.Timedelta(minutes=8)

        def with_hole(width: pd.Timedelta) -> pd.DatetimeIndex:
            return busy[(busy <= start) | (busy >= start + width)]

        assert long_gaps(with_hole(GAP_MIN_TIME - pd.Timedelta(seconds=5))) == []
        assert len(long_gaps(with_hole(GAP_MIN_TIME + pd.Timedelta(seconds=5)))) == 1

    @pytest.mark.parametrize("count", [0, 1])
    def test_too_few_times_have_no_gap(self, count: int) -> None:
        assert long_gaps(_session_times()[:count]) == []

    def test_times_that_span_no_time_have_no_gap(self) -> None:
        assert long_gaps(pd.DatetimeIndex([DAY, DAY, DAY])) == []


class TestBreakAtGaps:
    def test_a_blank_row_stands_in_the_gap(self, trades: pd.DataFrame) -> None:
        line = trades[["timestamp", "price", "direction"]]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = break_at_gaps(line)
        assert len(out) == len(line) + 1
        blank = out[out["price"].isna()]
        assert blank["timestamp"].tolist() == [CLOSE]
        assert blank["direction"].isna().all()
        assert out["timestamp"].is_monotonic_increasing
        assert not _crosses_the_night(out["timestamp"], out["price"])
        assert out["timestamp"].dtype == line["timestamp"].dtype

    def test_a_frame_with_no_gap_comes_back_as_it_is(
        self, trades: pd.DataFrame
    ) -> None:
        early = trades[trades["timestamp"] <= CLOSE]
        assert break_at_gaps(early) is early
        assert break_at_gaps(early.iloc[:0]).empty

    def test_a_held_line_runs_level_to_the_gap_and_from_its_end(self) -> None:
        """The quote stood from 00:30; its table has rows to 01:00 and from 09:00."""
        line = pd.DataFrame(
            {
                "timestamp": [
                    DAY,
                    DAY + pd.Timedelta(minutes=30),
                    DAY + pd.Timedelta(hours=10),
                ],
                "mid": [350.0, 351.0, 352.0],
            }
        )
        out = break_at_gaps(line, clock=_session_times(), held=True)
        assert out["timestamp"].tolist() == [
            DAY,
            DAY + pd.Timedelta(minutes=30),
            CLOSE,
            CLOSE,
            OPEN,
            DAY + pd.Timedelta(hours=10),
        ]
        np.testing.assert_array_equal(
            out["mid"].to_numpy(), [350.0, 351.0, 351.0, np.nan, 351.0, 352.0]
        )

    def test_a_line_of_changes_does_not_break_while_its_table_has_rows(self) -> None:
        clock = pd.date_range(DAY, DAY + pd.Timedelta(hours=15), freq="20s")
        line = pd.DataFrame(
            {"timestamp": [DAY, DAY + pd.Timedelta(hours=10)], "mid": [350.0, 352.0]}
        )
        assert break_at_gaps(line, clock=clock, held=True) is line
        assert len(break_at_gaps(line)) == 2

    def test_rows_inside_a_gap_are_left_out(self) -> None:
        windows = pd.DataFrame(
            {"timestamp": pd.date_range(DAY, periods=180, freq="5min"), "mean": 1.0}
        )
        out = break_at_gaps(windows, clock=_session_times())
        inside = (out["timestamp"] > CLOSE) & (out["timestamp"] < OPEN)
        assert not inside.any()
        assert out["mean"].isna().sum() == 1

    def test_a_window_that_ends_after_the_gap_starts_at_its_end(self) -> None:
        clock = _session_times().append(
            pd.DatetimeIndex([OPEN + pd.Timedelta(seconds=7)])
        )
        clock = pd.DatetimeIndex(clock[(clock <= CLOSE) | (clock > OPEN)].sort_values())
        windows = pd.DataFrame(
            {"timestamp": pd.date_range(DAY, periods=180, freq="5min")}
        ).assign(mean=lambda d: np.arange(len(d), dtype=float))
        out = break_at_gaps(windows, clock=clock, window=pd.Timedelta("5min"))
        first_after = out[out["timestamp"] > CLOSE].iloc[0]
        assert first_after["timestamp"] == OPEN + pd.Timedelta(seconds=7)
        assert first_after["mean"] == 9 * 12

    def test_a_gap_before_the_line_starts_adds_no_row(self) -> None:
        line = pd.DataFrame(
            {"timestamp": [OPEN, OPEN + pd.Timedelta(hours=1)], "mid": [1.0, 2.0]}
        )
        out = break_at_gaps(line, clock=_session_times(), held=True)
        assert out["mid"].tolist() == [1.0, 2.0]


class TestPayloadsBreakAtTheNight:
    def test_trade_imbalance_price_line(self, trades: pd.DataFrame) -> None:
        data = prepare.trade_imbalance(trade_imbalance(trades, window="5min"), trades)
        line = data["trades"]
        assert _on_both_sides(line["timestamp"], line["price"])
        assert not _crosses_the_night(line["timestamp"], line["price"])

    def test_trade_imbalance_without_trades_has_no_line(
        self, trades: pd.DataFrame
    ) -> None:
        data = prepare.trade_imbalance(trade_imbalance(trades, window="5min"))
        assert data["trades"] is None

    def test_hidden_executions_price_line(
        self, events: pd.DataFrame, trades: pd.DataFrame
    ) -> None:
        line = prepare.hidden_executions(events, trades)["trades"]
        assert _on_both_sides(line["timestamp"], line["price"])
        assert not _crosses_the_night(line["timestamp"], line["price"])

    def test_vpin_rolling_line(self, trades: pd.DataFrame) -> None:
        result = vpin(trades, bucket_volume=2_000.0, n_buckets=5)
        data = prepare.vpin(result, min_trades=1)
        line = data["rolling"]
        assert _on_both_sides(line["timestamp"], line["vpin_avg"])
        assert not _crosses_the_night(line["timestamp"], line["vpin_avg"])
        assert len(data["vpin_df"]) == len(result.table)

    def test_spread_of_every_quote(self, depth_summary: pd.DataFrame) -> None:
        data = prepare.spread(depth_summary, time_bins=None)
        assert data["window"] is None
        assert _on_both_sides(data["timestamp"], data["spread"])
        assert not _crosses_the_night(data["timestamp"], data["spread"])

    def test_spread_per_window(self, depth_summary: pd.DataFrame) -> None:
        data = prepare.spread(depth_summary, time_bins=50)
        assert data["window"] is not None
        assert _on_both_sides(data["timestamp"], data["spread"])
        assert not _crosses_the_night(data["timestamp"], data["spread"])
        gap = np.isnan(data["spread"])
        assert gap.sum() == 1
        assert data["spread_min"][gap].tolist() == [0.0]
        assert data["spread_max"][gap].tolist() == [0.0]
        assert not np.isnan(data["spread_max"]).any()

    def test_l1_lines(self, trades: pd.DataFrame, depth_summary: pd.DataFrame) -> None:
        l1 = depth_summary.assign(last_price=trades["price"])
        data = prepare.l1_ticker(l1)
        for key in ("best_bid_price", "best_ask_price", "last_price"):
            assert _on_both_sides(data["timestamp"], data[key])
            assert not _crosses_the_night(data["timestamp"], data[key])
        assert _on_both_sides(data["last_held_time"], data["last_held_price"])
        assert not _crosses_the_night(data["last_held_time"], data["last_held_price"])

    def test_l1_line_holds_while_only_the_sizes_change(self) -> None:
        """The line has two points, but the table has a row every 20 seconds."""
        times = pd.date_range(DAY, DAY + pd.Timedelta(hours=15), freq="20s")
        l1 = pd.DataFrame(
            {
                "timestamp": times,
                "best_bid_price": 350.0,
                "best_ask_price": 350.02,
                "last_price": 350.01,
                "best_bid_vol": np.arange(len(times), dtype=float),
            }
        )
        data = prepare.l1_ticker(l1)
        assert not np.isnan(data["best_bid_price"]).any()

    def test_depth_heatmap_mid_line(
        self, depth: pd.DataFrame, depth_summary: pd.DataFrame
    ) -> None:
        data = prepare.depth_heatmap(depth, spread=depth_summary)
        line = data["spread"]
        assert _on_both_sides(line["timestamp"], line["midprice"])
        assert not _crosses_the_night(line["timestamp"], line["midprice"])

    def test_trade_tape_l2_reference_line(
        self, trades: pd.DataFrame, depth_summary: pd.DataFrame
    ) -> None:
        for spread in (None, depth_summary):
            line = _data.prepare_trade_tape_l2_data(trades, spread)["mid_line"]
            assert _on_both_sides(line["timestamp"], line["mid"])
            assert not _crosses_the_night(line["timestamp"], line["mid"])

    def test_trade_tape_l3_reference_line(
        self, events: pd.DataFrame, trades: pd.DataFrame
    ) -> None:
        line = _data.prepare_trade_tape_l3_data(events, trades)["mid_line"]
        assert _on_both_sides(line["timestamp"], line["mid"])
        assert not _crosses_the_night(line["timestamp"], line["mid"])


def _drawn_lines(fig: Any, backend: str) -> list[tuple[Any, Any]]:
    """The x and y values of every line a figure draws."""
    if backend == "matplotlib":
        lines = []
        for ax in fig.axes:
            for line in ax.lines:
                x = np.asarray(ax.convert_xunits(line.get_xdata()), dtype=float)
                if len(x) > 2:
                    days = pd.to_timedelta(x, unit="D")
                    lines.append(
                        (pd.Timestamp(mdates.get_epoch()) + days, line.get_ydata())
                    )
        return lines
    if backend == "plotly":
        return [
            (trace.x, trace.y)
            for trace in fig.data
            if "lines" in (getattr(trace, "mode", None) or "")
            and len(trace.x) > 2
            and (trace.line.width is None or trace.line.width > 0)
        ]
    from bokeh.models import Line, Step

    lines = []
    for renderer in fig.renderers:
        glyph = renderer.glyph
        if isinstance(glyph, Line | Step):
            source = renderer.data_source.data
            x = pd.Series(source[glyph.x])
            if pd.api.types.is_numeric_dtype(x):
                x = pd.to_datetime(x, unit="ms")
            if len(x) > 2:
                lines.append((x, source[glyph.y]))
    return lines


def _faces(
    trades: pd.DataFrame,
    depth: pd.DataFrame,
    depth_summary: pd.DataFrame,
    events: pd.DataFrame,
) -> dict[tuple[str, str | None], dict]:
    l1 = depth_summary.assign(last_price=trades["price"])
    return {
        ("trade_imbalance", None): prepare.trade_imbalance(
            trade_imbalance(trades, window="5min"), trades
        ),
        ("hidden_executions", "L3"): prepare.hidden_executions(events, trades),
        ("vpin", None): prepare.vpin(
            vpin(trades, bucket_volume=2_000.0, n_buckets=5), min_trades=1
        ),
        ("spread", "L2"): prepare.spread(depth_summary, time_bins=50),
        ("l1_ticker", None): prepare.l1_ticker(l1),
        ("depth_heatmap", "L2"): prepare.depth_heatmap(depth, spread=depth_summary),
        ("trade_tape", "L2"): _data.prepare_trade_tape_l2_data(trades, depth_summary),
        ("trade_tape", "L3"): _data.prepare_trade_tape_l3_data(events, trades),
    }


BACKENDS = {
    "trade_imbalance": ("matplotlib", "plotly"),
    "hidden_executions": ("matplotlib", "plotly"),
    "vpin": ("matplotlib", "plotly"),
    "spread": ("matplotlib", "plotly", "bokeh"),
    "l1_ticker": ("matplotlib", "plotly"),
    "depth_heatmap": ("matplotlib", "plotly", "bokeh"),
    "trade_tape": ("matplotlib", "plotly", "bokeh"),
}

DRAWN = [
    (concept, level, backend)
    for concept, level in (
        ("trade_imbalance", None),
        ("hidden_executions", "L3"),
        ("vpin", None),
        ("spread", "L2"),
        ("l1_ticker", None),
        ("depth_heatmap", "L2"),
        ("trade_tape", "L2"),
        ("trade_tape", "L3"),
    )
    for backend in BACKENDS[concept]
]

LEVEL_LINES = {"vpin": 1, "trade_imbalance": 1}
"""Lines that are not data through time, per concept: the VPIN alert level
and the zero line of the trade imbalance run from end to end of the axis."""


@pytest.mark.parametrize(("concept", "level", "backend"), DRAWN)
def test_no_drawn_line_joins_across_the_night(
    concept: str,
    level: str | None,
    backend: str,
    trades: pd.DataFrame,
    depth: pd.DataFrame,
    depth_summary: pd.DataFrame,
    events: pd.DataFrame,
) -> None:
    pytest.importorskip(backend)
    payload = _faces(trades, depth, depth_summary, events)[concept, level]
    kwargs: dict[str, Any] = {} if level is None else {"level": level}
    fig = plot(concept, backend=backend, **kwargs, **payload)
    lines = _drawn_lines(fig, backend)
    crossing = [line for line in lines if _crosses_the_night(*line)]
    broken = [line for line in lines if _on_both_sides(*line) and line not in crossing]
    assert broken, "the face draws no line on both sides of the night"
    allowed = LEVEL_LINES.get(concept, 0) if backend != "matplotlib" else 0
    assert len(crossing) <= allowed
    for x, y in crossing:
        assert len(set(np.asarray(y, dtype=float))) == 1
