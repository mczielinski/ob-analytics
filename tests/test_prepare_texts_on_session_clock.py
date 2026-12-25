"""A text that a prepare step writes reads the run's clock and names its zone.

Four texts hold a clock reading that no axis draws: the notice line of Depth
Bands, the time on the Level 1 quote card, the window in the Kyle's lambda
note and the tick labels of bars that are not cut by time.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text

from ob_analytics.bars import bars
from ob_analytics.depth import summarize_depth
from ob_analytics.flow_toxicity import KyleLambdaResult
from ob_analytics.visualization import plot, prepare
from ob_analytics.visualization._data import (
    bar_axis_label,
    l1_card_texts,
    prepare_bars_data,
    prepare_kyle_lambda_data,
)
from ob_analytics.visualization._labels import clock_reading, plot_words

NEW_YORK = "America/New_York"
OPEN_UTC = pd.Timestamp("2026-12-07 14:30:00", tz="UTC")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _depth_summary() -> pd.DataFrame:
    rows = [
        (0, "bid", 37, 100.0),
        (0, "bid", 36, 5000.0),
        (0, "ask", 38, 200.0),
        (0, "ask", 39, 3000.0),
        (10, "bid", 37, 0.0),
        (20, "bid", 37, 100.0),
    ]
    depth = pd.DataFrame(
        {
            "timestamp": [OPEN_UTC + pd.Timedelta(seconds=r[0]) for r in rows],
            "price": [r[2] for r in rows],
            "volume": [r[3] for r in rows],
            "direction": pd.Categorical([r[1] for r in rows], ["bid", "ask"]),
        }
    )
    summary = summarize_depth(depth, depth_bps=25)
    display = summary.astype({"best_bid_price": float, "best_ask_price": float})
    display[["best_bid_price", "best_ask_price"]] *= 0.01
    display.attrs["tick_size"] = 0.01
    return display


def _kyle_with_one_heavy_window() -> KyleLambdaResult:
    rng = np.random.default_rng(1)
    flow = np.r_[rng.normal(0, 1_000, 60), -155_000.0]
    delta = np.r_[2e-5 * flow[:60] + rng.normal(0, 0.01, 60), -0.4]
    table = pd.DataFrame(
        {
            "timestamp": OPEN_UTC + pd.to_timedelta(np.arange(61) * 300, unit="s"),
            "delta_price": delta,
            "signed_volume": flow,
        }
    )
    slope, _ = np.polyfit(flow, delta, 1)
    return KyleLambdaResult(
        lambda_=float(slope),
        t_stat=3.0,
        r_squared=0.5,
        n_windows=len(table),
        table=table,
        ci_low=float(slope) * 0.5,
        ci_high=float(slope) * 1.5,
    )


def _tick_bars() -> pd.DataFrame:
    trades = pd.DataFrame(
        {
            "timestamp": pd.date_range(OPEN_UTC, periods=12, freq="10s"),
            "price": np.linspace(100.0, 101.1, 12),
            "volume": 1.0,
            "direction": pd.Categorical(["buy", "sell"] * 6),
        }
    )
    return bars(trades, rule="tick", threshold=4)


class TestClockReading:
    def test_reads_utc_outside_a_run_with_a_zone(self) -> None:
        assert clock_reading(OPEN_UTC, "%H:%M") == "14:30"

    def test_reads_the_session_clock_inside_one(self) -> None:
        with plot_words(session_tz=NEW_YORK):
            assert clock_reading(OPEN_UTC, "%H:%M") == "09:30"

    def test_a_time_with_no_zone_is_read_as_utc(self) -> None:
        with plot_words(session_tz=NEW_YORK):
            assert clock_reading("2026-12-07 14:30:00", "%H:%M") == "09:30"

    def test_reads_the_summer_offset_in_summer(self) -> None:
        summer = pd.Timestamp("2026-07-07 13:30:00", tz="UTC")
        with plot_words(session_tz=NEW_YORK):
            assert clock_reading(summer, "%H:%M") == "09:30"

    def test_a_time_in_another_zone_is_the_same_instant(self) -> None:
        tokyo = OPEN_UTC.tz_convert("Asia/Tokyo")
        assert clock_reading(tokyo, "%H:%M") == "14:30"
        with plot_words(session_tz=NEW_YORK):
            assert clock_reading(tokyo, "%H:%M") == "09:30"


class TestDepthBandsNotice:
    def test_names_utc_without_a_session_zone(self) -> None:
        notice = prepare.depth_bands(_depth_summary())["notice"]
        assert notice.startswith("14:30:00 to 14:30:20 UTC (20 s)")

    def test_reads_and_names_the_session_clock(self) -> None:
        with plot_words(session_tz=NEW_YORK):
            notice = prepare.depth_bands(_depth_summary())["notice"]
        assert notice.startswith(f"09:30:00 to 09:30:20 {NEW_YORK} (20 s)")

    @pytest.mark.parametrize("backend", ("matplotlib", "plotly"))
    def test_both_backends_draw_the_same_notice(self, backend: str) -> None:
        with plot_words(session_tz=NEW_YORK):
            data = prepare.depth_bands(_depth_summary())
            fig = plot("depth_bands", backend=backend, **data)
        assert f"09:30:00 to 09:30:20 {NEW_YORK}" in _all_text(fig, backend)


class TestKyleNote:
    def test_names_utc_without_a_session_zone(self) -> None:
        note = prepare_kyle_lambda_data(_kyle_with_one_heavy_window())["note"]
        assert "the window at 2026-12-07 19:30 UTC (net volume" in note

    def test_reads_and_names_the_session_clock(self) -> None:
        with plot_words(session_tz=NEW_YORK):
            note = prepare_kyle_lambda_data(_kyle_with_one_heavy_window())["note"]
        assert f"the window at 2026-12-07 14:30 {NEW_YORK} (net volume" in note
        assert "UTC" not in note


class TestBarTickLabels:
    def test_reads_utc_without_a_session_zone(self) -> None:
        data = prepare_bars_data(_tick_bars())
        assert data["ticks"][1][0] == "14:30:30"
        assert data["x_label"].endswith("close time, UTC)")
        assert data["x_label"] == bar_axis_label()

    def test_reads_and_names_the_session_clock(self) -> None:
        with plot_words(session_tz=NEW_YORK):
            data = prepare_bars_data(_tick_bars())
        assert data["ticks"][1] == ["09:30:30", "09:31:10", "09:31:50"]
        assert data["x_label"].endswith(f"close time, {NEW_YORK})")

    def test_matplotlib_draws_the_labels_and_the_zone(self) -> None:
        with plot_words(session_tz=NEW_YORK):
            fig = plot("bars", **prepare_bars_data(_tick_bars()))
        axis = next(ax for ax in fig.axes if NEW_YORK in ax.get_xlabel())
        assert next(t.get_text() for t in axis.get_xticklabels()) == "09:30:30"

    def test_plotly_draws_the_labels_and_the_zone(self) -> None:
        with plot_words(session_tz=NEW_YORK):
            fig = plot("bars", backend="plotly", **prepare_bars_data(_tick_bars()))
        assert NEW_YORK in fig.layout.xaxis.title.text
        assert fig.layout.xaxis.ticktext[0] == "09:30:30"


class TestQuoteCardStamp:
    def test_names_utc_without_a_session_zone(self) -> None:
        texts = [t.text for t in l1_card_texts({"bid": 99.0, "at": OPEN_UTC})]
        assert "2026-12-07 14:30:00 UTC" in texts

    def test_a_time_in_another_zone_is_written_in_utc(self) -> None:
        at = OPEN_UTC.tz_convert("Asia/Tokyo")
        texts = [t.text for t in l1_card_texts({"bid": 99.0, "at": at})]
        assert "2026-12-07 14:30:00 UTC" in texts

    def test_a_time_given_as_text_gets_no_zone(self) -> None:
        with plot_words(session_tz=NEW_YORK):
            texts = [t.text for t in l1_card_texts({"bid": 99.0, "at": "at the close"})]
        assert "at the close" in texts

    @pytest.mark.parametrize("backend", ("matplotlib", "plotly"))
    def test_a_drawn_card_reads_and_names_the_session_clock(self, backend) -> None:
        fig = plot(
            "l1_ticker",
            backend=backend,
            session_tz=NEW_YORK,
            bid=99.0,
            ask=101.0,
            last=100.0,
            at=OPEN_UTC,
            symbol="TOY",
        )
        assert f"Level 1 quote · 2026-12-07 09:30:00 {NEW_YORK}" in _all_text(
            fig, backend
        )


def _all_text(fig, backend: str) -> str:
    if backend == "matplotlib":
        return "\n".join(t.get_text() for t in fig.findobj(Text))
    return json.dumps(fig.to_plotly_json(), ensure_ascii=False, default=str)
