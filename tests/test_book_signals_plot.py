"""The Book Signals face: its price axis, its OBI panel and its legends."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ob_analytics.visualization import plot, prepare
from ob_analytics.visualization._data import (
    _book_signals_y_range,
    _obi_strip,
    _past_axis,
    stepped_band,
)

BACKENDS = ("matplotlib", "plotly", "bokeh")
OBI_TICKS = [-1.0, -0.5, 0.0, 0.5, 1.0]


def _summary(n: int = 2_000, far_rows: int = 2) -> pd.DataFrame:
    """A depth summary of *n* rows near 100 whose first *far_rows* quotes are far away.

    The bid size rises along the rows and the ask size falls, so the touch
    OBI climbs from -0.8 to +0.8.
    """
    step = np.arange(n)
    bid = 100.0 + 0.01 * (step % 50)
    ask = bid + 0.02
    bid[:far_rows] = 60.0
    ask[:far_rows] = 140.0
    bid_vol = np.linspace(1.0, 9.0, n)
    ask_vol = 10.0 - bid_vol
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-02 14:30", periods=n, freq="s"),
            "best_bid_price": bid,
            "best_bid_vol": bid_vol,
            "best_ask_price": ask,
            "best_ask_vol": ask_vol,
            "bid_vol25bps": bid_vol,
            "ask_vol25bps": ask_vol,
        }
    )


def _figure(backend: str, payload: dict[str, Any]) -> Any:
    if backend != "matplotlib":
        pytest.importorskip(backend)
    return plot("book_signals", backend=backend, **payload)


def _price_limits(backend: str, fig: Any) -> tuple[float, float]:
    if backend == "matplotlib":
        return fig.axes[0].get_ylim()
    if backend == "plotly":
        return tuple(fig.layout.yaxis.range)
    price = fig.children[0][0]
    return price.y_range.start, price.y_range.end


def _legend_labels(backend: str, fig: Any) -> set[str]:
    if backend == "matplotlib":
        return {
            text.get_text() for ax in fig.axes for text in ax.get_legend().get_texts()
        }
    if backend == "plotly":
        return {trace.name for trace in fig.data if trace.showlegend is not False}
    return {
        item.label.value
        for panel, _, _ in fig.children
        for legend in panel.legend
        for item in legend.items
    }


class TestPriceRange:
    def test_a_few_far_quotes_do_not_set_the_range(self) -> None:
        summary = _summary()
        y_range = _book_signals_y_range(
            summary["best_bid_price"].to_numpy(), summary["best_ask_price"].to_numpy()
        )
        assert y_range is not None
        low, high = y_range
        assert 99.0 < low <= 100.0
        assert 100.51 <= high < 101.5

    def test_a_series_with_no_far_quotes_keeps_its_full_range(self) -> None:
        summary = _summary(far_rows=0)
        bid = summary["best_bid_price"].to_numpy()
        ask = summary["best_ask_price"].to_numpy()
        assert _book_signals_y_range(bid, ask) == (bid.min(), ask.max())

    def test_a_one_tick_book_keeps_its_two_prices(self) -> None:
        bid, ask = np.full(500, 0.29), np.full(500, 0.30)
        assert _book_signals_y_range(bid, ask) == (0.29, 0.30)

    def test_no_readable_quote_gives_no_range(self) -> None:
        nothing = np.full(3, np.nan)
        assert _book_signals_y_range(nothing, nothing) is None

    def test_the_payload_marks_the_times_of_the_quotes_it_leaves_out(self) -> None:
        summary = _summary()
        payload = prepare.book_signals(summary)
        low, high = payload["y_range"]
        past = payload["past_axis"]
        far = pd.DatetimeIndex(summary["timestamp"].iloc[:2])
        assert list(past["above"]) == list(far)
        assert list(past["below"]) == list(far)
        axis_low, axis_high = payload["y_axis"]
        assert axis_low < low and high < axis_high

    def test_nothing_is_marked_when_every_quote_is_in_range(self) -> None:
        past = prepare.book_signals(_summary(far_rows=0))["past_axis"]
        assert len(past["above"]) == 0 and len(past["below"]) == 0

    def test_past_axis_without_a_range_is_empty(self) -> None:
        times = pd.Series(pd.date_range("2024-01-02", periods=2, freq="s"))
        past = _past_axis(times, np.array([1.0, 2.0]), np.array([2.0, 3.0]), None)
        assert len(past["above"]) == 0 and len(past["below"]) == 0

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_the_axis_is_the_clipped_range_with_a_mark_at_each_edge(
        self, backend: str
    ) -> None:
        payload = prepare.book_signals(_summary())
        fig = _figure(backend, payload)
        assert _price_limits(backend, fig) == pytest.approx(payload["y_axis"])
        assert "quote past the axis" in _legend_labels(backend, fig)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_no_mark_is_named_when_nothing_is_left_out(self, backend: str) -> None:
        fig = _figure(backend, prepare.book_signals(_summary(far_rows=0)))
        assert "quote past the axis" not in _legend_labels(backend, fig)


class TestObiStrip:
    def test_a_short_series_comes_back_row_for_row(self) -> None:
        times = pd.Series(pd.date_range("2024-01-02", periods=4, freq="s"))
        strip = _obi_strip(times, np.array([0.5, -0.25, np.nan, 1.0]))
        np.testing.assert_allclose(strip["above"], [0.5, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(strip["below"], [0.0, -0.25, 0.0, 0.0])
        assert not strip["averaged"]
        assert strip["label"] == "OBI, best quotes"

    def test_a_long_series_has_one_value_per_time(self) -> None:
        times = pd.Series(pd.date_range("2024-01-02", periods=5_000, freq="s"))
        obi = np.where(np.arange(5_000) % 2 == 0, 1.0, -1.0)
        strip = _obi_strip(times, obi, columns=100)
        assert len(strip["timestamp"]) == 101
        assert not np.any((strip["above"] > 0) & (strip["below"] < 0))
        assert np.abs(strip["above"] + strip["below"]).max() < 0.05
        assert strip["averaged"]
        assert strip["label"] == "OBI, best quotes (mean per time step)"

    def test_the_mean_is_weighted_by_how_long_each_value_stood(self) -> None:
        seconds = np.array([0, 9, 10, 19, 20, 29, 30])
        times = pd.Series(pd.Timestamp("2024-01-02") + pd.to_timedelta(seconds, "s"))
        obi = np.array([1.0, -1.0, 0.5, 0.5, -1.0, np.nan, 0.0])
        strip = _obi_strip(times, obi, columns=3)
        value = strip["above"] + strip["below"]
        np.testing.assert_allclose(value, [0.8, 0.5, -1.0, -1.0])
        assert strip["timestamp"][0] == times.iloc[0]
        assert strip["timestamp"][-1] == times.iloc[-1]

    def test_a_step_with_no_readable_obi_is_zero(self) -> None:
        times = pd.Series(pd.date_range("2024-01-02", periods=5, freq="s"))
        strip = _obi_strip(times, np.array([np.nan, np.nan, 1.0, 1.0, 1.0]), columns=2)
        np.testing.assert_allclose(strip["above"], [0.0, 1.0, 1.0])

    def test_none_keeps_every_row(self) -> None:
        times = pd.Series(pd.date_range("2024-01-02", periods=3_000, freq="s"))
        strip = _obi_strip(times, np.zeros(3_000), columns=None)
        assert len(strip["timestamp"]) == 3_000

    def test_the_payload_strip_follows_the_summary(self) -> None:
        payload = prepare.book_signals(_summary(), time_bins=100)
        strip = payload["obi_strip"]
        value = strip["above"] + strip["below"]
        assert value[0] == pytest.approx(-0.8, abs=0.02)
        assert value[-1] == pytest.approx(0.8, abs=0.02)
        assert np.all(np.diff(value) >= 0)


class TestSteppedBand:
    def test_one_closed_outline_per_run_of_quotes(self) -> None:
        times = pd.Series(pd.date_range("2024-01-02", periods=5, freq="s", tz="UTC"))
        low = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        high = low + 1.0
        x, y = stepped_band(times, low, high)
        gaps = np.flatnonzero(np.isnan(y))
        assert list(gaps) == [8, 17]
        assert list(np.flatnonzero(x.isna())) == [8, 17]
        np.testing.assert_allclose(y[:8], [2, 2, 3, 3, 2, 2, 1, 1])
        assert list(x[:4]) == [times[0], times[1], times[1], times[2]]
        assert x[9] == times[3] and x.tz is not None

    def test_no_quotes_gives_an_empty_outline(self) -> None:
        times = pd.Series(pd.date_range("2024-01-02", periods=2, freq="s"))
        x, y = stepped_band(times, np.full(2, np.nan), np.full(2, np.nan))
        assert len(x) == 0 and len(y) == 0


class TestObiPanel:
    def test_matplotlib_draws_the_obi_in_a_panel_under_the_price(self) -> None:
        fig = _figure("matplotlib", prepare.book_signals(_summary()))
        price_ax, obi_ax = fig.axes
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        assert obi_ax.get_tightbbox(renderer).y1 < price_ax.get_window_extent().y0
        assert obi_ax.get_ylabel() == "OBI"
        assert list(obi_ax.get_yticks()) == OBI_TICKS
        assert obi_ax.get_ylim() == (-1.05, 1.05)
        assert price_ax.get_shared_x_axes().joined(price_ax, obi_ax)

    def test_plotly_draws_the_obi_in_a_panel_under_the_price(self) -> None:
        fig = _figure("plotly", prepare.book_signals(_summary()))
        layout = fig.layout
        assert layout.yaxis2.domain[1] < layout.yaxis.domain[0]
        assert layout.yaxis2.overlaying is None
        assert layout.yaxis2.title.text == "OBI"
        assert list(layout.yaxis2.tickvals) == OBI_TICKS
        assert {trace.xaxis for trace in fig.data} == {None}

    def test_plotly_legend_is_under_the_panels(self) -> None:
        pytest.importorskip("plotly")
        from ob_analytics.visualization._plotly import LEGEND_BELOW

        fig = _figure("plotly", prepare.book_signals(_summary()))
        assert fig.layout.legend.yref == LEGEND_BELOW["yref"]
        assert fig.layout.legend.y == 0

    def test_bokeh_draws_the_obi_in_a_panel_under_the_price(self) -> None:
        fig = _figure("bokeh", prepare.book_signals(_summary()))
        (price, price_row, _), (obi, obi_row, _) = fig.children
        assert price_row < obi_row
        assert obi.x_range is price.x_range
        assert obi.yaxis[0].axis_label == "OBI"
        assert list(obi.yaxis[0].ticker.ticks) == OBI_TICKS
        assert (obi.y_range.start, obi.y_range.end) == (-1.05, 1.05)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_the_legend_names_every_mark(self, backend: str) -> None:
        fig = _figure(backend, prepare.book_signals(_summary()))
        assert _legend_labels(backend, fig) == {
            "spread (best bid to best ask)",
            "mid",
            "micro-price",
            "quote past the axis",
            "OBI, best quotes (mean per time step)",
            "OBI, 2 levels",
        }

    def test_matplotlib_legends_are_right_of_the_panels(self) -> None:
        fig = _figure("matplotlib", prepare.book_signals(_summary()))
        fig.canvas.draw()
        for ax in fig.axes:
            assert ax.get_legend().get_window_extent().x0 >= ax.get_window_extent().x1

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_a_short_series_does_not_call_the_fill_a_mean(self, backend: str) -> None:
        fig = _figure(backend, prepare.book_signals(_summary(n=50, far_rows=0)))
        assert "OBI, best quotes" in _legend_labels(backend, fig)

    def test_matplotlib_draws_into_a_given_axes(self) -> None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        out = plot("book_signals", ax=ax, **prepare.book_signals(_summary()))
        assert out is fig
        assert len(fig.axes) == 2 and fig.axes[0] is ax
