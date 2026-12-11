"""Each face keeps what makes it readable: its axis, its key and its colours.

The faces are drawn from the bundled sample, as :mod:`tests.test_every_face`
draws them.  The text rules every face shares are in
:mod:`tests.test_plot_text_rules`.
"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from ob_analytics.protocols import Level
from ob_analytics.visualization import _data, plot
from ob_analytics.visualization._labels import (
    format_number,
    format_tick,
    instant_text,
    size_label,
    tick_decimals,
)
from ob_analytics.visualization.gallery import _fit_panel_width
from tests import test_every_face
from tests.test_every_face import (
    Faces,
    _figure_text,
)

faces = test_every_face.faces


def _legend_texts(fig: Any) -> set[str]:
    from matplotlib.figure import Figure

    if isinstance(fig, Figure):
        legends = [fig.legends, *(ax.get_legend() for ax in fig.axes)]
        found = set()
        for legend in legends:
            for one in legend if isinstance(legend, list) else [legend]:
                if one is not None:
                    found |= {t.get_text() for t in one.get_texts()}
        return found
    if hasattr(fig, "layout"):
        return {t.name for t in fig.data if t.name and t.showlegend is not False}
    from bokeh.models import LegendItem

    return {item.label["value"] for item in fig.select({"type": LegendItem})}


class TestNumbersAndWords:
    @pytest.mark.parametrize(
        ("value", "text"),
        [
            (2000, "2,000"),
            (160000, "160,000"),
            (1e6, "1,000,000"),
            (0.01232, "0.01232"),
            (3.359e-10, "3.359 × 10⁻¹⁰"),
            (0, "0"),
            (float("nan"), ""),
        ],
    )
    def test_a_number_is_written_in_full(self, value: float, text: str) -> None:
        assert format_number(value) == text

    def test_ticks_share_their_decimals(self) -> None:
        ticks = [0.0, 0.25, 0.5, 1.0]
        decimals = tick_decimals(ticks)
        assert [format_tick(t, decimals) for t in ticks] == [
            "0.00",
            "0.25",
            "0.50",
            "1.00",
        ]
        assert format_tick(160000.0, tick_decimals([160000.0])) == "160,000"

    def test_a_size_label_names_the_unit(self) -> None:
        assert size_label("Volume traded") == "Volume traded (instrument units)"
        assert size_label("Size", "per order") == "Size (instrument units; per order)"

    def test_an_instant_names_its_zone(self) -> None:
        stamp = pd.Timestamp("2026-11-10 14:59:59", tz="UTC")
        assert instant_text(stamp) == "2026-11-10 14:59:59 UTC"


class TestAxisTop:
    def test_one_outlier_does_not_set_the_axis(self) -> None:
        values = np.r_[np.full(999, 0.1), 28.2]
        top, above = _data.axis_top(values)
        assert top == pytest.approx(0.125)
        assert above == 1

    def test_an_even_series_keeps_its_largest_value(self) -> None:
        values = np.linspace(1.0, 2.0, 200)
        assert _data.axis_top(values) == (2.0, 0)

    def test_the_spread_face_says_what_is_above_its_axis(self) -> None:
        times = pd.date_range("2026-11-10 09:00", periods=2000, freq="s", tz="UTC")
        ask = np.full(2000, 100.1)
        ask[1000] = 128.2
        summary = pd.DataFrame(
            {"timestamp": times, "best_bid_price": 100.0, "best_ask_price": ask}
        )
        data = _data.prepare_spread_data(summary, level="L2")
        assert data["y_range"][1] < 1.0
        assert "above it" in data["notice"]
        assert "28.2" in data["notice"]


class TestLiquidityAtTheTouch:
    def test_the_aggregate_face_draws_the_sides_apart(self, faces: Faces) -> None:
        data = faces.payload("liquidity_at_touch", Level.L2)
        low, high = data["y_range"]
        assert low < 0 < high
        assert all(not text.startswith("-") for text in data["y_tick_text"])
        for backend in ("matplotlib", "plotly"):
            fig = plot("liquidity_at_touch", Level.L2, backend=backend, **data)
            assert {
                "Best ask size (above zero)",
                "Best bid size (below zero)",
            } <= _legend_texts(fig)

    def test_the_per_order_face_shows_both_sides(self, faces: Faces) -> None:
        data = faces.payload("liquidity_at_touch", Level.L3)
        assert data["opposite"] is not None
        assert {data["side"], data["opposite"]["side"]} == {"bid", "ask"}

    def test_one_old_order_does_not_set_the_age_colours(self) -> None:
        ages = np.r_[np.full(999, 10.0), 5000.0]
        top, above = _data.axis_top(ages)
        assert top < 100 and above == 1


class TestOrderActivity:
    @pytest.mark.parametrize("backend", ("matplotlib", "plotly"))
    def test_the_key_names_every_outcome(self, faces: Faces, backend: str) -> None:
        pytest.importorskip(backend)
        data = faces.payload("order_activity", Level.L3)
        fig = plot("order_activity", Level.L3, backend=backend, **data)
        assert {"filled", "cancelled"} <= _legend_texts(fig)

    def test_many_refill_marks_are_drawn_small(self) -> None:
        few = _data.refill_marker_size(_data.REFILL_MARKERS_FEW)
        many = _data.refill_marker_size(_data.REFILL_MARKERS_FEW + 1)
        assert many < few


class TestQueuePosition:
    def test_plotly_writes_the_order_counts(self, faces: Faces) -> None:
        pytest.importorskip("plotly")
        data = faces.payload("queue_position", Level.L3)
        fig = plot("queue_position", Level.L3, backend="plotly", **data)
        counts = [t for t in fig.data if getattr(t, "mode", None) == "text"]
        assert counts and all(len(t.text) > 0 for t in counts)


class TestBars:
    def _bars(self, faces: Faces) -> dict:
        return faces.payload("bars", None)

    def test_the_candles_stay_above_the_volume_strip(self, faces: Faces) -> None:
        data = self._bars(faces)
        low, high = data["price_range"]
        bars = data["bars"]
        strip_top = low + _data.BARS_STRIP_SHARE * (high - low)
        assert bars["low"].min() >= strip_top
        assert bars["high"].max() <= high

    @pytest.mark.parametrize("backend", ("matplotlib", "plotly"))
    def test_the_candle_and_the_strip_each_have_a_key(
        self,
        faces: Faces,
        backend: str,
    ) -> None:
        pytest.importorskip(backend)
        fig = plot("bars", backend=backend, **self._bars(faces))
        assert {text for _, _, text in _data.BAR_LEGEND} <= _legend_texts(fig)

    def test_a_bar_length_reads_as_a_duration(self) -> None:
        assert _data.seconds_label(35.81) == "35.8 s"


class TestTradeImbalanceByWindow:
    @pytest.mark.parametrize("backend", ("matplotlib", "plotly"))
    def test_the_bands_have_a_key(self, faces: Faces, backend: str) -> None:
        pytest.importorskip(backend)
        data = faces.payload("trade_imbalance_by_window", None)
        assert len(data["band_key"]) == 2 * len(data["band_alphas"])
        fig = plot("trade_imbalance_by_window", backend=backend, **data)
        assert {text for _, _, text in data["band_key"]} <= _legend_texts(fig)


class TestOneNumberTile:
    def test_the_tile_is_short(self, faces: Faces) -> None:
        data = faces.payload("amihud", None)
        if not data.get("headline"):
            pytest.skip("the sample has more than one window")
        fig = plot("amihud", **data)
        width, height = fig.get_size_inches()
        assert height < width / 2
        assert "e-" not in _figure_text(fig)


class TestPlotlyWebGL:
    def test_only_a_large_trace_needs_webgl(self) -> None:
        go = pytest.importorskip("plotly.graph_objects")
        from ob_analytics.visualization._plotly import WEBGL_FROM, _scatter

        small = _scatter(go, x=list(range(WEBGL_FROM)), y=list(range(WEBGL_FROM)))
        large = _scatter(
            go, x=list(range(WEBGL_FROM + 1)), y=list(range(WEBGL_FROM + 1))
        )
        assert (small.type, large.type) == ("scatter", "scattergl")


class TestGallery:
    def test_a_bokeh_figure_takes_the_width_of_its_panel(self) -> None:
        bpl = pytest.importorskip("bokeh.plotting")
        fig = bpl.figure(width=900, height=400)
        _fit_panel_width(fig)
        assert fig.sizing_mode == "stretch_width"
        assert fig.height == 400

    def test_a_card_says_which_stretch_of_the_run_it_shows(
        self, bundled_sample_result: Any
    ) -> None:
        from ob_analytics.visualization.gallery import build_gallery_model

        model = build_gallery_model(bundled_sample_result)
        notes = {c.key: c.note for c in model.concepts}
        assert any("Shows the whole run." in note for note in notes.values())
        assert any("not the whole run" in note for note in notes.values())


class TestTooFewTrades:
    def test_a_thin_tape_still_says_so(self) -> None:
        trades = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=2, freq="s", tz="UTC"),
                "price": [100.0, 100.1],
                "volume": [1.0, 1.0],
                "direction": pd.Categorical(
                    ["buy", "sell"], categories=["buy", "sell"]
                ),
            }
        )
        data = _data.prepare_trade_imbalance_by_window_data(trades)
        assert data["too_few"].startswith("Too few trades to draw.")
        fig = plot("trade_imbalance_by_window", **data)
        assert data["too_few"] in _figure_text(fig)


class TestReviewedDetails:
    @pytest.mark.parametrize("backend", ("matplotlib", "plotly"))
    def test_a_volume_histogram_is_not_titled_price(self, backend: str) -> None:
        pytest.importorskip(backend)
        events = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=6, freq="s", tz="UTC"),
                "price": [100.0, 100.1, 100.2, 99.9, 99.8, 100.0],
                "volume": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
                "direction": pd.Categorical(["bid", "ask"] * 3),
            }
        )
        data = _data.prepare_events_histogram_data(events, val="volume", level="L2")
        text = _figure_text(plot("events_histogram", Level.L2, backend=backend, **data))
        assert "(volume)" in text and "(price)" not in text

    def test_the_axis_ends_where_the_notice_says(self) -> None:
        times = pd.date_range("2026-11-10 09:00", periods=2000, freq="s", tz="UTC")
        ask = np.full(2000, 100.1)
        ask[1000] = 128.2
        summary = pd.DataFrame(
            {"timestamp": times, "best_bid_price": 100.0, "best_ask_price": ask}
        )
        data = _data.prepare_spread_data(summary, level="L2")
        top = data["y_range"][1]
        assert f"The axis ends at {format_number(top, 3)}" in data["notice"]

    def test_the_order_activity_key_explains_line_width(self, faces: Faces) -> None:
        data = faces.payload("order_activity", Level.L3)
        fig = plot("order_activity", Level.L3, **data)
        assert "thicker line = larger order" in _legend_texts(fig)

    def test_tick_bars_say_the_axis_counts_bars(self) -> None:
        from ob_analytics.bars import bars

        trades = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2026-01-01", periods=12, freq="s", tz="UTC"
                ),
                "price": np.linspace(100.0, 101.1, 12),
                "volume": 1.0,
                "direction": pd.Categorical(["buy", "sell"] * 6),
            }
        )
        data = _data.prepare_bars_data(bars(trades, rule="tick", threshold=4))
        fig = plot("bars", **data)
        assert _data.bar_axis_label() in {ax.get_xlabel() for ax in fig.axes}

    def test_no_plotly_trace_asks_for_webgl_itself(self) -> None:
        import inspect

        from ob_analytics.visualization import _plotly

        source = inspect.getsource(_plotly)
        assert source.count("go.Scattergl") == 1

    def test_a_number_is_not_a_number_stays_text(self) -> None:
        assert _data._plain_number(float("nan")) == "nan"

    def test_a_caller_can_still_set_the_tick_format(self, faces: Faces) -> None:
        fig = plot("spread", Level.L2, **faces.payload("spread", Level.L2))
        fig.axes[0].ticklabel_format(axis="y", style="plain")
