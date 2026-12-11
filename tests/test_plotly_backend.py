"""Tests for ob_analytics._plotly – Plotly interactive rendering backend.

Skipped entirely if plotly is not installed.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

go = pytest.importorskip("plotly.graph_objects", reason="plotly not installed")

from ob_analytics.book import BookSnapshot
from ob_analytics.exceptions import UnknownNameError
from ob_analytics.flow_toxicity import KyleLambdaResult, VpinResult
from ob_analytics.visualization import plot, prepare
from ob_analytics.visualization._plotly import (
    _biased_color_norm,
    plotly_book_snapshot_aggregate,
    plotly_book_snapshot_per_order,
    plotly_cancellations_per_order,
    plotly_depth_bands,
    plotly_depth_chart_aggregate,
    plotly_depth_chart_per_order,
    plotly_depth_heatmap,
    plotly_events_histogram,
    plotly_kyle_lambda,
    plotly_liquidity_at_touch_aggregate,
    plotly_liquidity_at_touch_per_order,
    plotly_order_activity_aggregate,
    plotly_order_activity_per_order,
    plotly_order_outcome_per_order,
    plotly_time_series,
    plotly_trade_imbalance,
    plotly_trade_imbalance_by_window,
    plotly_trade_tape_aggregate,
    plotly_trade_tape_per_order,
    plotly_vpin,
)
from tests._drawn import drawn


class TestPlotlyTimeSeries:
    def test_returns_plotly_figure(self) -> None:
        ts = pd.Series(pd.date_range("2015-01-01", periods=5, freq="s"))
        vals = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        data = prepare.time_series(ts, vals)
        fig = plotly_time_series(data)
        assert drawn(fig) == {"scatter lines": len(vals)}


class TestPlotlyTrades:
    def test_returns_plotly_figure(self, plot_trades: pd.DataFrame) -> None:
        data = prepare.trade_tape(plot_trades, level="L2")
        fig = plotly_trade_tape_aggregate(data)
        # A marker for each trade; the mid and the volume stems are lines.
        assert drawn(fig)["scatter markers"] == len(plot_trades)

    def test_has_lollipop_traces(self, plot_trades: pd.DataFrame) -> None:
        # Signed lollipops by aggressor side, not one "Price" step line.
        data = prepare.trade_tape(plot_trades, level="L2")
        fig = plotly_trade_tape_aggregate(data)
        names = {tr.name for tr in fig.data}
        assert "buy (lifts ask)" in names
        assert "sell (hits bid)" in names

    def test_l2_ylabel_is_price(self, plot_trades: pd.DataFrame) -> None:
        data = prepare.trade_tape(plot_trades, level="L2")
        fig = plotly_trade_tape_aggregate(data)
        assert fig.layout.yaxis.title.text == "Price"

    def test_mid_line_is_step(self, plot_trades: pd.DataFrame) -> None:
        # The mid holds until the book changes; linear interpolation would
        # paint a diagonal ramp between sparse samples that never existed.
        data = prepare.trade_tape(plot_trades, level="L2")
        fig = plotly_trade_tape_aggregate(data)
        mid = next(tr for tr in fig.data if tr.name == data["mid_label"])
        assert mid.line.shape == "hv"


class TestBiasedColorNorm:
    """col_bias maps volumes to [0, 1] color positions, mirroring matplotlib."""

    def test_linear_is_proportional(self) -> None:
        t, bar = _biased_color_norm(np.array([1.0, 50.5, 100.0]), col_bias=1.0)
        assert t == pytest.approx([0.01, 0.505, 1.0])
        # Colorbar ticks live in [0,1] but are labeled in real volume units.
        assert bar["title"]["text"] == "Resting size"
        assert len(bar["tickvals"]) == len(bar["ticktext"])

    def test_fractional_bias_brightens_low_volume(self) -> None:
        vol = np.array([1.0, 10.0, 100.0])
        linear, _ = _biased_color_norm(vol, col_bias=1.0)
        biased, _ = _biased_color_norm(vol, col_bias=0.1)
        assert biased[1] > linear[1]

    def test_outputs_within_unit_range(self) -> None:
        vol = np.array([np.nan, 1.0, 10.0, 100.0])
        for bias in (1.0, 0.5, 0.1, 0.0, -1.0):
            t, _ = _biased_color_norm(vol, col_bias=bias)
            assert np.all((t >= 0.0) & (t <= 1.0))

    def test_log_is_monotonic(self) -> None:
        t, _ = _biased_color_norm(np.array([1.0, 10.0, 100.0]), col_bias=0.0)
        assert t[0] < t[1] < t[2]

    def test_empty_finite_is_safe(self) -> None:
        t, bar = _biased_color_norm(np.array([np.nan, np.nan]), col_bias=0.1)
        assert np.all(t == 0.0)
        assert bar["title"]["text"] == "Resting size"


class TestPlotlyPriceLevels:
    def test_returns_plotly_figure(self, plot_events: pd.DataFrame) -> None:
        depth = plot_events[["timestamp", "price", "volume"]].copy()
        depth["direction"] = "bid"
        data = prepare.depth_heatmap(depth)
        fig = plotly_depth_heatmap(data)
        assert drawn(fig)["image"] == 1

    def test_levels_are_one_image_with_a_volume_colorbar(
        self, plot_events: pd.DataFrame
    ) -> None:
        # #491: one marker per row made the sample's page 32 MiB.  The levels
        # are one image; an invisible trace carries the colorbar and spans
        # the image so the axes take it in.
        depth = plot_events[["timestamp", "price", "volume"]].copy()
        depth["direction"] = "bid"
        data = prepare.depth_heatmap(depth, col_bias=0.1)
        fig = plotly_depth_heatmap(data)
        (image,) = fig.layout.images
        assert (image.xref, image.yref, image.sizing) == ("x", "y", "stretch")
        assert image.source.startswith("data:image/png;base64,")
        depth_trace = next(tr for tr in fig.data if tr.name == "Depth")
        # Color is the normalized ramp (cmax == 1), ticks in real volume.
        assert depth_trace.marker.cmax == 1
        assert (
            depth_trace.marker.colorbar.title.text
            == "Resting size (instrument units; power scale)"
        )
        assert drawn(fig)["scatter markers"] == 2

    def test_spread_overlays_are_step(self, plot_events: pd.DataFrame) -> None:
        # Midprice and best bid/ask hold until the book changes; no ramps
        # between sparse samples.
        depth = plot_events[["timestamp", "price", "volume"]].copy()
        depth["direction"] = "bid"
        spread = pd.DataFrame(
            {
                "timestamp": depth["timestamp"],
                "best_bid_price": depth["price"] - 0.05,
                "best_ask_price": depth["price"] + 0.05,
            }
        )
        fig = plotly_depth_heatmap(
            prepare.depth_heatmap(depth, spread=spread, show_mp=True)
        )
        mp = next(tr for tr in fig.data if tr.name == "Midprice")
        assert mp.line.shape == "hv"

        fig = plotly_depth_heatmap(
            prepare.depth_heatmap(depth, spread=spread, show_mp=False)
        )
        for name in ("Best Ask", "Best Bid"):
            trace = next(tr for tr in fig.data if tr.name == name)
            assert trace.line.shape == "hv"

    def test_hidden_liquidity_overlay_adds_traces(
        self, plot_events: pd.DataFrame, hidden_liquidity_overlay: dict
    ) -> None:
        depth = plot_events[["timestamp", "price", "volume"]].copy()
        depth["direction"] = "bid"
        overlay = hidden_liquidity_overlay
        fig = plotly_depth_heatmap(
            prepare.depth_heatmap(
                depth,
                iceberg_lines=overlay["iceberg_lines"],
                iceberg_refills=overlay["iceberg_refills"],
                hidden_trades=overlay["hidden_trades"],
            )
        )
        names = {tr.name for tr in fig.data}
        assert {"Iceberg chain (side colour)", "Hidden-order trade"} <= names
        assert any(str(n).startswith("Iceberg refill (") for n in names)

    def test_no_overlay_adds_no_hidden_liquidity_traces(
        self, plot_events: pd.DataFrame
    ) -> None:
        depth = plot_events[["timestamp", "price", "volume"]].copy()
        depth["direction"] = "bid"
        fig = plotly_depth_heatmap(prepare.depth_heatmap(depth))
        names = {tr.name for tr in fig.data}
        assert not any(str(n).startswith("Iceberg refill") for n in names)
        assert "Hidden-order trade" not in names


class TestPlotlyEventMap:
    def test_returns_plotly_figure(self, plot_churn_depth: pd.DataFrame) -> None:
        data = prepare.order_activity(plot_churn_depth, level="L2")
        fig = plotly_order_activity_aggregate(data)
        assert drawn(fig)["heatmap"] > 0

    def test_empty_window_draws_no_data(self, plot_churn_depth: pd.DataFrame) -> None:
        data = prepare.order_activity(
            plot_churn_depth,
            start_time=pd.Timestamp("2015-05-01 00:00:00"),
            end_time=pd.Timestamp("2015-05-01 00:30:00"),
            level="L2",
        )
        fig = plotly_order_activity_aggregate(data)
        assert not drawn(fig)
        assert "No changes to draw" in fig.layout.annotations[0].text


class TestPlotlyCancellationsL3:
    def test_returns_plotly_figure(
        self, sample_cancellation_events: pd.DataFrame
    ) -> None:
        data = prepare.cancellations(sample_cancellation_events, level="L3")
        fig = plotly_cancellations_per_order(data)
        assert drawn(fig)["heatmap"] > 0

    def test_uses_prebinned_heatmap(
        self, sample_cancellation_events: pd.DataFrame
    ) -> None:
        # A server-side-binned density grid per side (not one Scattergl
        # marker per cancelled order) -- reveals the latent populations on
        # log-log axes and keeps the exported HTML small.
        data = prepare.cancellations(sample_cancellation_events, level="L3")
        fig = plotly_cancellations_per_order(data)
        assert fig.data
        assert all(trace.type == "heatmap" for trace in fig.data)


class TestPlotlyOrderActivityL3:
    def test_returns_plotly_figure(
        self, sample_order_lifecycle_events: pd.DataFrame
    ) -> None:
        data = prepare.order_activity(sample_order_lifecycle_events, level="L3")
        fig = plotly_order_activity_per_order(data)
        assert drawn(fig)["scatter lines"] > 0  # the order spans

    def test_a_small_cloud_needs_no_webgl(
        self, sample_order_lifecycle_events: pd.DataFrame
    ) -> None:
        # A browser may have WebGL turned off, so only a trace of many points
        # takes the WebGL Scattergl path; these few order spans draw as SVG.
        # tests/test_plot_readability.py checks that a large trace takes WebGL.
        data = prepare.order_activity(sample_order_lifecycle_events, level="L3")
        fig = plotly_order_activity_per_order(data)
        assert all(trace.type == "scatter" for trace in fig.data)

    def test_hidden_liquidity_overlay_adds_traces(
        self,
        sample_order_lifecycle_events: pd.DataFrame,
        hidden_liquidity_overlay: dict,
    ) -> None:
        overlay = hidden_liquidity_overlay
        data = prepare.order_activity(
            sample_order_lifecycle_events,
            iceberg_lines=overlay["iceberg_lines"],
            iceberg_refills=overlay["iceberg_refills"],
            hidden_trades=overlay["hidden_trades"],
            level="L3",
        )
        fig = plotly_order_activity_per_order(data)
        names = {tr.name for tr in fig.data}
        assert {"Iceberg chain (side colour)", "Hidden-order trade"} <= names
        assert any(str(n).startswith("Iceberg refill (") for n in names)

    def test_no_overlay_adds_no_hidden_liquidity_traces(
        self, sample_order_lifecycle_events: pd.DataFrame
    ) -> None:
        data = prepare.order_activity(sample_order_lifecycle_events, level="L3")
        fig = plotly_order_activity_per_order(data)
        names = {tr.name for tr in fig.data}
        assert not any(str(n).startswith("Iceberg refill") for n in names)
        assert "Hidden-order trade" not in names


class TestPlotlyLiquidityAtTouch:
    def test_returns_plotly_figure(self, plot_depth_summary: pd.DataFrame) -> None:
        data = prepare.liquidity_at_touch(plot_depth_summary, level="L2")
        fig = plotly_liquidity_at_touch_aggregate(data)
        assert isinstance(fig, go.Figure)
        # Two aggregate time series: best bid size + best ask size.
        assert len(fig.data) == 2

    def test_uses_svg_scatter(self, plot_depth_summary: pd.DataFrame) -> None:
        # Two small aggregate series -- the SVG Scatter path is appropriate here,
        # unlike the per-order WebGL clouds.
        data = prepare.liquidity_at_touch(plot_depth_summary, level="L2")
        fig = plotly_liquidity_at_touch_aggregate(data)
        assert all(trace.type == "scatter" for trace in fig.data)

    def test_event_rug_adds_tick_traces(
        self, plot_depth_summary: pd.DataFrame, plot_events: pd.DataFrame
    ) -> None:
        data = prepare.liquidity_at_touch(
            plot_depth_summary, events=plot_events, level="L2"
        )
        fig = plotly_liquidity_at_touch_aggregate(data)
        # Two series plus the rug ticks (created/cancelled).
        assert len(fig.data) > 2
        assert {"Created (event)", "Cancelled (event)"} <= {t.name for t in fig.data}


class TestPlotlyLiquidityAtTouchL3:
    def test_returns_heatmap(self) -> None:
        # Queue-composition strip -> a single binned Heatmap.
        ages = np.array([[1.0, 2.0, np.nan], [np.nan, 5.0, 6.0]])
        data = {
            "ages": ages,
            "times": pd.date_range("2015-05-01", periods=3, freq="s").to_numpy(),
            "max_rank": 2,
            "side": "bid",
        }
        fig = plotly_liquidity_at_touch_per_order(data)
        assert isinstance(fig, go.Figure)
        assert [tr.type for tr in fig.data] == ["heatmap"]


class TestPlotlyTradeImbalanceByWindow:
    @staticmethod
    def _trades() -> pd.DataFrame:
        ts = pd.Timestamp("2015-05-01 01:00:00")
        n = 120
        rng = np.random.default_rng(2)
        return pd.DataFrame(
            {
                "timestamp": [ts + pd.Timedelta(seconds=5 * i) for i in range(n)],
                "price": 236.0 + rng.normal(0, 0.05, n),
                "volume": rng.uniform(100, 1000, n),
                "direction": pd.Categorical(
                    rng.choice(["buy", "sell"], n), categories=["buy", "sell"]
                ),
            }
        )

    def test_returns_banded_subplots(self) -> None:
        data = prepare.trade_imbalance_by_window(self._trades())
        fig = plotly_trade_imbalance_by_window(data)
        assert isinstance(fig, go.Figure)
        # Horizon graph = stacked filled scatter bands (one subplot per row),
        # not a single heatmap.
        assert fig.data
        assert all(tr.type == "scatter" for tr in fig.data)
        bands = [tr for tr in fig.data if tr.mode != "markers"]
        assert bands and all(tr.fill == "tozeroy" for tr in bands)

    def test_empty_is_safe(self) -> None:
        data = {
            "trade_imbalance": np.empty((0, 0)),
            "times": np.array([], dtype="datetime64[ns]"),
            "windows": ["5s", "60s"],
        }
        assert not drawn(plotly_trade_imbalance_by_window(data))


class TestPlotlyOrderOutcomeL3:
    def test_draws_one_bar_per_distance_bin(self, sample_executed_orders) -> None:
        events, _trades = sample_executed_orders
        data = prepare.order_outcome(events, min_bin_orders=1, distance_bins=[0.0])
        fig = plotly_order_outcome_per_order(data)
        # Two bins, each a filled bar with a partial bar stacked on top.
        assert drawn(fig)["bar"] == 4
        assert fig.layout.barmode == "stack"

    def test_too_few_orders_draws_the_reason(self, sample_executed_orders) -> None:
        events, _trades = sample_executed_orders
        fig = plotly_order_outcome_per_order(prepare.order_outcome(events))
        assert not drawn(fig)
        assert "Too few orders" in fig.layout.annotations[0].text


class TestPlotlyTradeTapeL3:
    def test_returns_plotly_figure(self, sample_executed_orders) -> None:
        events, trades = sample_executed_orders
        data = prepare.trade_tape(
            events, trades, price_from=0.0, price_to=1e9, level="L3"
        )
        fig = plotly_trade_tape_per_order(data)
        # A marker for each trade whose maker is a measured order: three of the
        # four (the third trade's maker is not one).
        assert drawn(fig)["scatter markers"] == 3

    def test_a_small_cloud_needs_no_webgl(self, sample_executed_orders) -> None:
        # Both the maker-bar segment cloud and the execution-marker cloud are
        # small here, so they draw as SVG and need no WebGL.
        events, trades = sample_executed_orders
        data = prepare.trade_tape(
            events, trades, price_from=0.0, price_to=1e9, level="L3"
        )
        fig = plotly_trade_tape_per_order(data)
        assert all(trace.type == "scatter" for trace in fig.data)

    def test_mid_line_is_step(self, sample_executed_orders) -> None:
        # Same step semantics as the L2 tape: the mid holds between samples.
        events, trades = sample_executed_orders
        data = prepare.trade_tape(
            events, trades, price_from=0.0, price_to=1e9, level="L3"
        )
        fig = plotly_trade_tape_per_order(data)
        mid = next(tr for tr in fig.data if tr.name == data["mid_label"])
        assert mid.line.shape == "hv"


class TestPlotlyBookSnapshot:
    def test_aggregate_returns_figure(self, plot_order_book: BookSnapshot) -> None:
        data = prepare.book_snapshot(plot_order_book, level="L2")
        fig = plotly_book_snapshot_aggregate(data)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 2

    def test_per_order_returns_figure(self, plot_order_book: BookSnapshot) -> None:
        data = prepare.book_snapshot(plot_order_book, level="L3")
        fig = plotly_book_snapshot_per_order(data)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 2

    def test_per_order_uses_white_separators(
        self, plot_order_book: BookSnapshot
    ) -> None:
        # Dark separators were invisible on the dark plot background; white shows.
        data = prepare.book_snapshot(plot_order_book, level="L3")
        fig = plotly_book_snapshot_per_order(data)
        assert any(
            getattr(tr.marker, "line", None) is not None
            and tr.marker.line.color == "white"
            for tr in fig.data
        )

    def test_horizontal_orientation(self, plot_order_book: BookSnapshot) -> None:
        # Ladder is horizontal (price on y, size on x).
        data = prepare.book_snapshot(plot_order_book, level="L2")
        fig = plotly_book_snapshot_aggregate(data)
        bars = [tr for tr in fig.data if tr.type == "bar"]
        assert bars and all(tr.orientation == "h" for tr in bars)
        assert fig.layout.yaxis.title.text == "Price"

    @pytest.mark.parametrize(
        ("renderer", "wrong_per_order"),
        [
            (plotly_book_snapshot_aggregate, True),
            (plotly_book_snapshot_per_order, False),
        ],
    )
    def test_payload_level_mismatch_raises(
        self, plot_order_book: BookSnapshot, renderer, wrong_per_order: bool
    ) -> None:
        # The payload's per_order stamp must match the renderer's level.
        from ob_analytics.exceptions import ConfigError

        data = prepare.book_snapshot(
            plot_order_book, level="L3" if wrong_per_order else "L2"
        )
        with pytest.raises(ConfigError, match="prepare.book_snapshot"):
            renderer(data)


class TestPlotlyDepthChart:
    def test_aggregate_returns_figure(self, plot_order_book: BookSnapshot) -> None:
        data = prepare.book_snapshot(plot_order_book, level="L2")
        fig = plotly_depth_chart_aggregate(data)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 2

    def test_per_order_returns_figure(self, plot_order_book: BookSnapshot) -> None:
        data = prepare.book_snapshot(plot_order_book, level="L3")
        fig = plotly_depth_chart_per_order(data)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 2

    @pytest.mark.parametrize(
        ("renderer", "wrong_per_order"),
        [
            (plotly_depth_chart_aggregate, True),
            (plotly_depth_chart_per_order, False),
        ],
    )
    def test_payload_level_mismatch_raises(
        self, plot_order_book: BookSnapshot, renderer, wrong_per_order: bool
    ) -> None:
        # The payload's per_order stamp must match the renderer's level.
        from ob_analytics.exceptions import ConfigError

        data = prepare.book_snapshot(
            plot_order_book, level="L3" if wrong_per_order else "L2"
        )
        with pytest.raises(ConfigError, match="prepare.book_snapshot"):
            renderer(data)


class TestPlotlyVolumePercentiles:
    def test_returns_plotly_figure(self, plot_depth_summary: pd.DataFrame) -> None:
        data = prepare.depth_bands(plot_depth_summary)
        fig = plotly_depth_bands(data)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 20  # 20 asks + 20 bids


class TestPlotlyEventsHistogram:
    def test_returns_plotly_figure(self, plot_events: pd.DataFrame) -> None:
        data = prepare.events_histogram(plot_events, val="price")
        fig = plotly_events_histogram(data)
        # #491: binned before it is sent, so the page holds counts, not events.
        assert set(drawn(fig)) == {"bar"}
        assert sum(int(np.sum(tr.y)) for tr in fig.data) == len(plot_events)

    def test_tiny_bin_width_is_capped(self, plot_events: pd.DataFrame) -> None:
        data = prepare.events_histogram(plot_events, val="price", bw=1e-9)
        fig = plotly_events_histogram(data)
        assert all(len(tr.x) <= 1000 for tr in fig.data)
        assert sum(int(np.sum(tr.y)) for tr in fig.data) == len(plot_events)

    def test_empty_window_draws_no_data(self, plot_events: pd.DataFrame) -> None:
        data = prepare.events_histogram(
            plot_events,
            start_time=pd.Timestamp("2015-05-01 00:00:00"),
            end_time=pd.Timestamp("2015-05-01 00:30:00"),
            val="price",
        )
        fig = plotly_events_histogram(data)
        assert "no data" in fig.layout.title.text


def _fit(table: pd.DataFrame) -> VpinResult:
    """A :func:`vpin` result holding *table*, with a given bucket size."""
    return VpinResult(
        table=table, bucket_volume=1.0, bucket_volume_rule="given", n_buckets=50
    )


class TestPlotlyVpin:
    def test_returns_plotly_figure(self) -> None:
        ts = pd.date_range("2015-01-01", periods=5, freq="min")
        vpin_df = pd.DataFrame(
            {
                "timestamp_start": ts - pd.Timedelta("50s"),
                "timestamp_end": ts,
                "vpin": [0.3, 0.5, 0.7, 0.4, 0.6],
                "vpin_avg": [0.3, 0.4, 0.5, 0.45, 0.5],
            }
        )
        data = prepare.vpin(_fit(vpin_df))
        fig = plotly_vpin(data)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 2  # bar + rolling avg line

    def test_bar_spans_its_bucket(self) -> None:
        # The Bar ignored the bucket's span and auto-sized, overlapping at
        # sub-second cadence.  width is set in ms: each bucket took 50s.
        ts = pd.date_range("2015-01-01", periods=5, freq="min")
        vpin_df = pd.DataFrame(
            {
                "timestamp_start": ts - pd.Timedelta("50s"),
                "timestamp_end": ts,
                "vpin": [0.3, 0.5, 0.7, 0.4, 0.6],
            }
        )
        data = prepare.vpin(_fit(vpin_df))
        fig = plotly_vpin(data)
        bar = next(tr for tr in fig.data if tr.type == "bar")
        # One width per bucket, not one shared by all.
        assert list(bar.width) == pytest.approx([50_000.0] * 5)

    def test_empty_draws_no_buckets(self) -> None:
        # A capture shorter than one bucket gives vpin zero rows.
        vpin_df = pd.DataFrame(
            {
                "timestamp_end": pd.Series(dtype="datetime64[ns, UTC]"),
                "vpin": pd.Series(dtype="float64"),
                "vpin_avg": pd.Series(dtype="float64"),
            }
        )
        fig = plotly_vpin(prepare.vpin(_fit(vpin_df)))
        assert "no complete buckets" in fig.layout.title.text
        assert len(fig.data) == 0


class TestPlotlyL1Card:
    def test_draws_the_quote_from_plain_numbers(self) -> None:
        fig = plot(
            "l1_ticker", backend="plotly", bid=99, ask=101, last=None, symbol="TOY"
        )
        texts = {a.text for a in fig.layout.annotations}
        assert {"<b>TOY</b>", "<b>99</b>", "<b>101</b>", "<b>—</b>"} <= texts
        assert drawn(fig) == {"shape": 1}  # the card's frame


class TestPlotlyTradeImbalance:
    def test_returns_plotly_figure(self) -> None:
        ts = pd.date_range("2015-01-01", periods=5, freq="min")
        imbalance_df = pd.DataFrame(
            {"timestamp": ts, "trade_imbalance": [0.3, -0.5, 0.7, -0.4, 0.6]}
        )
        data = prepare.trade_imbalance(imbalance_df)
        fig = plotly_trade_imbalance(data)
        # A bar for each minute, and the zero line.
        assert drawn(fig) == {"bar": len(imbalance_df), "shape": 1}


class TestPlotlyKyleLambda:
    def test_returns_plotly_figure(self) -> None:
        fit = KyleLambdaResult(
            lambda_=0.01,
            t_stat=2.1,
            r_squared=0.5,
            n_windows=3,
            table=pd.DataFrame(
                {
                    "signed_volume": [1.0, -2.0, 3.0],
                    "delta_price": [0.01, -0.02, 0.03],
                }
            ),
        )
        data = prepare.kyle_lambda(fit, min_windows=3)
        fig = plotly_kyle_lambda(data)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 2  # scatter + regression line

    def test_too_few_windows_draw_no_fit_line(self) -> None:
        fit = KyleLambdaResult(
            lambda_=0.01,
            t_stat=2.1,
            r_squared=0.5,
            n_windows=3,
            table=pd.DataFrame(
                {
                    "signed_volume": [1.0, -2.0, 3.0],
                    "delta_price": [0.01, -0.02, 0.03],
                }
            ),
        )
        fig = plotly_kyle_lambda(prepare.kyle_lambda(fit))
        assert len(fig.data) == 1
        assert "No fit line: 3 windows" in fig.layout.title.text


class TestBackendDispatch:
    def test_plotly_backend_returns_plotly_figure(
        self, plot_trades: pd.DataFrame
    ) -> None:
        from ob_analytics.visualization import Level, plot, prepare

        fig = plot(
            "trade_tape",
            Level.L2,
            backend="plotly",
            **prepare.trade_tape(plot_trades, level="L2"),
        )
        assert drawn(fig)["scatter markers"] == len(plot_trades)

    def test_invalid_backend_raises(self, plot_trades: pd.DataFrame) -> None:
        from ob_analytics.visualization import plot, prepare

        with pytest.raises(UnknownNameError, match="Unknown plot backend"):
            plot(
                "trade_tape",
                backend="nonexistent",
                **prepare.trade_tape(plot_trades, level="L2"),
            )


class TestPlotlyPriceView:
    def test_returns_figure_with_microprice(
        self, plot_depth_summary: pd.DataFrame
    ) -> None:
        from ob_analytics.visualization import prepare
        from ob_analytics.visualization._plotly import plotly_price_view

        fig = plotly_price_view(prepare.price_view(plot_depth_summary))
        assert isinstance(fig, go.Figure)
        assert "microprice" in {tr.name for tr in fig.data}


class TestPlotlyTradeSize:
    def test_returns_figure_log_x(self, plot_trades: pd.DataFrame) -> None:
        from ob_analytics.visualization import prepare
        from ob_analytics.visualization._plotly import plotly_trade_size

        plot_trades.attrs["lot_size"] = 1.0  # whole units
        fig = plotly_trade_size(prepare.trade_size(plot_trades, min_trades=1))
        assert isinstance(fig, go.Figure)
        assert fig.layout.xaxis.type == "log"
