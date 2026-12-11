"""Marks and legends that used to cover the data they sit on.

Many hidden-order trade stars are drawn small, as many iceberg refills are,
and the legends of Queue Position, Liquidity at the Touch and per-order Order
Activity sit beside the axes, not over the boxes, the counts and the lines.
The volume axis of Plotly bars has ticks at round volumes.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from bokeh.models import Scatter
from bokeh.plotting import figure
from matplotlib.collections import PathCollection

from ob_analytics.bars import bars
from ob_analytics.display import display_result
from ob_analytics.pipeline import PipelineResult
from ob_analytics.protocols import Level
from ob_analytics.visualization import _bokeh, _matplotlib, _plotly, plot, prepare
from ob_analytics.visualization._data import (
    HIDDEN_TRADE_MARKER_SIZE,
    HIDDEN_TRADE_MARKER_SMALL,
    REFILL_MARKERS_FEW,
    hidden_trade_marker_size,
)
from ob_analytics.visualization._palette import DEFAULT_PALETTE
from ob_analytics.visualization.gallery import PlotSpec, build_gallery_model
from tests.test_every_face import Faces

FEW = REFILL_MARKERS_FEW
MANY = REFILL_MARKERS_FEW + 1


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def faces(bundled_sample_result: PipelineResult) -> Faces:
    model = build_gallery_model(bundled_sample_result)
    specs: dict[tuple[str, Level | None], PlotSpec] = {
        (concept.key, level): spec
        for concept in model.concepts
        for level, spec in concept.variants.items()
    }
    return Faces(display_result(bundled_sample_result), specs)


def _hidden_trades(count: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-12-07 14:30", periods=count, freq="1s", tz="UTC"
            ),
            "price": 100.0,
            "best_bid_price": 99.5,
            "best_ask_price": 100.5,
        }
    )


class TestHiddenTradeStars:
    def test_few_stars_are_large_and_many_are_small(self) -> None:
        assert hidden_trade_marker_size(FEW) == HIDDEN_TRADE_MARKER_SIZE
        assert hidden_trade_marker_size(MANY) == HIDDEN_TRADE_MARKER_SMALL
        assert HIDDEN_TRADE_MARKER_SMALL < HIDDEN_TRADE_MARKER_SIZE / 2

    @pytest.mark.parametrize("count", (FEW, MANY))
    def test_matplotlib_draws_the_shared_size(self, count: int) -> None:
        _, ax = plt.subplots()
        _matplotlib._draw_hidden_trades_overlay(
            ax, _hidden_trades(count), DEFAULT_PALETTE
        )
        stars = ax.collections[-1]
        assert isinstance(stars, PathCollection)
        assert stars.get_sizes()[0] == pytest.approx(
            hidden_trade_marker_size(count) ** 2
        )

    @pytest.mark.parametrize("count", (FEW, MANY))
    def test_plotly_draws_the_shared_size(self, count: int) -> None:
        fig = go.Figure()
        _plotly._add_hidden_trades_overlay(
            fig, go, _hidden_trades(count), DEFAULT_PALETTE
        )
        stars = next(t for t in fig.data if t.name == "Hidden-order trade")
        assert stars.marker.size == pytest.approx(1.4 * hidden_trade_marker_size(count))

    @pytest.mark.parametrize("count", (FEW, MANY))
    def test_bokeh_draws_the_shared_size(self, count: int) -> None:
        fig = figure(x_axis_type="datetime")
        _bokeh._bokeh_hidden_trades_overlay(fig, _hidden_trades(count), DEFAULT_PALETTE)
        stars = next(iter(fig.select(Scatter)))
        assert isinstance(stars, Scatter)
        assert stars.size == pytest.approx(1.75 * hidden_trade_marker_size(count))

    def test_many_stars_cover_a_fifth_of_the_area_of_few(self) -> None:
        small, large = (hidden_trade_marker_size(n) ** 2 for n in (MANY, FEW))
        assert small / large < 0.25


class TestLegendsBesideTheAxes:
    @pytest.mark.parametrize(
        ("key", "level"),
        (
            ("queue_position", Level.L3),
            ("liquidity_at_touch", Level.L2),
            ("order_activity", Level.L3),
        ),
    )
    def test_the_legend_is_right_of_the_axes(
        self, faces: Faces, key: str, level: Level
    ) -> None:
        fig = plot(key, level=level, **faces.payload(key, level))
        fig.canvas.draw()
        ax = fig.axes[0]
        legend = ax.get_legend()
        assert legend is not None
        assert legend.get_window_extent().x0 >= ax.get_window_extent().x1
        assert legend.get_window_extent().x1 <= fig.bbox.x1


class TestBarsVolumeAxis:
    def test_plotly_places_the_volume_ticks_itself(self) -> None:
        trades = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2026-12-07 14:30", periods=12, freq="10s", tz="UTC"
                ),
                "price": np.linspace(100.0, 101.1, 12),
                "volume": 1.0,
                "direction": pd.Categorical(["buy", "sell"] * 6),
            }
        )
        data = prepare.bars(bars(trades, rule="tick", threshold=4))
        fig = plot("bars", backend="plotly", **data)
        assert fig.layout.yaxis2.overlaying == "y"
        assert fig.layout.yaxis2.tickmode == "auto"
