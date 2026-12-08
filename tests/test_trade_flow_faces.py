"""VPIN, Kyle's lambda, trade imbalance and trade size draw what the data holds.

Also the gallery's sentence on how much of the printed trade volume a
Databento run's fills cover.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

from ob_analytics import Pipeline
from ob_analytics.data import load_data, save_data
from ob_analytics.databento import DatabentoSettings, DatabentoSource
from ob_analytics.flow_toxicity import KyleLambdaResult, VpinResult, kyle_lambda
from ob_analytics.schemas import FILLED_TRADE_VOLUME_ATTR, PRINTED_TRADE_VOLUME_ATTR
from ob_analytics.visualization import _bokeh, _matplotlib, _plotly
from ob_analytics.visualization._data import (
    _three_figures,
    prepare_kyle_lambda_data,
    prepare_trade_imbalance_data,
    prepare_trade_size_data,
    prepare_vpin_data,
)
from ob_analytics.visualization._palette import DEFAULT_PALETTE
from ob_analytics.visualization.gallery import GalleryModel, generate_gallery
from tests.test_databento import mbo_frame, px

T0 = pd.Timestamp("2026-01-05 14:30", tz="UTC")


def _legend_labels(ax: Axes) -> list[str]:
    legend = ax.get_legend()
    assert legend is not None
    return [t.get_text() for t in legend.get_texts()]


def _bars(ax: Axes) -> list[Rectangle]:
    return [p for p in ax.patches if isinstance(p, Rectangle)]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _vpin_result() -> VpinResult:
    starts = T0 + pd.to_timedelta([0, 600, 610, 615, 3600], unit="s")
    ends = T0 + pd.to_timedelta([590, 610, 615, 900, 3605], unit="s")
    table = pd.DataFrame(
        {
            "timestamp_start": starts,
            "timestamp_end": ends,
            "vpin": [0.1, 0.5, 0.9, 0.3, 0.2],
            "vpin_avg": [0.1, 0.3, 0.5, 0.45, 0.4],
            "n_trades": [50] * 5,
        }
    )
    return VpinResult(
        table, bucket_volume=10.0, bucket_volume_rule="given", n_buckets=3
    )


class TestVpin:
    def test_each_bar_spans_its_bucket(self):
        data = prepare_vpin_data(_vpin_result())
        ax = _matplotlib.mpl_vpin(data).axes[0]
        bars = [b for b in _bars(ax) if b.get_height() > 0]
        lefts = [b.get_x() for b in bars]
        rights = [b.get_x() + b.get_width() for b in bars]
        table = data["vpin_df"]
        assert lefts == pytest.approx(mdates.date2num(table["timestamp_start"]))
        assert rights == pytest.approx(mdates.date2num(table["timestamp_end"]))
        assert all(r <= l for r, l in zip(rights, lefts[1:], strict=False))
        assert all(b.get_alpha() is None for b in bars)

    def test_plotly_bars_span_their_buckets(self):
        data = prepare_vpin_data(_vpin_result())
        fig = _plotly.plotly_vpin(data)
        bar = next(t for t in fig.data if t.type == "bar")
        table = data["vpin_df"]
        spans = (table["timestamp_end"] - table["timestamp_start"]).dt.total_seconds()
        assert list(bar.width) == pytest.approx(list(spans * 1000.0))
        centres = pd.to_datetime(pd.Series(bar.x), utc=True)
        expected = (
            table["timestamp_start"]
            + (table["timestamp_end"] - table["timestamp_start"]) / 2
        )
        assert (centres.to_numpy() == expected.to_numpy()).all()
        assert bar.opacity is None

    def test_a_bucket_filled_in_an_instant_is_a_line(self):
        result = _vpin_result()
        table = result.table.copy()
        table["timestamp_start"] = table["timestamp_start"].where(
            table.index != 2, table["timestamp_end"]
        )
        data = prepare_vpin_data(
            VpinResult(
                table, bucket_volume=10.0, bucket_volume_rule="given", n_buckets=3
            )
        )
        assert "1 bucket filled in a single instant" in data["note"]
        ax = _matplotlib.mpl_vpin(data).axes[0]
        lines = [c for c in ax.collections if isinstance(c, LineCollection)]
        segments = lines[0].get_segments()
        assert len(segments) == 1
        assert segments[0][1][1] == pytest.approx(0.9)
        fig = _plotly.plotly_vpin(data)
        line = next(t for t in fig.data if t.type == "scatter" and not t.showlegend)
        assert list(line.y) == [0.0, 0.9, None]

    def test_the_threshold_is_explained(self):
        data = prepare_vpin_data(_vpin_result(), threshold=0.7)
        assert "rule-of-thumb alert level" in data["note"]
        ax = _matplotlib.mpl_vpin(data).axes[0]
        labels = _legend_labels(ax)
        assert data["threshold_label"] in labels
        names = [t.name for t in _plotly.plotly_vpin(data).data]
        assert data["threshold_label"] in names


def _kyle_result(*, outlier: bool, ci: bool = True) -> KyleLambdaResult:
    rng = np.random.default_rng(1)
    flow = rng.normal(0, 1_000, 60)
    delta = 2e-5 * flow + rng.normal(0, 0.01, 60)
    if outlier:
        flow = np.r_[flow, -155_000.0]
        delta = np.r_[delta, -0.4]
    table = pd.DataFrame(
        {
            "timestamp": T0 + pd.to_timedelta(np.arange(len(flow)) * 300, unit="s"),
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
        ci_low=float(slope) * 0.5 if ci else float("nan"),
        ci_high=float(slope) * 1.5 if ci else float("nan"),
    )


class TestKyleLambda:
    @pytest.mark.parametrize(
        ("value", "text"),
        [
            (0.000004, "4.00×10⁻⁶"),
            (3.6712e-6, "3.67×10⁻⁶"),
            (-0.0123456, "-0.0123"),
            (0.5, "0.500"),
            (123.456, "123"),
            (98765.0, "9.88×10⁴"),
            (0.0, "0.00"),
            (9999.5, "1.00×10⁴"),
            (0.00367, "0.00367"),
            (-7.19e-5, "-7.19×10⁻⁵"),
        ],
    )
    def test_three_significant_figures(self, value, text):
        assert _three_figures(value) == text

    def test_the_label_has_three_figures_and_a_unit(self):
        result = _kyle_result(outlier=False)
        data = prepare_kyle_lambda_data(result)
        assert data["lambda_label"] == (
            f"λ = {_three_figures(result.lambda_)} ΔPrice per unit of net volume"
        )
        assert data["subtitle"] == "R² = 0.500, t = 3.00, 60 windows"

    def test_one_window_that_carries_the_fit_is_named(self):
        data = prepare_kyle_lambda_data(_kyle_result(outlier=True))
        assert data["note"].startswith("One window carries much of the fit")
        assert "net volume -155,000" in data["note"]
        assert "2026-01-05 19:30 UTC" in data["note"]

    def test_no_note_when_no_window_carries_the_fit(self):
        assert prepare_kyle_lambda_data(_kyle_result(outlier=False))["note"] == ""

    def test_the_interval_is_drawn_when_the_result_has_one(self):
        result = _kyle_result(outlier=False)
        data = prepare_kyle_lambda_data(result)
        fit = data["fit_line"]
        mid = fit["x"].iloc[0]
        centre_x = result.table["signed_volume"].mean()
        assert (fit["y_low"].iloc[0] - fit["y"].iloc[0]) == pytest.approx(
            (result.ci_low - result.lambda_) * (mid - centre_x)
        )
        ax = _matplotlib.mpl_kyle_lambda(data).axes[0]
        labels = _legend_labels(ax)
        assert labels == [data["interval_label"], data["lambda_label"]]
        names = [t.name for t in _plotly.plotly_kyle_lambda(data).data]
        assert names[1:] == [data["interval_label"], data["lambda_label"]]

    def test_no_interval_without_a_bootstrap(self):
        data = prepare_kyle_lambda_data(_kyle_result(outlier=False, ci=False))
        assert "y_low" not in data["fit_line"]
        assert data["interval_label"] == ""

    def test_the_frame_holds_the_windows_not_the_interval(self):
        result = _kyle_result(outlier=True)
        data = prepare_kyle_lambda_data(result)
        lo, hi = data["y_range"]
        assert lo <= result.table["delta_price"].min()
        assert hi >= result.table["delta_price"].max()
        ax = _matplotlib.mpl_kyle_lambda(data).axes[0]
        assert ax.get_ylim() == pytest.approx(data["y_range"])
        fig = _plotly.plotly_kyle_lambda(data)
        assert list(fig.layout.yaxis.range) == pytest.approx(list(data["y_range"]))

    def test_the_regression_is_unchanged(self):
        rng = np.random.default_rng(3)
        trades = pd.DataFrame(
            {
                "timestamp": T0 + pd.to_timedelta(np.arange(400) * 7, unit="s"),
                "price": 100 + np.cumsum(rng.normal(0, 0.01, 400)),
                "volume": rng.uniform(1, 5, 400),
                "direction": rng.choice(["buy", "sell"], 400),
            }
        )
        result = kyle_lambda(trades, window="1min", n_boot=50)
        data = prepare_kyle_lambda_data(result)
        assert data["lambda_"] == result.lambda_


def _imbalance(values) -> pd.DataFrame:
    n = len(values)
    return pd.DataFrame(
        {
            "timestamp": T0 + pd.to_timedelta(np.arange(n) * 60, unit="s"),
            "trade_imbalance": values,
            "n_trades": [20] * n,
        }
    )


def _trades(n: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": T0 + pd.to_timedelta(np.arange(n) * 10, unit="s"),
            "price": np.linspace(100, 101, n),
        }
    )


class TestTradeImbalance:
    def test_bars_have_no_edge_and_the_legend_names_the_colours(self):
        data = prepare_trade_imbalance_data(_imbalance([0.5, -0.3, 0.2]), _trades())
        fig = _matplotlib.mpl_trade_imbalance(data)
        ax, ax2 = fig.axes
        bars = [b for b in _bars(ax) if b.get_width() > 0]
        assert len(bars) == 3
        assert all(b.get_linewidth() == 0 for b in bars)
        labels = _legend_labels(ax2)
        assert labels == [data["buy_label"], data["sell_label"], "Price"]

    def test_the_price_line_is_dark(self):
        data = prepare_trade_imbalance_data(_imbalance([0.5, -0.3]), _trades())
        ax2 = _matplotlib.mpl_trade_imbalance(data).axes[1]
        dark = mcolors.to_rgba(DEFAULT_PALETTE.price_line)
        assert mcolors.to_rgba(ax2.lines[0].get_color()) == dark
        assert mcolors.to_rgba(ax2.yaxis.label.get_color()) == dark
        tick = ax2.get_yticklabels()[0]
        assert mcolors.to_rgba(tick.get_color()) == dark

    def test_plotly_draws_one_trace_per_side(self):
        data = prepare_trade_imbalance_data(_imbalance([0.5, -0.3, 0.2]), _trades())
        fig = _plotly.plotly_trade_imbalance(data)
        bars = [t for t in fig.data if t.type == "bar"]
        assert [t.name for t in bars] == [data["buy_label"], data["sell_label"]]
        assert [len(t.y) for t in bars] == [2, 1]
        assert all(t.marker.line.width == 0 for t in bars)
        assert {t.marker.color for t in bars} == {
            DEFAULT_PALETTE.buy,
            DEFAULT_PALETTE.sell,
        }

    def test_one_side_only(self):
        data = prepare_trade_imbalance_data(_imbalance([0.5, 0.2]), None)
        ax = _matplotlib.mpl_trade_imbalance(data).axes[0]
        labels = _legend_labels(ax)
        assert labels == [data["buy_label"]]


class TestTradeSize:
    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(0)
        n = 40
        trades = pd.DataFrame(
            {
                "timestamp": T0 + pd.to_timedelta(np.arange(n), unit="s"),
                "price": np.full(n, 100.0),
                "volume": 10 ** rng.uniform(-1, 3, n),
                "direction": rng.choice(["buy", "sell"], n),
            }
        )
        return prepare_trade_size_data(trades, size_bins=20)

    def test_the_axis_has_room_beyond_the_outer_bars(self, data):
        edges = np.log10(data["size_edges"])
        half = (edges[-1] - edges[0]) / 20 / 2
        lo, hi = np.log10(data["x_range"])
        assert lo == pytest.approx(edges[0] - half)
        assert hi == pytest.approx(edges[-1] + half)

    def test_every_backend_uses_the_range(self, data):
        ax = _matplotlib.mpl_trade_size(data).axes[0]
        assert ax.get_xlim() == pytest.approx(data["x_range"])
        fig = _plotly.plotly_trade_size(data)
        assert list(fig.layout.xaxis.range) == pytest.approx(
            list(np.log10(data["x_range"]))
        )
        bokeh = _bokeh.bokeh_trade_size(data)
        assert (bokeh.x_range.start, bokeh.x_range.end) == pytest.approx(
            data["x_range"]
        )


AUCTION = [
    (1, "A", "B", px(100.00), 100),
    (2, "A", "A", px(100.05), 100),
    (0, "T", "B", px(100.05), 3),
    (2, "F", "A", px(100.05), 3),
    (2, "M", "A", px(100.05), 97),
    (0, "T", "N", px(100.00), 5000),
]


class TestFillCoverage:
    @pytest.fixture
    def result(self):
        with pytest.warns(UserWarning, match="fills account for"):
            return Pipeline(source=DatabentoSource()).run(mbo_frame(AUCTION))

    def test_the_loader_counts_both_volumes(self, result):
        assert result.events.attrs[FILLED_TRADE_VOLUME_ATTR] == 3
        assert result.events.attrs[PRINTED_TRADE_VOLUME_ATTR] == 5003

    def test_the_counts_survive_a_save(self, result, tmp_path):
        save_data(result.tables(), tmp_path, config=result.config)
        attrs = load_data(tmp_path)["events"].attrs
        assert attrs[FILLED_TRADE_VOLUME_ATTR] == 3
        assert attrs[PRINTED_TRADE_VOLUME_ATTR] == 5003

    def test_trades_from_prints_counts_nothing(self):
        source = DatabentoSource(settings=DatabentoSettings(trades_from="prints"))
        result = Pipeline(source=source).run(mbo_frame(AUCTION))
        assert FILLED_TRADE_VOLUME_ATTR not in result.events.attrs

    def test_the_gallery_says_what_share_it_shows(self, result, tmp_path):
        page = generate_gallery(
            result, tmp_path, model=GalleryModel(concepts=[]), backends=["matplotlib"]
        ).read_text()
        assert "The trade plots show 0.06% of the printed trade volume" in page

    def test_no_sentence_when_the_fills_cover_the_prints(self, tmp_path):
        records = AUCTION[:5]
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(records))
        page = generate_gallery(
            result, tmp_path, model=GalleryModel(concepts=[]), backends=["matplotlib"]
        ).read_text()
        assert "printed trade volume" not in page
