"""The depth heatmap's colour rule: limits, ticks, blank cells and row height."""

from __future__ import annotations

import base64
import inspect
import io

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from ob_analytics.visualization import _data, plot, prepare
from ob_analytics.visualization._data import DEPTH_COLORMAP

T0 = pd.Timestamp("2026-12-07 14:28:00", tz="UTC")
JUMP = T0 + pd.Timedelta(minutes=20)
END = T0 + pd.Timedelta(minutes=25)


def _one_level_depth() -> pd.DataFrame:
    """One level at 0.30 that holds 3.5 million, then 4.25 million from JUMP."""
    times = [T0, T0 + pd.Timedelta(minutes=10), JUMP, END]
    return pd.DataFrame(
        {
            "timestamp": times,
            "price": [0.30] * 4,
            "volume": [3_500_000.0, 3_520_000.0, 4_250_000.0, 4_250_000.0],
            "direction": ["ask"] * 4,
        }
    )


def _book_depth() -> pd.DataFrame:
    """Four levels a cent apart; the level at 100.02 is empty for a while."""
    rows = [
        (0, 100.00, 5.0),
        (0, 100.01, 40.0),
        (0, 100.02, 300.0),
        (0, 100.03, 9_000.0),
        (5, 100.00, 7.0),
        (5, 100.02, 0.0),
        (10, 100.01, 60.0),
        (15, 100.02, 250.0),
        (20, 100.03, 12_000.0),
        (25, 100.00, 5.0),
        (25, 100.01, 60.0),
        (25, 100.02, 250.0),
        (25, 100.03, 12_000.0),
    ]
    return pd.DataFrame(
        {
            "timestamp": [T0 + pd.Timedelta(minutes=m) for m, _, _ in rows],
            "price": [p for _, p, _ in rows],
            "volume": [v for _, _, v in rows],
            "direction": ["bid"] * len(rows),
        }
    )


def _is_round(value: float) -> bool:
    return float(f"{value:.0e}"[0]) in (1.0, 2.0, 5.0) and float(f"{value:.0e}") == (
        pytest.approx(value)
    )


class TestColorLimits:
    def test_log_limits_are_round_values_around_the_sizes(self):
        volume = np.array([np.nan, 16.0, 60.0, 100.0, 743.0, 13_340.0])
        assert _data.color_limits(volume, 0.0) == (20.0, 20_000.0)

    def test_log_limits_cover_at_least_a_factor_of_ten(self):
        volume = np.array([3_500_000.0, 3_520_000.0, 4_250_000.0])
        limits = _data.color_limits(volume, 0.0)
        assert limits == (500_000.0, 5_000_000.0)
        assert limits[1] / limits[0] >= _data.SCALE_MIN_RATIO

    def test_one_size_alone_still_has_a_range(self):
        assert _data.color_limits(np.array([306.0]), 0.0) == (50.0, 500.0)

    def test_a_few_dust_sizes_do_not_set_the_bottom(self):
        volume = np.concatenate([np.full(3, 1e-8), np.full(97, 0.5), [42.8]])
        assert _data.color_limits(volume, 0.0) == (0.5, 50.0)

    @pytest.mark.parametrize("col_bias", [1.0, 0.4, 0.1])
    def test_linear_and_power_limits_start_at_zero(self, col_bias):
        volume = np.array([3_500_000.0, 4_250_000.0])
        assert _data.color_limits(volume, col_bias) == (0.0, 5_000_000.0)

    @pytest.mark.parametrize("col_bias", [1.0, 0.0])
    def test_no_positive_size_has_no_limits(self, col_bias):
        assert _data.color_limits(np.array([np.nan, 0.0]), col_bias) is None

    @pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
    def test_limits_scale_with_the_unit(self, scale):
        rng = np.random.default_rng(0)
        volume = rng.lognormal(2.0, 1.5, 5_000)
        limits = _data.color_limits(volume, 0.0)
        scaled = _data.color_limits(volume * scale, 0.0)
        assert limits is not None
        assert scaled == pytest.approx((limits[0] * scale, limits[1] * scale))


class TestColourBarTicks:
    @pytest.mark.parametrize(
        "limits",
        [(500_000.0, 5_000_000.0), (10.0, 20_000.0), (0.001, 10.0), (1.0, 200_000.0)],
    )
    def test_log_ticks_are_round_and_include_both_limits(self, limits):
        _, positions, labels = _data.biased_color_norm(np.empty(0), 0.0, limits=limits)
        low, high = limits
        values = [np.exp(np.log(low) + p * np.log(high / low)) for p in positions]
        assert positions[0] == 0.0 and positions[-1] == 1.0
        assert all(_is_round(v) for v in values)
        assert np.diff(positions).min() >= 0.125 - 1e-9
        assert len(labels) >= 3

    def test_log_labels_are_short_and_mark_the_clamped_bottom(self):
        _, _, labels = _data.biased_color_norm(
            np.empty(0), 0.0, limits=(500_000.0, 5_000_000.0)
        )
        assert labels == ["≤ 500k", "1M", "2M", "5M"]

    def test_log_ticks_prefer_powers_of_ten(self):
        _, _, labels = _data.biased_color_norm(
            np.empty(0), 0.0, limits=(1.0, 200_000.0)
        )
        assert labels == ["≤ 1", "10", "100", "1k", "10k", "200k"]

    def test_linear_ticks_are_evenly_spaced_from_zero(self):
        _, positions, labels = _data.biased_color_norm(
            np.empty(0), 1.0, limits=(0.0, 5_000_000.0)
        )
        assert labels == ["0", "1M", "2M", "3M", "4M", "5M"]
        assert positions == pytest.approx([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    def test_power_ticks_are_round_and_apart(self):
        _, positions, labels = _data.biased_color_norm(
            np.empty(0), 0.1, limits=(0.0, 20_000.0)
        )
        assert labels[0] == "0" and labels[-1] == "20k"
        assert np.diff(positions).min() >= 0.125 - 1e-9

    @pytest.mark.parametrize(
        ("value", "label"),
        [
            (0.0, "0"),
            (1e-8, "1e-8"),
            (0.001, "0.001"),
            (0.5, "0.5"),
            (250.0, "250"),
            (1_500.0, "1.5k"),
            (200_000.0, "200k"),
            (5_000_000.0, "5M"),
            (2e9, "2B"),
        ],
    )
    def test_tick_labels(self, value, label):
        assert _data.format_volume_tick(value) == label

    def test_a_size_under_the_bottom_takes_the_darkest_colour(self):
        position, _, _ = _data.biased_color_norm(
            np.array([1e-8, 10.0, 20_000.0, 1e9]), 0.0, limits=(10.0, 20_000.0)
        )
        assert list(position) == [0.0, 0.0, 1.0, 1.0]


class TestBlankCells:
    def test_every_size_is_solid_and_only_a_missing_one_is_clear(self):
        alpha = _data.level_alpha(np.array([1e-8, 1.0, np.nan, 5e6]))
        assert list(alpha) == [1.0, 1.0, 0.0, 1.0]

    def test_the_smallest_sizes_are_drawn_solid(self):
        data = prepare.depth_heatmap(_book_depth(), show_all_depth=True)
        fig = plot("depth_heatmap", **data)
        (image,) = fig.axes[0].images
        alpha = np.asarray(image.get_array())[..., -1]
        grid = data["image"]["volume"]
        assert set(np.unique(alpha)) == {0.0, 1.0}
        np.testing.assert_array_equal(alpha == 0.0, np.isnan(grid))
        assert np.isnan(grid).any()

    def test_the_legend_names_the_blank_cell(self):
        data = prepare.depth_heatmap(_book_depth(), show_all_depth=True)
        assert data["blank_label"] == "Blank: no size"
        ax = plot("depth_heatmap", **data).axes[0]
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "Blank: no size" in labels

    def test_the_label_counts_unchanged_levels_left_out(self):
        depth = pd.DataFrame(
            {
                "timestamp": [T0, T0, T0, T0 + pd.Timedelta(minutes=5)],
                "price": [0.04, 0.05, 0.09, 0.04],
                "volume": [30.0, 12.0, 306.0, 40.0],
                "direction": ["bid", "bid", "ask", "bid"],
            }
        )
        data = prepare.depth_heatmap(depth, end_time=END)
        assert data["blank_label"] == ("Blank: no size, or 2 unchanged levels left out")

    def test_the_colour_bar_title_names_the_scale(self):
        depth = _book_depth()
        assert (
            prepare.depth_heatmap(depth)["size_label"]
            == "Resting size (instrument units; log scale)"
        )
        assert (
            prepare.depth_heatmap(depth, col_bias=1.0)["size_label"]
            == "Resting size (instrument units; linear scale)"
        )
        assert (
            prepare.depth_heatmap(depth, col_bias=0.4)["size_label"]
            == "Resting size (instrument units; power scale)"
        )

    def test_the_payload_has_no_faint_limit(self):
        assert "faint_below" not in prepare.depth_heatmap(_book_depth())


class TestOneLevelBook:
    def test_the_default_scale_is_log(self):
        default = inspect.signature(prepare.depth_heatmap).parameters["col_bias"]
        assert default.default == 0.0

    def test_the_level_is_filled_the_whole_time(self):
        data = prepare.depth_heatmap(_one_level_depth(), tick_size=0.01)
        grid = data["image"]["volume"]
        assert grid.shape[0] == 1
        assert not np.isnan(grid).any()

    def test_the_level_is_one_tick_tall(self):
        data = prepare.depth_heatmap(_one_level_depth(), tick_size=0.01)
        assert data["image"]["price_step"] == 0.01
        assert data["y_range"] == pytest.approx((0.295, 0.305))
        (image,) = plot("depth_heatmap", **data).axes[0].images
        assert image.get_extent()[2:] == pytest.approx([0.295, 0.305])

    def test_the_limits_are_not_the_level_s_own_range(self):
        data = prepare.depth_heatmap(_one_level_depth(), tick_size=0.01)
        assert data["color_limits"] == (500_000.0, 5_000_000.0)

    def test_the_jump_changes_the_colour_and_the_small_move_does_not(self):
        data = prepare.depth_heatmap(_one_level_depth(), tick_size=0.01)
        (image,) = plot("depth_heatmap", **data).axes[0].images
        row = np.asarray(image.get_array())[0]
        before, after = row[100, :3], row[-100, :3]
        assert np.abs(after - before).max() > 0.08
        assert np.abs(row[100, :3] - row[500, :3]).max() < 0.02

    def test_the_tick_is_read_from_the_whole_depth_table(self):
        static = pd.DataFrame(
            {
                "timestamp": [T0, T0],
                "price": [0.29, 0.50],
                "volume": [900.0, 800.0],
                "direction": ["bid", "ask"],
            }
        )
        depth = pd.concat([_one_level_depth(), static], ignore_index=True)
        data = prepare.depth_heatmap(depth, start_time=T0, end_time=END)
        assert set(data["depth"]["price"]) == {0.30}
        assert data["image"]["price_step"] == pytest.approx(0.01)
        assert data["blank_label"] == ("Blank: no size, or 2 unchanged levels left out")


class TestRowHeight:
    def test_two_levels_far_apart_are_each_one_tick_tall(self):
        depth = _book_depth()
        depth = depth[depth["price"].isin([100.00, 100.03])]
        data = prepare.depth_heatmap(depth, tick_size=0.01, show_all_depth=True)
        grid = data["image"]["volume"]
        assert data["image"]["price_step"] == 0.01
        assert grid.shape[0] == 4
        assert np.isnan(grid[1:3]).all()
        assert not np.isnan(grid[[0, 3]]).any()

    def test_y_range_takes_in_each_row_whole(self):
        data = prepare.depth_heatmap(_book_depth(), show_all_depth=True)
        assert data["y_range"] == pytest.approx((99.995, 100.035))

    def test_y_range_takes_in_the_quotes_inside_the_price_range(self):
        spread = pd.DataFrame(
            {
                "timestamp": [T0, END],
                "best_bid_price": [99.99, 99.99],
                "best_ask_price": [100.04, 107.0],
            }
        )
        data = prepare.depth_heatmap(
            _book_depth(),
            spread=spread,
            show_all_depth=True,
            price_from=99.9,
            price_to=100.1,
        )
        assert data["y_range"] == pytest.approx((99.985, 100.045))


class TestBackendsAgree:
    @pytest.fixture(params=[_one_level_depth, _book_depth])
    def data(self, request) -> dict:
        return prepare.depth_heatmap(
            request.param(), tick_size=0.01, show_all_depth=True
        )

    def _expected(self, data: dict) -> tuple[np.ndarray, list[float], list[str]]:
        return _data.biased_color_norm(
            data["image"]["volume"], data["col_bias"], limits=data["color_limits"]
        )

    def test_matplotlib(self, data):
        from matplotlib import colormaps

        position, ticks, labels = self._expected(data)
        fig = plot("depth_heatmap", **data)
        ax, colorbar = fig.axes[:2]
        (image,) = ax.images
        rgba = np.asarray(image.get_array())
        filled = ~np.isnan(data["image"]["volume"])
        np.testing.assert_allclose(
            rgba[filled][:, :3], colormaps[DEPTH_COLORMAP](position[filled])[:, :3]
        )
        assert list(colorbar.get_yticks()) == pytest.approx(ticks)
        assert [t.get_text() for t in colorbar.get_yticklabels()] == labels
        assert colorbar.get_ylabel() == data["size_label"]
        assert ax.get_title(loc="left") == "Depth Heatmap"

    def test_plotly(self, data):
        pytest.importorskip("plotly")
        from matplotlib import colormaps
        from PIL import Image

        position, ticks, labels = self._expected(data)
        fig = plot("depth_heatmap", backend="plotly", **data)
        (picture,) = fig.layout.images
        step = data["image"]["price_step"]
        assert picture.sizey == pytest.approx(step * data["image"]["volume"].shape[0])
        bar = next(t for t in fig.data if t.name == "Depth").marker.colorbar
        assert list(bar.tickvals) == pytest.approx(ticks)
        assert list(bar.ticktext) == labels
        assert bar.title.text == data["size_label"]
        assert data["blank_label"] in [
            t.name for t in fig.data if t.showlegend is not False
        ]
        assert fig.layout.title.text.startswith("Depth Heatmap")
        expected = colormaps[DEPTH_COLORMAP](position, bytes=True)
        expected[..., 3] = np.where(np.isnan(data["image"]["volume"]), 0, 255)
        encoded = picture.source.split(",", 1)[1]
        drawn = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))))
        repeat = drawn.shape[0] // expected.shape[0]
        np.testing.assert_array_equal(drawn[::repeat][::-1], expected)

    def test_bokeh(self, data):
        pytest.importorskip("bokeh")
        from bokeh.models import ColorBar, Legend

        _, ticks, labels = self._expected(data)
        fig = plot("depth_heatmap", backend="bokeh", **data)
        (image,) = [r for r in fig.renderers if type(r.glyph).__name__ == "ImageRGBA"]
        rgba = np.asarray(image.data_source.data["image"][0], dtype=np.uint32)
        alpha = rgba.view(np.uint8).reshape(*rgba.shape, 4)[..., 3]
        np.testing.assert_array_equal(alpha == 0, np.isnan(data["image"]["volume"]))
        assert set(np.unique(alpha)) <= {0, 255}
        assert image.glyph.dh == pytest.approx(
            data["image"]["price_step"] * rgba.shape[0]
        )
        (bar,) = [r for r in fig.right if isinstance(r, ColorBar)]
        assert list(bar.ticker.ticks) == pytest.approx(ticks)
        assert [bar.major_label_overrides[t] for t in bar.ticker.ticks] == labels
        assert bar.title == data["size_label"]
        (legend,) = [r for r in fig.below if isinstance(r, Legend)]
        names = [item.label.value for item in legend.items]
        assert data["blank_label"] in names
        assert fig.title.text == "Depth Heatmap"
