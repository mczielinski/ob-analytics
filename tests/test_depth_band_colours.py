"""The depth bands take their hues from the theme's side colours."""

from __future__ import annotations

import colorsys

import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb

from ob_analytics.visualization import PlotTheme, plot, prepare
from ob_analytics.visualization._data import _depth_band_palette
from ob_analytics.visualization._palette import DEFAULT_PALETTE, Palette

CUSTOM = Palette(bid="#00aa44", ask="#8800cc")
LUMA = np.array([0.2126, 0.7152, 0.0722])


def _data() -> dict:
    times = pd.date_range("2024-01-01", periods=10, freq="s", tz="UTC")
    columns: dict = {"timestamp": times}
    for bps in (25, 50, 75):
        columns[f"bid_vol{bps}bps"] = np.ones(10)
        columns[f"ask_vol{bps}bps"] = np.ones(10)
    return prepare.depth_bands(pd.DataFrame(columns))


def _hue(colour) -> float:
    return colorsys.rgb_to_hsv(*to_rgb(colour))[0]


def _assert_side_hues(colours: dict, data: dict, palette: Palette) -> None:
    for names, side in (
        (data["bids_cols"], palette.bid),
        (data["asks_cols"], palette.ask),
    ):
        assert [_hue(colours[n]) for n in names] == pytest.approx(
            [_hue(side)] * len(names), abs=0.01
        )


@pytest.mark.parametrize("palette", [DEFAULT_PALETTE, CUSTOM])
def test_matplotlib_draws_bands_and_legend_in_the_side_hues(palette: Palette) -> None:
    data = _data()
    figure = plot("depth_bands", "L2", theme=PlotTheme(palette=palette), **data)
    ax = figure.axes[0]

    bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
    drawn = {
        name: tuple(np.asarray(band.get_facecolor())[0][:3])
        for name, band in zip(data["all_cols"], bands, strict=True)
    }
    _assert_side_hues(drawn, data, palette)

    legend = ax.get_legend()
    assert legend is not None
    for text, patch in zip(legend.get_texts(), legend.get_patches(), strict=True):
        assert patch.get_facecolor()[:3] == pytest.approx(drawn[text.get_text()])


@pytest.mark.parametrize("palette", [DEFAULT_PALETTE, CUSTOM])
def test_plotly_draws_bands_and_legend_in_the_side_hues(palette: Palette) -> None:
    pytest.importorskip("plotly")
    figure = plot(
        "depth_bands",
        "L2",
        backend="plotly",
        theme=PlotTheme(palette=palette),
        **(data := _data()),
    )
    fills = {t.name: t.fillcolor for t in figure.data if t.fillcolor}
    swatches = {t.name: t.marker.color for t in figure.data if t.showlegend}

    drawn = {
        name: tuple(int(v) / 255 for v in fill[5:-1].split(",")[:3])
        for name, fill in fills.items()
    }
    _assert_side_hues(drawn, data, palette)
    assert swatches
    assert swatches == {name: fills[name] for name in swatches}


@pytest.mark.parametrize(
    "bid, ask",
    [
        (DEFAULT_PALETTE.bid, DEFAULT_PALETTE.ask),
        (CUSTOM.bid, CUSTOM.ask),
        ("#000080", "#ffff00"),
        ("black", "#eeeeee"),
    ],
)
def test_the_two_sides_have_the_same_luminance(bid: str, ask: str) -> None:
    bids = np.array(_depth_band_palette(6, bid))[:, :3] @ LUMA
    asks = np.array(_depth_band_palette(6, ask))[:, :3] @ LUMA
    assert bids == pytest.approx(asks)
    assert np.all(np.diff(bids) > 0)


def test_a_gray_side_colour_gives_a_gray_ramp() -> None:
    for red, green, blue, _ in _depth_band_palette(6, "#777777"):
        assert red == pytest.approx(green) == pytest.approx(blue)
