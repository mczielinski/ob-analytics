"""The Plotly and Bokeh pictures of the bundled sample read as the Matplotlib ones do.

Issue #585 found defects that only a person looking at a picture would see:
SI tick labels, a legend over a colour bar, a linear colour scale that hides
all but one cell.  These tests check the figure objects for each fix, so a
change that brings one back fails here.  ``tests/test_every_face.py`` draws
every declared face on every backend; ``scripts/render_face_images.py``
writes the images to look at.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ob_analytics.pipeline import PipelineResult
from ob_analytics.protocols import Level
from ob_analytics.visualization import _concepts, plot
from ob_analytics.visualization.gallery import PlotSpec, build_gallery_model

go = pytest.importorskip("plotly.graph_objects")

from ob_analytics.visualization._plotly import (
    _SIZE_TITLE,
    PRICE_TICKS,
    SIZE_TICKS,
    _format_axes,
)

L2, L3 = Level.L2, Level.L3


@pytest.fixture(scope="module")
def specs(
    bundled_sample_result: PipelineResult,
) -> dict[tuple[str, Level | None], PlotSpec]:
    """How the gallery binds each face of the bundled sample."""
    model = build_gallery_model(bundled_sample_result)
    found: dict[tuple[str, Level | None], PlotSpec] = {
        (concept.key, level): spec
        for concept in model.concepts
        for level, spec in concept.variants.items()
    }
    found.update({(spec.plot_name, None): spec for spec in model.analytics})
    return found


def _draw(specs: dict, key: str, level: Level | None, backend: str) -> Any:
    spec = specs[key, level]
    return plot(key, level, backend=backend, **spec.prepare(**spec.prep_kwargs))


def test_price_axis_takes_the_price_format() -> None:
    fig = _format_axes(go.Figure(layout={"yaxis": {"title": {"text": "Price"}}}))
    assert fig.layout.yaxis.exponentformat == "none"
    assert fig.layout.yaxis.separatethousands is True
    assert fig.layout.yaxis.tickformat is None


def test_size_axis_takes_the_size_format() -> None:
    fig = _format_axes(
        go.Figure(layout={"xaxis": {"title": {"text": "Size (per order)"}}})
    )
    assert fig.layout.xaxis.tickformat == SIZE_TICKS["tickformat"]
    assert fig.layout.xaxis.exponentformat == "none"


def test_date_and_labelled_axes_are_left_alone() -> None:
    fig = go.Figure(
        layout={
            "xaxis": {"type": "date"},
            "yaxis": {"tickvals": [0, 1], "ticktext": ["no", "yes"]},
            "yaxis2": {"tickformat": ".0%", "overlaying": "y"},
        }
    )
    _format_axes(fig)
    assert fig.layout.xaxis.exponentformat is None
    assert fig.layout.yaxis.exponentformat is None
    assert fig.layout.yaxis2.tickformat == ".0%"


def test_a_theme_tick_format_is_kept() -> None:
    from ob_analytics.visualization._theme import PlotTheme

    theme = PlotTheme(plotly_layout={"yaxis": {"tickformat": ".2f"}})
    from ob_analytics.visualization import _data

    times = pd.date_range("2026-01-01", periods=3, freq="min", tz="UTC")
    data = _data.prepare_time_series_data(
        timestamp=pd.Series(times), series=pd.Series([1.0, 2.0, 3.0]), y_label="Size"
    )
    fig = plot("time_series", None, backend="plotly", theme=theme, **data)
    assert fig.layout.yaxis.tickformat is None  # the theme's ".2f" applies


def test_a_theme_legend_place_is_kept() -> None:
    from ob_analytics.visualization._plotly import _clear_legend, _template
    from ob_analytics.visualization._theme import PlotTheme

    theme = PlotTheme(plotly_layout={"legend": {"x": 0.01, "y": 0.99}})
    fig = go.Figure(
        layout={
            "template": _template(go, theme),
            "yaxis2": {"side": "right", "overlaying": "y"},
        }
    )
    assert _clear_legend(fig).layout.legend.x is None


def test_an_axis_only_a_trace_names_is_formatted() -> None:
    fig = go.Figure(go.Scatter(x=[1, 2], y=[3, 4], xaxis="x3", yaxis="y3"))
    _format_axes(fig)
    assert fig.layout.xaxis3.exponentformat == "none"
    assert fig.layout.yaxis3.exponentformat == "none"


def test_each_registered_plotly_renderer_finishes_its_figure() -> None:
    from ob_analytics.visualization._plotly import FINISHED_RENDERERS
    from ob_analytics.visualization._renderers import RENDERERS

    plotly = [
        RENDERERS.get((key, level, backend))
        for key, level, backend in _concepts.PLOTS
        if backend == "plotly"
    ]
    assert plotly
    assert all(fn in FINISHED_RENDERERS for fn in plotly)


def test_no_plotly_face_of_the_sample_has_an_si_axis(specs: dict) -> None:
    unformatted = []
    for key, level, backend in _concepts.PLOTS:
        if backend != "plotly" or (key, level) not in specs:
            continue
        fig = _draw(specs, key, level, "plotly")
        for name in fig.layout:
            if not name[1:].startswith("axis"):
                continue
            axis = fig.layout[name]
            if axis.type in ("date", "category") or axis.ticktext is not None:
                continue
            if axis.exponentformat != PRICE_TICKS["exponentformat"]:
                unformatted.append(f"{key} {level} {name}")
            title = axis.title.text or ""
            if (
                _SIZE_TITLE.search(title)
                and axis.tickformat != SIZE_TICKS["tickformat"]
            ):
                unformatted.append(f"{key} {level} {name} ({title})")
    assert not unformatted


@pytest.mark.parametrize("key", ["trade_imbalance", "book_signals"])
def test_legend_is_clear_of_the_right_axis(specs: dict, key: str) -> None:
    from ob_analytics.visualization._plotly import LEGEND_BELOW

    fig = _draw(specs, key, None, "plotly")
    axes = [n for n in fig.layout if n[0] in "xy" and n[1:].startswith("axis")]
    assert any(fig.layout[n].side == "right" for n in axes)
    assert fig.layout.legend.yref == LEGEND_BELOW["yref"]
    assert fig.layout.legend.y == 0


def test_a_placed_legend_stays_where_it_is() -> None:
    from ob_analytics.visualization._plotly import _clear_legend

    fig = go.Figure(
        layout={"yaxis2": {"side": "right", "overlaying": "y"}, "legend": {"x": 0.1}}
    )
    assert _clear_legend(fig).layout.legend.x == 0.1


def test_cancellations_colour_is_log(specs: dict) -> None:
    fig = _draw(specs, "cancellations", L3, "plotly")
    heatmaps = [t for t in fig.data if t.type == "heatmap"]
    assert len(heatmaps) == 2
    for trace in heatmaps:
        counts = np.asarray(trace.customdata, dtype=float)
        np.testing.assert_allclose(np.asarray(trace.z, dtype=float), np.log10(counts))
    bar = fig.layout.coloraxis.colorbar
    assert bar.ticktext[0] == "1"
    assert all(text.replace(",", "").isdigit() for text in bar.ticktext)
    assert fig.layout.coloraxis.cmin == 0


def test_both_cancellation_panels_share_the_payload_placement_ticks(
    specs: dict,
) -> None:
    fig = _draw(specs, "cancellations", L3, "plotly")
    assert "0" in fig.layout.yaxis.ticktext
    assert fig.layout.yaxis2.ticktext == fig.layout.yaxis.ticktext
    assert fig.layout.xaxis.type == fig.layout.xaxis2.type == "log"
    assert fig.layout.yaxis2.title.text is None


def test_order_outcome_axis_reads_in_percent(specs: dict) -> None:
    fig = _draw(specs, "order_outcome", L3, "plotly")
    assert fig.layout.yaxis.title.text == "Orders that traded (%)"
    assert fig.layout.yaxis.ticksuffix == "%"
    bins = specs["order_outcome", L3].prepare(**specs["order_outcome", L3].prep_kwargs)[
        "bins"
    ]
    np.testing.assert_allclose(fig.data[0].y, bins["filled_pct"])
    axes = _draw(specs, "order_outcome", L3, "matplotlib").axes[0]
    axes.figure.canvas.draw()
    labels = [t.get_text() for t in axes.get_yticklabels() if t.get_text()]
    assert labels
    assert all(text.endswith("%") for text in labels)


def test_bokeh_order_outcome_axis_reads_in_percent(specs: dict) -> None:
    pytest.importorskip("bokeh")
    fig = _draw(specs, "order_outcome", L3, "bokeh")
    formatter = fig.yaxis[0].formatter
    assert type(formatter).__name__ == "CustomJSTickFormatter"
    assert "'%'" in formatter.code
    assert fig.yaxis[0].axis_label == "Orders that traded (%)"


def test_shared_axes_of_a_plotly_face_have_one_type(specs: dict) -> None:
    mismatched = []
    for key, level, backend in _concepts.PLOTS:
        if backend != "plotly" or (key, level) not in specs:
            continue
        fig = _draw(specs, key, level, "plotly")
        for name in fig.layout:
            if not name[1:].startswith("axis"):
                continue
            axis = fig.layout[name]
            if axis.matches is None:
                continue
            other = fig.layout[axis.matches[0] + "axis" + axis.matches[1:]]
            if (axis.type or "-") != (other.type or "-"):
                mismatched.append(f"{key} {level} {name}")
    assert not mismatched


@pytest.mark.parametrize("key", ["depth_chart", "book_snapshot"])
def test_l3_book_faces_leave_out_the_crossed_asks(specs: dict, key: str) -> None:
    # On the sample two asks from the start of the capture rest under the best
    # bid at the snapshot; drawn, they made a line along zero under the bids.
    spec = specs[key, L3]
    data = spec.prepare(**spec.prep_kwargs)
    assert data["asks"]["price"].min() > data["bids"]["price"].max()
    assert data["note"] == (
        "The L3 book leaves out 2 ask orders priced below the best bid."
    )


def test_heatmap_legend_is_clear_of_the_colour_bar(specs: dict) -> None:
    fig = _draw(specs, "depth_heatmap", L2, "plotly")
    legend = fig.layout.legend
    assert legend.orientation == "h"
    assert legend.yref == "container"
    assert legend.y == 0


def test_bokeh_heatmap_legend_is_outside_the_data(specs: dict) -> None:
    pytest.importorskip("bokeh")
    from bokeh.models import Legend

    fig = _draw(specs, "depth_heatmap", L2, "bokeh")
    (image,) = [r for r in fig.renderers if type(r.glyph).__name__ == "ImageRGBA"]
    rgba = np.asarray(image.data_source.data["image"][0], dtype=np.uint32)
    alpha = rgba.view(np.uint8).reshape(*rgba.shape, 4)[..., 3]
    volume = np.asarray(image.data_source.data["volume"][0])
    assert set(np.unique(alpha)) == {0, 26, 255}
    assert volume[alpha == 26].max() < volume[alpha == 255].min()
    assert not [r for r in fig.center if isinstance(r, Legend)]
    (legend,) = [r for r in fig.below if isinstance(r, Legend)]
    assert legend.orientation == "horizontal"


@pytest.mark.parametrize("level", [L2, L3])
def test_replay_legend_and_slider(specs: dict, level: Level) -> None:
    fig = _draw(specs, "book_replay", level, "plotly")
    # The legend sits in its own row over the panel titles, left of the toolbar.
    assert fig.layout.legend.x == 0
    assert fig.layout.legend.y > 1
    (slider,) = fig.layout.sliders
    # One label per frame would overlap: the steps show none.
    assert slider.font.color == "rgba(0,0,0,0)"
    assert slider.ticklen == 0
    assert slider.currentvalue.font.color not in (None, "rgba(0,0,0,0)")


def test_liquidity_rug_is_in_the_legend(specs: dict) -> None:
    fig = _draw(specs, "liquidity_at_touch", L2, "plotly")
    entries = [t.name for t in fig.data if t.showlegend is not False]
    assert {"Created (event)", "Cancelled (event)", "Filled (event)"} <= set(entries)
    lines = [t for t in fig.data if t.name in ("Best bid size", "Best ask size")]
    assert all(t.opacity < 1 for t in lines)


def test_trade_imbalance_price_line_reads_on_the_theme() -> None:
    from ob_analytics.visualization._theme import DEFAULT_THEME

    times = pd.date_range("2026-01-01", periods=4, freq="min", tz="UTC")
    data: dict[str, Any] = {
        "imbalance_df": pd.DataFrame(
            {"timestamp": times, "trade_imbalance": [0.5, -0.2, 0.1, -0.7]}
        ),
        "trades": pd.DataFrame({"timestamp": times, "price": [10.0, 11, 12, 11]}),
        "bar_gap": pd.Timedelta("1min"),
        "buy_label": "More buy volume",
        "sell_label": "More sell volume",
    }
    fig = plot("trade_imbalance", None, backend="plotly", **data)
    price = next(t for t in fig.data if t.name == "Price")
    assert price.line.color == DEFAULT_THEME.palette.price_line
    assert fig.layout.yaxis2.tickfont.color == DEFAULT_THEME.palette.price_line


def test_image_script_reads_its_sizes_and_finds_no_pages(tmp_path) -> None:
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parent.parent / "scripts" / "render_face_images.py"
    spec = importlib.util.spec_from_file_location("render_face_images", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    assert script._size("1100x650") == (1100, 650)
    # No gallery drawn and no browser run: the folders are empty.
    args = ["--output", str(tmp_path), "--skip-gallery", "--browser", "true"]
    assert script.main(args) == 0
