"""Plotly interactive rendering backend for ob-analytics.

Each ``plotly_*()`` function takes a prepared data dict (from
:mod:`~ob_analytics.visualization._data`) and returns a
:class:`plotly.graph_objects.Figure` with interactive zoom, pan, and hover.

Install via ``pip install ob-analytics[interactive]``.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from datetime import datetime
from functools import lru_cache, wraps
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd

from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import Level
from ob_analytics.visualization import _renderers
from ob_analytics.visualization._concepts import face_title
from ob_analytics.visualization._cuts import (
    columns_between_cuts,
    cuts_in_ms,
    cuts_within,
)
from ob_analytics.visualization._data import (
    BAR_LEGEND,
    DEPTH_COLORMAP,
    HIDDEN_TRADE_MARKER_SIZE,
    MAKER_SPAN_LABEL,
    NO_DEPTH_NOTICE,
    QUEUE_WAIT_BOX_WIDTH,
    QUEUE_WAIT_OFFSETS,
    biased_color_norm,
    check_book_payload_level,
    depth_band_colors,
    events_histogram_label,
    events_histogram_title,
    hidden_trade_marker_size,
    l1_card_texts,
    level_alpha,
    mpl_marker_area_to_plotly_size,
    refill_marker_size,
    trade_tape_layers,
)
from ob_analytics.visualization._labels import (
    format_number,
    instant_text,
    notice_lines,
    price_label,
    size_label,
    time_axis_label,
    time_cuts_text,
    time_zone,
)
from ob_analytics.visualization._palette import Palette, sequential_colorscale
from ob_analytics.visualization._theme import DEFAULT_THEME, PlotTheme

L2, L3 = Level.L2, Level.L3

_Fn = TypeVar("_Fn", bound=Callable[..., Any])

FINISHED_RENDERERS: set[Callable[..., Any]] = set()


def renders(concept: str, level: Level | None) -> Callable[[_Fn], _Fn]:
    """Register the decorated function as this backend's renderer of a
    ``(concept, level)``.

    The registered function passes every figure it returns through
    :func:`_cut_time_axes`, :func:`_format_axes` and :func:`_clear_legend`,
    so each Plotly plot leaves out the time with no data, shows prices and
    sizes the same way, and has no legend over an axis.  Stacking
    the decorator registers the same function again; its figure is finished
    once.
    """
    register = _renderers.renders(concept, level, backend="plotly")

    def decorate(fn: _Fn) -> _Fn:
        if fn in FINISHED_RENDERERS:
            return register(fn)

        @wraps(fn)
        def finished(*args: Any, **kwargs: Any) -> Any:
            return _clear_legend(_format_axes(_cut_time_axes(fn(*args, **kwargs))))

        FINISHED_RENDERERS.add(finished)
        return register(cast(_Fn, finished))

    return decorate


@lru_cache(maxsize=1)
def _import_plotly() -> Any:
    """Lazy-import plotly with a friendly error message.

    Cached so plotly is imported once per process rather than on every
    render call.  ``lru_cache`` only stores successful returns, so when
    plotly is missing the ``ConfigError`` is re-raised on each call
    exactly as before.
    """
    try:
        import plotly.graph_objects as go

        return go
    except ImportError:
        raise ConfigError(
            "Plotly is required for interactive visualizations. "
            "Install it with:  pip install ob-analytics[interactive]"
        ) from None


# Font size of the default theme; other themes scale it by
# ``PlotTheme.text_scale`` (context x font_scale).
_BASE_FONT_SIZE = 13

_BASE_LAYOUT: dict[str, Any] = {
    "font": {"family": "Inter, sans-serif"},
    "margin": {"l": 60, "r": 30, "t": 50, "b": 50},
    "hovermode": "x unified",
}


def _template(go: Any, theme: PlotTheme) -> Any:
    """Translate *theme* into a Plotly template for one figure.

    The light styles start from ``plotly_white`` and the dark ones from
    ``seaborn`` (seaborn's gray background); ``"ticks"`` adds outside tick
    marks.  ``theme.plotly_layout`` is applied last.  A new template is built
    per call, so nothing is registered in ``plotly.io.templates``.
    """
    import plotly.io as pio

    base = pio.templates["seaborn" if theme.dark else "plotly_white"]
    template = go.layout.Template(base)
    template.layout.update(_BASE_LAYOUT)
    template.layout.update(font={"size": _BASE_FONT_SIZE * theme.text_scale})
    if theme.style == "ticks":
        template.layout.update(xaxis={"ticks": "outside"}, yaxis={"ticks": "outside"})
    template.layout.update(theme.plotly_layout)
    return template


def _base_figure(
    go: Any,
    theme: PlotTheme,
    title: str = "",
    *,
    notice: str | None = None,
    **kwargs: Any,
) -> Any:
    """Create a Plotly figure styled by *theme*.

    *notice*, a payload's note on the chart (why it is empty, or what it left
    out), goes on a second, smaller line of the title, where it covers no data.
    """
    title_layout: dict[str, Any] = {"text": title}
    if notice:
        size = round(_BASE_FONT_SIZE * theme.text_scale)
        title_layout.update(
            # Plotly's own subtitle is left out of the margin it reserves and
            # hangs over the plot; one two-line title is measured whole.
            text=(
                f"{title}<br><span style='font-size:{size}px;font-weight:normal;"
                f"color:{theme.palette.label}'>"
                f"{'<br>'.join(html.escape(line) for line in notice_lines(notice))}</span>"
            ),
            # Sit the title on top of the plot area and grow the top margin
            # to fit it.
            yref="paper",
            y=1.0,
            yanchor="bottom",
            pad={"b": 8},
            automargin=True,
        )
    layout = {"template": _template(go, theme), "title": title_layout}
    layout.update(kwargs)
    return go.Figure(layout=layout)


#: The tick format of a price axis: every digit, no SI prefix (``78,432.5``,
#: not ``78.4k``).  Plotly picks the decimals from the tick step.
PRICE_TICKS: dict[str, Any] = {"exponentformat": "none", "separatethousands": True}

#: The tick format of a size axis: up to six significant digits, no SI prefix
#: and no trailing zeros (``0.0025``, ``1,500``; not ``2.5m`` or ``1.5k``).
SIZE_TICKS: dict[str, Any] = {**PRICE_TICKS, "tickformat": ",~r"}

# An axis whose title names one of these holds sizes.
_SIZE_TITLE = re.compile(r"\b(size|volume|liquidity)\b", re.IGNORECASE)
_AXIS_NAME = re.compile(r"^[xy]axis\d*$")


def _format_axes(fig: Any) -> Any:
    """Give each numeric axis of *fig* the price or the size tick format.

    Every Plotly renderer returns its figure through this function (see
    :func:`renders`).  An axis whose title names a size, volume or liquidity
    takes :data:`SIZE_TICKS`; any other numeric axis takes
    :data:`PRICE_TICKS`, so no axis shows an SI prefix.  A date or category
    axis, and an axis with its own tick format or tick labels, is left as it
    is, and so is every axis when the theme sets a tick format of its own.
    A layout colour axis (``coloraxis``) with no tick labels of its own loses
    its SI prefix too; a colour bar on a trace keeps its own format.
    """
    layout = fig.layout
    themed = layout.template.layout
    names = {name for name in layout if _AXIS_NAME.match(name)}
    for trace in fig.data:
        for letter in "xy":
            ref = getattr(trace, f"{letter}axis", None)
            if ref:  # "x2" names the layout's "xaxis2"
                names.add(f"{letter}axis{ref[1:]}")
    for name in sorted(names):
        if name not in layout:  # Plotly would draw it with its own defaults
            layout.update({name: {}})
        axis = layout[name]
        if axis.type in ("date", "category", "multicategory"):
            continue
        if axis.tickformat or axis.ticktext is not None:
            continue
        default = themed[name[0] + "axis"]  # the theme's x or y axis
        if default.tickformat or default.exponentformat:
            continue
        title = axis.title.text or ""
        axis.update(SIZE_TICKS if _SIZE_TITLE.search(title) else PRICE_TICKS)
    for name in layout:
        if name.startswith("coloraxis"):
            bar = layout[name].colorbar
            if bar.ticktext is None and not bar.tickformat:
                bar.update(exponentformat="none", separatethousands=True)
    return fig


WEBGL_FROM = 20_000


def _time_span_ms(values: Any) -> tuple[float, float] | None:
    """The first and last time in *values* in milliseconds, or ``None`` with no time."""
    if values is None or len(values) == 0:
        return None
    array = np.asarray(values)
    if array.dtype.kind != "M":
        first = next((item for item in array.ravel() if item is not None), None)
        if array.dtype != object or not isinstance(first, datetime | np.datetime64):
            return None
    times = pd.to_datetime(pd.Series(array.ravel()), errors="coerce", utc=True)
    times = times.dropna()
    if times.empty:
        return None
    return times.min().value / 1e6, times.max().value / 1e6


def _scatter(go: Any, **trace: Any) -> Any:
    """A scatter trace, drawn with WebGL only when it holds many points.

    A browser with WebGL off does not draw a WebGL plot.  SVG draws anywhere,
    but slows down past some tens of thousands of points, and a face may hold
    up to its point budget, which is larger.  So a trace of up to
    :data:`WEBGL_FROM` points is a ``Scatter`` and a larger one a
    ``Scattergl``.  A gallery page with a ``Scattergl`` trace says what to do
    in a browser with WebGL off.

    Plotly draws no WebGL trace on an axis with a range break, so a trace
    over time is a ``Scatter`` at any size when the plot leaves spans out of
    its time axis (:func:`_cut_time_axes`).
    """
    large = len(trace["x"]) > WEBGL_FROM
    if large and len(cuts_in_ms()) and _time_span_ms(trace["x"]) is not None:
        large = False
    return (go.Scattergl if large else go.Scatter)(**trace)


CUT_EDGE_MS = 1.0
"""How far inside a span with no data a range break starts and ends, so the
last time before the span and the first one after it stay on the axis."""


def _cut_time_axes(fig: Any) -> Any:
    """Leave the spans with no data out of each time axis of *fig*.

    Every Plotly renderer returns its figure through this function (see
    :func:`renders`).  An x axis whose traces are over time, with at least
    one of the plot's spans
    (:func:`~ob_analytics.visualization._labels.time_cuts`) between its first
    and last time, gets one range break for each such span.  A dashed line
    marks the place of each span, and the axis title says what was left
    out.  Any other axis is left as it is.
    """
    cuts = cuts_in_ms()
    if not len(cuts):
        return fig
    shown: dict[str, list[float]] = {}
    beside: dict[str, str] = {}
    for trace in fig.data:
        span = _time_span_ms(getattr(trace, "x", None))
        if span is None:
            continue
        x_ref = getattr(trace, "xaxis", None) or "x"
        low, high = shown.setdefault(x_ref, [span[0], span[1]])
        shown[x_ref] = [min(low, span[0]), max(high, span[1])]
        beside.setdefault(x_ref, getattr(trace, "yaxis", None) or "y")
    note = time_cuts_text()
    for x_ref, (low, high) in shown.items():
        inside = cuts_within(cuts, low, high)
        if not len(inside):
            continue
        axis = fig.layout[f"xaxis{x_ref[1:]}"]
        axis.type = "date"
        axis.rangebreaks = [
            {
                "bounds": [
                    _plotly_time(start + CUT_EDGE_MS),
                    _plotly_time(end - CUT_EDGE_MS),
                ]
            }
            for start, end in inside
        ]
        for _, end in inside:
            fig.add_shape(
                type="line",
                xref=x_ref,
                yref=f"{beside[x_ref]} domain",
                x0=_plotly_time(end),
                x1=_plotly_time(end),
                y0=0,
                y1=1,
                line={"color": "rgba(128, 128, 128, 0.7)", "width": 1, "dash": "dash"},
                layer="below",
            )
        if axis.title.text and note:
            axis.title.text = f"{axis.title.text}; {note}"
    return fig


def _plotly_time(ms: float) -> str:
    """The time *ms* milliseconds after the epoch, as Plotly reads a date."""
    return pd.Timestamp(ms, unit="ms").isoformat(sep=" ")


#: A legend in one row along the bottom of the figure, under the x axis,
#: where it covers no data, colour bar or right-hand axis.
LEGEND_BELOW: dict[str, Any] = {
    "orientation": "h",
    "x": 0,
    "xanchor": "left",
    "y": 0,
    "yref": "container",
    "yanchor": "bottom",
}


def _clear_legend(fig: Any) -> Any:
    """Move the legend of *fig* under the plot when an axis on the right needs room.

    Plotly puts the legend just right of the plot, over the tick labels of
    an axis on that side.  A figure with such an axis and a legend its
    renderer or theme did not place gets :data:`LEGEND_BELOW`.  Every Plotly
    renderer returns its figure through this function (see :func:`renders`).
    """
    layout = fig.layout
    if layout.showlegend is False:
        return fig
    if layout.legend.x is not None or layout.template.layout.legend.x is not None:
        return fig
    if any(_AXIS_NAME.match(name) and layout[name].side == "right" for name in layout):
        fig.update_layout(legend=LEGEND_BELOW)
    return fig


@renders("time_series", None)
def plotly_time_series(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render a time-series step plot."""
    pal = theme.palette
    go = _import_plotly()
    df = data["df"]
    fig = _base_figure(go, theme, title=data["title"])
    fig.add_trace(
        go.Scatter(
            x=df["ts"],
            y=df["val"],
            mode="lines",
            line={"shape": "hv", "width": 2, "color": pal.series},
            name=data["y_label"],
        )
    )
    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(title_text=data["y_label"])
    return fig


@renders("trade_tape", L2)
def plotly_trade_tape_aggregate(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render the L2 signed-lollipop trade tape.

    Each trade is a stem from the reference line to its execution price,
    tipped by a volume-sized marker and coloured by aggressor side.  The
    legend says what the line is and what the marker sizes stand for.  The
    price axis spans the full data extent (no quantile clip), so spike prints
    stay visible.
    """
    go = _import_plotly()
    fig = _base_figure(go, theme, title=face_title("trade_tape"))
    _plotly_tape_marks(fig, go, data, theme.palette, data["buys"], data["sells"])
    fig.update_xaxes(title_text=time_axis_label(), type="date")
    fig.update_yaxes(title_text=price_label())
    _apply_y_range(fig, data.get("y_range"))
    return fig


def _plotly_tape_marks(
    fig: Any,
    go: Any,
    data: dict,
    pal: Palette,
    buys: Any,
    sells: Any,
    span: dict[str, Any] | None = None,
) -> None:
    """Add a trade tape's mid line, stems, markers and legend entries to *fig*.

    The markers go on in the layers of
    :func:`~ob_analytics.visualization._data.trade_tape_layers`, so neither
    side is always on top.  The legend has one entry per side, one for the
    line, one for *span* (the line style of the L3 tape's resting spans) and
    one per marker size of the payload's ``size_key``.
    """
    sides = {
        "buy": (buys, pal.buy, "buy (lifts ask)"),
        "sell": (sells, pal.sell, "sell (hits bid)"),
    }

    def key(label: str, color: str, size: float, group: str) -> None:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": size, "color": color},
                name=label,
                legendgroup=group,
            )
        )

    for side, (rows, color, label) in sides.items():
        if not rows.empty:
            key(label, color, 8, side)

    mid_line = data.get("mid_line")
    if mid_line is not None and not mid_line.empty:
        fig.add_trace(
            _scatter(
                go,
                x=mid_line["timestamp"],
                y=mid_line["mid"],
                mode="lines",
                line={"color": pal.reference_line, "width": 1, "shape": "hv"},
                opacity=0.8,
                name=data.get("mid_label", "mid"),
                hoverinfo="skip",
            )
        )

    if span is not None and not (buys.empty and sells.empty):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line={"color": pal.label, **span},
                name=MAKER_SPAN_LABEL,
            )
        )

    for label, area in data.get("size_key", []):
        size = float(mpl_marker_area_to_plotly_size(np.array(area)))
        key(label, pal.label, size, "size")

    for side, (rows, color, label) in sides.items():
        if not rows.empty:
            _plotly_lollipops(fig, go, rows, color, label, group=side, markers=False)
    for side, rows in trade_tape_layers(buys, sells):
        _, color, label = sides[side]
        _plotly_lollipops(fig, go, rows, color, label, group=side, stems=False)


def _biased_color_norm(
    volume: np.ndarray,
    col_bias: float,
    n_ticks: int = 5,
    *,
    limits: tuple[float, float] | None = None,
    title: str = "Resting size",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Map volumes to [0, 1] color positions under a power/log bias.

    Wraps the shared :func:`~ob_analytics.visualization._data.biased_color_norm`
    (also used by the bokeh backend) and packages the result into Plotly's
    ``marker.colorbar`` kwarg shape: ticks sit in normalized ``[0, 1]`` space
    but are labeled in original volume units.
    """
    t, tickvals, ticktext = biased_color_norm(volume, col_bias, n_ticks, limits=limits)
    bar: dict[str, Any] = {
        "title": {"text": title, "side": "right"},
        "x": 1.02,
        "len": 0.75,
    }
    if tickvals:
        bar["tickvals"] = tickvals
        bar["ticktext"] = ticktext
    return t, bar


def _add_notice(fig: Any, text: str, pal: Palette) -> None:
    """Write why a chart has nothing to draw in the middle of *fig*."""
    fig.add_annotation(
        text=text.replace("\n", "<br>"),
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 16, "color": pal.reference_line},
    )


def _hide_axes(fig: Any) -> None:
    """Hide both axes of *fig*, for a chart that shows only text."""
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)


_IMAGE_MIN_HEIGHT = 600


def _add_depth_image(fig: Any, go: Any, data: dict, blank_edge: str) -> None:
    """Draw the payload's depth ``image`` behind the other traces.

    One image, not one marker per row, keeps the page small however many
    rows the book has.  The colours and the colorbar's ticks and title come
    from the payload's ``col_bias``, ``color_limits`` and ``size_label``, as
    on the other backends.  A cell with volume is solid and a cell with none
    is clear.  The columns between two spans the time axis leaves out are an
    image of their own, because Plotly draws an image straight between its
    ends.  Each price row is repeated so the image is at least
    ``_IMAGE_MIN_HEIGHT`` pixels tall: the browser smooths an image it
    stretches, and would blur a few rows into each other.  An invisible
    trace carries the colorbar and spans the image, so the axes take in
    the whole image.  A second one puts the payload's ``blank_label`` in the
    legend, beside a swatch of the plot's background.
    """
    from matplotlib import colormaps
    from PIL import Image

    raster = data["image"]
    if raster is None:
        return
    grid = raster["volume"]
    rows = grid.shape[0]
    step = raster["price_step"]
    bottom = raster["price0"] - step / 2
    top = bottom + rows * step
    t0, t1 = raster["t0"], raster["t1"]

    color_t, colorbar = _biased_color_norm(
        grid.ravel(),
        data["col_bias"],
        limits=data["color_limits"],
        title=data["size_label"],
    )
    rgba = colormaps[DEPTH_COLORMAP](color_t.reshape(grid.shape), bytes=True)
    rgba[..., 3] = np.rint(255 * level_alpha(grid))
    rgba = np.repeat(rgba[::-1], -(-_IMAGE_MIN_HEIGHT // rows), axis=0)
    edges = np.linspace(0.0, (t1 - t0).total_seconds() * 1000, grid.shape[1] + 1)
    cuts = cuts_in_ms() - t0.value / 1e6
    for first, last in columns_between_cuts(edges, cuts):
        fig.add_layout_image(
            source=Image.fromarray(np.ascontiguousarray(rgba[:, first:last]), "RGBA"),
            xref="x",
            yref="y",
            x=t0 + pd.Timedelta(round(edges[first]), unit="ms"),
            y=top,
            sizex=edges[last] - edges[first],
            sizey=top - bottom,
            xanchor="left",
            yanchor="top",
            sizing="stretch",
            layer="below",
        )
    fig.add_trace(
        go.Scatter(
            x=[t0, t1],
            y=[bottom, top],
            mode="markers",
            marker={
                "size": 0,
                "opacity": 0,
                "color": [0, 1],
                "colorscale": "Viridis_r",
                "cmin": 0,
                "cmax": 1,
                "colorbar": colorbar,
                "showscale": True,
            },
            hoverinfo="skip",
            showlegend=False,
            name="Depth",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={
                "symbol": "square",
                "size": 11,
                "color": fig.layout.plot_bgcolor or "white",
                "line": {"width": 1, "color": blank_edge},
            },
            hoverinfo="skip",
            legendrank=2000,
            name=data["blank_label"],
        )
    )


@renders("depth_heatmap", L2)
def plotly_depth_heatmap(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render the price-level depth heatmap: the levels as one image.

    The plot has no grid: a blank cell means no resting size, and a grid
    line across the image would read as a thin level.
    """
    pal = theme.palette
    go = _import_plotly()
    depth = data["depth"]
    spread = data["spread"]
    trades = data["trades"]
    show_mp = data["show_mp"]

    notice = data.get("notice") or (NO_DEPTH_NOTICE if depth.empty else None)
    fig = _base_figure(go, theme, title=face_title("depth_heatmap"), notice=notice)

    if not depth.empty:
        _add_depth_image(fig, go, data, pal.label)
        fig.update_layout(margin={"l": 60, "r": 110, "t": 50, "b": 50})

    if spread is not None and show_mp:
        if "best_bid_price" in spread and "best_ask_price" in spread:
            fig.add_trace(
                go.Scatter(
                    x=spread["timestamp"],
                    y=spread["midprice"],
                    mode="lines",
                    line={"color": pal.price_line, "width": 1.2, "shape": "hv"},
                    name="Midprice",
                )
            )
    elif spread is not None:
        if "best_ask_price" in spread:
            fig.add_trace(
                go.Scatter(
                    x=spread["timestamp"],
                    y=spread["best_ask_price"],
                    mode="lines",
                    line={
                        "color": pal.ask,
                        "width": 1.2,
                        "dash": "dot",
                        "shape": "hv",
                    },
                    name="Best Ask",
                )
            )
        if "best_bid_price" in spread:
            fig.add_trace(
                go.Scatter(
                    x=spread["timestamp"],
                    y=spread["best_bid_price"],
                    mode="lines",
                    line={
                        "color": pal.bid,
                        "width": 1.2,
                        "dash": "dot",
                        "shape": "hv",
                    },
                    name="Best Bid",
                )
            )

    if trades is not None and not trades.empty:
        buys = trades[trades["direction"] == "buy"]
        sells = trades[trades["direction"] == "sell"]
        if not sells.empty:
            fig.add_trace(
                go.Scatter(
                    x=sells["timestamp"],
                    y=sells["price"],
                    mode="markers",
                    marker={
                        "symbol": "triangle-down",
                        "size": 8,
                        "color": pal.sell,
                        "line": {"width": 1, "color": "white"},
                    },
                    name="Sell Trades",
                )
            )
        if not buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=buys["timestamp"],
                    y=buys["price"],
                    mode="markers",
                    marker={
                        "symbol": "triangle-up",
                        "size": 8,
                        "color": pal.buy,
                        "line": {"width": 1, "color": "white"},
                    },
                    name="Buy Trades",
                )
            )

    _add_iceberg_overlay(
        fig, go, data["iceberg_chains"], data.get("iceberg_refills"), pal
    )
    _add_hidden_trades_overlay(fig, go, data.get("hidden_trades"), pal)

    fig.update_xaxes(title_text=time_axis_label(), showgrid=False)
    fig.update_yaxes(title_text=price_label("Limit price"), showgrid=False)
    fig.update_layout(legend=LEGEND_BELOW)
    _apply_y_range(fig, data.get("y_range"))
    _apply_price_ticks(fig, data["price_ticks"])
    return fig


@renders("order_activity", L2)
def plotly_order_activity_aggregate(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """Render where the book changed: price-level changes counted per time and price cell.

    The cells hold log10 counts, so a few very busy cells do not wash out the
    rest, and the colour bar is labelled in counts at each power of ten.
    """
    go = _import_plotly()
    title = face_title("order_activity", "price-level changes")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(
        go,
        theme,
        title=title,
        notice=f"{data['n_changes']:,} size changes to price levels",
    )
    lo, hi = np.log10(data["count_range"])
    hi = max(hi, lo + 1)
    powers = np.arange(np.floor(lo), np.floor(hi) + 1)
    counts = data["counts"]
    fig.add_trace(
        go.Heatmap(
            z=np.log10(counts),
            customdata=counts,
            x=data["time_edges"],
            y=data["price_edges"],
            colorscale=sequential_colorscale(),
            zmin=lo,
            zmax=hi,
            colorbar={
                "title": "Changes<br>per cell",
                "tickvals": powers.tolist(),
                "ticktext": [f"{10**p:,.0f}" for p in powers],
            },
            hovertemplate=(
                "%{x}<br>price: %{y:,.2f}<br>changes: %{customdata:,.0f}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(
        title_text=price_label(), tickvals=data["price_ticks"], **PRICE_TICKS
    )
    return fig


def _rgba(hex_color: str, alpha: float) -> str:
    """``"#4477dd"`` -> ``"rgba(68,119,221,0.15)"``."""
    r, g, b = (int(hex_color.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _book_bar_traces(
    go: Any,
    data: dict,
    *,
    per_order: bool,
    pal: Palette,
    width: float | None = None,
) -> list:
    """The bid and ask bars of one book-snapshot payload, in that order.

    A side with no orders still gets its (empty) trace, so a replay's frames
    all carry the same traces.  *width* fixes the bar thickness in price
    units; ``None`` lets Plotly size it from the gaps between prices.
    """
    # White per-order separators (dark ones vanished against the fill).
    line = {"color": "white", "width": 1.0} if per_order else {"width": 0}
    return [
        go.Bar(
            y=side["price"],
            x=side["seg_hi"] - side["seg_lo"],
            base=side["seg_lo"],
            orientation="h",
            width=width,
            marker={"color": color, "line": line},
            name=label,
            hovertemplate="Price: %{y:.2f}<br>Size: %{x:.4f}<extra></extra>",
        )
        for side, color, label in (
            (data["bids"], pal.bid, "bid"),
            (data["asks"], pal.ask, "ask"),
        )
    ]


def _book_size_label(per_order: bool) -> str:
    """The size axis of a book face: per order, or the total at each level."""
    return size_label("Size", "per order" if per_order else "total per level")


def _plotly_book_bars(
    data: dict, *, per_order: bool, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """Horizontal book ladder: price on y, size on x, bids below / asks above.

    L2 draws one bar per price level; L3 segments each level into its individual
    orders with white separators, so equal-total levels with different
    composition read differently.
    """
    pal = theme.palette
    check_book_payload_level(data, per_order=per_order)
    go = _import_plotly()
    fig = _base_figure(
        go, theme, title=face_title("book_snapshot", instant_text(data["timestamp"]))
    )

    width = 0.9 * data["bar_thickness"]
    for trace in _book_bar_traces(go, data, per_order=per_order, pal=pal, width=width):
        if len(trace.y):
            fig.add_trace(trace)

    mid = data["mid"]
    if mid is not None:
        fig.add_hline(y=mid, line_dash="dash", line_color=pal.rule, line_width=1)

    if data["show_quantiles"]:
        for y_val in (*data["bid_quantiles"], *data["ask_quantiles"]):
            fig.add_hline(
                y=y_val, line_dash="dot", line_color=pal.reference_line, line_width=1
            )

    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text=_book_size_label(per_order), rangemode="tozero")
    fig.update_yaxes(title_text=price_label())
    return fig


def _plotly_depth_curve(
    data: dict, *, per_order: bool, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """Cumulative-depth curve: stepped per level (L2) or per order (L3)."""
    pal = theme.palette
    check_book_payload_level(data, per_order=per_order)
    go = _import_plotly()
    fig = _base_figure(
        go, theme, title=face_title("depth_chart", instant_text(data["timestamp"]))
    )

    for side, color, label in (
        (data["bid_curve"], pal.bid, "bid"),
        (data["ask_curve"], pal.ask, "ask"),
    ):
        if side.empty:
            continue
        s = side
        mode = "lines+markers" if per_order or len(s) == 1 else "lines"
        fig.add_trace(
            go.Scatter(
                x=s["price"],
                y=s["liquidity"],
                mode=mode,
                line={"shape": "vh", "color": color, "width": 2},
                marker={"size": 6, "color": color},
                name=label,
                fill="tozeroy",
                fillcolor=_rgba(color, 0.15),
            )
        )

    fig.update_xaxes(title_text=price_label())
    fig.update_yaxes(title_text=size_label("Cumulative liquidity"))
    return fig


def _replay_frame(
    go: Any,
    snapshot: dict,
    *,
    per_order: bool,
    size_max: float,
    bar_width: float,
    price_range: list[float] | None,
    bar_slots: tuple[int, int],
    pad_price: float,
    pal: Palette,
) -> list:
    """The traces one replay frame changes: the ladder and the time line.

    Always the same four, in the same order -- bid bars, ask bars, the mid, the
    line marking the frame's time on the trades panel -- because a Plotly
    animation matches each frame's traces to the figure's by position.

    Each side also always has the same number of bars, *bar_slots*: a frame
    with fewer price levels is filled out with zero-length bars at
    *pad_price*, below the visible range.  Stepping between frames without a
    full redraw, Plotly updates the bars it has but draws any extra bar
    without its colour, which shows as black.
    """
    t = snapshot["timestamp"]
    mid = snapshot["mid"]
    padded = {
        **snapshot,
        **{
            name: _pad_bars(snapshot[name], slots, pad_price)
            for name, slots in zip(("bids", "asks"), bar_slots, strict=True)
        },
    }
    traces = _book_bar_traces(go, padded, per_order=per_order, pal=pal, width=bar_width)
    traces.append(
        go.Scatter(
            x=[0, size_max] if mid is not None else [],
            y=[mid, mid] if mid is not None else [],
            mode="lines",
            line={"color": pal.rule, "dash": "dash", "width": 1},
            name="mid",
            hoverinfo="skip",
        )
    )
    traces.append(
        go.Scatter(
            x=[t, t] if price_range else [],
            y=price_range or [],
            mode="lines",
            line={"color": pal.price_line, "width": 1.5},
            name="book time",
            xaxis="x2",
            yaxis="y2",
            hoverinfo="skip",
        )
    )
    # The legend comes from fixed entries (see _replay_legend): Plotly drops an
    # empty trace's entry, so a frame with an empty side would reflow it.
    for trace in traces:
        trace.update(showlegend=False, legendgroup=trace.name)
    return traces


def _pad_bars(side: Any, slots: int, pad_price: float) -> Any:
    """Fill *side* out to *slots* rows with zero-length bars at *pad_price*."""
    missing = slots - len(side)
    if missing <= 0:
        return side
    filler = pd.DataFrame(
        {
            "price": [pad_price] * missing,
            "seg_lo": [0.0] * missing,
            "seg_hi": [0.0] * missing,
        }
    )
    return pd.concat([side[["price", "seg_lo", "seg_hi"]], filler], ignore_index=True)


def _replay_timeline(
    go: Any, snapshots: list[dict], labels: list[str], trades: Any, pal: Palette
) -> list:
    """The trades panel, which stays still for the whole replay.

    The mid at each frame as a step line, every trade of the replay as a
    marker coloured by aggressor side, and an empty ring that marks the trade
    last clicked.

    Each trade carries the name of the last frame at or before it, and its
    trace the side of the book it traded against, for the click handler in
    :data:`BOOK_REPLAY_SCRIPT`.
    """
    mids = [(s["timestamp"], s["mid"]) for s in snapshots if s["mid"] is not None]
    frame_times = pd.DatetimeIndex([s["timestamp"] for s in snapshots])
    traces = [
        go.Scatter(
            x=[t for t, _ in mids],
            y=[m for _, m in mids],
            mode="lines",
            line={"color": pal.rule, "dash": "dash", "width": 1, "shape": "hv"},
            name="mid",
            legendgroup="mid",
            showlegend=False,
            xaxis="x2",
            yaxis="y2",
            hoverinfo="skip",
        )
    ]
    # A buy lifts the ask and a sell hits the bid.
    for direction, book_side, color, label in (
        ("buy", "ask", pal.buy, "Buy (lifts ask)"),
        ("sell", "bid", pal.sell, "Sell (hits bid)"),
    ):
        side = trades[trades["direction"] == direction]
        position = frame_times.searchsorted(
            pd.DatetimeIndex(side["timestamp"]), "right"
        )
        frame = [labels[max(int(k) - 1, 0)] for k in position]
        traces.append(
            go.Scatter(
                x=side["timestamp"],
                y=side["price"],
                customdata=list(zip(side["volume"], frame, strict=True)),
                mode="markers",
                marker={"color": color, "size": 8, "line": {"width": 0}},
                name=label,
                meta=f"replay-trades:{book_side}",
                xaxis="x2",
                yaxis="y2",
                hovertemplate=(
                    "%{x}<br>Price: %{y:.2f}<br>Size: %{customdata[0]:.4f}"
                    "<br>Click to see the book here<extra></extra>"
                ),
            )
        )
    traces.append(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={
                "symbol": "circle-open",
                "size": 18,
                "line": {"width": 3},
                "color": pal.price_line,
            },
            name="Selected trade",
            meta="replay-selected",
            showlegend=False,
            xaxis="x2",
            yaxis="y2",
            hoverinfo="skip",
        )
    )
    return traces


def _replay_legend(go: Any, pal: Palette) -> list:
    """Fixed legend entries for the traces the frames change.

    Each holds a single empty point, which keeps it in the legend whatever the
    frame shows.  It shares its trace's legend group, so clicking it still
    hides or shows that trace.
    """
    entries = [
        ("bid", {"mode": "markers", "marker": {"color": pal.bid, "symbol": "square"}}),
        ("ask", {"mode": "markers", "marker": {"color": pal.ask, "symbol": "square"}}),
        ("mid", {"mode": "lines", "line": {"color": pal.rule, "dash": "dash"}}),
    ]
    return [
        go.Scatter(
            x=[None], y=[None], name=name, legendgroup=name, hoverinfo="skip", **style
        )
        for name, style in entries
    ]


def _frame_labels(snapshots: list[dict]) -> list[str]:
    """One unique name per frame: the time to the second, or to the millisecond.

    Plotly finds a frame by its name, so two frames in one second need the
    finer form.
    """
    times = [s["timestamp"] for s in snapshots]
    labels = [t.strftime("%H:%M:%S") for t in times]
    if len(set(labels)) < len(labels):
        labels = [t.strftime("%H:%M:%S.%f")[:-3] for t in times]
    return labels


#: The script that makes a book replay's trades clickable, for
#: ``post_script=`` of :meth:`plotly.graph_objects.Figure.write_html` or
#: ``to_html``.  Clicking a trade moves the replay to the last frame at or
#: before it, rings the trade, and marks the price level it traded against
#: (the ask for a buy, the bid for a sell) in the trade's colour.
BOOK_REPLAY_SCRIPT = """
(function () {
  var gd = document.getElementById('{plot_id}');
  var replay = (gd.layout.meta || {}).book_replay;
  if (!replay) { return; }
  var ring = gd.data.findIndex(function (t) { return t.meta === 'replay-selected'; });
  gd.on('plotly_click', function (event) {
    var point = event.points[0];
    var tag = point.data.meta;
    if (typeof tag !== 'string' || tag.indexOf('replay-trades:') !== 0) { return; }
    var side = tag.split(':')[1];
    var color = replay.colors[side];
    var half = replay.band / 2;
    Plotly.animate(gd, [point.customdata[1]], {
      mode: 'immediate',
      frame: {duration: 0, redraw: false},
      transition: {duration: 0}
    }).then(function () {
      Plotly.restyle(gd, {
        x: [[point.x]], y: [[point.y]], 'marker.color': color
      }, [ring]);
      Plotly.relayout(gd, {shapes: [{
        type: 'rect', layer: 'below',
        xref: 'x domain', x0: 0, x1: 1,
        yref: 'y', y0: point.y - half, y1: point.y + half,
        fillcolor: color, opacity: 0.35,
        line: {color: color, width: 2}
      }]});
    });
  });
})();
"""


def _with_replay_script(post_script: Any) -> list[str]:
    """*post_script* (none, one script or a list) with the replay script added."""
    if post_script is None:
        scripts = []
    elif isinstance(post_script, str):
        scripts = [post_script]
    else:
        scripts = list(post_script)
    return [*scripts, BOOK_REPLAY_SCRIPT]


@lru_cache(maxsize=1)
def _book_replay_figure_class() -> type:
    """The Figure subclass a book replay is drawn on (see BookReplayFigure).

    Built on first use, so this module still imports without plotly.
    """
    go = _import_plotly()

    class BookReplayFigure(go.Figure):
        """A Plotly figure that adds :data:`BOOK_REPLAY_SCRIPT` to its HTML.

        Plotly keeps no script inside a figure, so the replay's click handling
        is added each time the figure becomes HTML: :meth:`to_html`,
        :meth:`write_html`, :meth:`show`, and display in a notebook.  In a
        notebook the figure displays as HTML, which runs the script in a
        trusted notebook, rather than through Plotly's own renderer, which
        runs none.  ``plotly.graph_objects.Figure(fig)`` makes a plain copy
        without the clicking.
        """

        def to_html(self, *args: Any, **kwargs: Any) -> str:
            kwargs["post_script"] = _with_replay_script(kwargs.get("post_script"))
            return super().to_html(*args, **kwargs)

        def write_html(self, *args: Any, **kwargs: Any) -> Any:
            kwargs["post_script"] = _with_replay_script(kwargs.get("post_script"))
            return super().write_html(*args, **kwargs)

        def _repr_html_(self) -> str:
            return self.to_html(full_html=False, include_plotlyjs="cdn")

        def _repr_mimebundle_(self, *args: Any, **kwargs: Any) -> dict[str, str]:
            return {"text/html": self._repr_html_()}

        def _ipython_display_(self) -> None:
            # IPython calls this before _repr_mimebundle_, and Plotly's own
            # version sends the figure through its renderer, without the
            # script.  Outside a notebook (terminal IPython) there is no HTML
            # to draw into, so show() opens the browser instead, as Plotly does.
            if not _in_notebook():
                self.show()
                return
            from IPython.display import display

            display(self._repr_mimebundle_(), raw=True)

        def show(self, *args: Any, **kwargs: Any) -> None:
            if not args and "renderer" not in kwargs and _in_notebook():
                from IPython.display import display

                display(self)
                return
            kwargs["post_script"] = _with_replay_script(kwargs.get("post_script"))
            super().show(*args, **kwargs)

    return BookReplayFigure


def _in_notebook() -> bool:
    """Whether this runs inside a Jupyter kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and hasattr(shell, "kernel")


def _plotly_book_replay(
    data: dict, *, per_order: bool, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """Animated book ladder beside the trades, with a time slider.

    Each frame is the ``book_snapshot`` ladder at one instant (one bar per
    price level at L2, one segment per order at L3).  Beside it, the trades
    panel shows the whole replay at once, and a vertical line marks the
    frame's time.  A slider steps through the frames, and one play button per
    speed in the payload plays them, each frame shown for the market time it
    covers divided by the speed.
    No axis moves: the price, size and time axes are fixed for the whole
    replay, so the book changes against a still scale and bar lengths compare
    across frames.
    """
    pal = theme.palette
    check_book_payload_level(data, per_order=per_order)
    go = _import_plotly()
    from plotly.subplots import make_subplots

    snapshots = data["snapshots"]
    size_max = data["size_max"]
    # One thickness for every frame: Plotly would otherwise size each frame's
    # bars from that frame's own price gaps, and the bars would change height.
    bar_width = 0.9 * data["bar_thickness"]
    view_range = data["view_range"]
    price_range = list(view_range) if view_range is not None else None
    # The most bars either side has in any frame, and a price for the filler
    # bars that make up the rest: below the visible range, so they are never
    # seen or hovered.
    bar_slots = (
        max(len(s["bids"]) for s in snapshots),
        max(len(s["asks"]) for s in snapshots),
    )
    lowest = min(
        (
            float(side["price"].min())
            for s in snapshots
            for side in (s["bids"], s["asks"])
            if not side.empty
        ),
        default=0.0,
    )
    pad_price = min(lowest, price_range[0] if price_range else lowest) - 100 * bar_width
    built = [
        _replay_frame(
            go,
            snapshot,
            per_order=per_order,
            size_max=size_max,
            bar_width=bar_width,
            price_range=price_range,
            bar_slots=bar_slots,
            pad_price=pad_price,
            pal=pal,
        )
        for snapshot in snapshots
    ]
    labels = _frame_labels(snapshots)

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        column_widths=[0.6, 0.4],
        horizontal_spacing=0.03,
        subplot_titles=("Book", "Trades"),
        figure=_book_replay_figure_class()(),
    )
    # The frames update the first traces by position; the still trades panel
    # and the legend entries come after them, so no frame touches them.
    for trace in [
        *built[0],
        *_replay_timeline(go, snapshots, labels, data["trades"], pal),
        *_replay_legend(go, pal),
    ]:
        fig.add_trace(trace)
    fig.update_layout(template=_template(go, theme))
    # The legend has a row of its own, under the title and the toolbar and
    # over the panel titles.  The figure's height and margins are fixed, so
    # the row's place in plot units is fixed too.
    height, top, bottom = 700, 110, 200
    fig.update_layout(
        title={
            "text": face_title(
                "book_replay", f"{snapshots[0]['timestamp']:%Y-%m-%d} ({time_zone()})"
            ),
            "y": 0.98,
            "yanchor": "top",
        },
        barmode="overlay",
        hovermode="closest",
        height=height,
        margin={"t": top, "b": bottom},
        legend={
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": 1 + 40 / (height - top - bottom),
            "yanchor": "bottom",
        },
        # Keep the viewer's own zoom while the frames play.
        uirevision="book_replay",
        # Read by BOOK_REPLAY_SCRIPT: the height of one price level, and the
        # colour to mark each side with when a trade against it is clicked.
        meta={
            "book_replay": {
                "band": bar_width / 0.9,
                "colors": {"ask": pal.buy, "bid": pal.sell},
            }
        },
    )
    fig.update_xaxes(
        title_text=_book_size_label(per_order),
        range=[0, size_max * 1.05],
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text=time_axis_label(),
        range=[snapshots[0]["timestamp"], snapshots[-1]["timestamp"]],
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text=price_label(), range=price_range, row=1, col=1)
    fig.frames = [
        go.Frame(name=label, data=traces, traces=list(range(len(traces))))
        for label, traces in zip(labels, built, strict=True)
    ]

    # A frame is shown for the market time it covers divided by the speed, so
    # a play button at speed 1 replays in real time.
    interval_ms = pd.Timedelta(data.get("interval", "1s")).total_seconds() * 1000
    # Each frame is drawn as it is, with no transition: Plotly would otherwise
    # animate every bar's length between frames.  No frame changes the layout,
    # so none needs a full redraw; updating the traces in place is what keeps
    # dragging the slider smooth.
    step = {"mode": "immediate", "transition": {"duration": 0}}
    fig.update_layout(
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0,
                "y": 0,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {"t": 160},
                "showactive": False,
                "buttons": [
                    *(
                        {
                            "label": f"Play {speed:g}×",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    **step,
                                    "frame": {
                                        "duration": interval_ms / speed,
                                        "redraw": False,
                                    },
                                    "fromcurrent": True,
                                },
                            ],
                        }
                        for speed in data.get("speeds", (1,))
                    ),
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {**step, "frame": {"duration": 0, "redraw": False}},
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0,
                "len": 1,
                "y": 0,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {"t": 75},
                # One label per frame would overlap, so the steps have none
                # (their text is clear and they have no ticks), and the
                # current value names the time of the frame shown.
                "font": {"color": "rgba(0,0,0,0)"},
                "ticklen": 0,
                "minorticklen": 0,
                "currentvalue": {
                    "prefix": "Book at ",
                    "font": {"color": pal.label},
                },
                "steps": [
                    {
                        "label": label,
                        "method": "animate",
                        "args": [
                            [label],
                            {**step, "frame": {"duration": 0, "redraw": False}},
                        ],
                    }
                    for label in labels
                ],
            }
        ],
    )
    return fig


@renders("book_replay", L2)
def plotly_book_replay_aggregate(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L2 (MBP) book replay: the price-level ladder through time."""
    return _plotly_book_replay(data, per_order=False, theme=theme)


@renders("book_replay", L3)
def plotly_book_replay_per_order(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L3 (MBO) book replay: the per-order ladder through time."""
    return _plotly_book_replay(data, per_order=True, theme=theme)


@renders("book_snapshot", L2)
def plotly_book_snapshot_aggregate(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L2 (MBP) book snapshot: aggregate size per price level."""
    return _plotly_book_bars(data, per_order=False, theme=theme)


@renders("book_snapshot", L3)
def plotly_book_snapshot_per_order(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L3 (MBO) book snapshot: each order a stacked segment within its level."""
    return _plotly_book_bars(data, per_order=True, theme=theme)


@renders("depth_chart", L2)
def plotly_depth_chart_aggregate(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L2 (MBP) depth chart: cumulative liquidity stepped per price level."""
    return _plotly_depth_curve(data, per_order=False, theme=theme)


@renders("depth_chart", L3)
def plotly_depth_chart_per_order(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L3 (MBO) depth chart: cumulative liquidity stepped per individual order."""
    return _plotly_depth_curve(data, per_order=True, theme=theme)


@renders("cancellations", L3)
def plotly_cancellations_per_order(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L3 (MBO) cancellations: cancelled orders per side, by age and placement.

    A ``go.Heatmap`` of the payload's counts per side (small multiples,
    bid | ask), so the exported HTML holds one grid of counts, not one
    marker per cancelled order.  The ticks, the cell edges and the axis
    titles all come from the payload, as on Matplotlib: the age axis is a
    log axis, and the placement axis runs from behind the touch at the
    bottom to inside the spread at the top.  Two thin lines set off the row
    of orders placed at the touch.  The shade is the count on a log scale:
    the cells hold log10 counts, and the colour bar is labelled in counts at
    each power of ten.
    """
    go = _import_plotly()
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        subplot_titles=("bid orders", "ask orders"),
    )
    fig.update_layout(template=_template(go, theme))
    count_range = data["count_range"]
    # Log colour, as the matplotlib face: the densest cells hold orders
    # of magnitude more orders than the others, which a linear scale washes
    # out.  The cells hold log10 counts, and the colour bar is labelled in
    # counts at each power of ten.
    colorbar: dict[str, Any] = {"title": "Orders<br>per cell"}
    coloraxis: dict[str, Any] = {
        "colorscale": sequential_colorscale(),
        "colorbar": colorbar,
    }
    if count_range is not None:
        lo, hi = np.log10(count_range)
        coloraxis["cmin"], coloraxis["cmax"] = lo, max(hi, lo + 1)
        powers = np.arange(np.floor(lo), np.floor(max(hi, lo + 1)) + 1)
        colorbar.update(
            tickvals=powers.tolist(),
            ticktext=[f"{10**p:,.0f}" for p in powers],
        )
    fig.update_layout(
        title={"text": face_title("cancellations")},
        coloraxis=coloraxis,
        hovermode="closest",
    )

    # The cell edges, one more than the cells, place each cell on the
    # axes; both panels share them.
    drawn_any = False
    for col, counts in ((1, data["bid_counts"]), (2, data["ask_counts"])):
        if counts is None or count_range is None:
            continue
        drawn_any = True
        fig.add_trace(
            go.Heatmap(
                z=np.log10(counts),
                customdata=counts,
                text=[
                    [f"age: {age}<br>placed: {placed}" for age in data["age_cells"]]
                    for placed in data["distance_cells"]
                ],
                x=data["age_edges"],
                y=data["distance_edges"],
                coloraxis="coloraxis",
                hoverongaps=False,
                hovertemplate=("%{text}<br>orders: %{customdata:,.0f}<extra></extra>"),
            ),
            row=1,
            col=col,
        )
        for edge in data["touch_band"]:
            fig.add_hline(
                y=edge,
                line={"color": theme.palette.label, "width": 0.8},
                row=1,
                col=col,
            )

    for col in (1, 2):
        fig.update_xaxes(title_text="Age at cancel (log)", type="log", row=1, col=col)
        if drawn_any:
            fig.update_xaxes(
                tickvals=data["age_ticks"],
                ticktext=data["age_tick_labels"],
                range=np.log10(data["age_edges"][[0, -1]]).tolist(),
                row=1,
                col=col,
            )
            fig.update_yaxes(
                tickvals=data["distance_ticks"],
                ticktext=data["distance_tick_labels"],
                range=[data["distance_edges"][0], data["distance_edges"][-1]],
                row=1,
                col=col,
            )
    label = data.get("distance_label") or "Placed from the touch (bps, log each way)"
    fig.update_yaxes(title_text=label.replace("\n", "<br>"), row=1, col=1)
    return fig


def _segments_xy(start: Any, end: Any, y: Any) -> tuple[Any, Any]:
    """Interleave per-order spans into one ``None``-gapped line for Scattergl.

    Each order draws a horizontal segment ``(start, y) -> (end, y)``; a ``None``
    gap separates consecutive orders so the whole fate frame renders as a single
    WebGL trace (one trace per fate, like the L2 volume map this pairs with).
    """
    n = len(y)
    xs = np.empty(n * 3, dtype=object)
    xs[0::3] = start.to_numpy()
    xs[1::3] = end.to_numpy()
    xs[2::3] = None
    ys = np.empty(n * 3, dtype=object)
    ys[0::3] = y.to_numpy()
    ys[1::3] = y.to_numpy()
    ys[2::3] = None
    return xs, ys


def _vstem_xy(x: Any, y0: Any, y1: Any) -> tuple[Any, Any]:
    """Interleave vertical lollipop stems into one ``None``-gapped Scattergl line.

    Each trade draws a stem ``(x, y0) -> (x, y1)`` (mid -> price); a ``None`` gap
    separates consecutive stems so a whole side renders as a single WebGL trace.
    """
    n = len(x)
    xv = np.asarray(x)
    xs = np.empty(n * 3, dtype=object)
    xs[0::3] = xv
    xs[1::3] = xv
    xs[2::3] = None
    ys = np.empty(n * 3, dtype=object)
    ys[0::3] = np.asarray(y0)
    ys[1::3] = np.asarray(y1)
    ys[2::3] = None
    return xs, ys


def _plotly_lollipops(
    fig: Any,
    go: Any,
    side: Any,
    color: str,
    label: str,
    *,
    group: str | None = None,
    stems: bool = True,
    markers: bool = True,
) -> None:
    """Stems (reference line -> price) plus volume-sized markers for one side.

    With a *group*, the traces join that legend group and add no legend entry
    of their own.
    """
    if stems:
        xs, ys = _vstem_xy(side["timestamp"], side["mid"], side["price"])
        fig.add_trace(
            _scatter(
                go,
                x=xs,
                y=ys,
                mode="lines",
                line={"color": color, "width": 1},
                opacity=0.5,
                name=label,
                legendgroup=group,
                hoverinfo="skip",
                showlegend=False,
            )
        )
    if markers:
        fig.add_trace(
            _scatter(
                go,
                x=side["timestamp"],
                y=side["price"],
                mode="markers",
                marker={
                    "size": mpl_marker_area_to_plotly_size(
                        side["marker_area"].to_numpy()
                    ),
                    "color": color,
                    "opacity": 0.9,
                    "line": {"width": 0},
                },
                name=label,
                legendgroup=group,
                showlegend=group is None,
                hovertemplate="Time: %{x}<br>Price: %{y:.10~g}<extra></extra>",
            )
        )


# Hidden-liquidity overlay (#272): iceberg refills + trades against hidden
# orders, shared by the depth heatmap and the L3 order-activity map.


def _add_iceberg_overlay(
    fig: Any,
    go: Any,
    chains: list[dict[str, Any]],
    refills: Any | None,
    pal: Palette,
) -> None:
    """Add suspected-iceberg chains (opacity = confidence) + refill markers.

    The chains of one side and opacity share one ``None``-gapped trace.
    """
    traces: dict[tuple[str, float], tuple[list, list]] = {}
    for chain in chains:
        xs, ys = traces.setdefault((chain["direction"], chain["opacity"]), ([], []))
        xs.extend([*chain["timestamp"], None])
        ys.extend([*chain["price"], None])
    for i, ((direction, opacity), (xs, ys)) in enumerate(traces.items()):
        fig.add_trace(
            _scatter(
                go,
                x=xs,
                y=ys,
                mode="lines",
                line={
                    "color": pal.bid if direction == "bid" else pal.ask,
                    "width": 1.4,
                },
                opacity=opacity,
                name="Iceberg chain (side colour)",
                legendgroup="iceberg_chain",
                showlegend=i == 0,
                hoverinfo="skip",
            )
        )
    if refills is not None and not refills.empty:
        size = 1.4 * refill_marker_size(len(refills))
        for side, color in (("bid", pal.bid), ("ask", pal.ask)):
            marks = refills[refills["direction"].to_numpy() == side]
            if marks.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=marks["timestamp"],
                    y=marks["price"],
                    mode="markers",
                    marker={
                        "symbol": "diamond",
                        "size": size,
                        "color": color,
                        "line": {"width": 0.8, "color": "black"},
                    },
                    name=f"Iceberg refill ({side})",
                    hovertemplate="Iceberg %{customdata}<br>Time: %{x}<br>Price: %{y}<extra></extra>",
                    customdata=marks["iceberg"],
                )
            )


def _add_hidden_trades_overlay(
    fig: Any, go: Any, hidden: Any | None, pal: Palette
) -> None:
    """Add trades ``hidden_trades()`` flagged as printing inside the spread.

    An I-beam runs from the standing best bid to the standing best ask, with
    the trade print marked between them.
    """
    if hidden is None or hidden.empty:
        return
    xs, ys = _vstem_xy(
        hidden["timestamp"], hidden["best_bid_price"], hidden["best_ask_price"]
    )
    size = hidden_trade_marker_size(len(hidden))
    fig.add_trace(
        _scatter(
            go,
            x=xs,
            y=ys,
            mode="lines",
            line={"color": pal.neutral, "width": 1},
            opacity=0.5,
            name="Spread at print",
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hidden["timestamp"],
            y=hidden["price"],
            mode="markers",
            marker={
                "symbol": "star",
                "size": 1.4 * size,
                "color": pal.hidden_trade,
                "line": {"width": size / HIDDEN_TRADE_MARKER_SIZE, "color": "black"},
            },
            name="Hidden-order trade",
            hovertemplate="Price: %{y}<br>Time: %{x}<extra></extra>",
        )
    )


def _apply_y_range(fig: Any, y_range: tuple[float, float] | None) -> None:
    """Set the payload's y-range, if it has one; the prepare step padded it."""
    if y_range is not None:
        fig.update_yaxes(range=list(y_range))


def _apply_price_ticks(fig: Any, ticks: np.ndarray | None) -> None:
    """Put the price axis ticks at the payload's *ticks*, if it has them."""
    if ticks is not None:
        fig.update_yaxes(tickmode="array", tickvals=list(ticks))


@renders("order_activity", L3)
def plotly_order_activity_per_order(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L3 (MBO) order activity: each order one lifecycle bar, coloured by fate.

    A per-order face draws one segment per limit order.  A line cloud of more
    than :data:`WEBGL_FROM` points is drawn with WebGL (``Scattergl``); a
    smaller one is drawn as SVG, which needs no WebGL in the browser.
    """
    pal = theme.palette
    go = _import_plotly()
    fig = _base_figure(
        go,
        theme,
        title=face_title("order_activity", "order lifecycles, place to outcome"),
    )
    show_markers = data["show_markers"]
    for side, color, label, symbol in (
        (data["filled"], pal.filled, "filled", "x-thin-open"),
        (data["cancelled"], pal.cancelled, "cancelled", "circle-open"),
        (data["resting"], pal.partial, "still resting", None),
    ):
        if side.empty:
            continue
        xs, ys = _segments_xy(side["start_ts"], side["end_ts"], side["price"])
        fig.add_trace(
            _scatter(
                go,
                x=xs,
                y=ys,
                mode="lines",
                line={"color": color, "width": 1.5},
                opacity=0.6,
                name=label,
                legendgroup=label,
                hoverinfo="skip",
            )
        )
        if show_markers and symbol is not None:
            fig.add_trace(
                _end_markers(go, side["end_ts"], side["price"], color, symbol, label)
            )

    _add_iceberg_overlay(
        fig, go, data["iceberg_chains"], data.get("iceberg_refills"), pal
    )
    _add_hidden_trades_overlay(fig, go, data.get("hidden_trades"), pal)

    shown_of = data.get("shown_of")
    if shown_of is not None:
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.99,
            y=0.01,
            text=f"showing {shown_of[0]:,} of {shown_of[1]:,} orders",
            showarrow=False,
            font={"size": 10, "color": pal.label},
        )
    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(title_text=price_label("Limit price"))
    _apply_y_range(fig, data.get("y_range"))
    _apply_price_ticks(fig, data["price_ticks"])
    return fig


def _end_markers(go: Any, x: Any, y: Any, color: str, symbol: str, label: str) -> Any:
    """The marks at the end of each order of one fate (× filled, ○ cancelled)."""
    return _scatter(
        go,
        x=x,
        y=y,
        mode="markers",
        marker={"symbol": symbol, "size": 6, "color": color, "line": {"width": 1}},
        name=label,
        legendgroup=label,
        showlegend=False,
        hoverinfo="skip",
    )


@renders("queue_position", L3)
def plotly_queue_position_per_order(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L3 (MBO) queue waits: a box of waiting times per starting rank and fate.

    Each box is a Plotly box drawn from the payload's percentiles: the box
    spans the middle half of the waits, the line is the median and the
    whiskers run from the 10th to the 90th percentile.  A group too small
    for a box is drawn as one dot per order.
    """
    pal = theme.palette
    go = _import_plotly()
    title = face_title("queue_position", "waits at the touch, by starting rank")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))
    labels = data["rank_labels"]
    boxes, dots = data["boxes"], data["dots"]
    for fate, color in (("filled", pal.filled), ("cancelled", pal.cancelled)):
        box = boxes[boxes["fate"] == fate]
        offset = QUEUE_WAIT_OFFSETS[fate]
        if not box.empty:
            x = box["rank_group"].to_numpy(dtype=float) + offset
            fig.add_trace(
                go.Box(
                    x=x,
                    width=QUEUE_WAIT_BOX_WIDTH,
                    q1=box["p25"],
                    median=box["median"],
                    q3=box["p75"],
                    lowerfence=box["p10"],
                    upperfence=box["p90"],
                    name=fate,
                    legendgroup=fate,
                    marker_color=color,
                    fillcolor=_rgba(color, 0.35),
                    line={"color": color, "width": 1.5},
                    customdata=box["n_orders"],
                    hovertemplate=(f"{fate}: %{{customdata:,}} orders<extra></extra>"),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=box["p90"],
                    mode="text",
                    text=[f"{n:,}" for n in box["n_orders"]],
                    textposition="top center",
                    textfont={"size": 9, "color": pal.label},
                    legendgroup=fate,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        dot = dots[dots["fate"] == fate]
        if not dot.empty:
            fig.add_trace(
                go.Scatter(
                    x=dot["rank_group"].to_numpy(dtype=float) + offset,
                    y=dot["wait_s"],
                    mode="markers",
                    name=fate,
                    legendgroup=fate,
                    showlegend=box.empty,
                    marker={"color": color, "size": 5},
                    hovertemplate="%{y:.3g} s<extra></extra>",
                )
            )
    low, high = data["y_range"]
    fig.update_layout(boxmode="overlay")
    fig.update_xaxes(
        title_text="Rank when the order joined the touch queue (1 = front)",
        tickmode="array",
        tickvals=list(range(len(labels))),
        ticktext=labels,
        range=[-0.6, len(labels) - 0.4],
    )
    fig.update_yaxes(
        title_text="Wait until filled or cancelled (log)",
        type="log",
        range=[np.log10(low), np.log10(high)],
        tickvals=data["y_ticks"],
        ticktext=data["y_tick_labels"],
    )
    return fig


@renders("liquidity_at_touch", L2)
def plotly_liquidity_at_touch_aggregate(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L2 (MBP) liquidity at the touch: best bid/ask resting size over time."""
    pal = theme.palette
    go = _import_plotly()
    fig = _base_figure(
        go, theme, title=face_title("liquidity_at_touch"), notice=data.get("notice")
    )
    ts = data["timestamp"]
    # Thin step lines, as on matplotlib: the ask above zero and the bid
    # below it, so neither series is drawn over the other.
    for vol, sign, color, label in (
        (data["ask_vol"], 1.0, pal.ask, "Best ask size (above zero)"),
        (data["bid_vol"], -1.0, pal.bid, "Best bid size (below zero)"),
    ):
        sizes = np.asarray(vol, dtype=float)
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=sign * sizes,
                customdata=sizes,
                mode="lines",
                line={"color": color, "width": 0.9, "shape": "hv"},
                name=label,
                hovertemplate="%{customdata:,}<extra>" + label + "</extra>",
            )
        )
    fig.add_hline(y=0, line_color=pal.rule, line_width=0.8)

    rug = data.get("rug")
    if rug is not None:
        # Event rug at the bottom, on a hidden axis that spans 0 to 1, so each
        # row sits at a fixed height whatever the sizes (as on matplotlib).
        fig.update_layout(yaxis2={"overlaying": "y", "range": [0, 1], "visible": False})
        for cat, color, level in (
            ("created", pal.reference_line, 0.008),
            ("cancelled", pal.cancelled, 0.028),
            ("filled", pal.filled, 0.048),
        ):
            t = rug.get(cat)
            if t is not None and len(t):
                name = f"{cat.capitalize()} (event)"
                fig.add_trace(
                    _scatter(
                        go,
                        x=t,
                        y=[level] * len(t),
                        yaxis="y2",
                        mode="markers",
                        marker={
                            "symbol": "line-ns-open",
                            "size": 6,
                            "color": color,
                            "opacity": 0.4,
                        },
                        name=name,
                        legendgroup=name,
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                # The rug's own marks are too faint for a legend entry, so
                # the entry is a mark of its own, in the rug's legend group:
                # clicking it still hides or shows the rug.
                fig.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        yaxis="y2",
                        mode="markers",
                        marker={
                            "symbol": "line-ns-open",
                            "size": 10,
                            "color": color,
                            "line": {"width": 2, "color": color},
                        },
                        name=name,
                        legendgroup=name,
                        hoverinfo="skip",
                    )
                )

    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(
        title_text=size_label("Size at the touch", "asks above zero, bids below")
    )
    if data.get("y_range") is not None:
        fig.update_layout(
            yaxis={
                "range": list(data["y_range"]),
                "tickmode": "array",
                "tickvals": data["y_ticks"],
                "ticktext": data["y_tick_text"],
            }
        )
    return fig


@renders("liquidity_at_touch", L3)
def plotly_liquidity_at_touch_per_order(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L3 (MBO) queue composition at the touch: order age by rank over time.

    A ``go.Heatmap`` of order age over time x FIFO rank (rank 1 = front, at the
    bottom); pale = recent churn, dark = sticky liquidity.
    """
    import pandas as pd
    from plotly.subplots import make_subplots

    go = _import_plotly()
    opposite = data.get("opposite")
    if opposite is None:
        panels = [data]
        detail = f"queue composition, {data.get('side', 'bid')} side"
    else:
        panels = [data, opposite] if data["side"] == "ask" else [opposite, data]
        detail = "queue composition, asks over bids"
    fig = make_subplots(
        rows=len(panels),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        figure=_base_figure(go, theme, title=face_title("liquidity_at_touch", detail)),
    )
    if len(panels) > 1:
        fig.update_layout(height=700)
    top = data.get("age_top") or None
    for row, panel in enumerate(panels, start=1):
        ages = panel["ages"]
        max_rank = panel["max_rank"]
        if max_rank and ages.size:
            fig.add_trace(
                go.Heatmap(
                    z=ages,
                    x=pd.to_datetime(panel["times"]),
                    y=list(range(1, max_rank + 1)),
                    colorscale=sequential_colorscale(),
                    zmin=0,
                    zmax=top,
                    showscale=not any(t.type == "heatmap" for t in fig.data),
                    colorbar={"title": "Order age (s)"},
                    hovertemplate=(
                        "Time: %{x}<br>Rank: %{y}<br>Age: %{z:.1f}s<extra></extra>"
                    ),
                ),
                row=row,
                col=1,
            )
        fig.update_yaxes(
            title_text=f"Queue rank (1 = front, {panel.get('side', 'bid')})",
            row=row,
            col=1,
        )
    fig.update_xaxes(title_text=time_axis_label(), row=len(panels), col=1)
    return fig


@renders("price_view", L2)
def plotly_price_view(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """L2 price view: spread ribbon + volume-weighted microprice over time."""
    pal = theme.palette
    go = _import_plotly()
    ts = data["timestamp"]
    if len(ts) == 0:
        return _base_figure(go, theme, title=face_title("price_view", "no data"))
    fig = _base_figure(go, theme, title=face_title("price_view"))

    fig.add_trace(
        go.Scatter(
            x=ts,
            y=data["best_bid_price"],
            mode="lines",
            line={"color": pal.bid, "width": 1.1, "shape": "hv"},
            opacity=0.9,
            name="best bid",
            legendrank=5,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=data["best_ask_price"],
            mode="lines",
            line={"color": pal.ask, "width": 1.1, "shape": "hv"},
            opacity=0.9,
            fill="tonexty",
            fillcolor=_rgba(pal.spread_fill, 0.2),
            name="best ask",
            legendrank=1,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={
                "size": 12,
                "symbol": "square",
                "color": _rgba(pal.spread_fill, 0.2),
            },
            name="spread",
            legendrank=2,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=data["mid"],
            mode="lines",
            line={
                "color": pal.reference_line,
                "width": 1.6,
                "shape": "hv",
                "dash": "dash",
            },
            name="mid",
            legendrank=3,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=ts,
            y=data["microprice"],
            mode="lines",
            line={"color": pal.price_line, "width": 1, "shape": "hv"},
            name="microprice",
            legendrank=4,
        )
    )
    trades = data.get("trades")
    if trades is not None and not trades.empty:
        colors = {"buy": pal.buy, "sell": pal.sell}
        named: set[str] = set()
        layers = trade_tape_layers(
            trades[trades["direction"] == "buy"],
            trades[trades["direction"] == "sell"],
        )
        for side, rows in layers:
            fig.add_trace(
                _scatter(
                    go,
                    x=rows["timestamp"],
                    y=rows["price"],
                    mode="markers",
                    marker={"size": 5, "color": colors[side], "opacity": 0.7},
                    name=side,
                    legendgroup=side,
                    showlegend=side not in named,
                )
            )
            named.add(side)

    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(title_text=price_label())
    fig.update_layout(legend={"traceorder": "normal"})
    _apply_y_range(fig, data.get("y_range"))
    return fig


@renders("spread", L2)
def plotly_spread(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Spread through time: best ask minus best bid, with its range per window."""
    pal = theme.palette
    go = _import_plotly()
    title = face_title("spread")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))
    x = data["timestamp"]
    if data["spread_min"] is not None:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=data["spread_min"],
                mode="lines",
                line={"width": 0, "shape": "hv"},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=data["spread_max"],
                mode="lines",
                line={"width": 0, "shape": "hv"},
                fill="tonexty",
                fillcolor=_rgba(pal.spread_fill, 0.35),
                name="smallest to largest",
                hoverinfo="skip",
            )
        )
        label = "mean, weighted by time"
    else:
        label = "spread"
    fig.add_trace(
        go.Scatter(
            x=x,
            y=data["spread"],
            mode="lines",
            line={"color": pal.price_line, "width": 2, "shape": "hv"},
            name=label,
            hovertemplate="%{y:,.6~g}",
        )
    )
    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(title_text=price_label("Spread", "quote currency"))
    _apply_y_range(fig, data.get("y_range"))
    return fig


@renders("cost_to_trade", L2)
def plotly_cost_to_trade(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Cost to trade: the cost of buying and of selling one size, through time."""
    pal = theme.palette
    go = _import_plotly()
    title = face_title("cost_to_trade")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))
    x = pd.DatetimeIndex(data["timestamp"])
    size = data["size"]
    for values, color, label in (
        (data["buy_bps"], pal.buy, f"buy {format_number(size)}"),
        (data["sell_bps"], pal.sell, f"sell {format_number(size)}"),
    ):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=values,
                mode="lines",
                line={"color": color, "width": 1.2},
                name=label,
                hovertemplate="%{y:,.2f} bps",
            )
        )
    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(title_text="Cost (bps of the mid)")
    _apply_y_range(fig, data["y_range"])
    return fig


@renders("l1_ticker", None)
def plotly_l1_ticker(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Level 1 quote: a quote card for one instant, or the prices over time.

    The payload decides which (see
    :func:`~ob_analytics.visualization._data.prepare_l1_ticker_data`): one with
    ``bid`` is a card, one with ``timestamp`` is the prices over time.
    """
    if "bid" in data:
        return _plotly_l1_card(data, theme)
    pal = theme.palette
    go = _import_plotly()
    ts = data["timestamp"]
    if len(ts) == 0:
        return _base_figure(go, theme, title=face_title("l1_ticker", "no data"))
    fig = _base_figure(
        go,
        theme,
        title=face_title("l1_ticker"),
        notice=data.get("notice"),
    )
    fig.add_trace(
        go.Scatter(
            x=data["last_held_time"],
            y=data["last_held_price"],
            mode="lines",
            line={"color": pal.price_line, "width": 4},
            opacity=0.45,
            connectgaps=False,
            name="last trade",
            legendrank=2,
        )
    )
    for key, color, name, rank in (
        ("best_ask_price", pal.ask, "best ask", 1),
        ("best_bid_price", pal.bid, "best bid", 3),
    ):
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=data[key],
                mode="lines",
                line={"color": color, "width": 1.5, "shape": "hv"},
                opacity=0.85,
                name=name,
                legendrank=rank,
            )
        )
    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(title_text=price_label())
    y_range = data.get("y_range")
    if y_range is not None and y_range[0] < y_range[1]:
        fig.update_yaxes(range=list(y_range))
        clipped = data["clipped"]
        shown = False
        for edge, symbol, y in (
            ("high", "triangle-up", y_range[1]),
            ("low", "triangle-down", y_range[0]),
        ):
            for side, color in (("ask", pal.ask), ("bid", pal.bid)):
                marks = clipped[(clipped["edge"] == edge) & (clipped["side"] == side)]
                if marks.empty:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=marks["timestamp"],
                        y=[y] * len(marks),
                        mode="markers",
                        marker={"symbol": symbol, "size": 9, "color": color},
                        cliponaxis=False,
                        name="quote off the axis",
                        legendgroup="clipped",
                        showlegend=not shown,
                        legendrank=4,
                        hovertemplate=f"best {side} off the axis<extra></extra>",
                    )
                )
                shown = True
    return fig


def _plotly_l1_card(data: dict, theme: PlotTheme) -> Any:
    """The Level 1 quote card: best bid, best ask and last trade at one time."""
    pal = theme.palette
    go = _import_plotly()
    fig = _base_figure(
        go,
        theme,
        width=460,
        height=200,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        xaxis={"visible": False, "range": [0, 1]},
        yaxis={"visible": False, "range": [0, 1]},
        hovermode=False,
        showlegend=False,
    )
    fig.add_shape(
        type="rect",
        x0=0.02,
        y0=0.04,
        x1=0.98,
        y1=0.96,
        line={"color": pal.rule, "width": 1},
        fillcolor=pal.neutral,
        opacity=0.15,
        layer="below",
    )
    # The layout is in points; plotly sizes text in pixels, 96 to the inch.
    for t in l1_card_texts(data):
        text = html.escape(t.text)
        fig.add_annotation(
            x=t.x,
            y=t.y,
            text=f"<b>{text}</b>" if t.bold else text,
            showarrow=False,
            xanchor=t.align,
            font={"size": t.size * 96 / 72, "color": getattr(pal, t.color)},
        )
    return fig


@renders("book_signals", None)
def plotly_book_signals(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Predictive touch signals: micro-price vs mid, over an OBI panel.

    The upper panel holds the prices: the spread as a band between the best
    bid and the best ask, the mid as a dotted line and the micro-price as a
    solid line.  Its axis is the payload's ``y_axis``; a triangle at its top
    or bottom edge marks each time in ``past_axis``, where a quote lies
    outside it.

    The lower panel holds the order book imbalance (OBI) from -1 to +1 on
    the same time axis: the touch OBI as stepped fills from zero, from the
    payload's ``obi_strip``, and the OBI over several levels as a line.
    The legend sits under the panels.
    """
    from ob_analytics.visualization._data import stepped_band

    pal = theme.palette
    go = _import_plotly()
    fig = _base_figure(
        go,
        theme,
        title=face_title("book_signals"),
    )
    ts = data["timestamp"]

    strip = data["obi_strip"]
    for part, color, shown in (
        (strip["above"], pal.buy, True),
        (strip["below"], pal.sell, False),
    ):
        fig.add_trace(
            go.Scatter(
                x=strip["timestamp"],
                y=part,
                mode="lines",
                line={"width": 0, "shape": "hv"},
                fill="tozeroy",
                fillcolor=_rgba(color, 0.3),
                name=strip.get("label", "OBI, best quotes"),
                legendgroup="obi",
                showlegend=shown,
                yaxis="y2",
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=data["obi_depth"],
            mode="lines",
            line={"color": pal.imbalance, "width": 1.2, "shape": "hv"},
            name=f"OBI, {data['levels']} levels",
            yaxis="y2",
        )
    )

    band_x, band_y = stepped_band(ts, data["best_bid_price"], data["best_ask_price"])
    fig.add_trace(
        go.Scatter(
            x=band_x,
            y=band_y,
            mode="lines",
            line={"width": 0},
            fill="toself",
            fillcolor=_rgba(pal.spread_fill, 0.2),
            name="spread (best bid to best ask)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=data["mid"],
            mode="lines",
            line={
                "color": pal.reference_line,
                "width": 1,
                "shape": "hv",
                "dash": "dot",
            },
            name="mid",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=data["microprice"],
            mode="lines",
            line={"color": pal.price_line, "width": 2, "shape": "hv"},
            name="micro-price",
        )
    )

    y_axis = data.get("y_axis") or data.get("y_range")
    past = data.get("past_axis") or {}
    shown = True
    for side, edge, symbol in (
        ("above", 1, "triangle-up"),
        ("below", 0, "triangle-down"),
    ):
        times = past.get(side)
        if y_axis is None or times is None or not len(times):
            continue
        fig.add_trace(
            go.Scatter(
                x=times,
                y=np.full(len(times), y_axis[edge]),
                mode="markers",
                marker={"symbol": symbol, "size": 8, "color": pal.reference_line},
                cliponaxis=False,
                name="quote past the axis",
                legendgroup="past",
                showlegend=shown,
                hoverinfo="x+name",
            )
        )
        shown = False

    fig.update_layout(
        xaxis={"title": {"text": time_axis_label()}, "anchor": "y2"},
        yaxis={"title": {"text": price_label()}, "domain": [0.36, 1.0]},
        yaxis2={
            "title": {"text": "OBI"},
            "domain": [0.0, 0.3],
            "range": [-1.05, 1.05],
            "tickvals": [-1, -0.5, 0, 0.5, 1],
            "zeroline": True,
            "zerolinecolor": pal.rule,
        },
        legend=LEGEND_BELOW,
    )
    if y_axis is not None:
        fig.update_layout(yaxis={"range": list(y_axis)})
    return fig


def _too_few_figure(go: Any, theme: PlotTheme, title: str, text: str) -> Any:
    """A figure with *title* and the reason the face has too little data."""
    fig = _base_figure(go, theme, title=title)
    _add_notice(fig, text, theme.palette)
    _hide_axes(fig)
    return fig


@renders("trade_size", L2)
def plotly_trade_size(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Trade-size distribution: trades per size range, buys up and sells down."""
    pal = theme.palette
    go = _import_plotly()
    title = face_title("trade_size")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))
    edges = data["size_edges"]
    # A filled step per side: bar widths on a log axis are not drawn true to
    # the bins, a step through the bin edges is.
    for counts, sign, color, label in (
        (data["buy_counts"], 1, pal.buy, "buy"),
        (data["sell_counts"], -1, pal.sell, "sell"),
    ):
        fig.add_trace(
            go.Scatter(
                x=edges,
                y=sign * np.r_[counts, counts[-1]],
                mode="lines",
                line={"shape": "hv", "color": color, "width": 1},
                fill="tozeroy",
                fillcolor=_rgba(color, 0.7),
                name=label,
                customdata=np.column_stack(
                    [edges, np.r_[edges[1:], edges[-1]], np.r_[counts, counts[-1]]]
                ),
                hovertemplate=(
                    "%{customdata[0]:,.6~g} to %{customdata[1]:,.6~g}: "
                    "%{customdata[2]:,} trades"
                ),
            )
        )
    fig.add_hline(y=0, line_color=pal.rule, line_width=1)
    fig.update_xaxes(
        title_text=size_label("Trade size", "log scale"),
        type="log",
        tickvals=data["x_ticks"],
        ticktext=data["x_tick_labels"],
        range=[float(np.log10(bound)) for bound in data["x_range"]],
    )
    fig.update_yaxes(
        title_text="Trades (buys up, sells down)",
        tickvals=data["y_ticks"],
        ticktext=data["y_tick_labels"],
        range=list(data["y_range"]),
    )
    fig.update_layout(hovermode="closest")
    return fig


@renders("volume_profile", L2)
def plotly_volume_profile(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Volume profile: size traded per price range, buys and sells stacked."""
    pal = theme.palette
    go = _import_plotly()
    title = face_title("volume_profile")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title)
    profile = data["profile"]
    custom = profile[["price_low", "price_last", "n_trades"]].to_numpy()
    one_price = bool(np.allclose(profile["price_low"], profile["price_last"]))
    prices = (
        "%{customdata[0]:,~f}"
        if one_price
        else "%{customdata[0]:,~f} to %{customdata[1]:,~f}"
    )
    for column, color, label in (
        ("buy_volume", pal.buy, "buy"),
        ("sell_volume", pal.sell, "sell"),
    ):
        fig.add_trace(
            go.Bar(
                x=profile[column],
                y=profile["price_mid"],
                width=data["bin_height"],
                orientation="h",
                marker={"color": color},
                opacity=0.8,
                name=label,
                customdata=custom,
                hovertemplate=(
                    prices + ": %{x:,.6~g} traded<extra>" + label + "</extra>"
                ),
            )
        )
    fig.update_xaxes(
        title_text=data.get("x_label") or size_label("Volume traded"),
        range=[0, float(profile["volume"].max()) * 1.05],
    )
    fig.update_yaxes(title_text=price_label())
    _apply_y_range(fig, data.get("y_range"))
    fig.update_layout(barmode="stack", bargap=0, hovermode="closest")
    return fig


@renders("cumulative_signed_volume", L2)
def plotly_cumulative_signed_volume(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """Cumulative signed volume: running buy volume minus sell volume."""
    pal = theme.palette
    go = _import_plotly()
    title = face_title("cumulative_signed_volume")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title)
    x, y = data["timestamp"], data["cumulative_signed_volume"]
    for values, color, label in (
        (np.maximum(y, 0), pal.buy, "net buying"),
        (np.minimum(y, 0), pal.sell, "net selling"),
    ):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=values,
                mode="lines",
                line={"width": 0, "shape": "hv"},
                fill="tozeroy",
                fillcolor=_rgba(color, 0.25),
                name=label,
                showlegend=bool(np.any(values != 0)),
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line={"color": pal.price_line, "width": 1.2, "shape": "hv"},
            name="buys minus sells",
            hovertemplate="%{y:,.6~g}",
        )
    )
    fig.add_hline(y=0, line_color=pal.rule, line_width=1)
    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(title_text=size_label("Signed volume", "buys minus sells"))
    _apply_y_range(fig, data.get("y_range"))
    return fig


@renders("mid_response", L2)
def plotly_mid_response(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Mid response: the mean mid move after buys and after sells, by wait."""
    pal = theme.palette
    go = _import_plotly()
    title = face_title("mid_response")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))
    x = data["x"]
    for side in data["sides"]:
        color = getattr(pal, side["side"])
        band_x, band_y = _band_polygons(x, side["high"], side["low"])
        fig.add_trace(
            go.Scatter(
                x=band_x,
                y=band_y,
                mode="lines",
                fill="toself",
                fillcolor=_rgba(color, 0.2),
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=side["mean"],
                mode="lines+markers",
                line={"color": color, "width": 2},
                name=side["label"],
                text=data["x_labels"],
                customdata=np.column_stack([side["low"], side["high"]]),
                hovertemplate=(
                    "%{text} after: %{y:.2f} bps "
                    "(95%: %{customdata[0]:.2f} to %{customdata[1]:.2f})"
                    "<extra></extra>"
                ),
            )
        )
    fig.add_hline(y=0, line_color=pal.rule, line_width=1)
    fig.update_xaxes(
        title_text="Wait after the trade (evenly spaced, not to scale)",
        tickvals=list(x),
        ticktext=data["x_labels"],
        range=[x[0] - 0.3, x[-1] + 0.3],
    )
    fig.update_yaxes(title_text="Mean mid move (bps)", range=list(data["y_range"]))
    return fig


@renders("event_rate", L2)
@renders("event_rate", L3)
def plotly_event_rate(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Event rate: events per second through time, stacked by kind."""
    pal = theme.palette
    go = _import_plotly()
    title = face_title("event_rate")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))
    times = pd.DatetimeIndex(data["times"])
    for layer in data["layers"]:
        color = getattr(pal, layer["color"])
        fig.add_trace(
            go.Scatter(
                x=times.append(times[::-1]),
                y=np.r_[layer["top"], layer["bottom"][::-1]],
                mode="lines",
                fill="toself",
                fillcolor=_rgba(color, 0.55),
                line={"color": color, "width": 0.8},
                name=layer["label"],
                hoverinfo="skip",
            )
        )
    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(title_text="Events per second", range=list(data["y_range"]))
    return fig


@renders("time_of_day", L2)
def plotly_time_of_day(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Time-of-day profile: one panel per measure over the hours of the day."""
    from plotly.subplots import make_subplots

    pal = theme.palette
    go = _import_plotly()
    title = face_title("time_of_day")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    panels = data["panels"]
    base = _base_figure(go, theme, title=title, notice=data.get("notice"))
    fig = make_subplots(
        rows=len(panels),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        figure=base,
    )
    fig.update_layout(height=180 + 230 * len(panels))
    for row, panel in enumerate(panels, start=1):
        x = panel["hours"]
        first = row == 1
        for low, high, alpha, name in (
            ("min", "max", 0.15, "lowest to highest day"),
            ("q25", "q75", 0.4, "middle half of the days"),
        ):
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=panel[low],
                    mode="lines",
                    line={"width": 0},
                    showlegend=False,
                    legendgroup=name,
                    hoverinfo="skip",
                ),
                row=row,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=panel[high],
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor=_rgba(pal.series, alpha),
                    name=name,
                    legendgroup=name,
                    showlegend=first,
                    hoverinfo="skip",
                ),
                row=row,
                col=1,
            )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=panel["median"],
                mode="lines",
                line={"color": pal.series, "width": 1.6},
                name="median day",
                legendgroup="median day",
                showlegend=first,
                hovertemplate=f"%{{y:.4g}}<extra>{html.escape(panel['label'])}</extra>",
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text=panel["label"], row=row, col=1)
    fig.update_xaxes(
        range=list(data["x_range"]),
        tickvals=data["hour_ticks"],
        ticktext=data["hour_labels"],
    )
    fig.update_xaxes(title_text=f"Time of day ({data['tz']})", row=len(panels), col=1)
    return fig


@renders("order_lifetime", L3)
def plotly_order_lifetime(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Order lifetime: the share of each outcome's orders per lifetime range."""
    pal = theme.palette
    go = _import_plotly()
    title = face_title("order_lifetime")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))
    edges = data["edges"]
    x = np.repeat(edges, 2)
    for share, color, label, n in (
        (data["cancelled_share"], pal.cancelled, "cancelled", data["n_cancelled"]),
        (data["filled_share"], pal.filled, "filled", data["n_filled"]),
    ):
        y = np.r_[0.0, np.repeat(share, 2), 0.0]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                fill="tozeroy",
                fillcolor=_rgba(color, 0.3),
                line={"color": color, "width": 1.5},
                name=f"{label} ({n:,} orders)",
                hovertemplate="%{x:.3g} s: %{y:.1f}%<extra></extra>",
            )
        )
    fig.update_xaxes(
        title_text="Lifetime, from placement to fill or cancel (log)",
        type="log",
        range=[np.log10(edges[0]), np.log10(edges[-1])],
        tickvals=list(data["x_ticks"]),
        ticktext=list(data["x_tick_labels"]),
    )
    fig.update_yaxes(
        title_text="Share of the outcome's orders",
        ticksuffix="%",
        range=list(data["y_range"]),
    )
    return fig


@renders("data_quality", L2)
@renders("data_quality", L3)
def plotly_data_quality(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Data quality: crossed book, stale orders and sequence breaks through time."""
    pal = theme.palette
    go = _import_plotly()
    title = face_title("data_quality")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))
    lanes = data["lanes"]
    for row, lane in enumerate(lanes):
        y = len(lanes) - 1 - row
        color = getattr(pal, lane["color"])
        spans = lane["spans"]
        n = len(spans["start"])
        if n:
            x = np.empty(3 * n, dtype=object)
            x[0::3], x[1::3], x[2::3] = list(spans["start"]), list(spans["end"]), None
            text = np.repeat(np.asarray(spans["text"], dtype=object), 3)
            text[2::3] = None
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=np.where(np.arange(3 * n) % 3 == 2, np.nan, y),
                    mode="lines",
                    line={
                        "color": _rgba(color, 0.7 * spans.get("strength", 1.0)),
                        "width": 26,
                        "simplify": False,
                    },
                    text=text,
                    hovertemplate="%{x|%H:%M:%S.%L}: %{text}<extra></extra>",
                    showlegend=False,
                )
            )
        for mark in lane["marks"]:
            fig.add_trace(
                go.Scatter(
                    x=mark["times"],
                    y=np.full(len(mark["times"]), y),
                    mode="markers",
                    marker={
                        "symbol": "line-ns",
                        "size": 22,
                        "line": {"width": 2, "color": getattr(pal, mark["color"])},
                    },
                    name=mark["label"],
                    text=mark["text"],
                    hovertemplate="%{x|%H:%M:%S.%L}: %{text}<extra></extra>",
                )
            )
    lo, hi = data["x_range"]
    fig.update_xaxes(title_text=time_axis_label(), type="date", range=[lo, hi])
    fig.update_yaxes(
        tickvals=list(range(len(lanes))),
        ticktext=[lane["label"].replace("\n", "<br>") for lane in reversed(lanes)],
        range=[-0.6, len(lanes) - 0.4],
        showgrid=False,
        zeroline=False,
    )
    return fig


@renders("order_outcome", L3)
def plotly_order_outcome_per_order(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L3 (MBO) order outcome: the share of orders that filled, per distance bin."""
    pal = theme.palette
    go = _import_plotly()
    title = face_title("order_outcome", "fill rate by placement distance")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))
    bins = data["bins"]
    opacity = np.where(bins["thin"], 0.3, 0.85)
    custom = bins[["n_orders", "filled_pct", "partial_pct"]].to_numpy()
    hover = (
        "%{x} bps: %{customdata[0]:,} orders, %{customdata[1]:.3~f}% filled, "
        "%{customdata[2]:.3~f}% partial<extra></extra>"
    )
    fig.add_trace(
        go.Bar(
            x=bins["label"],
            y=bins["filled_pct"],
            marker={"color": pal.filled, "opacity": opacity},
            name="filled",
            customdata=custom,
            hovertemplate=hover,
        )
    )
    fig.add_trace(
        go.Bar(
            x=bins["label"],
            y=bins["partial_pct"],
            marker={"color": pal.partial, "opacity": opacity},
            name="partial",
            # The number of orders sits above the whole bar.
            text=[f"{n:,}" for n in bins["n_orders"]],
            textposition="outside",
            textfont={"color": pal.label},
            cliponaxis=False,
            customdata=custom,
            hovertemplate=hover,
        )
    )
    if data.get("touch_at") is not None:
        fig.add_vline(
            x=data["touch_at"],
            line_dash="dash",
            line_color=pal.reference_line,
            line_width=1,
            annotation_text="touch",
            annotation_position="top",
        )
    top = (bins["filled_pct"] + bins["partial_pct"]).max()
    fig.update_xaxes(
        title_text="Distance from the touch at placement (bps); 0 joined it, above 0 improved it",
        type="category",
    )
    fig.update_yaxes(
        title_text="Orders that traded (%)",
        ticksuffix="%",
        range=[0, float(top) * 1.15 if top > 0 else 1.0],
    )
    fig.update_layout(barmode="stack", hovermode="closest")
    return fig


@renders("trade_tape", L3)
def plotly_trade_tape_per_order(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """L3 (MBO) signed-lollipop trade tape with maker resting spans.

    Same signed lollipops as the L2 tape (stem mid -> price, marker sized by
    volume, coloured by aggressor side), plus the L3 differentiator: a faint
    span from each consumed maker order's creation to its fill.  Trade prices
    are never clipped; the spans are fainter when the tape was thinned.  All
    clouds of more than :data:`WEBGL_FROM` points use ``Scattergl`` (WebGL).
    """
    pal = theme.palette
    go = _import_plotly()
    fig = _base_figure(
        go, theme, title=face_title("trade_tape", "maker order lifecycles")
    )

    dense = data.get("dense", False)
    span_opacity = 0.12 if dense else 0.35
    for side, color in (
        (data["buys"], pal.buy),
        (data["sells"], pal.sell),
    ):
        if side.empty:
            continue
        xs, ys = _segments_xy(side["created_ts"], side["timestamp"], side["price"])
        fig.add_trace(
            _scatter(
                go,
                x=xs,
                y=ys,
                mode="lines",
                line={"color": color, "width": 1.0},
                opacity=span_opacity,
                hoverinfo="skip",
                showlegend=False,
            )
        )

    _plotly_tape_marks(
        fig,
        go,
        data,
        pal,
        data["lolli_buys"],
        data["lolli_sells"],
        span={"width": 1.0},
    )

    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(title_text=price_label("Execution price"))
    _apply_y_range(fig, data.get("y_range"))
    return fig


@renders("book_shape", L2)
def plotly_book_shape(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Book shape: the average resting volume in each depth bin, bids left, asks right."""
    pal = theme.palette
    go = _import_plotly()
    title = face_title("book_shape")
    if data["too_few"]:
        return _too_few_figure(go, theme, title, data["too_few"])
    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))
    bps = data["bps"]
    low = bps - data["width"]
    centre = bps - data["width"] / 2
    for sign, volume, color, label in (
        (-1, data["bid_volume"], pal.bid, "bids"),
        (1, data["ask_volume"], pal.ask, "asks"),
    ):
        fig.add_trace(
            go.Bar(
                x=sign * centre,
                y=volume,
                width=data["width"] * 0.85,
                marker={"color": color, "opacity": 0.85},
                name=label,
                customdata=np.column_stack([low, bps]),
                hovertemplate=(
                    f"{label} %{{customdata[0]}} to %{{customdata[1]}} bps: "
                    "%{y:,.4g}<extra></extra>"
                ),
            )
        )
    fig.add_vline(x=0, line_color=pal.rule, line_width=1)
    fig.update_xaxes(
        title_text=data["x_label"],
        range=list(data["x_range"]),
        tickvals=data["x_ticks"],
        ticktext=data["x_tick_labels"],
    )
    fig.update_yaxes(
        title_text=size_label("Average resting volume"), range=list(data["y_range"])
    )
    fig.update_layout(barmode="overlay", bargap=0)
    return fig


@renders("depth_bands", L2)
def plotly_depth_bands(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Depth bands: resting size over time, stacked by distance from the best price.

    Asks stack upward from zero and bids downward, each from the best price
    outward.  The values are averages over time steps, drawn as steps.
    """
    pal = theme.palette
    go = _import_plotly()
    asks_cumsum = data["asks_cumsum"]
    bids_cumsum_neg = data["bids_cumsum_neg"]
    colors = depth_band_colors(data["bids_cols"], data["asks_cols"], pal)

    if asks_cumsum.empty:
        return _base_figure(go, theme, title=face_title("depth_bands", "no data"))
    fig = _base_figure(
        go, theme, title=face_title("depth_bands"), notice=data.get("notice")
    )

    def _to_rgb(c: Any) -> str:
        if isinstance(c, tuple):
            return f"rgba({int(c[0] * 255)},{int(c[1] * 255)},{int(c[2] * 255)},{c[3]:.2f})"
        return str(c)

    # The band traces carry no legend entries; the legend is drawn from
    # legend_entries below.  Columns run from the best price outward, so the
    # first band fills to zero (tozeroy) and each next one to the band before.
    # A line between bands only when the payload asks for it.
    line = {"shape": "hv", "width": 0.3 if data["edges"] else 0, "color": pal.rule}
    for cols, cumsum in (
        (data["asks_cols"], asks_cumsum),
        (data["bids_cols"], bids_cumsum_neg),
    ):
        previous = np.zeros(len(cumsum))
        for col in cols:
            total = cumsum[col].to_numpy()
            fig.add_trace(
                go.Scatter(
                    x=cumsum.index,
                    y=total,
                    mode="lines",
                    line=line,
                    fill="tozeroy" if col == cols[0] else "tonexty",
                    fillcolor=_to_rgb(colors[col]),
                    name=str(col),
                    showlegend=False,
                    customdata=np.abs(total - previous),
                    hovertemplate=f"{col}: %{{customdata:,.6g}}<extra></extra>",
                )
            )
            previous = total

    # The legend: the payload's choice of bands.  Hue = side, luminance =
    # distance from the best price.  Marker-only, no data on the axes.
    for label, _ in data["legend_entries"]:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={
                    "size": 10,
                    "color": _to_rgb(colors[label]),
                    "symbol": "square",
                },
                name=label,
                showlegend=True,
                hoverinfo="skip",
            )
        )

    if data["side_line"]:
        fig.add_hline(y=0, line_color=pal.rule, line_width=0.5)

    fig.update_yaxes(
        title_text=size_label("Resting volume", "asks above zero, bids below")
    )
    if data["y_range"] is not None:
        fig.update_yaxes(
            range=list(data["y_range"]),
            tickmode="array",
            tickvals=data["y_ticks"],
            ticktext=data["y_tick_text"],
        )
    fig.update_xaxes(title_text=time_axis_label())
    fig.update_layout(
        legend={
            "title_text": data["legend_title"].replace("\n", "<br>"),
            "traceorder": "normal",
            "orientation": "v",
            "yanchor": "middle",
            "y": 0.5,
            "xanchor": "left",
            "x": 1.02,
            "font_size": 10,
        }
    )
    return fig


@renders("events_histogram", L2)
def plotly_events_histogram(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render an events price/volume histogram.

    Bars from the payload's bins, so the page holds counts and not every
    event.  Each bar spans its bin and is an outline with no fill, as on
    Matplotlib, so where the bid and the ask bars cover the same bins
    neither hides the other and no third colour appears.
    """
    pal = theme.palette
    go = _import_plotly()
    val = data["val"]
    edges = data["edges"]

    if edges is None:
        return _base_figure(go, theme, title=events_histogram_title(val, "no data"))
    fig = _base_figure(go, theme, title=events_histogram_title(val))

    # Bars from the payload's bins, not a Histogram trace: plotly.js would
    # be sent every event.  Each bar spans its bin.
    for counts, color, name in (
        (data["bid_counts"], pal.bid, "bid"),
        (data["ask_counts"], pal.ask, "ask"),
    ):
        if counts is None:
            continue
        fig.add_trace(
            go.Bar(
                x=edges[:-1],
                y=counts,
                width=np.diff(edges),
                offset=0,
                name=name,
                marker={
                    "color": "rgba(0,0,0,0)",
                    "line": {"color": color, "width": 1.6},
                },
                customdata=edges[1:],
                hovertemplate=(
                    "%{x:,~f} to %{customdata:,~f}: %{y:,} " + name + "<extra></extra>"
                ),
            )
        )

    # Overlay (not "group"): grouped bars split each bin into side-by-side
    # combs that misread as finer x-resolution; overlaid outlined bars
    # compare the two distributions bin-for-bin (mirrors the mpl step face).
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(
        title_text=events_histogram_label(val), range=list(data["x_range"])
    )
    fig.update_yaxes(title_text="Count", rangemode="tozero")
    return fig


@renders("vpin", None)
def plotly_vpin(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render VPIN time series."""
    pal = theme.palette
    go = _import_plotly()
    vpin_df = data["vpin_df"]
    threshold = data["threshold"]

    too_few = data.get("too_few")
    if too_few:
        # Buckets of a few trades sit near 1 whatever the flow: say so, not draw.
        fig = _base_figure(go, theme, title=face_title("vpin"))
        _hide_axes(fig)
        _add_notice(fig, too_few, pal)
        return fig

    if vpin_df.empty:
        # A capture shorter than one bucket fills none: draw the bare panel.
        fig = _base_figure(
            go,
            theme,
            title=face_title("vpin", "no complete buckets"),
        )
        fig.update_yaxes(range=[0, 1.05], title_text="VPIN")
        fig.update_xaxes(title_text=time_axis_label())
        return fig

    fig = _base_figure(go, theme, title=face_title("vpin"))

    # go.Bar centres a bar on its x and takes its width in milliseconds on a
    # date axis, so each bucket is placed at the middle of its span and is as
    # wide as the time it took to fill.
    span = vpin_df["timestamp_end"] - vpin_df["timestamp_start"]
    fig.add_trace(
        go.Bar(
            x=vpin_df["timestamp_start"] + span / 2,
            y=vpin_df["vpin"],
            width=span.dt.total_seconds().to_numpy() * 1000.0,
            marker={"color": pal.series, "line": {"width": 0}},
            name="Per-bucket VPIN",
            customdata=np.column_stack(
                [
                    vpin_df["timestamp_start"].astype(str),
                    vpin_df["timestamp_end"].astype(str),
                ]
            ),
            hovertemplate=(
                "%{customdata[0]} to %{customdata[1]}<br>VPIN: %{y:.3f}<extra></extra>"
            ),
        )
    )
    instant = vpin_df[span == pd.Timedelta(0)]
    if not instant.empty:
        fig.add_trace(
            go.Scatter(
                x=np.repeat(instant["timestamp_end"].to_numpy(), 3),
                y=np.column_stack(
                    [
                        np.zeros(len(instant)),
                        instant["vpin"],
                        np.full(len(instant), None),
                    ]
                ).ravel(),
                mode="lines",
                line={"color": pal.series, "width": 1},
                showlegend=False,
                hoverinfo="skip",
            )
        )

    rolling = data["rolling"]
    if rolling is not None:
        fig.add_trace(
            go.Scatter(
                x=rolling["timestamp"],
                y=rolling["vpin_avg"],
                mode="lines+markers",
                marker={"size": 4},
                line={"color": pal.emphasis, "width": 2.5},
                name="VPIN (rolling avg)",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[vpin_df["timestamp_start"].iloc[0], vpin_df["timestamp_end"].iloc[-1]],
            y=[threshold, threshold],
            mode="lines",
            line={"color": pal.threshold, "width": 2, "dash": "dash"},
            name=data["threshold_label"],
            hoverinfo="skip",
        )
    )

    fig.update_yaxes(range=[0, 1.05], title_text="VPIN")
    fig.update_xaxes(title_text=time_axis_label())
    return fig


@renders("trade_imbalance", None)
def plotly_trade_imbalance(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render trade imbalance bar chart."""
    pal = theme.palette
    go = _import_plotly()
    imbalance_df = data["imbalance_df"]
    trades = data["trades"]
    too_few = data.get("too_few")
    if too_few or imbalance_df.empty:
        fig = _base_figure(go, theme, title=face_title("trade_imbalance"))
        _hide_axes(fig)
        _add_notice(fig, too_few or "No windows to draw.", pal)
        return fig
    fig = _base_figure(
        go, theme, title=face_title("trade_imbalance"), notice=data.get("notice")
    )

    # Plotly sizes bars from the closest pair; with thin windows left out
    # that pair can be far apart, so use 80% of the gap between all windows.
    gap = data.get("bar_gap")
    width_ms = gap.total_seconds() * 800.0 if gap is not None else None
    buying = imbalance_df["trade_imbalance"] >= 0
    for side, color, label in (
        (imbalance_df[buying], pal.buy, data["buy_label"]),
        (imbalance_df[~buying], pal.sell, data["sell_label"]),
    ):
        fig.add_trace(
            go.Bar(
                x=side["timestamp"],
                y=side["trade_imbalance"],
                width=width_ms,
                marker={"color": color, "line": {"width": 0}},
                name=label,
                hovertemplate=(
                    "Time: %{x}<br>Trade imbalance: %{y:.3f}<extra></extra>"
                ),
            )
        )

    fig.add_hline(y=0, line_color=pal.rule, line_width=0.5, opacity=0.6)
    fig.update_yaxes(range=[-1.05, 1.05], title_text="Trade imbalance")
    fig.update_xaxes(title_text=time_axis_label())

    if trades is not None and "price" in trades.columns:
        fig.add_trace(
            go.Scatter(
                x=trades["timestamp"],
                y=trades["price"],
                mode="lines",
                line={"color": pal.price_line, "width": 1.5},
                name="Price",
                yaxis="y2",
            )
        )
        # The theme's price line colour: it reads on the theme's background,
        # where the light secondary-axis yellow does not on white.
        fig.update_layout(
            yaxis2={
                "title": {"text": price_label(), "font": {"color": pal.price_line}},
                "overlaying": "y",
                "side": "right",
                "tickfont": {"color": pal.price_line},
                # Ticks at round prices, not lined up with the imbalance
                # grid, so the price axis draws no grid of its own.
                "tickmode": "auto",
                "showgrid": False,
            },
        )

    return fig


HEADLINE_HEIGHT = 260


@renders("amihud", None)
@renders("roll_spread", None)
def plotly_window_measure(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render one value per window: the Amihud and Roll faces.

    A single window is drawn as its value, in large type, with no time axis.
    """
    pal = theme.palette
    go = _import_plotly()
    fig = _base_figure(go, theme, title=data["title"], notice=data["notice"])
    headline = data.get("headline")
    if headline:
        _hide_axes(fig)
        fig.add_annotation(
            text=html.escape(headline),
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.55,
            showarrow=False,
            font={"size": 48, "color": pal.series},
        )
        fig.add_annotation(
            text=html.escape(data["ylabel"]),
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.3,
            showarrow=False,
            font={"size": 14, "color": pal.reference_line},
        )
        fig.update_layout(height=HEADLINE_HEIGHT)
        return fig
    fig.add_trace(
        go.Scatter(
            x=data["times"],
            y=data["values"],
            mode="lines+markers",
            line={"color": pal.series, "width": 2},
            name=data["title"],
            hovertemplate="Time: %{x}<br>%{y:.4g}<extra></extra>",
        )
    )
    fig.update_yaxes(title_text=data["ylabel"])
    fig.update_xaxes(title_text=time_axis_label())
    return fig


def _band_polygons(
    x: np.ndarray, upper: np.ndarray, lower: np.ndarray
) -> tuple[list[Any], list[Any]]:
    """The band between *upper* and *lower* as closed shapes, one per unbroken run.

    A fill to the previous trace bridges the gaps where a value is missing;
    a shape per run of points with both values leaves the gaps empty.  The
    shapes are separated by ``None``, which Plotly reads as a break.
    """
    finite = np.isfinite(upper) & np.isfinite(lower)
    starts = np.flatnonzero(finite & ~np.r_[False, finite[:-1]])
    ends = np.flatnonzero(finite & ~np.r_[finite[1:], False]) + 1
    xs: list[Any] = []
    ys: list[Any] = []
    for a, b in zip(starts, ends, strict=True):
        xs += [*x[a:b], *x[a:b][::-1], None]
        ys += [*upper[a:b], *lower[a:b][::-1], None]
    return xs, ys


@renders("transaction_costs", None)
def plotly_transaction_costs(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render the transaction-cost decomposition: effective, realized, impact.

    The matplotlib face's two lines and shaded gap, as a filled band: the
    realized-spread trace draws first and the effective-spread trace fills
    down to it, so the fill is the price impact.
    """
    pal = theme.palette
    go = _import_plotly()
    times = data["times"]
    horizon = data["horizon"]
    title = face_title("transaction_costs", f"realized spread at {horizon}")
    if data.get("too_few"):
        return _too_few_figure(go, theme, title, data["too_few"])

    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))

    fig.add_trace(
        go.Scatter(
            x=data["trade_times"],
            y=data["trade_effective"],
            mode="markers",
            marker={"size": 4, "color": pal.reference_line, "opacity": 0.3},
            name="Per-trade effective spread",
            hovertemplate="Time: %{x}<br>Effective: %{y:.2f} bps<extra></extra>",
        )
    )
    band_x, band_y = _band_polygons(times, data["effective"], data["realized"])
    fig.add_trace(
        go.Scatter(
            x=band_x,
            y=band_y,
            mode="none",
            fill="toself",
            fillcolor=_rgba(pal.spread_fill, 0.35),
            name="Price impact",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=data["effective"],
            mode="lines+markers",
            marker={"size": 4},
            line={"color": pal.effective_spread, "width": 2},
            name="Effective spread",
            hovertemplate="Time: %{x}<br>Effective: %{y:.2f} bps<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=data["realized"],
            mode="lines+markers",
            marker={"size": 4},
            line={"color": pal.realized_spread, "width": 1.6, "dash": "dash"},
            name="Realized spread",
            hovertemplate="Time: %{x}<br>Realized: %{y:.2f} bps<extra></extra>",
        )
    )

    fig.add_hline(y=0, line_color=pal.rule, line_width=0.5, opacity=0.6)
    fig.update_yaxes(title_text="Basis points")
    _apply_y_range(fig, data.get("y_range"))
    fig.update_xaxes(title_text=time_axis_label())
    return fig


@renders("trade_imbalance_by_window", None)
def plotly_trade_imbalance_by_window(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """Trade-imbalance horizon graph across several trailing windows.

    One stacked subplot per window (sharing the time axis); each fills from
    its baseline in the theme's buy (net buy) / sell (net sell) colours,
    height and colour saturation (three overlaid bands) both growing with the
    imbalance.  Short rows are jumpy, long rows smooth -- fleeting vs
    persistent pressure.
    """
    pal = theme.palette
    go = _import_plotly()
    imbalance = data["trade_imbalance"]
    windows = data["windows"]
    title = face_title("trade_imbalance_by_window")
    if data.get("too_few") or getattr(imbalance, "size", 0) == 0:
        return _too_few_figure(
            go, theme, title, data.get("too_few") or "No trades to draw."
        )

    from plotly.subplots import make_subplots

    n = len(windows)
    fig = make_subplots(
        rows=n,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_titles=[str(h) for h in windows],
    )
    x = data["times"]
    for i in range(n):
        for b, alpha in enumerate(data["band_alphas"]):
            for bands, color in (
                (data["buy_bands"], pal.buy),
                (data["sell_bands"], pal.sell),
            ):
                height = bands[i, b]
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=height,
                        fill="tozeroy",
                        mode="none",
                        fillcolor=_rgba(color, alpha),
                        hoverinfo="skip",
                        showlegend=False,
                    ),
                    row=i + 1,
                    col=1,
                )
        fig.update_yaxes(range=[0, 1], showticklabels=False, row=i + 1, col=1)
    colors = {"buy": pal.buy, "sell": pal.sell}
    for side, alpha, text in data["band_key"]:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={
                    "symbol": "square",
                    "size": 12,
                    "color": _rgba(colors[side], alpha),
                },
                name=text,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
    fig.update_xaxes(type="date")
    fig.update_layout(
        legend={
            "title": {
                "text": "Buys minus sells, as a share of<br>the window's volume (height and shade)"
            }
        },
        template=_template(go, theme),
        title=_base_figure(
            go, theme, title=title, notice=data.get("notice")
        ).layout.title,
    )
    fig.update_xaxes(title_text=time_axis_label(), row=n, col=1)
    return fig


@renders("kyle_lambda", None)
def plotly_kyle_lambda(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render Kyle's Lambda regression scatter."""
    pal = theme.palette
    go = _import_plotly()
    reg_df = data["reg_df"]

    title = face_title("kyle_lambda")
    if data["subtitle"]:
        title += f"<br><sub>{data['subtitle']}</sub>"

    fig = _base_figure(go, theme, title=title, notice=data.get("notice"))

    fig.add_trace(
        go.Scatter(
            x=reg_df["signed_volume"],
            y=reg_df["delta_price"],
            mode="markers",
            marker={
                "size": 7,
                "color": pal.series,
                "opacity": 0.6,
                "line": {"width": 0.5, "color": "white"},
            },
            name="Observations",
            hovertemplate=(
                "Signed Volume: %{x:.4f}<br>ΔPrice: %{y:.6f}<extra></extra>"
            ),
        )
    )

    fit_line = data["fit_line"]
    if fit_line is not None:
        if "y_low" in fit_line:
            fig.add_trace(
                go.Scatter(
                    x=np.r_[fit_line["x"].to_numpy(), fit_line["x"].to_numpy()[::-1]],
                    y=np.r_[
                        fit_line["y_low"].to_numpy(),
                        fit_line["y_high"].to_numpy()[::-1],
                    ],
                    mode="lines",
                    line={"width": 0},
                    fill="toself",
                    fillcolor=_rgba(pal.emphasis, 0.15),
                    name=data["interval_label"],
                    hoverinfo="skip",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=fit_line["x"],
                y=fit_line["y"],
                mode="lines",
                line={"color": pal.emphasis, "width": 2.5},
                name=data["lambda_label"],
            )
        )

    fig.add_hline(y=0, line_color=pal.rule, line_width=0.3, opacity=0.5)
    fig.add_vline(x=0, line_color=pal.rule, line_width=0.3, opacity=0.5)
    fig.update_xaxes(title_text=size_label("Signed order flow", "buys minus sells"))
    fig.update_yaxes(
        title_text=price_label("Price change", "quote currency"), range=data["y_range"]
    )
    if data.get("x_range") is not None:
        fig.update_xaxes(range=list(data["x_range"]))
    return fig


@renders("hidden_executions", L3)
def plotly_hidden_executions(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render hidden execution volume overlaid on the trade price."""
    pal = theme.palette
    go = _import_plotly()
    trades = data["trades"]
    hidden = data["hidden"]
    has_hidden = data["has_hidden"]

    title = face_title("hidden_executions", "" if has_hidden else "none to draw")
    fig = _base_figure(go, theme, title=title)

    if has_hidden and not hidden.empty:
        # Hue by aggressor side instead of a Reds-by-volume ramp: size already
        # encodes volume (bounded via ``normalized_marker_areas``), so colouring
        # by volume too washed typical prints out to near-white.
        sizes = mpl_marker_area_to_plotly_size(data["marker_area"])
        direction = data.get("direction")
        col_map = {"bid": pal.bid, "ask": pal.ask}
        if direction is not None:
            for d in ("bid", "ask"):
                mask = np.asarray(direction == d)
                if not mask.any():
                    continue
                subset = hidden[mask]
                fig.add_trace(
                    go.Scatter(
                        x=subset["timestamp"],
                        y=subset["price"],
                        mode="markers",
                        customdata=subset["volume"],
                        marker={
                            "size": sizes[mask],
                            "color": col_map[d],
                            "opacity": 0.55,
                            "line": {"width": 0.4, "color": "white"},
                        },
                        name=f"Hidden ({d})",
                        hovertemplate=(
                            "Time: %{x}<br>Price: %{y:.2f}<br>"
                            "Volume: %{customdata}<extra></extra>"
                        ),
                    )
                )
        else:
            fig.add_trace(
                go.Scatter(
                    x=hidden["timestamp"],
                    y=hidden["price"],
                    mode="markers",
                    customdata=hidden["volume"],
                    marker={
                        "size": sizes,
                        "color": pal.neutral,
                        "opacity": 0.55,
                        "line": {"width": 0.4, "color": "white"},
                    },
                    name="Hidden executions",
                    hovertemplate=(
                        "Time: %{x}<br>Price: %{y:.2f}<br>"
                        "Volume: %{customdata}<extra></extra>"
                    ),
                )
            )

    # Trade price drawn after the markers so it renders on top and stays legible.
    if not trades.empty:
        fig.add_trace(
            go.Scatter(
                x=trades["timestamp"],
                y=trades["price"],
                mode="lines",
                line={"color": pal.price_line, "width": 1, "shape": "hv"},
                name="Trade price",
                opacity=0.9,
            )
        )

    if not has_hidden:
        _add_notice(fig, data["none_text"].replace("\n", " "), pal)

    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(title_text=price_label())
    _apply_y_range(fig, data.get("y_range"))
    return fig


@renders("trading_halts", None)
def plotly_trading_halts(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render trade price with shaded halt periods."""
    pal = theme.palette
    go = _import_plotly()
    trades = data["trades"]
    halt_periods = data["halt_periods"]
    has_halts = data["has_halts"]

    title = face_title("trading_halts", "" if has_halts else "no halt data")
    fig = _base_figure(go, theme, title=title)

    if not trades.empty:
        fig.add_trace(
            go.Scatter(
                x=trades["timestamp"],
                y=trades["price"],
                mode="lines",
                line={"color": pal.series, "width": 1, "shape": "hv"},
                name="Trade price",
                opacity=0.8,
            )
        )

    if has_halts and halt_periods:
        for i, (h_start, h_end) in enumerate(halt_periods):
            fig.add_vrect(
                x0=h_start,
                x1=h_end,
                fillcolor=pal.emphasis,
                opacity=0.2,
                layer="below",
                line_width=0,
                annotation_text="Halt" if i == 0 else None,
            )
    elif not has_halts:
        _add_notice(fig, "No trading halt events (raw_event_type == 7)", pal)

    fig.update_xaxes(title_text=time_axis_label())
    fig.update_yaxes(title_text=price_label())
    return fig


@renders("bars", None)
def plotly_bars(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render bars as candlesticks over a signed-volume strip.

    Time bars are drawn on a time axis; activity bars get one slot each, with
    their closing times as tick labels (see
    :func:`~ob_analytics.visualization._data.prepare_bars_data`).
    """
    pal = theme.palette
    go = _import_plotly()
    bars = data["bars"]
    on_clock = data["x_axis"] == "time"

    label = data.get("label", "")
    fig = _base_figure(go, theme, title=face_title("bars", label))

    x = data["x"]
    # go.Bar takes a width in milliseconds on a date axis and in axis units on
    # a numeric one; the candles size themselves from the x spacing.
    width = (
        data["bar_width"].total_seconds() * 1000.0
        if on_clock
        else float(data["bar_width"])
    )

    volume = bars["volume"].to_numpy(dtype=float)
    signed = bars["signed_volume"].to_numpy(dtype=float)
    names = {(mark, buy): text for mark, buy, text in BAR_LEGEND}
    strip_x = pd.Series(x).reset_index(drop=True)
    for buying, color in ((True, pal.buy), (False, pal.sell)):
        keep = (signed >= 0) == buying
        fig.add_trace(
            go.Bar(
                x=strip_x[keep],
                y=volume[keep],
                width=width,
                marker_color=color,
                opacity=0.3,
                name=names["strip", buying],
                yaxis="y2",
                hovertemplate="Volume: %{y}<extra></extra>",
            )
        )
    # One trace per direction, each in a single colour.  Plotly colours a
    # candle that closes where it opened by the close before it; the
    # matplotlib face, and the payload's "rising", count it as up.
    rising = np.asarray(data["rising"], dtype=bool)
    # Both traces are always added, so the legend names both colours even
    # when every bar moves the same way.  A Series keeps the time axis's time
    # zone through the mask.
    x_values = pd.Series(x).reset_index(drop=True)
    for up, color in ((True, pal.buy), (False, pal.sell)):
        name = names["candle", up]
        keep = rising == up
        rows = bars[keep]
        fig.add_trace(
            go.Candlestick(
                x=x_values[keep],
                open=rows["open"],
                high=rows["high"],
                low=rows["low"],
                close=rows["close"],
                increasing_line_color=color,
                increasing_fillcolor=color,
                decreasing_line_color=color,
                decreasing_fillcolor=color,
                name=name,
                # The bar's own close time, so an ordinal axis still hovers
                # a time.
                text=rows["timestamp_end"].astype(str),
            )
        )

    fig.update_layout(
        xaxis_rangeslider_visible=False,
        showlegend=True,
        yaxis2={
            "overlaying": "y",
            "side": "right",
            "range": [0, data["volume_top"]],
            "tickmode": "auto",
            "showgrid": False,
            "title": {"text": size_label("Volume")},
        },
        barmode="overlay",
    )
    if data.get("price_range") is not None:
        fig.update_layout(yaxis_range=list(data["price_range"]))
    if on_clock:
        fig.update_xaxes(title_text=time_axis_label())
    else:
        positions, labels = data["ticks"]
        fig.update_xaxes(
            title_text=data["x_label"],
            tickmode="array",
            tickvals=positions,
            ticktext=labels,
            range=[-1, len(bars)],
        )
    # The price axis only: update_yaxes would retitle the volume axis too.
    fig.update_layout(yaxis_title_text=price_label())
    return fig
