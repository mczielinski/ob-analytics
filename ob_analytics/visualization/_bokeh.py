"""Bokeh interactive rendering backend for ob-analytics.

Each ``bokeh_*()`` function takes a prepared data dict (from
:mod:`~ob_analytics.visualization._data`) and returns a
:class:`bokeh.plotting.figure` with interactive zoom, pan, and hover.  The
figure is static once drawn: it does not update as new data arrives.  A
gallery that asks for Bokeh saves each figure as its own HTML page and shows
it in a frame on the gallery page.

The backend draws ``trade_tape``, ``depth_heatmap``, ``book_snapshot``,
``depth_chart``, ``order_outcome``, ``trade_size``, ``volume_profile``,
``cumulative_signed_volume``, ``spread``, ``book_shape``, ``cost_to_trade``,
``event_rate``, ``order_lifetime``, ``data_quality``, ``mid_response``,
``time_of_day`` and ``book_signals``, at each level the other backends draw them.  ``time_of_day`` returns a Bokeh
grid of one figure per measure and ``book_signals`` a grid of two panels.  Every other concept is drawn by the Matplotlib default or the
Plotly backend.

Install via ``pip install ob-analytics[bokeh]``.
"""

from __future__ import annotations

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
    CUT_GUTTER,
    CUT_TICK_ROOM,
    CutTime,
    closed_time,
    columns_between_cuts,
    cuts_in_ms,
    cuts_within,
)
from ob_analytics.visualization._data import (
    HIDDEN_TRADE_MARKER_SIZE,
    MAKER_SPAN_LABEL,
    NO_DEPTH_NOTICE,
    biased_color_norm,
    check_book_payload_level,
    hidden_trade_marker_size,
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
)
from ob_analytics.visualization._palette import Palette
from ob_analytics.visualization._theme import DEFAULT_THEME, PlotTheme

L2, L3 = Level.L2, Level.L3

_Fn = TypeVar("_Fn", bound=Callable[..., Any])

FINISHED_RENDERERS: set[Callable[..., Any]] = set()


def renders(concept: str, level: Level | None) -> Callable[[_Fn], _Fn]:
    """Register the decorated function as this backend's renderer of a
    ``(concept, level)``.

    The registered function passes every figure it returns through
    :func:`_cut_time_axes` and :func:`_format_axes`, so each Bokeh plot
    leaves out the time with no data and writes its numbers the same way.
    Stacking the decorator registers the same function again; its figure is
    finished once.
    """
    register = _renderers.renders(concept, level, backend="bokeh")

    def decorate(fn: _Fn) -> _Fn:
        if fn in FINISHED_RENDERERS:
            return register(fn)

        @wraps(fn)
        def finished(*args: Any, **kwargs: Any) -> Any:
            return _format_axes(_cut_time_axes(fn(*args, **kwargs)))

        FINISHED_RENDERERS.add(finished)
        return register(cast(_Fn, finished))

    return decorate


#: Writes a tick in full, with a comma between thousands and no power of
#: ten.
_FULL_NUMBER_TICK = "return tick.toLocaleString('en-US', {maximumFractionDigits: 10})"


def _format_axes(fig: Any) -> Any:
    """Give each numeric axis of *fig* tick labels written in full.

    A linear or log axis with Bokeh's default labels reads ``160,000`` and
    ``1,000``, not ``1.6e+5`` and ``10^3``.  A time axis, a category axis and
    an axis whose renderer set its own labels are left as they are.
    """
    from bokeh.models import (
        BasicTickFormatter,
        CustomJSTickFormatter,
        LinearAxis,
        LogAxis,
        LogTickFormatter,
    )

    for kind, default in (
        (LinearAxis, BasicTickFormatter),
        (LogAxis, LogTickFormatter),
    ):
        for axis in fig.select({"type": kind}):
            if type(axis) is kind and type(axis.formatter) is default:
                axis.formatter = CustomJSTickFormatter(code=_FULL_NUMBER_TICK)
    return fig


_TIME_FIELDS = ("x", "left", "right", "x0", "x1", "xs")
"""The properties of a glyph that hold its places along the x axis."""

_CUT_PLACE_JS = """
function mapped(v, source, target) {
  const n = source.length;
  if (v <= source[0]) return target[0] + v - source[0];
  if (v >= source[n - 1]) return target[n - 1] + v - source[n - 1];
  let i = 1;
  while (source[i] < v) i++;
  const share = (v - source[i - 1]) / (source[i] - source[i - 1]);
  return target[i - 1] + share * (target[i] - target[i - 1]);
}
"""

_CUT_TICKS_JS = (
    _CUT_PLACE_JS
    + """
const low = mapped(Math.min(cb_data.start, cb_data.end), places, knots);
const high = mapped(Math.max(cb_data.start, cb_data.end), places, knots);
let closed = 0;
for (let i = 0; i < knots.length; i += 2) {
  closed += Math.max(0, Math.min(knots[i + 1], high) - Math.max(knots[i], low));
}
const shown = high - low - closed;
const step = steps.find((s) => shown / s <= 8) ?? steps[steps.length - 1];
const least = room * (mapped(high, knots, places) - mapped(low, knots, places));
const ticks = [];
for (let t = Math.ceil(low / step) * step; t <= high; t += step) {
  let inside = false;
  for (let i = 0; i < knots.length; i += 2) {
    if (t > knots[i] && t < knots[i + 1]) inside = true;
  }
  if (inside) continue;
  const place = mapped(t, knots, places);
  if (ticks.length && place - ticks[ticks.length - 1] < least) continue;
  ticks.push(place);
}
return ticks;
"""
)

_CUT_TICK_TEXT_JS = (
    _CUT_PLACE_JS
    + """
const two = (n) => String(n).padStart(2, "0");
const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
                "Oct", "Nov", "Dec"];
const times = ticks.map((p) => Math.round(mapped(p, places, knots)));
const whole = (step) => times.every((t) => t % step === 0);
const time = times[index];
const d = new Date(time);
const day = months[d.getUTCMonth()] + " " + two(d.getUTCDate());
if (whole(86400000)) return day;
let clock = two(d.getUTCHours()) + ":" + two(d.getUTCMinutes());
if (!whole(60000)) clock += ":" + two(d.getUTCSeconds());
if (!whole(1000)) clock += "." + String(d.getUTCMilliseconds()).padStart(3, "0");
const first_of_day = index === 0 || time % 86400000 === 0
  || Math.floor(time / 86400000) !== Math.floor(times[index - 1] / 86400000);
return first_of_day ? clock + "\\n" + day : clock;
"""
)

_CUT_HOVER_JS = (
    _CUT_PLACE_JS
    + """
const time = new Date(Math.round(mapped(value, places, knots)));
return time.toISOString().slice(0, 19).replace("T", " ");
"""
)

_CUT_TICK_STEPS_MS = [
    step * unit
    for unit, steps in (
        (1, (1, 2, 5, 10, 20, 50, 100, 200, 500)),
        (1_000, (1, 2, 5, 10, 15, 30)),
        (60_000, (1, 2, 5, 10, 15, 30)),
        (3_600_000, (1, 2, 3, 6, 12)),
        (86_400_000, (1, 2, 7, 14, 28, 91, 364)),
    )
    for step in steps
]
"""The steps a cut time axis may put between two ticks, in milliseconds."""


def _ms(values: Any) -> np.ndarray | None:
    """*values* as milliseconds on a Bokeh time axis, or ``None`` if they are not times."""
    if getattr(getattr(values, "dtype", None), "kind", "") != "M":
        array = np.asarray(values)
        if array.dtype.kind in "iuf":
            return array.astype(np.float64)
        first = next((item for item in array.ravel() if item is not None), None)
        if array.dtype != object or not isinstance(first, datetime | np.datetime64):
            return None
        values = array.ravel()
    times = pd.DatetimeIndex(pd.to_datetime(values, utc=True))
    ms = times.asi8 / (pd.Timedelta(1, "ms") / pd.Timedelta(1, times.unit))
    ms[times.isna()] = np.nan
    return ms


def _time_columns(fig: Any) -> tuple[list[tuple[Any, str]], list[tuple[Any, str]]]:
    """Where the glyphs of *fig* keep their places along the x axis.

    Returns the ``(data source, column)`` pairs, each once, and the
    ``(glyph, property)`` pairs that hold one number in place of a column.
    """
    columns: dict[tuple[int, str], tuple[Any, str]] = {}
    values: list[tuple[Any, str]] = []
    for renderer in fig.renderers:
        glyph = getattr(renderer, "glyph", None)
        source = getattr(renderer, "data_source", None)
        if glyph is None or source is None:
            continue
        for name in _TIME_FIELDS:
            held = getattr(glyph, name, None)
            if isinstance(held, str) and held in source.data:
                columns.setdefault((id(source), held), (source, held))
            elif isinstance(held, int | float):
                values.append((glyph, name))
    return list(columns.values()), values


def _column_ms(column: Any) -> list[np.ndarray] | None:
    """The parts of *column* in milliseconds: one, or one for each line of a ``xs``."""
    if isinstance(column, list) and column and np.ndim(column[0]) > 0:
        parts = [_ms(part) for part in column]
    else:
        parts = [_ms(column)]
    if any(part is None for part in parts):
        return None
    return cast("list[np.ndarray]", parts)


def _cut_time_axes(root: Any) -> Any:
    """Leave the spans with no data out of each time axis under *root*.

    Every Bokeh renderer returns its figure through this function (see
    :func:`renders`).  Bokeh has no axis with a break, so the figure is given
    one: each time of a glyph is moved to its place on an axis that gives a
    span :data:`~ob_analytics.visualization._cuts.CUT_GUTTER` of the shown
    time, the ticks are put at round clock times and labelled with them, and
    a hover reads the true time.  A grey band marks each span and the axis
    label says what was left out.  The figures under *root* that have a time
    axis take one cut axis between them, so panels that share a range stay
    in line.  Nothing changes when their data holds none of the plot's spans
    (:func:`~ob_analytics.visualization._labels.time_cuts`), or on a Bokeh
    too old to place ticks from code.
    """
    cuts = cuts_in_ms()
    if not len(cuts):
        return root
    try:
        from bokeh.models import CustomJSTicker
    except ImportError:
        return root
    from bokeh.models import (
        BoxAnnotation,
        CustomJSHover,
        CustomJSTickFormatter,
        DatetimeAxis,
        HoverTool,
        Plot,
        Range1d,
    )

    figures = []
    ends: list[np.ndarray] = []
    for fig in root.select({"type": Plot}):
        axes = [axis for axis in fig.xaxis if isinstance(axis, DatetimeAxis)]
        if not axes:
            continue
        columns, values = _time_columns(fig)
        parts = {
            (id(source), name): _column_ms(source.data[name])
            for source, name in columns
        }
        ends += [part for held in parts.values() if held for part in held]
        ends += [
            np.array([getattr(glyph, name)], dtype=float) for glyph, name in values
        ]
        if isinstance(fig.x_range, Range1d):
            held = _ms([fig.x_range.start, fig.x_range.end])
            if held is not None:
                ends.append(held)
        figures.append((fig, axes, columns, parts, values))
    ends = [part for part in ends if np.isfinite(part).any()]
    if not ends:
        return root
    low = min(float(np.nanmin(part)) for part in ends)
    high = max(float(np.nanmax(part)) for part in ends)
    inside = cuts_within(cuts, low, high)
    shown = (high - low) - closed_time(inside, low, high)
    if not len(inside) or not shown > 0:
        return root
    cut = CutTime(inside, CUT_GUTTER * shown)
    args = {"knots": cut.knots.tolist(), "places": cut.places.tolist()}
    note = time_cuts_text()
    moved: set[Any] = set()
    hovered: set[str] = set()
    for fig, *_ in figures:
        hovered |= _true_time_hovers(fig, args, CustomJSHover, HoverTool)
    for fig, axes, columns, parts, values in figures:
        for source, name in columns:
            held = parts[(id(source), name)]
            if held is None or (id(source), name) in moved:
                continue
            moved.add((id(source), name))
            column = source.data[name]
            if name in hovered:
                source.data[f"{name}{_TRUE_TIME}"] = column
            if isinstance(column, list) and column and np.ndim(column[0]) > 0:
                source.data[name] = [cut.forward(part) for part in held]
            else:
                source.data[name] = cut.forward(held[0])
        for glyph, name in values:
            if (id(glyph), name) not in moved:
                moved.add((id(glyph), name))
                setattr(glyph, name, float(cut.forward(getattr(glyph, name))))
        span = fig.x_range
        if isinstance(span, Range1d) and id(span) not in moved:
            moved.add(id(span))
            for end in ("start", "end"):
                at = _ms([getattr(span, end)])
                if at is not None and np.isfinite(at[0]):
                    setattr(span, end, float(cut.forward(at[0])))
        for axis in axes:
            axis.ticker = CustomJSTicker(
                args={**args, "steps": _CUT_TICK_STEPS_MS, "room": CUT_TICK_ROOM},
                major_code=_CUT_TICKS_JS,
            )
            axis.formatter = CustomJSTickFormatter(args=args, code=_CUT_TICK_TEXT_JS)
            if axis.axis_label and note:
                axis.axis_label = f"{axis.axis_label}; {note}"
        for start, end in zip(cut.places[::2], cut.places[1::2], strict=True):
            fig.add_layout(
                BoxAnnotation(
                    left=float(start),
                    right=float(end),
                    fill_color="gray",
                    fill_alpha=0.15,
                    line_alpha=0,
                    level="underlay",
                )
            )
        for renderer in fig.renderers:
            data = getattr(getattr(renderer, "data_source", None), "data", {})
            for name in hovered:
                if name in data and f"{name}{_TRUE_TIME}" not in data:
                    data[f"{name}{_TRUE_TIME}"] = data[name]
    return root


_TRUE_TIME = "_true_time"
"""The end of the name of a column that keeps the true times of a moved one."""


def _true_time_hovers(
    fig: Any, args: dict[str, list[float]], hover_js: Any, hover_tool: Any
) -> set[str]:
    """Make each hover of *fig* that shows a time read the true one.

    A hover that shows a column of times is pointed at a copy of the column
    that is not moved; one that shows the place of the pointer works the
    time out from the place, with the ends of the spans in *args*.  Returns
    the names of the columns to copy.
    """
    copied: set[str] = set()
    for tool in fig.select({"type": hover_tool}):
        formats = dict(tool.formatters)
        for key, kind in list(formats.items()):
            if kind != "datetime":
                continue
            if key == "$x":
                formats[key] = hover_js(args=args, code=_CUT_HOVER_JS)
            elif key.startswith("@"):
                name = key[1:].strip("{}")
                copied.add(name)
                del formats[key]
                formats[f"@{name}{_TRUE_TIME}"] = kind
                pattern = re.compile(rf"@\{{?{re.escape(name)}\}}?(?![A-Za-z0-9_])")
                if isinstance(tool.tooltips, list):
                    tool.tooltips = [
                        (label, pattern.sub(f"@{name}{_TRUE_TIME}", text))
                        for label, text in tool.tooltips
                    ]
        tool.formatters = formats
    return copied


@lru_cache(maxsize=1)
def _import_bokeh() -> Any:
    """Lazy-import ``bokeh.plotting`` with a friendly error message.

    Cached so bokeh is imported once per process rather than on every
    render call.  ``lru_cache`` only stores successful returns, so when
    bokeh is missing the ``ConfigError`` is re-raised on each call exactly
    as before.
    """
    try:
        import bokeh.plotting as bpl

        return bpl
    except ImportError:
        raise ConfigError(
            "Bokeh is required for interactive visualizations. "
            "Install it with:  pip install ob-analytics[bokeh]"
        ) from None


_BASE_FIGURE_KWARGS: dict[str, Any] = {
    "width": 900,
    "height": 520,
    "tools": "pan,wheel_zoom,box_zoom,reset,save",
    "toolbar_location": "above",
}

# Plot-area background of the light and dark styles (the dark one is
# seaborn's gray, as in the matplotlib and plotly backends).
_LIGHT_BACKGROUND = "#ffffff"
_DARK_BACKGROUND = "#EAEAF2"

# Text sizes of the default theme (bokeh's own axis defaults); other themes
# scale them by ``PlotTheme.text_scale`` (context x font_scale).
_TITLE_FONT_PT = 13
_AXIS_LABEL_FONT_PX = 13
_TICK_LABEL_FONT_PX = 11


def _base_figure(
    bpl: Any,
    theme: PlotTheme,
    title: str = "",
    *,
    notice: str | None = None,
    **kwargs: Any,
) -> Any:
    """Create a Bokeh figure styled by *theme*.

    ``theme.bokeh_figure`` goes on top of the theme's defaults; the face's own
    *kwargs* (axis types, ranges) go last.  *notice*, a payload's note on the
    chart (why it is empty, or what it left out), goes on a line under the
    title, where it covers no data.
    """
    opts: dict[str, Any] = {
        **_BASE_FIGURE_KWARGS,
        "background_fill_color": _DARK_BACKGROUND if theme.dark else _LIGHT_BACKGROUND,
        "title": title,
        "x_axis_type": "datetime",
    }
    opts.update(theme.bokeh_figure)
    opts.update(kwargs)
    fig = bpl.figure(**opts)
    scale = theme.text_scale
    fig.title.text_font_size = f"{_TITLE_FONT_PT * scale:g}pt"
    fig.title.align = "left"
    fig.axis.axis_label_text_font_size = f"{_AXIS_LABEL_FONT_PX * scale:g}px"
    fig.axis.major_label_text_font_size = f"{_TICK_LABEL_FONT_PX * scale:g}px"
    fig.grid.grid_line_dash = [2, 2]
    fig.grid.grid_line_alpha = 0.35
    if theme.dark:
        fig.grid.grid_line_color = "white"
        fig.grid.grid_line_alpha = 1.0
        fig.grid.grid_line_dash = []
    if notice:
        from bokeh.models import Title

        for line in reversed(notice_lines(notice)):
            fig.add_layout(
                Title(
                    text=line,
                    text_color=theme.palette.label,
                    text_font_style="normal",
                    text_font_size=f"{_AXIS_LABEL_FONT_PX * scale:g}px",
                ),
                "above",
            )
    return fig


def _move_below(fig: Any, legend: Any) -> None:
    """Move *legend* out of the plot area of *fig* to the space under its x axis.

    bokeh before 3.8 adds the legend below and also leaves it over the data,
    so it is taken out of the plot area first.
    """
    fig.center = [item for item in fig.center if item is not legend]
    fig.add_layout(legend, "below")


def _maybe_legend(fig: Any) -> None:
    """Place and enable click-to-hide on the legend, if any glyph declared one."""
    if fig.legend:
        fig.legend.location = "top_left"
        fig.legend.click_policy = "hide"


def _apply_y_range(fig: Any, y_range: tuple[float, float] | None) -> None:
    """Set the payload's y-range, if it has one; the prepare step padded it."""
    if y_range is not None:
        fig.y_range.start, fig.y_range.end = y_range


def _bokeh_mid_line(
    fig: Any, mid_line: Any, pal: Palette, label: str | None = None
) -> None:
    """Reference mid/microprice line, held constant until the next sample.

    "after" steps: the mid holds until the book changes; linear
    interpolation would paint a ramp between sparse samples.
    """
    if mid_line is None or mid_line.empty:
        return
    legend = {} if label is None else {"legend_label": label}
    fig.step(
        **legend,
        x=mid_line["timestamp"],
        y=mid_line["mid"],
        mode="after",
        line_color=pal.reference_line,
        line_width=1,
        line_alpha=0.8,
    )


def _bokeh_lollipops(
    fig: Any,
    side: Any,
    color: str,
    label: str,
    *,
    stems: bool = True,
    markers: bool = True,
) -> None:
    """Stems (reference line -> price) plus volume-sized markers for one side."""
    from bokeh.models import ColumnDataSource

    # One source shared by the stem + marker glyphs, so the (potentially
    # large, one-row-per-order) timestamp/price columns convert once.
    source = ColumnDataSource(
        {
            "timestamp": side["timestamp"],
            "mid": side["mid"],
            "price": side["price"],
            "size": mpl_marker_area_to_plotly_size(side["marker_area"].to_numpy()),
        }
    )
    if stems:
        fig.segment(
            x0="timestamp",
            y0="mid",
            x1="timestamp",
            y1="price",
            source=source,
            line_color=color,
            line_width=1,
            line_alpha=0.5,
        )
    if markers:
        fig.scatter(
            x="timestamp",
            y="price",
            source=source,
            size="size",
            fill_color=color,
            line_color=None,
            fill_alpha=0.9,
            legend_label=label,
        )


@renders("trade_tape", L2)
def bokeh_trade_tape_aggregate(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render the L2 signed-lollipop trade tape.

    Each trade is a stem from the reference line to its execution price,
    tipped by a volume-sized marker and coloured by aggressor side.  The
    legend says what the line is and what the marker sizes stand for; a size
    entry is a round line end, because bokeh draws every legend marker at one
    size.  The price axis spans the full data extent (no quantile clip), so
    spike prints stay visible.
    """
    pal = theme.palette
    bpl = _import_bokeh()
    fig = _base_figure(
        bpl,
        theme,
        title=face_title("trade_tape"),
        x_axis_label=time_axis_label(),
        y_axis_label=price_label(),
    )
    _bokeh_tape_marks(fig, data, pal, data["buys"], data["sells"])

    _apply_y_range(fig, data.get("y_range"))
    _maybe_legend(fig)
    if fig.legend:
        legend = fig.legend[0]
        legend.orientation = "horizontal"
        _move_below(fig, legend)
    return fig


def _bokeh_tape_marks(
    fig: Any,
    data: dict,
    pal: Palette,
    buys: Any,
    sells: Any,
    span_alpha: float | None = None,
) -> None:
    """Add a trade tape's mid line, stems, markers and legend entries to *fig*.

    The markers go on in the layers of
    :func:`~ob_analytics.visualization._data.trade_tape_layers`, so neither
    side is always on top.  With *span_alpha* the legend also names the L3
    tape's resting spans.
    """
    sides = {
        "buy": (buys, pal.buy, "buy (lifts ask)"),
        "sell": (sells, pal.sell, "sell (hits bid)"),
    }

    def key(label: str, color: str, size: float) -> None:
        fig.line(
            x=[np.nan],
            y=[np.nan],
            line_color=color,
            line_width=size,
            line_cap="round",
            line_dash=[1, 100],
            line_dash_offset=-10,
            legend_label=label,
        )

    for rows, color, label in sides.values():
        if not rows.empty:
            key(label, color, 8)
    _bokeh_mid_line(fig, data.get("mid_line"), pal, data.get("mid_label", "mid"))
    if span_alpha is not None and not (buys.empty and sells.empty):
        fig.line(
            x=[np.nan],
            y=[np.nan],
            line_color=pal.label,
            line_width=1.0,
            line_alpha=max(span_alpha, 0.5),
            legend_label=MAKER_SPAN_LABEL,
        )
    for label, area in data.get("size_key", []):
        key(label, pal.label, float(mpl_marker_area_to_plotly_size(np.array(area))))

    for rows, color, label in sides.values():
        if not rows.empty:
            _bokeh_lollipops(fig, rows, color, label, markers=False)
    for side, rows in trade_tape_layers(buys, sells):
        _, color, label = sides[side]
        _bokeh_lollipops(fig, rows, color, label, stems=False)


@renders("trade_tape", L3)
def bokeh_trade_tape_per_order(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """L3 (MBO) signed-lollipop trade tape with maker resting spans.

    Same signed lollipops as the L2 tape (stem mid -> price, marker sized by
    volume, coloured by aggressor side), plus the L3 differentiator: a faint
    span from each consumed maker order's creation to its fill.  The spans
    are fainter when the tape was thinned.
    """
    pal = theme.palette
    bpl = _import_bokeh()
    fig = _base_figure(
        bpl,
        theme,
        title=face_title("trade_tape", "maker order lifecycles"),
        x_axis_label=time_axis_label(),
        y_axis_label=price_label("Execution price"),
    )

    dense = data.get("dense", False)
    span_alpha = 0.12 if dense else 0.35
    for side, color in ((data["buys"], pal.buy), (data["sells"], pal.sell)):
        if side.empty:
            continue
        fig.segment(
            x0=side["created_ts"],
            y0=side["price"],
            x1=side["timestamp"],
            y1=side["price"],
            line_color=color,
            line_width=1.0,
            line_alpha=span_alpha,
        )

    _bokeh_tape_marks(
        fig, data, pal, data["lolli_buys"], data["lolli_sells"], span_alpha
    )

    _apply_y_range(fig, data.get("y_range"))
    _maybe_legend(fig)
    if fig.legend:
        legend = fig.legend[0]
        legend.orientation = "horizontal"
        _move_below(fig, legend)
    return fig


def _too_few_figure(bpl: Any, theme: PlotTheme, title: str, text: str) -> Any:
    """A figure with *title* and the reason the face has too little data."""
    from bokeh.models import Label, Range1d

    fig = _base_figure(
        bpl,
        theme,
        title=title,
        x_axis_type="linear",
        x_range=Range1d(start=0, end=1),
        y_range=Range1d(start=0, end=1),
    )
    fig.axis.visible = False
    fig.grid.visible = False
    fig.add_layout(
        Label(
            x=0.5,
            y=0.5,
            text=text,
            text_align="center",
            text_baseline="middle",
            text_color=theme.palette.reference_line,
            text_font_size=f"{16 * theme.text_scale:g}px",
        )
    )
    return fig


def _plain_axis(axis: Any) -> None:
    """Write *axis*'s tick labels in full: no exponent, whatever their size."""
    from bokeh.models import BasicTickFormatter

    axis.formatter = BasicTickFormatter(use_scientific=False)


def _fixed_ticks(axis: Any, ticks: list[float], labels: list[str]) -> None:
    """Put *axis*'s ticks at *ticks*, labelled with *labels*."""
    from bokeh.models import FixedTicker

    axis.ticker = FixedTicker(ticks=list(ticks))
    axis.major_label_overrides = dict(zip(ticks, labels, strict=True))


@renders("trade_size", L2)
def bokeh_trade_size(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Trade-size distribution: trades per size range, buys up and sells down."""
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import ColumnDataSource, HoverTool, Range1d, Span

    title = face_title("trade_size")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    edges = data["size_edges"]
    fig = _base_figure(
        bpl,
        theme,
        title=title,
        notice=data.get("notice"),
        x_axis_type="log",
        x_axis_label=size_label("Trade size", "log scale"),
        y_axis_label="Trades (buys up, sells down)",
        x_range=Range1d(start=data["x_range"][0], end=data["x_range"][1]),
        y_range=Range1d(start=data["y_range"][0], end=data["y_range"][1]),
    )
    renderers = []
    for counts, sign, color, label in (
        (data["buy_counts"], 1, pal.buy, "buy"),
        (data["sell_counts"], -1, pal.sell, "sell"),
    ):
        source = ColumnDataSource(
            {
                "left": edges[:-1],
                "right": edges[1:],
                "top": sign * counts,
                "count": counts,
            }
        )
        renderers.append(
            fig.quad(
                left="left",
                right="right",
                bottom=0,
                top="top",
                source=source,
                fill_color=color,
                fill_alpha=0.8,
                line_color="white",
                line_width=0.5,
                legend_label=label,
            )
        )
    fig.add_layout(Span(location=0, dimension="width", line_color=pal.rule))
    fig.add_tools(
        HoverTool(
            renderers=renderers,
            tooltips=[
                ("size", "@left{0,0.[000000]} to @right{0,0.[000000]}"),
                ("trades", "@count{0,0}"),
            ],
        )
    )
    _fixed_ticks(fig.xaxis, data["x_ticks"], data["x_tick_labels"])
    _fixed_ticks(fig.yaxis, data["y_ticks"], data["y_tick_labels"])
    fig.xgrid.visible = False
    _maybe_legend(fig)
    fig.legend.location = "top_right"
    return fig


@renders("volume_profile", L2)
def bokeh_volume_profile(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Volume profile: size traded per price range, buys and sells stacked."""
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import ColumnDataSource, HoverTool, Range1d

    title = face_title("volume_profile")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    profile = data["profile"]
    fig = _base_figure(
        bpl,
        theme,
        title=title,
        x_axis_type="linear",
        x_axis_label=data.get("x_label") or size_label("Volume traded"),
        y_axis_label=price_label(),
        x_range=Range1d(start=0, end=float(profile["volume"].max()) * 1.05),
        y_range=Range1d(start=data["y_range"][0], end=data["y_range"][1]),
    )
    source = ColumnDataSource(
        {
            "price": profile["price_mid"],
            "low": profile["price_low"],
            "high": profile["price_last"],
            "buy": profile["buy_volume"],
            "total": profile["buy_volume"] + profile["sell_volume"],
            "sell": profile["sell_volume"],
        }
    )
    height = data["bin_height"]
    buys = fig.hbar(
        y="price",
        height=height,
        left=0,
        right="buy",
        source=source,
        fill_color=pal.buy,
        fill_alpha=0.8,
        line_color=None,
        legend_label="buy",
    )
    sells = fig.hbar(
        y="price",
        height=height,
        left="buy",
        right="total",
        source=source,
        fill_color=pal.sell,
        fill_alpha=0.8,
        line_color=None,
        legend_label="sell",
    )
    one_price = bool(np.allclose(profile["price_low"], profile["price_last"]))
    prices = "@low{0,0.[00000000]}"
    if not one_price:
        prices += " to @high{0,0.[00000000]}"
    fig.add_tools(
        HoverTool(
            renderers=[buys, sells],
            tooltips=[
                ("price", prices),
                ("buy", "@buy{0,0.[000000]}"),
                ("sell", "@sell{0,0.[000000]}"),
            ],
        )
    )
    _plain_axis(fig.xaxis)
    _plain_axis(fig.yaxis)
    _maybe_legend(fig)
    fig.legend.location = "top_right"
    return fig


@renders("cumulative_signed_volume", L2)
def bokeh_cumulative_signed_volume(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """Cumulative signed volume: running buy volume minus sell volume."""
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import Range1d, Span

    title = face_title("cumulative_signed_volume")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    fig = _base_figure(
        bpl,
        theme,
        title=title,
        x_axis_label=time_axis_label(),
        y_axis_label=size_label("Signed volume", "buys minus sells"),
        y_range=Range1d(start=data["y_range"][0], end=data["y_range"][1]),
    )
    x, y = data["timestamp"], data["cumulative_signed_volume"]
    for low, high, color, label in (
        (0, np.maximum(y, 0), pal.buy, "net buying"),
        (np.minimum(y, 0), 0, pal.sell, "net selling"),
    ):
        if not np.any(np.asarray(high) - np.asarray(low) > 0):
            continue
        fig.varea_step(
            x=x,
            y1=low,
            y2=high,
            step_mode="after",
            fill_color=color,
            fill_alpha=0.25,
            legend_label=label,
        )
    fig.step(x=x, y=y, mode="after", line_color=pal.price_line, line_width=1.2)
    fig.add_layout(Span(location=0, dimension="width", line_color=pal.rule))
    _plain_axis(fig.yaxis)
    _maybe_legend(fig)
    return fig


@renders("spread", L2)
def bokeh_spread(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Spread through time: best ask minus best bid, with its range per window."""
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import Range1d

    title = face_title("spread")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    fig = _base_figure(
        bpl,
        theme,
        title=title,
        notice=data.get("notice"),
        x_axis_label=time_axis_label(),
        y_axis_label=price_label("Spread", "quote currency"),
        y_range=Range1d(start=data["y_range"][0], end=data["y_range"][1]),
    )
    x = data["timestamp"]
    if data["spread_min"] is not None:
        fig.varea_step(
            x=x,
            y1=data["spread_min"],
            y2=data["spread_max"],
            step_mode="after",
            fill_color=pal.spread_fill,
            fill_alpha=0.35,
            legend_label="smallest to largest",
        )
        label = "mean, weighted by time"
    else:
        label = "spread"
    fig.step(
        x=x,
        y=data["spread"],
        mode="after",
        line_color=pal.price_line,
        line_width=2,
        legend_label=label,
    )
    _plain_axis(fig.yaxis)
    _maybe_legend(fig)
    fig.legend.location = "top_right"
    return fig


@renders("cost_to_trade", L2)
def bokeh_cost_to_trade(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Cost to trade: the cost of buying and of selling one size, through time."""
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import Range1d

    title = face_title("cost_to_trade")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    fig = _base_figure(
        bpl,
        theme,
        title=title,
        notice=data.get("notice"),
        x_axis_label=time_axis_label(),
        y_axis_label="Cost (bps of the mid)",
        y_range=Range1d(start=data["y_range"][0], end=data["y_range"][1]),
    )
    x = np.asarray(data["timestamp"], dtype="datetime64[ns]")
    size = data["size"]
    for values, color, label in (
        (data["buy_bps"], pal.buy, f"buy {format_number(size)}"),
        (data["sell_bps"], pal.sell, f"sell {format_number(size)}"),
    ):
        fig.line(x=x, y=values, line_color=color, line_width=1.2, legend_label=label)
    _plain_axis(fig.yaxis)
    _maybe_legend(fig)
    fig.legend.location = "top_left"
    return fig


@renders("mid_response", L2)
def bokeh_mid_response(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Mid response: the mean mid move after buys and after sells, by wait."""
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import ColumnDataSource, HoverTool, Range1d, Span

    title = face_title("mid_response")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    x = data["x"]
    fig = _base_figure(
        bpl,
        theme,
        title=title,
        notice=data.get("notice"),
        x_axis_label="Wait after the trade (evenly spaced, not to scale)",
        x_axis_type="linear",
        y_axis_label="Mean mid move (bps)",
        x_range=Range1d(start=x[0] - 0.3, end=x[-1] + 0.3),
        y_range=Range1d(start=data["y_range"][0], end=data["y_range"][1]),
    )
    renderers = []
    for side in data["sides"]:
        color = getattr(pal, side["side"])
        source = ColumnDataSource(
            {
                "x": x,
                "mean": side["mean"],
                "low": side["low"],
                "high": side["high"],
                "wait": data["x_labels"],
            }
        )
        fig.varea(
            x="x",
            y1="low",
            y2="high",
            source=source,
            fill_color=color,
            fill_alpha=0.2,
            legend_label=side["label"],
        )
        fig.line(
            x="x",
            y="mean",
            source=source,
            line_color=color,
            line_width=2,
            legend_label=side["label"],
        )
        renderers.append(
            fig.scatter(
                x="x",
                y="mean",
                source=source,
                color=color,
                size=7,
                legend_label=side["label"],
            )
        )
    fig.add_layout(Span(location=0, dimension="width", line_color=pal.rule))
    fig.add_tools(
        HoverTool(
            renderers=renderers,
            tooltips=[
                ("wait", "@wait"),
                ("mean move", "@mean{0.00} bps"),
                ("95%", "@low{0.00} to @high{0.00} bps"),
            ],
        )
    )
    _fixed_ticks(fig.xaxis, list(x), data["x_labels"])
    fig.xgrid.visible = False
    _maybe_legend(fig)
    fig.legend.location = "bottom_left"
    return fig


@renders("event_rate", L2)
@renders("event_rate", L3)
def bokeh_event_rate(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Event rate: events per second through time, stacked by kind."""
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import Range1d

    title = face_title("event_rate")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    fig = _base_figure(
        bpl,
        theme,
        title=title,
        notice=data.get("notice"),
        x_axis_label=time_axis_label(),
        y_axis_label="Events per second",
        y_range=Range1d(start=data["y_range"][0], end=data["y_range"][1]),
    )
    x = np.asarray(data["times"], dtype="datetime64[ns]")
    for layer in data["layers"]:
        color = getattr(pal, layer["color"])
        fig.varea(
            x=x,
            y1=layer["bottom"],
            y2=layer["top"],
            fill_color=color,
            fill_alpha=0.55,
            legend_label=layer["label"],
        )
        fig.line(x=x, y=layer["top"], line_color=color, line_width=0.8)
    _maybe_legend(fig)
    fig.legend.location = "top_left"
    return fig


@renders("book_signals", None)
def bokeh_book_signals(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Predictive touch signals: micro-price vs mid, over an OBI panel.

    The upper panel holds the prices: the spread as a band between the best
    bid and the best ask, the mid as a dotted line and the micro-price as a
    solid line.  Its axis is the payload's ``y_axis``; a triangle at its top
    or bottom edge marks each time in ``past_axis``, where a quote lies
    outside it.

    The lower panel holds the order book imbalance (OBI) from -1 to +1:
    the touch OBI as stepped fills from zero, from the payload's
    ``obi_strip``, and the OBI over several levels as a line.  The panels
    are stacked in a Bokeh grid of one column, with one toolbar, and share
    the time axis.  Each legend sits right of its panel.
    """
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.layouts import gridplot
    from bokeh.models import Legend, Range1d, Span

    from ob_analytics.visualization._data import stepped_band

    price = _base_figure(
        bpl,
        theme,
        title=face_title("book_signals"),
        y_axis_label=price_label(),
        height=380,
    )
    obi = _base_figure(
        bpl,
        theme,
        x_axis_label=time_axis_label(),
        y_axis_label="OBI",
        x_range=price.x_range,
        y_range=Range1d(start=-1.05, end=1.05),
        height=240,
    )
    x = data["timestamp"]

    band_x, band_y = stepped_band(x, data["best_bid_price"], data["best_ask_price"])
    price_items = [
        (
            "spread (best bid to best ask)",
            [
                price.patch(
                    x=band_x,
                    y=band_y,
                    line_width=0,
                    fill_color=pal.spread_fill,
                    fill_alpha=0.2,
                )
            ],
        ),
        (
            "mid",
            [
                price.step(
                    x=x,
                    y=data["mid"],
                    mode="after",
                    line_color=pal.reference_line,
                    line_dash="dotted",
                    line_width=1,
                )
            ],
        ),
        (
            "micro-price",
            [
                price.step(
                    x=x,
                    y=data["microprice"],
                    mode="after",
                    line_color=pal.price_line,
                    line_width=1.6,
                )
            ],
        ),
    ]
    y_axis = data.get("y_axis") or data.get("y_range")
    _apply_y_range(price, y_axis)
    past = data.get("past_axis") or {}
    marks = []
    for side, edge, marker in (
        ("above", 1, "triangle"),
        ("below", 0, "inverted_triangle"),
    ):
        times = past.get(side)
        if y_axis is None or times is None or not len(times):
            continue
        marks.append(
            price.scatter(
                x=times,
                y=np.full(len(times), y_axis[edge]),
                marker=marker,
                size=9,
                color=pal.reference_line,
                level="overlay",
            )
        )
    if marks:
        price_items.append(("quote past the axis", marks))

    strip = data["obi_strip"]
    fills = [
        obi.varea_step(
            x=strip["timestamp"],
            y1=0,
            y2=part,
            step_mode="after",
            fill_color=color,
            fill_alpha=0.3,
        )
        for part, color in ((strip["above"], pal.buy), (strip["below"], pal.sell))
    ]
    depth_line = obi.step(
        x=x,
        y=data["obi_depth"],
        mode="after",
        line_color=pal.imbalance,
        line_width=1.2,
    )
    obi.add_layout(Span(location=0, dimension="width", line_color=pal.rule))
    obi.yaxis.ticker = [-1, -0.5, 0, 0.5, 1]
    _plain_axis(price.yaxis)
    price.xaxis.major_label_text_font_size = "0pt"

    fills[0].js_link("visible", fills[1], "visible")
    obi_items = [
        (strip.get("label", "OBI, best quotes"), fills[:1]),
        (f"OBI, {data['levels']} levels", [depth_line]),
    ]
    for fig, items in ((price, price_items), (obi, obi_items)):
        fig.add_layout(Legend(items=items, click_policy="hide"), "right")
    return gridplot([price, obi], ncols=1, toolbar_location="above")


@renders("time_of_day", L2)
def bokeh_time_of_day(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Time-of-day profile: one panel per measure over the hours of the day.

    The panels are stacked in a Bokeh grid of one column, with one toolbar,
    and share the hour axis.
    """
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.layouts import gridplot
    from bokeh.models import Range1d

    title = face_title("time_of_day")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    panels = data["panels"]
    x_range = Range1d(start=data["x_range"][0], end=data["x_range"][1])
    figures = []
    for i, panel in enumerate(panels):
        first, last = i == 0, i == len(panels) - 1
        fig = _base_figure(
            bpl,
            theme,
            title=title if first else "",
            notice=data.get("notice") if first else None,
            x_axis_type="linear",
            x_axis_label=f"Time of day ({data['tz']})" if last else None,
            y_axis_label=panel["label"],
            x_range=x_range,
            height=320 if first else 240,
        )
        x = panel["hours"]
        for low, high, alpha, name in (
            ("min", "max", 0.15, "lowest to highest day"),
            ("q25", "q75", 0.4, "middle half of the days"),
        ):
            fig.varea(
                x=x,
                y1=panel[low],
                y2=panel[high],
                fill_color=pal.series,
                fill_alpha=alpha,
                **({"legend_label": name} if first else {}),
            )
        fig.line(
            x=x,
            y=panel["median"],
            line_color=pal.series,
            line_width=1.6,
            **({"legend_label": "median day"} if first else {}),
        )
        _fixed_ticks(fig.xaxis, data["hour_ticks"], data["hour_labels"])
        _plain_axis(fig.yaxis)
        if first:
            _maybe_legend(fig)
            fig.legend.location = "top_left"
        figures.append(fig)
    return gridplot(figures, ncols=1, toolbar_location="above")


@renders("order_lifetime", L3)
def bokeh_order_lifetime(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Order lifetime: the share of each outcome's orders per lifetime range."""
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import FixedTicker, HoverTool, Range1d

    title = face_title("order_lifetime")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    edges = data["edges"]
    fig = _base_figure(
        bpl,
        theme,
        title=title,
        notice=data.get("notice"),
        x_axis_type="log",
        x_axis_label="Lifetime, from placement to fill or cancel (log)",
        y_axis_label="Share of the outcome's orders (%)",
        x_range=Range1d(start=edges[0], end=edges[-1]),
        y_range=Range1d(start=data["y_range"][0], end=data["y_range"][1]),
    )
    renderers = []
    for share, color, label, n in (
        (data["cancelled_share"], pal.cancelled, "cancelled", data["n_cancelled"]),
        (data["filled_share"], pal.filled, "filled", data["n_filled"]),
    ):
        renderers.append(
            fig.quad(
                left=edges[:-1],
                right=edges[1:],
                bottom=0,
                top=share,
                fill_color=color,
                fill_alpha=0.3,
                line_color=color,
                line_width=1.5,
                legend_label=f"{label} ({n:,} orders)",
            )
        )
    fig.add_tools(
        HoverTool(
            renderers=renderers,
            tooltips=[
                ("lifetime", "@left{0.[000]} to @right{0.[000]} s"),
                ("share", "@top{0.0}%"),
            ],
        )
    )
    fig.xaxis.ticker = FixedTicker(ticks=list(data["x_ticks"]))
    fig.xaxis.major_label_overrides = dict(
        zip(data["x_ticks"], data["x_tick_labels"], strict=True)
    )
    fig.xgrid.visible = False
    _maybe_legend(fig)
    fig.legend.location = "top_right"
    return fig


@renders("book_shape", L2)
def bokeh_book_shape(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Book shape: the average resting volume in each depth bin, bids left, asks right."""
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import ColumnDataSource, HoverTool, Range1d, Span

    title = face_title("book_shape")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    fig = _base_figure(
        bpl,
        theme,
        title=title,
        notice=data.get("notice"),
        x_axis_type="linear",
        x_axis_label=data["x_label"],
        y_axis_label=size_label("Average resting volume"),
        x_range=Range1d(start=data["x_range"][0], end=data["x_range"][1]),
        y_range=Range1d(start=data["y_range"][0], end=data["y_range"][1]),
    )
    bps = data["bps"]
    low = bps - data["width"]
    centre = bps - data["width"] / 2
    renderers = []
    for sign, volume, color, label in (
        (-1, data["bid_volume"], pal.bid, "bids"),
        (1, data["ask_volume"], pal.ask, "asks"),
    ):
        source = ColumnDataSource(
            {
                "x": sign * centre,
                "width": data["width"] * 0.85,
                "top": volume,
                "low": low,
                "high": bps,
                "side": [label] * len(bps),
            }
        )
        renderers.append(
            fig.vbar(
                x="x",
                top="top",
                width="width",
                bottom=0,
                source=source,
                fill_color=color,
                fill_alpha=0.85,
                line_color=color,
                legend_label=label,
            )
        )
    fig.add_tools(
        HoverTool(
            renderers=renderers,
            tooltips=[
                ("side", "@side"),
                ("distance", "@low to @high bps"),
                ("volume", "@top{0,0.[0000]}"),
            ],
        )
    )
    fig.add_layout(Span(location=0, dimension="height", line_color=pal.rule))
    _fixed_ticks(fig.xaxis, data["x_ticks"], data["x_tick_labels"])
    fig.xgrid.visible = False
    _plain_axis(fig.yaxis)
    _maybe_legend(fig)
    fig.legend.location = "top_right"
    return fig


@renders("data_quality", L2)
@renders("data_quality", L3)
def bokeh_data_quality(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Data quality: crossed book, stale orders and sequence breaks through time."""
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import ColumnDataSource, FixedTicker, HoverTool, Range1d

    title = face_title("data_quality")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    lanes = data["lanes"]
    lo, hi = data["x_range"]
    fig = _base_figure(
        bpl,
        theme,
        title=title,
        notice=data.get("notice"),
        x_axis_label=time_axis_label(),
        x_range=Range1d(
            start=lo.tz_convert(None) if lo.tzinfo else lo,
            end=hi.tz_convert(None) if hi.tzinfo else hi,
        ),
        y_range=Range1d(start=-0.6, end=len(lanes) - 0.4),
        height=330,
    )
    renderers = []
    for row, lane in enumerate(lanes):
        y = len(lanes) - 1 - row
        color = getattr(pal, lane["color"])
        spans = lane["spans"]
        if len(spans["start"]):
            source = ColumnDataSource(
                {
                    "left": np.asarray(spans["start"], dtype="datetime64[ns]"),
                    "right": np.asarray(spans["end"], dtype="datetime64[ns]"),
                    "y": np.full(len(spans["start"]), y),
                    "text": spans["text"],
                }
            )
            renderers.append(
                fig.hbar(
                    y="y",
                    left="left",
                    right="right",
                    height=0.6,
                    source=source,
                    fill_color=color,
                    fill_alpha=0.7 * spans.get("strength", 1.0),
                    line_alpha=0,
                )
            )
        for mark in lane["marks"]:
            source = ColumnDataSource(
                {
                    "left": np.asarray(mark["times"], dtype="datetime64[ns]"),
                    "y": np.full(len(mark["times"]), y),
                    "text": mark["text"],
                }
            )
            renderers.append(
                fig.scatter(
                    x="left",
                    y="y",
                    source=source,
                    marker="dash",
                    angle=np.pi / 2,
                    size=22,
                    line_width=2,
                    line_color=getattr(pal, mark["color"]),
                    legend_label=mark["label"],
                )
            )
    fig.add_tools(
        HoverTool(
            renderers=renderers,
            tooltips=[("time", "@left{%H:%M:%S.%3N}"), ("", "@text")],
            formatters={"@left": "datetime"},
        )
    )
    fig.yaxis.ticker = FixedTicker(ticks=list(range(len(lanes))))
    fig.yaxis.major_label_overrides = {
        i: lane["label"] for i, lane in enumerate(reversed(lanes))
    }
    fig.ygrid.visible = False
    _maybe_legend(fig)
    if fig.legend:
        fig.add_layout(fig.legend[0], "right")
    return fig


@renders("order_outcome", L3)
def bokeh_order_outcome_per_order(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L3 (MBO) order outcome: the share of orders that filled, per distance bin."""
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import (
        ColumnDataSource,
        CustomJSTickFormatter,
        HoverTool,
        Range1d,
        Span,
    )

    title = face_title("order_outcome", "fill rate by placement distance")
    if data["too_few"]:
        return _too_few_figure(bpl, theme, title, data["too_few"])
    bins = data["bins"]
    labels = list(bins["label"])
    top = (bins["filled_pct"] + bins["partial_pct"]).to_numpy()
    peak = float(top.max())
    fig = _base_figure(
        bpl,
        theme,
        title=title,
        notice=data.get("notice"),
        x_axis_type="auto",
        x_range=labels,
        y_range=Range1d(start=0, end=peak * 1.15 if peak > 0 else 1.0),
        x_axis_label="Distance from the touch at placement (bps); 0 joined it, above 0 improved it",
        y_axis_label="Orders that traded (%)",
    )
    fig.yaxis.formatter = CustomJSTickFormatter(
        code="return Number(tick.toPrecision(6)) + '%'"
    )
    source = ColumnDataSource(
        {
            "label": labels,
            "filled": bins["filled_pct"],
            "top": top,
            "partial": bins["partial_pct"],
            "n": bins["n_orders"],
            "n_text": [f"{n:,}" for n in bins["n_orders"]],
            "alpha": np.where(bins["thin"], 0.3, 0.85),
        }
    )
    bars = [
        fig.vbar(
            x="label",
            width=0.8,
            bottom=0,
            top="filled",
            source=source,
            fill_color=pal.filled,
            fill_alpha="alpha",
            line_color=None,
            legend_label="filled",
        ),
        fig.vbar(
            x="label",
            width=0.8,
            bottom="filled",
            top="top",
            source=source,
            fill_color=pal.partial,
            fill_alpha="alpha",
            line_color=None,
            legend_label="partial",
        ),
    ]
    fig.text(
        x="label",
        y="top",
        text="n_text",
        source=source,
        text_align="center",
        text_baseline="bottom",
        y_offset=-3,
        text_color=pal.label,
        text_font_size=f"{_TICK_LABEL_FONT_PX * theme.text_scale:g}px",
    )
    if data.get("touch_at") is not None:
        # A categorical axis puts bar i at i + 0.5, so the edge between two
        # bars sits on a whole number.
        fig.add_layout(
            Span(
                location=data["touch_at"] + 0.5,
                dimension="height",
                line_color=pal.reference_line,
                line_dash="dashed",
            )
        )
    fig.add_tools(
        HoverTool(
            renderers=bars,
            tooltips=[
                ("distance (bps)", "@label"),
                ("orders", "@n{0,0}"),
                ("filled", "@filled{0.[000]}%"),
                ("partial", "@partial{0.[000]}%"),
            ],
        )
    )
    fig.xaxis.major_label_orientation = 0.5
    fig.xgrid.visible = False
    _maybe_legend(fig)
    return fig


@renders("depth_heatmap", L2)
def bokeh_depth_heatmap(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """Render the price-level depth heatmap.

    The plot has no grid: a blank cell means no resting size, and a grid
    line across the image would read as a thin level.
    """
    pal = theme.palette
    bpl = _import_bokeh()
    from bokeh.models import (
        ColorBar,
        ColumnDataSource,
        FixedTicker,
        HoverTool,
        LinearColorMapper,
    )
    from bokeh.palettes import Viridis256

    depth = data["depth"]
    spread = data["spread"]
    trades = data["trades"]
    show_mp = data["show_mp"]

    fig = _base_figure(
        bpl,
        theme,
        title=face_title("depth_heatmap"),
        notice=data.get("notice") or (NO_DEPTH_NOTICE if depth.empty else None),
        x_axis_label=time_axis_label(),
        y_axis_label=price_label("Limit price"),
    )
    fig.xgrid.visible = False
    fig.ygrid.visible = False

    raster = data["image"]
    if raster is not None:
        grid = raster["volume"]
        color_t, tickvals, ticktext = biased_color_norm(
            grid, data["col_bias"], limits=data["color_limits"]
        )
        palette = np.array(
            [[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in Viridis256[::-1]],
            dtype=np.uint8,
        )
        rgba = np.empty((*grid.shape, 4), dtype=np.uint8)
        rgba[..., :3] = palette[np.rint(color_t * 255).astype(np.int64)]
        rgba[..., 3] = np.rint(255 * level_alpha(grid))
        mapper = LinearColorMapper(palette=Viridis256[::-1], low=0.0, high=1.0)
        step = raster["price_step"]
        t0 = raster["t0"]
        packed = rgba.view(np.uint32)[..., 0]
        edges = np.linspace(
            0.0, (raster["t1"] - t0).total_seconds() * 1000, grid.shape[1] + 1
        )
        images = [
            fig.image_rgba(
                image="image",
                source=ColumnDataSource(
                    {
                        "image": [np.ascontiguousarray(packed[:, first:last])],
                        "volume": [grid[:, first:last]],
                    }
                ),
                x=t0 + pd.Timedelta(round(edges[first]), unit="ms"),
                y=raster["price0"] - step / 2,
                dw=edges[last] - edges[first],
                dh=grid.shape[0] * step,
                level="image",
            )
            for first, last in columns_between_cuts(
                edges, cuts_in_ms() - t0.value / 1e6
            )
        ]
        if tickvals:
            fig.add_layout(
                ColorBar(
                    color_mapper=mapper,
                    title=data["size_label"],
                    ticker=FixedTicker(ticks=tickvals),
                    major_label_overrides=dict(zip(tickvals, ticktext, strict=True)),
                    width=8,
                ),
                "right",
            )
        fig.add_tools(
            HoverTool(
                renderers=images,
                tooltips=[
                    ("Time", "$x{%F %T}"),
                    ("Price", "$y{0.00}"),
                    ("Size", "@volume{0.0000}"),
                ],
                formatters={"$x": "datetime"},
            )
        )

    if spread is not None and show_mp:
        if "best_bid_price" in spread and "best_ask_price" in spread:
            fig.step(
                x=spread["timestamp"],
                y=spread["midprice"],
                mode="after",
                line_color=pal.price_line,
                line_width=1.2,
                legend_label="Midprice",
            )
    elif spread is not None:
        if "best_ask_price" in spread:
            fig.step(
                x=spread["timestamp"],
                y=spread["best_ask_price"],
                mode="after",
                line_color=pal.ask,
                line_width=1.2,
                line_dash="dotted",
                legend_label="Best Ask",
            )
        if "best_bid_price" in spread:
            fig.step(
                x=spread["timestamp"],
                y=spread["best_bid_price"],
                mode="after",
                line_color=pal.bid,
                line_width=1.2,
                line_dash="dotted",
                legend_label="Best Bid",
            )

    if trades is not None and not trades.empty:
        buys = trades[trades["direction"] == "buy"]
        sells = trades[trades["direction"] == "sell"]
        if not sells.empty:
            fig.scatter(
                x=sells["timestamp"],
                y=sells["price"],
                marker="inverted_triangle",
                size=8,
                fill_color=pal.sell,
                line_color="white",
                legend_label="Sell Trades",
            )
        if not buys.empty:
            fig.scatter(
                x=buys["timestamp"],
                y=buys["price"],
                marker="triangle",
                size=8,
                fill_color=pal.buy,
                line_color="white",
                legend_label="Buy Trades",
            )

    _bokeh_iceberg_overlay(
        fig, data["iceberg_chains"], data.get("iceberg_refills"), pal
    )
    _bokeh_hidden_trades_overlay(fig, data.get("hidden_trades"), pal)
    if raster is not None:
        fig.scatter(
            x=[raster["t0"]],
            y=[float("nan")],
            marker="square",
            size=11,
            fill_color=fig.background_fill_color or "white",
            line_color=pal.label,
            legend_label=data["blank_label"],
        )

    _apply_y_range(fig, data.get("y_range"))
    price_ticks = data["price_ticks"]
    if price_ticks is not None:
        fig.yaxis.ticker = FixedTicker(ticks=list(price_ticks))

    _maybe_legend(fig)
    if fig.legend:
        # The levels fill the plot, so the legend goes outside it, in one row
        # under the time axis; the colour bar takes the right.
        legend = fig.legend[0]
        legend.orientation = "horizontal"
        _move_below(fig, legend)
    return fig


def _bokeh_iceberg_overlay(
    fig: Any, chains: list[dict[str, Any]], refills: Any | None, pal: Palette
) -> None:
    """Draw suspected-iceberg chains (opacity = confidence) + refill markers."""
    from bokeh.models import ColumnDataSource

    if chains:
        source = ColumnDataSource(
            {
                "xs": [c["timestamp"].to_numpy() for c in chains],
                "ys": [c["price"].to_numpy() for c in chains],
                "color": [
                    pal.bid if c["direction"] == "bid" else pal.ask for c in chains
                ],
                "alpha": [c["opacity"] for c in chains],
            }
        )
        fig.multi_line(
            xs="xs",
            ys="ys",
            source=source,
            line_color="color",
            line_alpha="alpha",
            line_width=1.4,
            legend_label="Iceberg chain (side colour)",
        )
    if refills is not None and not refills.empty:
        size = 1.75 * refill_marker_size(len(refills))
        for side, color in (("bid", pal.bid), ("ask", pal.ask)):
            marks = refills[refills["direction"].to_numpy() == side]
            if marks.empty:
                continue
            fig.scatter(
                x=marks["timestamp"],
                y=marks["price"],
                marker="diamond",
                size=size,
                fill_color=color,
                line_color="black",
                legend_label=f"Iceberg refill ({side})",
            )


def _bokeh_hidden_trades_overlay(fig: Any, hidden: Any | None, pal: Palette) -> None:
    """Draw trades ``hidden_trades()`` flagged as printing inside the spread.

    An I-beam runs from the standing best bid to the standing best ask, with
    the trade print marked between them.
    """
    if hidden is None or hidden.empty:
        return
    size = hidden_trade_marker_size(len(hidden))
    fig.segment(
        x0=hidden["timestamp"],
        y0=hidden["best_bid_price"],
        x1=hidden["timestamp"],
        y1=hidden["best_ask_price"],
        line_color=pal.neutral,
        line_width=1,
        line_alpha=0.5,
    )
    fig.scatter(
        x=hidden["timestamp"],
        y=hidden["price"],
        marker="star",
        size=1.75 * size,
        fill_color=pal.hidden_trade,
        line_color="black",
        line_width=size / HIDDEN_TRADE_MARKER_SIZE,
        legend_label="Hidden-order trade",
    )


def _bokeh_book_bars(
    data: dict, *, per_order: bool, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """Horizontal book ladder: price on y, size on x, bids below / asks above.

    L2 draws one bar per price level; L3 segments each level into its
    individual orders with white separators, so equal-total levels with
    different composition read differently.
    """
    pal = theme.palette
    check_book_payload_level(data, per_order=per_order)
    bpl = _import_bokeh()
    from bokeh.models import Span

    bids = data["bids"]
    asks = data["asks"]
    fig = _base_figure(
        bpl,
        theme,
        title=face_title("book_snapshot", instant_text(data["timestamp"])),
        x_axis_type="linear",
        x_axis_label=size_label(
            "Size", "per order" if per_order else "total per level"
        ),
        y_axis_label=price_label(),
    )

    thickness = data["bar_thickness"] * 0.9
    # White per-order separators (dark ones vanished against the fill).
    line_color = "white" if per_order else None
    line_width = 1.0 if per_order else 0.0
    for side, color, label in ((bids, pal.bid, "bid"), (asks, pal.ask, "ask")):
        if side.empty:
            continue
        fig.hbar(
            y=side["price"],
            left=side["seg_lo"],
            right=side["seg_hi"],
            height=thickness,
            fill_color=color,
            line_color=line_color,
            line_width=line_width,
            legend_label=label,
        )

    mid = data["mid"]
    if mid is not None:
        fig.add_layout(
            Span(
                location=mid,
                dimension="width",
                line_color=pal.rule,
                line_dash="dashed",
                line_width=1,
            )
        )

    if data["show_quantiles"]:
        for y_val in (*data["bid_quantiles"], *data["ask_quantiles"]):
            fig.add_layout(
                Span(
                    location=y_val,
                    dimension="width",
                    line_color=pal.reference_line,
                    line_dash="dotted",
                    line_width=0.8,
                )
            )

    fig.x_range.start = 0
    _maybe_legend(fig)
    return fig


@renders("book_snapshot", L2)
def bokeh_book_snapshot_aggregate(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L2 (MBP) book snapshot: aggregate size per price level."""
    return _bokeh_book_bars(data, per_order=False, theme=theme)


@renders("book_snapshot", L3)
def bokeh_book_snapshot_per_order(
    data: dict, *, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """L3 (MBO) book snapshot: each order a stacked segment within its level."""
    return _bokeh_book_bars(data, per_order=True, theme=theme)


def _bokeh_depth_curve(
    data: dict, *, per_order: bool, theme: PlotTheme = DEFAULT_THEME
) -> Any:
    """Cumulative-depth curve: stepped per level (L2) or per order (L3)."""
    pal = theme.palette
    check_book_payload_level(data, per_order=per_order)
    bpl = _import_bokeh()
    from bokeh.models import ColumnDataSource

    fig = _base_figure(
        bpl,
        theme,
        title=face_title("depth_chart", instant_text(data["timestamp"])),
        x_axis_type="linear",
        x_axis_label=price_label(),
        y_axis_label=size_label("Cumulative liquidity"),
    )

    for side, color, label in (
        (data["bid_curve"], pal.bid, "bid"),
        (data["ask_curve"], pal.ask, "ask"),
    ):
        if side.empty:
            continue
        s = side
        # One source shared across the fill/step/scatter glyphs below, so the
        # price/liquidity columns are converted once per side, not per glyph.
        source = ColumnDataSource({"price": s["price"], "liquidity": s["liquidity"]})
        # "before" steps mirror the matplotlib ``where="pre"`` curve: the
        # level jumps to y_i before reaching x_i.
        fig.varea_step(
            x="price",
            y1=0,
            y2="liquidity",
            source=source,
            step_mode="before",
            fill_color=color,
            fill_alpha=0.15,
        )
        fig.step(
            x="price",
            y="liquidity",
            source=source,
            mode="before",
            line_color=color,
            line_width=2,
            legend_label=label,
        )
        if per_order or len(s) == 1:
            fig.scatter(
                x="price",
                y="liquidity",
                source=source,
                size=6,
                fill_color=color,
                line_color=None,
            )

    fig.y_range.start = 0
    _maybe_legend(fig)
    return fig


@renders("depth_chart", L2)
def bokeh_depth_chart_aggregate(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """L2 (MBP) depth chart: cumulative liquidity stepped per price level."""
    return _bokeh_depth_curve(data, per_order=False, theme=theme)


@renders("depth_chart", L3)
def bokeh_depth_chart_per_order(data: dict, *, theme: PlotTheme = DEFAULT_THEME) -> Any:
    """L3 (MBO) depth chart: cumulative liquidity stepped per individual order."""
    return _bokeh_depth_curve(data, per_order=True, theme=theme)
