"""Matplotlib / seaborn rendering backend for ob-analytics.

This module contains all matplotlib-specific rendering logic.  Each
``mpl_*()`` function takes a prepared data dict (from
:mod:`~ob_analytics.visualization._data`) and an optional *ax* parameter, and
returns a :class:`~matplotlib.figure.Figure`.

The :class:`PlotTheme` value object lives in :mod:`._theme`; each renderer
reads its colours from ``theme.palette``.
"""

from __future__ import annotations

import functools
import math
import textwrap
import weakref
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar, cast

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.layout_engine import PlaceHolderLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.text import Annotation

from ob_analytics.protocols import Level
from ob_analytics.visualization import _renderers
from ob_analytics.visualization._concepts import face_title
from ob_analytics.visualization._cuts import (
    CUT_GUTTER,
    CUT_TICK_ROOM,
    CutTime,
    columns_between_cuts,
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
    refill_marker_size,
    trade_tape_layers,
)
from ob_analytics.visualization._labels import (
    format_number,
    format_tick,
    instant_text,
    price_label,
    size_label,
    tick_decimals,
    time_axis_label,
    time_cuts,
    time_cuts_text,
)
from ob_analytics.visualization._palette import SEQUENTIAL_RAMP, Palette
from ob_analytics.visualization._theme import DEFAULT_THEME, PlotTheme

L2, L3 = Level.L2, Level.L3

renders = functools.partial(_renderers.renders, backend="matplotlib")

_SEQUENTIAL = mcolors.LinearSegmentedColormap.from_list(
    "ob_sequential", SEQUENTIAL_RAMP
)


def _theme_rc(theme: PlotTheme) -> dict[str, Any]:
    """Return the rc settings :func:`seaborn.set_theme` would apply for *theme*.

    Built as a plain dict so it can be scoped with
    :func:`matplotlib.rc_context` instead of written to the global
    ``rcParams``.
    """
    return {
        **sns.axes_style(cast(Any, theme.style), rc={"font.family": "sans-serif"}),
        **sns.plotting_context(cast(Any, theme.context), theme.font_scale),
        "axes.prop_cycle": cycler(color=sns.color_palette("deep")),
        **theme.rc,
    }


_Renderer = TypeVar("_Renderer", bound=Callable[..., Figure])


def _themed(renderer: _Renderer) -> _Renderer:
    """Apply the ``theme=`` kwarg to *renderer* for that call only.

    When the renderer creates its own figure (``ax is None``) the whole call
    runs inside :func:`matplotlib.rc_context`: figure creation and every
    drawing call (titles, legends, tick labels) read the theme, and the
    global ``rcParams`` are restored on return.  A caller's own ``ax`` keeps
    the caller's settings.
    """

    @functools.wraps(renderer)
    def wrapper(
        data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
    ) -> Figure:
        if ax is not None:
            host = ax.get_figure()
            before = set(host.axes) - {ax} if host is not None else set()
            fig = renderer(data, ax, theme=theme)
            drawn = [a for a in fig.axes if a not in before]
            _format_axes(drawn)
            _cut_time_axes(drawn)
            _fit_notices(fig)
            return fig
        with mpl.rc_context(cast(Any, _theme_rc(theme))):
            fig = renderer(data, None, theme=theme)
            _format_axes(fig.axes)
            _cut_time_axes(fig.axes)
            _lay_out(fig)
            if _fit_notices(fig):
                _lay_out(fig)
            return fig

    return cast(_Renderer, wrapper)


class _FullNumbers(mticker.ScalarFormatter):
    """Tick labels of a linear axis, each number written in full.

    Every label has the decimals the ticks need and a comma between
    thousands; the axis has no offset and no power of ten beside it.
    """

    def __init__(self) -> None:
        super().__init__(useOffset=False)
        self._decimals = 0

    def set_locs(self, locs: Any) -> None:
        """Take the tick positions, and from them the decimals to write."""
        super().set_locs(locs)
        self._decimals = tick_decimals(locs)

    def get_offset(self) -> str:
        """Nothing: every label is the whole number."""
        return ""

    def __call__(self, x: float, pos: int | None = None) -> str:
        """The label of the tick at *x*."""
        return format_tick(x, self._decimals)


class _FullLogNumbers(mticker.Formatter):
    """Tick labels of a log axis, each number written in full.

    *chosen* is the axis's own log formatter.  It still decides which ticks
    get a label; a labelled tick reads ``1,000`` or ``2``, not ``10³`` or
    ``2 × 10⁰``.
    """

    def __init__(self, chosen: mticker.Formatter) -> None:
        self._chosen = chosen

    def set_axis(self, axis: Any) -> None:
        """Bind this formatter and the axis's own to *axis*."""
        super().set_axis(axis)
        self._chosen.set_axis(axis)

    def set_locs(self, locs: Any) -> None:
        """Hand the tick positions to the axis's own formatter."""
        self._chosen.set_locs(locs)

    def __call__(self, x: float, pos: int | None = None) -> str:
        """The label of the tick at *x*, or nothing where the axis labels none."""
        return format_number(x) if self._chosen(x, pos) else ""


def _format_axes(axes: Iterable[Axes]) -> None:
    """Give each of *axes* the shared number and time formats.

    Every Matplotlib renderer returns its figure through this function (see
    :func:`_themed`).  A linear axis with Matplotlib's default labels takes
    :class:`_FullNumbers`, a log axis :class:`_FullLogNumbers`, and a date
    axis with Matplotlib's default labels the format of
    :func:`format_time_axis`.  An axis whose renderer set its own labels (a
    fixed list, a function, a percentage) keeps them.
    """
    for ax in axes:
        for axis in (ax.xaxis, ax.yaxis):
            major = axis.get_major_formatter()
            minor = axis.get_minor_formatter()
            if type(major) is mticker.ScalarFormatter:
                axis.set_major_formatter(_FullNumbers())
            elif isinstance(major, mticker.LogFormatter):
                axis.set_major_formatter(_FullLogNumbers(major))
            elif isinstance(major, mdates.AutoDateFormatter) and axis is ax.xaxis:
                format_time_axis(ax)
            if isinstance(minor, mticker.LogFormatter):
                axis.set_minor_formatter(_FullLogNumbers(minor))


def _create_axes(
    ax: Axes | None,
    figsize: tuple[float, float] = (10, 6),
) -> tuple[Figure, Axes]:
    """Return ``(fig, ax)``, creating a new figure only when *ax* is ``None``.

    A renderer lays out only a figure it created here.  A caller's figure may
    hold axes that ``tight_layout`` cannot place (a spanning colorbar, a
    gridspec strip), so its layout stays the caller's.
    """
    if ax is not None:
        fig = ax.get_figure()
        assert isinstance(fig, Figure)
        return fig, ax
    fig, new_ax = plt.subplots(figsize=figsize)
    return fig, new_ax


_TIME_TICKS = ["%Y", "%b", "%d", "%H:%M", "%H:%M", "%S.%f"]
_TIME_TICKS_AT_ZERO = ["", "%Y", "%b", "%H:%M\n%b %d", "%H:%M", "%H:%M"]

_TIME_OFFSETS = ["", "%Y", "%Y-%m", "%Y-%m-%d", "%Y-%m-%d", "%Y-%m-%d %H:%M"]


def format_time_axis(ax: Axes) -> None:
    """Consistent intraday ticks for a date-valued x-axis.

    Sets an explicit ``AutoDateLocator`` + ``ConciseDateFormatter`` pair.
    Renderers that plot ``date2num`` floats stay off matplotlib's date
    *units converter*, whose registration forces the slow collection-draw
    path (one ``Path`` rebuilt per segment on every draw, as profiling
    showed); for unit-converted axes only the tick style changes (the
    default formatter rendered "02 02:45"-style day prefixes).

    The ticks read the times as drawn: UTC, or the wall clock of the run's
    session time zone when the plot is drawn with one (the axis label names
    it).  A tick at midnight reads ``00:00`` with the new
    day under it, and the date the ticks leave out is written once at the
    end of the axis, as ``2026-11-10``.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes whose x axis holds times.
    """
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(
            locator,
            formats=_TIME_TICKS,
            zero_formats=_TIME_TICKS_AT_ZERO,
            offset_formats=_TIME_OFFSETS,
        )
    )


def _cut_nums() -> np.ndarray:
    """The spans the time axis leaves out, as Matplotlib date numbers, one row each."""
    spans = [
        (mdates.date2num(start), mdates.date2num(end))
        for start, end in time_cuts()
        if end > start
    ]
    return np.array(sorted(spans), dtype=np.float64).reshape(-1, 2)


class _CutDateLocator(mdates.AutoDateLocator):
    """Time ticks for an axis that leaves spans out.

    The step between ticks is the one :class:`~matplotlib.dates.AutoDateLocator`
    takes for the time the axis shows, not for the time from its first to
    its last tick, so an axis that leaves a night out does not lose most of
    its ticks.  A tick inside a span is dropped, and so is a tick too near
    the one before it to read, as the last tick before a span and the first
    one after it can be.
    """

    def __init__(self, cut: CutTime) -> None:
        super().__init__()
        self._cut = cut

    def __call__(self) -> Any:
        first, last = self.viewlim_to_dt()
        low, high = sorted(mdates.date2num([first, last]))
        shown = (high - low) - self._cut.closed(low, high)
        if not shown > 0:
            return super().__call__()
        step = self.get_locator(first, mdates.num2date(low + shown, tz=first.tzinfo))
        ticks = np.asarray(step.tick_values(first, last), dtype=np.float64)
        ticks = ticks[(ticks >= low) & (ticks <= high)]
        cuts = self._cut.cuts
        inside = ((ticks[:, None] > cuts[:, 0]) & (ticks[:, None] < cuts[:, 1])).any(
            axis=1
        )
        ticks = ticks[~inside]
        places = self._cut.forward(ticks)
        room = CUT_TICK_ROOM * float(np.ptp(self._cut.forward([low, high])))
        kept: list[int] = []
        for i, place in enumerate(places):
            if not kept or place - places[kept[-1]] >= room:
                kept.append(i)
        return ticks[kept]


def _limits_without_cut_margins(ax: Axes, cuts: np.ndarray) -> tuple[float, float]:
    """The x limits of *ax*, with margins that are a share of the time shown.

    Matplotlib puts a margin of a share of the whole span at each end.  With
    a night cut out of the axis that margin is much wider than the same
    share of what is left, and it shows as a blank strip.  Limits that the
    renderer set itself are returned as they are.
    """
    low, high = ax.get_xlim()
    if not ax.get_autoscalex_on():
        return low, high
    first, last = sorted(ax.dataLim.intervalx)
    if not (np.isfinite(first) and np.isfinite(last) and last > first):
        return low, high
    cut = (np.clip(cuts[:, 1], first, last) - np.clip(cuts[:, 0], first, last)).sum()
    margin = float(getattr(ax, "_xmargin", 0.05)) * ((last - first) - float(cut))
    return max(low, first - margin), min(high, last + margin)


def _cut_time_axes(axes: Iterable[Axes]) -> None:
    """Leave the spans with no data out of each time axis of *axes*.

    Every Matplotlib renderer returns its figure through this function (see
    :func:`_themed`).  It changes an x-axis that shows dates, as
    :func:`format_time_axis` set it, and holds at least one of the spans
    the plot was given (:func:`~ob_analytics.visualization._labels.time_cuts`).
    Each span becomes a grey gutter :data:`~ob_analytics.visualization._cuts.CUT_GUTTER` of the shown time
    wide, and the axis label says what was left out.  An axis with no span
    in it is left as it is.
    """
    cuts = _cut_nums()
    if not len(cuts):
        return
    for ax in axes:
        axis = ax.xaxis
        placed = axis.get_major_locator()
        if isinstance(placed, _CutDateLocator):
            _mark_cuts(ax, placed._cut.cuts)
            _name_cuts(ax)
            continue
        if not isinstance(axis.get_major_formatter(), mdates.ConciseDateFormatter):
            continue
        low, high = sorted(ax.get_xlim())
        inside = cuts[(cuts[:, 1] > low) & (cuts[:, 0] < high)]
        if not len(inside):
            continue
        shown = (high - low) - float(
            (np.clip(inside[:, 1], low, high) - np.clip(inside[:, 0], low, high)).sum()
        )
        if not shown > 0:
            continue
        cut = CutTime(inside, CUT_GUTTER * shown)
        formatter = axis.get_major_formatter()
        limits = _limits_without_cut_margins(ax, inside)
        ax.set_xscale("function", functions=(cut.forward, cut.inverse))
        axis.set_major_locator(_CutDateLocator(cut))
        axis.set_major_formatter(formatter)
        axis.set_minor_locator(mticker.NullLocator())
        ax.set_xlim(limits)
        _mark_cuts(ax, inside)
        _name_cuts(ax)


def _name_cuts(ax: Axes) -> None:
    """Add what the time axis of *ax* leaves out to its label, on a line of its own.

    The label is centred and the date sits at the end of the axis, so a note
    on the label's own line can run into the date when the axes are narrow
    or are made narrower by a legend beside them.  An axis with no label, or
    one that has the note already, is left as it is.
    """
    label, note = ax.get_xlabel(), time_cuts_text()
    if not label or not note or note in label:
        return
    ax.set_xlabel(f"{label}\n{note}")


def _mark_cuts(ax: Axes, cuts: np.ndarray) -> None:
    """Shade each of *cuts* on *ax*, without changing the limits of *ax*."""
    for start, end in cuts:
        band = ax.axvspan(start, end, facecolor="0.5", alpha=0.15, linewidth=0)
        band.set_zorder(0.5)
        band.set_in_layout(False)


def save_figure(
    fig: Figure,
    path: str | Path,
    *,
    dpi: int = 150,
    **kwargs: object,
) -> None:
    """Save a matplotlib *fig* to *path* with sensible defaults.

    Parameters
    ----------
    fig : Figure
        The matplotlib figure to save.
    path : str or Path
        Destination file path (e.g. ``"output/plot.png"``).
    dpi : int, optional
        Resolution in dots per inch (default 150).
    **kwargs
        Additional keyword arguments forwarded to
        :meth:`~matplotlib.figure.Figure.savefig`.  Pass
        ``bbox_inches="tight"`` explicitly to crop to artist extents —
        it is not the default because it forces a second full draw
        (roughly doubling save time on dense figures), and every
        renderer already lays out the figures it creates.
    """
    fig.savefig(path, dpi=dpi, **kwargs)  # type: ignore


@renders("time_series", None)
@_themed
def mpl_time_series(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render a time-series step plot."""
    df = data["df"]
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(10, 6))
    sns.lineplot(data=df, x="ts", y="val", drawstyle="steps-post", ax=ax)
    ax.set_title(data["title"])
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(data["y_label"])
    format_time_axis(ax)
    ax.grid(True)
    if own_figure:
        fig.tight_layout()
    return fig


STEMS_AT_FULL_STRENGTH = 60
"""The most trades of one side whose stems are drawn at full strength.  The
stems of more trades are fainter, by more than in proportion, so that hundreds of them
between two prices one tick apart do not make a solid block."""


def _draw_lollipops(
    ax: Axes,
    side: pd.DataFrame,
    color: str,
    label: str,
    *,
    stem_alpha: float = 0.55,
    marker_alpha: float = 0.9,
) -> None:
    """Stems from the reference line to each trade price, with sized markers.

    The stem carries direction (against the mid, buys reach up and sells down)
    and the price excursion; the marker area carries the trade size.  The
    stems fade as the trades grow past :data:`STEMS_AT_FULL_STRENGTH`.
    """
    x = mdates.date2num(side["timestamp"])
    ax.vlines(
        x,
        side["mid"].to_numpy(),
        side["price"].to_numpy(),
        colors=color,
        linewidth=0.9,
        alpha=stem_alpha * min(1.0, STEMS_AT_FULL_STRENGTH / max(len(side), 1)) ** 1.5,
    )
    ax.scatter(
        x,
        side["price"],
        s=side["marker_area"],
        color=color,
        alpha=marker_alpha,
        edgecolors="none",
        label=label,
        zorder=3,
    )


@renders("trade_tape", L2)
@_themed
def mpl_trade_tape_aggregate(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render the L2 signed-lollipop trade tape.

    Each trade is a stem from the reference line to its execution price,
    tipped by a volume-sized marker and coloured by aggressor side.  The
    legend says what the line is and what the marker sizes stand for.  The
    price axis spans the full data extent (no quantile clip), so spike prints
    stay visible.
    """
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(10, 6))
    colors = {"buy": pal.buy, "sell": pal.sell}
    handles = [
        Line2D([], [], linestyle="none", marker="o", color=color, label=label)
        for side, color, label in (
            ("buys", pal.buy, "buy (lifts ask)"),
            ("sells", pal.sell, "sell (hits bid)"),
        )
        if not data[side].empty
    ]

    mid_line = data.get("mid_line")
    if mid_line is not None and not mid_line.empty:
        # The mid holds until the book changes; steps-post avoids painting a
        # diagonal ramp between sparse samples that never existed.
        handles += ax.plot(
            mdates.date2num(mid_line["timestamp"]),
            mid_line["mid"].to_numpy(),
            color=pal.reference_line,
            linewidth=1.0,
            alpha=0.8,
            zorder=1,
            drawstyle="steps-post",
            label=data["mid_label"],
        )

    for side, rows in trade_tape_layers(data["buys"], data["sells"]):
        _draw_lollipops(ax, rows, colors[side], "_nolegend_")

    handles += [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=area**0.5,
            color=pal.label,
            label=label,
        )
        for label, area in data["size_key"]
    ]

    ax.set_title(face_title("trade_tape"))
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(price_label())
    y_range = data.get("y_range")
    if y_range is not None:
        ax.set_ylim(y_range)
    format_time_axis(ax)
    ax.grid(True)
    if handles:
        _legend_below(ax, handles)
    if own_figure:
        fig.tight_layout()
    return fig


def _legend_below(ax: Axes, handles: list[Any]) -> None:
    """Put a legend of *handles* under *ax*, in as few rows as fit the figure.

    The legend is one row when the row is no wider than the figure.  With
    large text it is not, and a legend wider than its figure leaves the
    layout no room for the axes, so the entries go on more rows.
    """
    fig = cast(Figure, ax.get_figure())
    renderer = cast(Any, fig.canvas).get_renderer()
    for columns in range(len(handles), 0, -1):
        legend = ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=columns,
            columnspacing=1.2,
            handletextpad=0.4,
        )
        if legend.get_window_extent(renderer).width <= fig.bbox.width:
            return


# Hidden-liquidity overlay (#272): iceberg refills + trades against hidden
# orders, shared by the depth heatmap and the L3 order-activity map.

_HIDDEN_TRADE_LABEL = "Hidden-order trade"


def _draw_iceberg_overlay(
    ax: Axes,
    chains: list[dict[str, Any]],
    refills: pd.DataFrame | None,
    pal: Palette,
) -> bool:
    """Draw suspected-iceberg chains (line, opacity = confidence) + refill (♦) markers.

    Returns whether anything was drawn, so callers can add a legend entry.
    """
    drew = False
    for chain in chains:
        ax.plot(
            mdates.date2num(chain["timestamp"]),
            chain["price"],
            color=pal.bid if chain["direction"] == "bid" else pal.ask,
            alpha=chain["opacity"],
            linewidth=1.2,
            zorder=4,
        )
        drew = True
    if refills is not None and not refills.empty:
        colors = np.where(refills["direction"].to_numpy() == "bid", pal.bid, pal.ask)
        ax.scatter(
            mdates.date2num(refills["timestamp"]),
            refills["price"],
            s=refill_marker_size(len(refills)) ** 2,
            marker="D",
            c=colors,
            edgecolors="black",
            linewidths=0.4,
            zorder=5,
        )
        drew = True
    return drew


def _iceberg_legend_handles(pal: Palette) -> list[Line2D]:
    """The legend of the iceberg overlay: the chain, and a refill of each side."""
    return [
        Line2D(
            [0],
            [0],
            color=pal.reference_line,
            alpha=0.7,
            linewidth=1.2,
            label="Iceberg chain (side colour)",
        ),
        *(
            Line2D(
                [0],
                [0],
                marker="D",
                linestyle="none",
                markerfacecolor=color,
                markeredgecolor="black",
                markersize=6,
                label=f"Iceberg refill ({side})",
            )
            for side, color in (("bid", pal.bid), ("ask", pal.ask))
        ),
    ]


def _draw_hidden_trades_overlay(
    ax: Axes, hidden: pd.DataFrame | None, pal: Palette
) -> bool:
    """Draw trades ``hidden_trades()`` flagged as printing inside the spread.

    An I-beam runs from the standing best bid to the standing best ask, with
    the trade print marked between them.
    """
    if hidden is None or hidden.empty:
        return False
    x = mdates.date2num(hidden["timestamp"])
    ax.vlines(
        x,
        hidden["best_bid_price"],
        hidden["best_ask_price"],
        colors=pal.neutral,
        linewidth=0.8,
        alpha=0.5,
        zorder=3,
    )
    size = hidden_trade_marker_size(len(hidden))
    ax.scatter(
        x,
        hidden["price"],
        marker="*",
        s=size**2,
        color=pal.hidden_trade,
        edgecolors="black",
        linewidths=0.4 * size / HIDDEN_TRADE_MARKER_SIZE,
        zorder=6,
    )
    return True


def _hidden_trade_legend_handles(
    hidden: pd.DataFrame | None, pal: Palette
) -> list[Line2D]:
    if hidden is None or hidden.empty:
        return []
    return [
        Line2D(
            [0],
            [0],
            marker="*",
            linestyle="none",
            markerfacecolor=pal.hidden_trade,
            markeredgecolor="black",
            markersize=8,
            label=_HIDDEN_TRADE_LABEL,
        )
    ]


def _draw_notice(ax: Axes, text: str, pal: Palette) -> None:
    """Write why a chart has nothing to draw in the middle of *ax*."""
    ax.text(
        0.5,
        0.5,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=14,
        color=pal.reference_line,
    )


_NOTICE_TEXT: weakref.WeakKeyDictionary[Annotation, str] = weakref.WeakKeyDictionary()
_TIGHT_RECT: weakref.WeakKeyDictionary[Figure, tuple[float, float, float, float]] = (
    weakref.WeakKeyDictionary()
)
_NOTICE_LINE = 1.6


def _set_title(ax: Axes, title: str, notice: str | None, pal: Palette) -> None:
    """Set *ax*'s title, with *notice* on its own lines beneath it.

    A payload's ``notice`` explains the chart (why it is empty, or what it
    left out). Between the title and the plot it covers no data and cannot
    run into the title, however narrow the axes.  The notice is written on
    one line here; :func:`_fit_notices` breaks it into lines no wider than
    the axes once the figure is laid out.
    """
    if not notice:
        ax.set_title(title)
        return
    size = FontProperties(size="small").get_size_in_points()
    pad = mpl.rcParams["axes.titlepad"]
    ax.set_title(title, pad=pad + _NOTICE_LINE * size)
    x, ha = {"left": (0.0, "left"), "right": (1.0, "right")}.get(
        mpl.rcParams["axes.titlelocation"], (0.5, "center")
    )
    drawn = ax.annotate(
        notice,
        xy=(x, 1.0),
        xycoords="axes fraction",
        xytext=(0, pad),
        textcoords="offset points",
        ha=ha,
        va="bottom",
        fontsize=size,
        color=pal.label,
    )
    drawn.set_in_layout(False)
    _NOTICE_TEXT[drawn] = notice


def _lay_out(fig: Figure) -> None:
    """Place the axes of *fig* so that every label is inside the figure.

    A renderer lays its figure out before the tick labels get their final
    text, and a label written in full is longer than the default one.  This
    lays the figure out again, inside the rectangle the renderer asked for.
    A figure with a layout engine of its own is left to that engine.
    """
    engine = fig.get_layout_engine()
    if engine is None or isinstance(engine, PlaceHolderLayoutEngine):
        fig.tight_layout(rect=_TIGHT_RECT.get(fig))


def _fit_notices(fig: Figure) -> bool:
    """Break each notice of *fig* into lines no wider than its axes.

    The title above a notice moves up by one line for each line of the
    notice.  Returns whether any notice now has a different number of lines,
    which changes the room the figure needs above its axes.
    """
    notices = [
        (child, ax)
        for ax in fig.axes
        for child in ax.get_children()
        if isinstance(child, Annotation) and child in _NOTICE_TEXT
    ]
    if not notices:
        return False
    if not isinstance(fig.get_layout_engine(), (type(None), PlaceHolderLayoutEngine)):
        fig.draw_without_rendering()
    renderer = cast(Any, fig)._get_renderer()
    changed = False
    for drawn, ax in notices:
        text = _NOTICE_TEXT[drawn]
        room = ax.get_window_extent(renderer).width
        drawn.set_text(text)
        width = drawn.get_window_extent(renderer).width
        per_line = len(text)
        lines = [text]
        while width > room and per_line > 20:
            per_line = min(per_line - 1, int(per_line * room / width))
            lines = textwrap.wrap(text, per_line)
            drawn.set_text("\n".join(lines))
            width = drawn.get_window_extent(renderer).width
        size = float(drawn.get_fontsize())
        pad = mpl.rcParams["axes.titlepad"]
        for loc in ("left", "center", "right"):
            if ax.get_title(loc):
                ax.set_title(
                    ax.get_title(loc),
                    loc=loc,
                    pad=pad + _NOTICE_LINE * size * len(lines),
                )
        changed = changed or len(lines) > 1
    return changed


def _draw_depth_image(ax: Axes, data: dict) -> None:
    """Draw the payload's depth ``image``, colored by volume, with its colorbar.

    The colours and the colorbar's ticks and title come from the payload's
    ``col_bias``, ``color_limits`` and ``size_label``, as on the other
    backends.  A cell with volume is solid and a cell with none is clear.
    Each cell is drawn as one flat block: smoothing would blur a book of a
    few price levels into a gradient.
    """
    raster = data["image"]
    cmap = plt.get_cmap(DEPTH_COLORMAP)
    if raster is not None:
        grid = raster["volume"]
        color_t, _, _ = biased_color_norm(
            grid, data["col_bias"], limits=data["color_limits"]
        )
        rgba = cmap(color_t)
        rgba[..., -1] = level_alpha(grid)
        step = raster["price_step"]
        bottom = raster["price0"] - step / 2
        t0, t1 = mdates.date2num([raster["t0"], raster["t1"]])
        edges = np.linspace(t0, t1, grid.shape[1] + 1)
        for first, last in columns_between_cuts(edges, _cut_nums()):
            ax.imshow(
                rgba[:, first:last],
                origin="lower",
                extent=(
                    edges[first],
                    edges[last],
                    bottom,
                    bottom + grid.shape[0] * step,
                ),
                aspect="auto",
                interpolation="nearest",
                zorder=1,
            )
        ax.set_xlim(t0, t1)
    _, tickvals, ticktext = biased_color_norm(
        np.empty(0), data["col_bias"], limits=data["color_limits"]
    )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0.0, 1.0))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_ticks(tickvals, labels=ticktext)
    cbar.ax.minorticks_off()
    cbar.set_label(data["size_label"])


@renders("depth_heatmap", L2)
@_themed
def mpl_depth_heatmap(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render the price-level depth heatmap.

    On a figure of its own the legend sits under the time axis, clear of
    the levels.  On an *ax* the caller passes, the legend stays inside the
    axes, because the space under them belongs to the caller's layout.
    """
    pal = theme.palette
    depth = data["depth"]
    spread = data["spread"]
    trades = data["trades"]
    show_mp = data["show_mp"]

    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 7))

    # The depth heatmap draws on the theme's own background with no grid: a
    # blank cell means no resting size, and a grid line across it would read
    # as a thin level. Other faces keep the theme's grid.
    ax.set_axisbelow(True)
    ax.grid(False)

    # An empty book still draws the midprice and trades; the notice under the
    # title says why there are no levels.
    if not depth.empty:
        _draw_depth_image(ax, data)

    if spread is not None:
        spread_x = mdates.date2num(spread["timestamp"])
        if show_mp and "midprice" in spread:
            ax.plot(
                spread_x,
                spread["midprice"],
                color=pal.price_line,
                linewidth=0.9,
                zorder=4,
                label="Midprice",
                drawstyle="steps-post",
            )
        else:
            if "best_ask_price" in spread:
                ax.step(
                    spread_x,
                    spread["best_ask_price"],
                    color=pal.ask,
                    linewidth=1.5,
                    where="post",
                    label="Best Ask",
                )
            if "best_bid_price" in spread:
                ax.step(
                    spread_x,
                    spread["best_bid_price"],
                    color=pal.bid,
                    linewidth=1.5,
                    where="post",
                    label="Best Bid",
                )

    if trades is not None:
        buys = trades[trades["direction"] == "buy"]
        sells = trades[trades["direction"] == "sell"]

        if not sells.empty:
            ax.scatter(
                mdates.date2num(sells["timestamp"]),
                sells["price"],
                s=36,
                facecolors="none",
                edgecolors=pal.sell,
                linewidths=1.2,
                zorder=5,
                marker="v",
                label="Sell Trades",
            )
        if not buys.empty:
            ax.scatter(
                mdates.date2num(buys["timestamp"]),
                buys["price"],
                s=36,
                facecolors="none",
                edgecolors=pal.buy,
                linewidths=1.2,
                zorder=5,
                marker="^",
                label="Buy Trades",
            )

    drew_icebergs = _draw_iceberg_overlay(
        ax, data["iceberg_chains"], data.get("iceberg_refills"), pal
    )
    hidden_trades_df = data.get("hidden_trades")
    drew_hidden = _draw_hidden_trades_overlay(ax, hidden_trades_df, pal)

    # All artists above plot date2num floats; format_time_axis keeps the
    # axis off the date units converter (see its docstring).
    format_time_axis(ax)

    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(price_label("Limit price"))
    notice = data.get("notice") or (NO_DEPTH_NOTICE if depth.empty else None)
    _set_title(ax, face_title("depth_heatmap"), notice, pal)

    y_range = data.get("y_range")
    if y_range is not None:
        ax.set_ylim(y_range)

    price_ticks = data["price_ticks"]
    if price_ticks is not None:
        ax.set_yticks(price_ticks)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if drew_icebergs:
        for h in _iceberg_legend_handles(pal):
            by_label[h.get_label()] = h
    if drew_hidden:
        for h in _hidden_trade_legend_handles(hidden_trades_df, pal):
            by_label[h.get_label()] = h
    if data["image"] is not None:
        by_label[data["blank_label"]] = Patch(
            facecolor=ax.get_facecolor(), edgecolor=pal.label, linewidth=0.8
        )
    if own_figure:
        ax.legend(
            by_label.values(),
            by_label.keys(),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=4,
            frameon=False,
            borderaxespad=0.0,
        )
        fig.tight_layout()
    else:
        ax.legend(by_label.values(), by_label.keys())
    return fig


@renders("order_activity", L2)
@_themed
def mpl_order_activity_aggregate(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render where the book changed: price-level changes counted per time and price cell."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(10, 6))
    title = face_title("order_activity", "price-level changes")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    mesh = ax.pcolormesh(
        mdates.date2num(data["time_edges"]),
        data["price_edges"],
        data["counts"],
        cmap=_SEQUENTIAL,
        norm=mcolors.LogNorm(*data["count_range"]),
    )
    mesh.set_rasterized(True)
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Changes per cell")
    format_time_axis(ax)
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(price_label())
    ax.set_yticks(data["price_ticks"])
    _set_title(ax, title, f"{data['n_changes']:,} size changes to price levels", pal)
    if own_figure:
        fig.tight_layout()
    return fig


def _mpl_book_bars(
    data: dict, ax: Axes | None, theme: PlotTheme, *, per_order: bool
) -> Figure:
    """Horizontal book ladder: price on y, size on x, bids below / asks above.

    L2 draws one bar per price level; L3 segments each level into its individual
    orders (biggest-first from the axis) with white separators, so a whale and a
    crowd of small orders that look identical on L2 read differently here.
    """
    pal = theme.palette
    check_book_payload_level(data, per_order=per_order)
    bids = data["bids"]
    asks = data["asks"]
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(11, 8))

    thickness = data["bar_thickness"] * 0.9
    for side, color, label in ((bids, pal.bid, "bid"), (asks, pal.ask, "ask")):
        if side.empty:
            continue
        ax.barh(
            side["price"],
            side["seg_hi"] - side["seg_lo"],
            left=side["seg_lo"],
            height=thickness,
            color=color,
            align="center",
            label=label,
            linewidth=0.0,
        )
        if per_order:
            ax.vlines(
                side["seg_hi"],
                side["price"] - thickness / 2,
                side["price"] + thickness / 2,
                color="white",
                linewidth=1.0,
            )

    mid = data["mid"]
    if mid is not None:
        ax.axhline(mid, color=pal.rule, linestyle="--", linewidth=1, zorder=1)

    if data["show_quantiles"]:
        for y_value in (*data["bid_quantiles"], *data["ask_quantiles"]):
            ax.axhline(
                y=y_value,
                color=pal.reference_line,
                linestyle=":",
                linewidth=0.8,
                alpha=0.5,
                zorder=1,
            )

    ax.set_title(face_title("book_snapshot", instant_text(data["timestamp"])))
    ax.set_xlabel(size_label("Size", "per order" if per_order else "total per level"))
    ax.set_ylabel(price_label())
    ax.set_xlim(left=0)
    if not (bids.empty and asks.empty):
        ax.legend(loc="best")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("book_snapshot", L2)
@_themed
def mpl_book_snapshot_aggregate(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L2 (MBP) book snapshot: aggregate size per price level."""
    return _mpl_book_bars(data, ax, theme, per_order=False)


@renders("book_snapshot", L3)
@_themed
def mpl_book_snapshot_per_order(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L3 (MBO) book snapshot: each order a stacked segment within its level."""
    return _mpl_book_bars(data, ax, theme, per_order=True)


def _mpl_depth_curve(
    data: dict, ax: Axes | None, theme: PlotTheme, *, per_order: bool
) -> Figure:
    """Cumulative-depth curve: stepped per level (L2) or per order (L3).

    The L3 face currently differs from L2 only by per-order markers; making the
    per-order resolution legible is a possible future enhancement (a density toggle).
    A side with a single level has no step to draw, so it gets a marker too.
    """
    pal = theme.palette
    check_book_payload_level(data, per_order=per_order)
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 7))
    for side, color, label in (
        (data["bid_curve"], pal.bid, "bid"),
        (data["ask_curve"], pal.ask, "ask"),
    ):
        if side.empty:
            continue
        s = side
        ax.step(
            s["price"],
            s["liquidity"],
            where="pre",
            color=color,
            linewidth=2,
            label=label,
        )
        ax.fill_between(s["price"], s["liquidity"], step="pre", color=color, alpha=0.15)
        if per_order or len(s) == 1:
            ax.scatter(s["price"], s["liquidity"], s=18, color=color, zorder=3)

    ax.set_title(face_title("depth_chart", instant_text(data["timestamp"])))
    ax.set_xlabel(price_label())
    ax.set_ylabel(size_label("Cumulative liquidity"))
    ax.legend(loc="upper center")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("depth_chart", L2)
@_themed
def mpl_depth_chart_aggregate(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L2 (MBP) depth chart: cumulative liquidity stepped per price level."""
    return _mpl_depth_curve(data, ax, theme, per_order=False)


@renders("depth_chart", L3)
@_themed
def mpl_depth_chart_per_order(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L3 (MBO) depth chart: cumulative liquidity stepped per individual order."""
    return _mpl_depth_curve(data, ax, theme, per_order=True)


@renders("cancellations", L3)
@_themed
def mpl_cancellations_per_order(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L3 (MBO) cancellations: cancelled orders per side, by age and placement.

    Each side gets its own grid of the payload's counts (small multiples,
    bid | ask), where the shade is the cancelled orders in a cell on a log
    scale.  The ticks, the cell edges and the axis titles all come from the
    payload: the age axis is a log axis, and the placement axis runs from
    behind the touch at the bottom to inside the spread at the top.  Two
    thin lines set off the row of orders placed at the touch.  In a window,
    the cursor readout names the cell under the cursor, as the hover text
    does on Plotly.
    """
    cmap = _SEQUENTIAL
    count_range = data["count_range"]
    ages, placements = data["age_cells"], data["distance_cells"]

    def cell_under(x: float, y: float) -> str:
        column = int(np.searchsorted(data["age_edges"], x, side="right")) - 1
        row = int(np.searchsorted(data["distance_edges"], y, side="right")) - 1
        if not (0 <= column < len(ages) and 0 <= row < len(placements)):
            return ""
        return f"age: {ages[column]}, placed: {placements[row]}"

    if ax is None:
        # constrained layout: tight_layout cannot place a colorbar spanning two
        # axes (it warns and mis-sizes), so let the constrained engine do it.
        fig, axes = plt.subplots(
            1, 2, figsize=(14, 6.5), sharex=True, sharey=True, layout="constrained"
        )
        panels: list[tuple[Axes, np.ndarray | None, str]] = [
            (axes[0], data["bid_counts"], "bid"),
            (axes[1], data["ask_counts"], "ask"),
        ]
    else:
        fig = ax.get_figure()
        assert isinstance(fig, Figure)
        # Composition into a caller's single ax: both sides as one density.
        panels = [(ax, data["counts"], "orders")]

    last_mesh = None
    for panel_ax, counts, label in panels:
        panel_ax.set_xscale("log")
        if counts is not None and count_range is not None:
            mesh = panel_ax.pcolormesh(
                data["age_edges"],
                data["distance_edges"],
                counts,
                cmap=cmap,
                # Log color: the densest cells hold orders of magnitude more
                # orders than the others, which a linear ramp
                # washes out entirely.
                norm=mcolors.LogNorm(*count_range),
                edgecolors="white",
                linewidths=0.2,
            )
            mesh.set_rasterized(True)
            last_mesh = mesh
            for edge in data["touch_band"]:
                panel_ax.axhline(edge, color=theme.palette.label, linewidth=0.6)
            panel_ax.set_xticks(data["age_ticks"], data["age_tick_labels"])
            panel_ax.xaxis.set_minor_locator(mticker.NullLocator())
            panel_ax.set_yticks(data["distance_ticks"], data["distance_tick_labels"])
            panel_ax.set_xlim(data["age_edges"][0], data["age_edges"][-1])
            panel_ax.set_ylim(data["distance_edges"][0], data["distance_edges"][-1])
            panel_ax.format_coord = cell_under
        panel_ax.set_title(face_title("cancellations", f"{label} orders"))
        panel_ax.set_xlabel("Age at cancel (log)")
    panels[0][0].set_ylabel(
        data.get("distance_label") or "Placed from the touch (bps, log each way)"
    )

    if last_mesh is not None:
        # One panel (the caller's ax) takes a single Axes, not a list: the
        # colorbar then shares the caller's gridspec, so the caller's
        # tight_layout can place it.  The two-panel colorbar is placed by the
        # constrained engine.
        cbar_ax = panels[0][0] if len(panels) == 1 else [p[0] for p in panels]
        cbar = fig.colorbar(last_mesh, ax=cbar_ax)
        cbar.set_label("Cancelled orders per cell")
    # Layout is managed by the constrained engine (ax is None) or the caller
    # (ax provided); tight_layout cannot handle the multi-axes colorbar.
    return fig


@renders("order_activity", L3)
@_themed
def mpl_order_activity_per_order(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L3 (MBO) order activity: each order one lifeline, coloured by outcome.

    Width encodes order size; the terminal marker (x filled, o cancelled) is
    drawn when few enough spans survive.  Dense books are degraded upstream
    (see :func:`prepare_order_activity_l3_data`) and annotated "showing n of N".
    """
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(11, 7))
    show_markers = data["show_markers"]
    drew_any = False
    for side, color, label, marker in (
        (data["filled"], pal.filled, "filled", "x"),
        (data["cancelled"], pal.cancelled, "cancelled", "o"),
        (data["resting"], pal.partial, "still resting", None),
    ):
        if side.empty:
            continue
        drew_any = True
        ax.hlines(
            side["price"],
            mdates.date2num(side["start_ts"]),
            mdates.date2num(side["end_ts"]),
            colors=color,
            linewidth=side["linewidth"].to_numpy(),
            alpha=0.6,
            label=label,
        )
        if show_markers and marker is not None:
            ends = mdates.date2num(side["end_ts"])
            if marker == "o":
                ax.scatter(
                    ends,
                    side["price"],
                    marker="o",
                    s=22,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=0.8,
                    zorder=4,
                )
            else:
                ax.scatter(
                    ends, side["price"], marker=marker, s=22, color=color, zorder=4
                )

    drew_icebergs = _draw_iceberg_overlay(
        ax, data["iceberg_chains"], data.get("iceberg_refills"), pal
    )
    hidden_trades_df = data.get("hidden_trades")
    drew_hidden = _draw_hidden_trades_overlay(ax, hidden_trades_df, pal)

    format_time_axis(ax)

    y_range = data.get("y_range")
    if y_range is not None:
        ax.set_ylim(y_range)
    price_ticks = data["price_ticks"]
    if price_ticks is not None:
        ax.set_yticks(price_ticks)

    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(price_label("Limit price"))
    ax.set_title(face_title("order_activity", "order lifecycles, place to outcome"))

    shown_of = data.get("shown_of")
    if shown_of is not None:
        ax.text(
            0.99,
            0.01,
            f"showing {shown_of[0]:,} of {shown_of[1]:,} orders",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color=pal.label,
            fontstyle="italic",
        )
    handles: list[Any] = [
        Line2D([0], [0], color=color, linewidth=2.5, label=label)
        for side, color, label in (
            (data["filled"], pal.filled, "filled"),
            (data["cancelled"], pal.cancelled, "cancelled"),
            (data["resting"], pal.partial, "still resting"),
        )
        if not side.empty
    ]
    if drew_any:
        handles.append(
            Line2D(
                [0],
                [0],
                color=pal.reference_line,
                linewidth=4,
                label="thicker line = larger order",
            )
        )
    if drew_icebergs:
        handles.extend(_iceberg_legend_handles(pal))
    if drew_hidden:
        handles.extend(_hidden_trade_legend_handles(hidden_trades_df, pal))
    if handles:
        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
        )
    if own_figure:
        fig.tight_layout()
    return fig


QUEUE_LABEL_DECADES = 0.5
"""Two count labels of one rank this many decades apart or less would overlap;
the second is written a line higher."""


@renders("queue_position", L3)
@_themed
def mpl_queue_position_per_order(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L3 (MBO) queue waits: a box of waiting times per starting rank and fate.

    The box spans the middle half of the waits, the line across it is the
    median and the whisker runs from the 10th to the 90th percentile.  The
    number above the whisker is the box's orders.  A group too small for a
    box is drawn as one dot per order.
    """
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(11, 6))
    title = face_title("queue_position", "waits at the touch, by starting rank")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    colors = {"filled": pal.filled, "cancelled": pal.cancelled}
    boxes, dots = data["boxes"], data["dots"]
    labelled: dict[float, float] = {}
    for fate, color in colors.items():
        box = boxes[boxes["fate"] == fate]
        dot = dots[dots["fate"] == fate]
        if box.empty and dot.empty:
            continue
        x = box["rank_group"].to_numpy(dtype=float) + QUEUE_WAIT_OFFSETS[fate]
        ax.vlines(x, box["p10"], box["p90"], color=color, linewidth=1)
        ax.bar(
            x,
            box["p75"] - box["p25"],
            bottom=box["p25"],
            width=QUEUE_WAIT_BOX_WIDTH,
            color=mcolors.to_rgba(color, 0.35),
            edgecolor=color,
            linewidth=1,
            label=fate if len(box) else None,
        )
        ax.hlines(
            box["median"],
            x - QUEUE_WAIT_BOX_WIDTH / 2,
            x + QUEUE_WAIT_BOX_WIDTH / 2,
            color=color,
            linewidth=2,
        )
        ranks = box["rank_group"].to_numpy(dtype=float)
        for xi, rank, top, n in zip(x, ranks, box["p90"], box["n_orders"], strict=True):
            beside = labelled.get(rank)
            close = (
                beside is not None
                and beside > 0
                and top > 0
                and abs(math.log10(top / beside)) < QUEUE_LABEL_DECADES
            )
            anchor = max(top, beside) if close and beside is not None else top
            labelled[rank] = top
            ax.annotate(
                f"{n:,}",
                (xi, anchor),
                xytext=(0, 13 if close else 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize="x-small",
                color=pal.label,
            )
        if not dot.empty:
            ax.scatter(
                dot["rank_group"].to_numpy(dtype=float) + QUEUE_WAIT_OFFSETS[fate],
                dot["wait_s"],
                s=14,
                color=color,
                alpha=0.8,
                linewidths=0,
                label=None if box.size else fate,
            )
    labels = data["rank_labels"]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_yscale("log")
    ax.set_ylim(*data["y_range"])
    ax.set_yticks(data["y_ticks"], data["y_tick_labels"])
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Rank when the order joined the touch queue (1 = front)")
    ax.set_ylabel("Wait until filled or cancelled (log)")
    _set_title(ax, title, data.get("notice"), pal)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    if own_figure:
        fig.tight_layout()
    return fig


@renders("liquidity_at_touch", L2)
@_themed
def mpl_liquidity_at_touch_aggregate(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L2 (MBP) liquidity at the touch: best bid/ask resting size over time."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(10, 6))
    ts = data["timestamp"]
    # Thin step lines, the ask above zero and the bid below it, so neither
    # series is drawn over the other.
    for sizes, sign, color, label in (
        (data["ask_vol"], 1.0, pal.ask, "Best ask size (above zero)"),
        (data["bid_vol"], -1.0, pal.bid, "Best bid size (below zero)"),
    ):
        ax.plot(
            ts,
            sign * np.asarray(sizes, dtype=float),
            color=color,
            linewidth=0.9,
            drawstyle="steps-post",
            label=label,
        )
    ax.axhline(0, color=pal.rule, linewidth=0.8)
    rug = data.get("rug")
    if rug is not None:
        # Event rug at the bottom (x = data, y = axes fraction): when the book
        # churned -- created / cancelled / filled bursts the size line hides.
        trans = ax.get_xaxis_transform()
        for cat, color, y0 in (
            ("created", pal.reference_line, 0.0),
            ("cancelled", pal.cancelled, 0.020),
            ("filled", pal.filled, 0.040),
        ):
            t = rug.get(cat)
            if t is not None and len(t):
                ax.vlines(
                    t,
                    y0,
                    y0 + 0.016,
                    transform=trans,
                    colors=color,
                    linewidth=0.5,
                    alpha=0.4,
                )
                ax.plot([], [], color=color, linewidth=1.5, label=f"{cat} (event)")

    format_time_axis(ax)
    if data.get("y_range") is not None:
        ax.set_ylim(data["y_range"])
        ax.set_yticks(data["y_ticks"], data["y_tick_text"])
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(size_label("Size at the touch", "asks above zero, bids below"))
    _set_title(ax, face_title("liquidity_at_touch"), data.get("notice"), pal)
    if len(ts) > 0:
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            fontsize="small",
        )
    ax.grid(True)
    if own_figure:
        fig.tight_layout()
    return fig


@renders("liquidity_at_touch", L3)
@_themed
def mpl_liquidity_at_touch_per_order(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L3 (MBO) queue composition at the touch: order age by rank over time.

    A ``pcolormesh`` of order age over time (x) x FIFO rank (y, 1 = front at the
    bottom); pale = recent churn, dark = sticky liquidity.
    """
    own_figure = ax is None
    opposite = data.get("opposite") if own_figure else None
    if opposite is None:
        fig, ax = _create_axes(ax, figsize=(12, 6))
        _mpl_queue_ages(fig, ax, data, time_label=True)
    else:
        asks, bids = (data, opposite) if data["side"] == "ask" else (opposite, data)
        fig, (upper, lower) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        _mpl_queue_ages(fig, upper, asks, time_label=False)
        _mpl_queue_ages(fig, lower, bids, time_label=True)
    if own_figure:
        fig.tight_layout()
    return fig


def _mpl_queue_ages(fig: Figure, ax: Axes, data: dict, *, time_label: bool) -> None:
    """Draw one side's touch queue on *ax*: order age by rank over time."""
    ages = data["ages"]
    times = data["times"]
    max_rank = data["max_rank"]
    side = data.get("side", "bid")

    if max_rank == 0 or ages.size == 0:
        ax.set_title(face_title("liquidity_at_touch", "queue composition, no data"))
        return

    xc = mdates.date2num(pd.to_datetime(times))
    if len(xc) > 1:
        mids = (xc[:-1] + xc[1:]) / 2
        xedges = np.concatenate([[2 * xc[0] - mids[0]], mids, [2 * xc[-1] - mids[-1]]])
    else:
        xedges = np.array([xc[0] - 0.5, xc[0] + 0.5])
    yedges = np.arange(0.5, max_rank + 1.5)

    top = data.get("age_top") or None
    oldest = float(np.nanmax(ages)) if np.isfinite(ages).any() else 0.0
    cut = top is not None and oldest > top
    pcm = ax.pcolormesh(
        xedges, yedges, ages, cmap=_SEQUENTIAL, shading="flat", vmin=0, vmax=top
    )
    cbar = fig.colorbar(pcm, ax=ax, extend="max" if cut else "neither")
    cbar.set_label("Order age (s)")

    format_time_axis(ax)
    if time_label:
        ax.set_xlabel(time_axis_label())
    ax.set_ylabel(f"Queue rank (1 = front, {side})")
    ax.set_title(face_title("liquidity_at_touch", f"queue composition, {side} side"))


@renders("price_view", L2)
@_themed
def mpl_price_view(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L2 price view: spread ribbon + volume-weighted microprice over time."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(11, 6))
    if len(data["timestamp"]) == 0:
        ax.set_title(face_title("price_view", "no data"))
        return fig
    x = mdates.date2num(data["timestamp"])
    bid = data["best_bid_price"]
    ask = data["best_ask_price"]

    quote: dict[str, Any] = {"where": "post", "linewidth": 0.9, "alpha": 0.9}
    ax.step(x, ask, color=pal.ask, label="best ask", **quote)
    ax.fill_between(
        x, bid, ask, step="post", color=pal.spread_fill, alpha=0.2, label="spread"
    )
    ax.step(
        x,
        data["mid"],
        where="post",
        color=pal.reference_line,
        linewidth=1.2,
        linestyle="--",
        label="mid",
    )
    ax.step(
        x,
        data["microprice"],
        where="post",
        color=pal.price_line,
        linewidth=0.8,
        label="microprice",
    )
    ax.step(x, bid, color=pal.bid, label="best bid", zorder=1.9, **quote)

    trades = data.get("trades")
    if trades is not None and not trades.empty:
        colors = {"buy": pal.buy, "sell": pal.sell}
        buys = trades[trades["direction"] == "buy"]
        sells = trades[trades["direction"] == "sell"]
        for side, rows in trade_tape_layers(buys, sells):
            ax.scatter(
                mdates.date2num(rows["timestamp"]),
                rows["price"],
                s=12,
                color=colors[side],
                alpha=0.7,
                edgecolors="none",
                zorder=4,
            )
        for side, rows in (("buy", buys), ("sell", sells)):
            if not rows.empty:
                ax.scatter([], [], s=12, color=colors[side], label=side)

    format_time_axis(ax)
    y_range = data.get("y_range")
    if y_range is not None:
        ax.set_ylim(y_range)
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(price_label())
    ax.set_title(face_title("price_view"))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    if own_figure:
        fig.tight_layout()
    return fig


@renders("spread", L2)
@_themed
def mpl_spread(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Spread through time: best ask minus best bid, with its range per window."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(11, 5))
    title = face_title("spread")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    x = mdates.date2num(data["timestamp"])
    if data["spread_min"] is not None:
        ax.fill_between(
            x,
            data["spread_min"],
            data["spread_max"],
            step="post",
            color=pal.spread_fill,
            alpha=0.35,
            linewidth=0,
            label="smallest to largest",
        )
        label = "mean, weighted by time"
    else:
        label = "spread"
    ax.step(
        x,
        data["spread"],
        where="post",
        color=pal.price_line,
        linewidth=2,
        zorder=3,
        label=label,
    )
    format_time_axis(ax)
    ax.set_ylim(data["y_range"])
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(price_label("Spread", "quote currency"))
    _set_title(ax, title, data.get("notice"), pal)
    ax.legend(loc="best")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("cost_to_trade", L2)
@_themed
def mpl_cost_to_trade(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Cost to trade: the cost of buying and of selling one size, through time."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 5))
    title = face_title("cost_to_trade")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    x = mdates.date2num(pd.DatetimeIndex(data["timestamp"]))
    size = data["size"]
    for values, color, label in (
        (data["buy_bps"], pal.buy, f"buy {format_number(size)}"),
        (data["sell_bps"], pal.sell, f"sell {format_number(size)}"),
    ):
        ax.plot(x, values, color=color, linewidth=1.2, label=label)
    ax.set_ylim(*data["y_range"])
    format_time_axis(ax)
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel("Cost (bps of the mid)")
    _set_title(ax, title, data.get("notice"), pal)
    ax.legend(loc="upper left")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("l1_ticker", None)
@_themed
def mpl_l1_ticker(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Level 1 quote: a quote card for one instant, or the prices over time.

    The payload decides which (see
    :func:`~ob_analytics.visualization._data.prepare_l1_ticker_data`): one with
    ``bid`` is a card, one with ``timestamp`` is the prices over time.
    """
    if "bid" in data:
        return _mpl_l1_card(data, ax, theme)
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(11, 5))
    if len(data["timestamp"]) == 0:
        ax.set_title(face_title("l1_ticker", "no data"))
        return fig
    x = mdates.date2num(data["timestamp"])
    last: dict[str, Any] = {"color": pal.price_line, "lw": 2.6, "alpha": 0.45}
    quote: dict[str, Any] = {"lw": 1.1, "alpha": 0.85}
    held = pd.DatetimeIndex(data["last_held_time"])
    ax.plot(
        mdates.date2num(
            (held if held.tz is None else held.tz_convert(None)).to_numpy()
        ),
        data["last_held_price"],
        solid_capstyle="butt",
        zorder=2,
        **last,
    )
    ax.step(x, data["best_ask_price"], where="post", color=pal.ask, zorder=3, **quote)
    ax.step(x, data["best_bid_price"], where="post", color=pal.bid, zorder=3, **quote)
    # Legend entries in the order the lines sit on the chart: ask on top.
    handles = [
        Line2D([], [], color=pal.ask, **quote),
        Line2D([], [], **last),
        Line2D([], [], color=pal.bid, **quote),
    ]
    labels = ["best ask", "last trade", "best bid"]
    y_range = data.get("y_range")
    if y_range is not None and y_range[0] < y_range[1]:
        ax.set_ylim(y_range)
        clipped = data["clipped"]
        for edge, marker, y in (("high", "^", 1.0), ("low", "v", 0.0)):
            marks = clipped[clipped["edge"] == edge]
            for side, color in (("ask", pal.ask), ("bid", pal.bid)):
                ax.scatter(
                    mdates.date2num(marks.loc[marks["side"] == side, "timestamp"]),
                    np.full(int((marks["side"] == side).sum()), y),
                    marker=marker,
                    s=30,
                    color=color,
                    transform=ax.get_xaxis_transform(),
                    clip_on=False,
                    zorder=4,
                )
        if len(clipped):
            handles.append(
                Line2D([], [], color=pal.label, marker="^", linestyle="none")
            )
            labels.append("quote off the axis")
    ax.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
    )
    format_time_axis(ax)
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(price_label())
    _set_title(
        ax,
        face_title("l1_ticker"),
        data.get("notice"),
        pal,
    )
    if own_figure:
        fig.tight_layout()
    return fig


def _mpl_l1_card(data: dict, ax: Axes | None, theme: PlotTheme) -> Figure:
    """The Level 1 quote card: best bid, best ask and last trade at one time."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(4.6, 2.0))
    if own_figure:
        ax.set_position((0, 0, 1, 1))  # the card is the whole figure
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0.02, 0.04),
            0.96,
            0.92,
            boxstyle="round,pad=0,rounding_size=0.04",
            transform=ax.transAxes,
            facecolor=pal.neutral,
            alpha=0.08,
            edgecolor=pal.rule,
            linewidth=1.0,
            zorder=0,
        )
    )
    for t in l1_card_texts(data):
        ax.text(
            t.x,
            t.y,
            t.text,
            transform=ax.transAxes,
            fontsize=t.size,
            fontweight="bold" if t.bold else "normal",
            color=getattr(pal, t.color),
            ha=t.align,
            va="center",
        )
    return fig


@renders("book_signals", None)
@_themed
def mpl_book_signals(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Predictive touch signals: micro-price vs mid, over an OBI panel.

    The upper panel holds the prices: the spread as a band between the best
    bid and the best ask, the mid as a dotted line and the micro-price as a
    solid line.  Its axis is the payload's ``y_axis``; a triangle at its top
    or bottom edge marks each time in ``past_axis``, where a quote lies
    outside it.

    The lower panel holds the order book imbalance (OBI) from -1 to +1 on
    the same time axis: the touch OBI as a stepped fill from zero, in the
    buy colour above zero and the sell colour below, and the OBI over
    several levels as a line.  The panel is cut from the bottom of *ax*.
    Both legends sit right of the panels, off the data.
    """
    from matplotlib.legend_handler import HandlerTuple
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 6.5))
    obi_ax = make_axes_locatable(ax).append_axes(
        "bottom", size="42%", pad=0.18, sharex=ax
    )
    x = mdates.date2num(data["timestamp"])

    # OBI panel: the touch OBI as fills from zero, the depth OBI as a line.
    strip = data["obi_strip"]
    x_strip = mdates.date2num(strip["timestamp"])
    strip_label = strip.get("label", "OBI, best quotes")
    for part, color in ((strip["above"], pal.buy), (strip["below"], pal.sell)):
        obi_ax.fill_between(
            x_strip, part, 0.0, step="post", color=color, alpha=0.3, lw=0
        )
    (depth_line,) = obi_ax.step(
        x,
        data["obi_depth"],
        where="post",
        color=pal.imbalance,
        linewidth=1.0,
        label=f"OBI, {data['levels']} levels",
    )
    obi_ax.axhline(y=0, color=pal.rule, linewidth=0.6)
    obi_ax.set_ylim(-1.05, 1.05)
    obi_ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    obi_ax.set_ylabel("OBI")

    # Price panel: the spread band under the mid and the micro-price.
    ax.fill_between(
        x,
        data["best_bid_price"],
        data["best_ask_price"],
        step="post",
        color=pal.spread_fill,
        alpha=0.20,
        label="spread (best bid to best ask)",
    )
    ax.step(
        x,
        data["mid"],
        where="post",
        color=pal.reference_line,
        linewidth=0.8,
        alpha=0.7,
        linestyle=":",
        label="mid",
    )
    ax.step(
        x,
        data["microprice"],
        where="post",
        color=pal.price_line,
        linewidth=1.4,
        label="micro-price",
    )

    y_axis = data.get("y_axis") or data.get("y_range")
    if y_axis is not None:
        ax.set_ylim(y_axis)
    past = data.get("past_axis") or {}
    marked = False
    for side, edge, marker in (("above", 1.0, "^"), ("below", 0.0, "v")):
        times = past.get(side)
        if times is None or not len(times):
            continue
        ax.plot(
            mdates.date2num(times),
            np.full(len(times), edge),
            transform=ax.get_xaxis_transform(),
            linestyle="none",
            marker=marker,
            markersize=5,
            color=pal.reference_line,
            clip_on=False,
            label=None if marked else "quote past the axis",
        )
        marked = True

    ax.tick_params(axis="x", labelbottom=False)
    format_time_axis(obi_ax)
    obi_ax.set_xlabel(time_axis_label())
    ax.set_ylabel(price_label())
    ax.set_title(face_title("book_signals"))

    outside = {
        "loc": "upper left",
        "bbox_to_anchor": (1.01, 1.0),
        "borderaxespad": 0,
        "fontsize": 9,
    }
    ax.legend(**outside)
    swatches = tuple(Patch(color=c, alpha=0.3, lw=0) for c in (pal.buy, pal.sell))
    obi_ax.legend(
        [swatches, depth_line],
        [strip_label, depth_line.get_label()],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        **outside,
    )
    if own_figure:
        fig.tight_layout()
    return fig


def _too_few(ax: Axes, title: str, text: str, pal: Palette) -> None:
    """Draw *title* and the reason a face has too little data, in place of the plot."""
    ax.set_axis_off()
    ax.set_title(title)
    _draw_notice(ax, text, pal)


@renders("trade_size", L2)
@_themed
def mpl_trade_size(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Trade-size distribution: trades per size range, buys up and sells down."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(11, 5))
    title = face_title("trade_size")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    edges = data["size_edges"]
    left, width = edges[:-1], np.diff(edges)
    ax.set_xscale("log")
    for counts, color, label in (
        (data["buy_counts"], pal.buy, "buy"),
        (-data["sell_counts"], pal.sell, "sell"),
    ):
        ax.bar(
            left,
            counts,
            width=width,
            align="edge",
            color=color,
            alpha=0.8,
            edgecolor="white",
            linewidth=0.5,
            label=label,
        )
    ax.axhline(0, color=pal.rule, linewidth=0.8)
    ax.set_xticks(data["x_ticks"], data["x_tick_labels"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_yticks(data["y_ticks"], data["y_tick_labels"])
    ax.set_xlim(data["x_range"])
    ax.set_ylim(data["y_range"])
    ax.set_xlabel(size_label("Trade size", "log scale"))
    ax.set_ylabel("Trades (buys up, sells down)")
    _set_title(ax, title, data.get("notice"), pal)
    ax.legend(loc="upper right")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("volume_profile", L2)
@_themed
def mpl_volume_profile(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Volume profile: size traded per price range, buys and sells stacked."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(9, 7))
    title = face_title("volume_profile")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    profile = data["profile"]
    for left, width, color, label in (
        (0.0, profile["buy_volume"], pal.buy, "buy"),
        (profile["buy_volume"], profile["sell_volume"], pal.sell, "sell"),
    ):
        ax.barh(
            profile["price_mid"],
            width,
            height=data["bin_height"],
            left=left,
            align="center",
            alpha=0.8,
            color=color,
            label=label,
        )
    ax.set_ylim(data["y_range"])
    ax.set_xlim(0, float(profile["volume"].max()) * 1.05)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.set_xlabel(data.get("x_label") or size_label("Volume traded"))
    ax.set_ylabel(price_label())
    ax.set_title(title)
    ax.legend(loc="upper right")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("cumulative_signed_volume", L2)
@_themed
def mpl_cumulative_signed_volume(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Cumulative signed volume: running buy volume minus sell volume."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(11, 5))
    title = face_title("cumulative_signed_volume")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    x = mdates.date2num(data["timestamp"])
    y = data["cumulative_signed_volume"]
    ax.fill_between(
        x,
        0,
        np.maximum(y, 0),
        step="post",
        color=pal.buy,
        alpha=0.25,
        linewidth=0,
        label="net buying" if np.any(np.asarray(y) > 0) else None,
    )
    ax.fill_between(
        x,
        np.minimum(y, 0),
        0,
        step="post",
        color=pal.sell,
        alpha=0.25,
        linewidth=0,
        label="net selling" if np.any(np.asarray(y) < 0) else None,
    )
    ax.step(x, y, where="post", color=pal.price_line, linewidth=1.2)
    ax.axhline(0, color=pal.rule, linewidth=0.8)
    format_time_axis(ax)
    ax.set_ylim(data["y_range"])
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(size_label("Signed volume", "buys minus sells"))
    ax.set_title(title)
    ax.legend(loc="best")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("mid_response", L2)
@_themed
def mpl_mid_response(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Mid response: the mean mid move after buys and after sells, by wait."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(11, 5))
    title = face_title("mid_response")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    x = data["x"]
    for side in data["sides"]:
        color = getattr(pal, side["side"])
        ax.fill_between(
            x, side["low"], side["high"], color=color, alpha=0.2, linewidth=0
        )
        ax.plot(
            x, side["mean"], color=color, marker="o", linewidth=1.8, label=side["label"]
        )
    ax.axhline(0, color=pal.rule, linewidth=0.8)
    ax.set_xticks(x, data["x_labels"])
    ax.set_xlim(x[0] - 0.3, x[-1] + 0.3)
    ax.set_ylim(*data["y_range"])
    ax.set_xlabel("Wait after the trade (evenly spaced, not to scale)")
    ax.set_ylabel("Mean mid move (bps)")
    _set_title(ax, title, data.get("notice"), pal)
    ax.legend(loc="best")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("event_rate", L2)
@renders("event_rate", L3)
@_themed
def mpl_event_rate(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Event rate: events per second through time, stacked by kind."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 5))
    title = face_title("event_rate")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    x = mdates.date2num(pd.DatetimeIndex(data["times"]))
    for layer in data["layers"]:
        color = getattr(pal, layer["color"])
        ax.fill_between(
            x,
            layer["bottom"],
            layer["top"],
            color=mcolors.to_rgba(color, 0.55),
            linewidth=0,
            label=layer["label"],
        )
        ax.plot(x, layer["top"], color=color, linewidth=0.8)
    ax.set_ylim(*data["y_range"])
    ax.set_xlim(x[0], x[-1])
    format_time_axis(ax)
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel("Events per second")
    _set_title(ax, title, data.get("notice"), pal)
    ax.legend(loc="upper left")
    if own_figure:
        fig.tight_layout()
    return fig


def _mpl_time_of_day_panel(
    ax: Axes, panel: dict, data: dict, pal: Palette, *, legend: bool
) -> None:
    """Draw one time-of-day measure on *ax*: the range, the middle half, the median."""
    x = panel["hours"]
    ax.fill_between(
        x,
        panel["min"],
        panel["max"],
        color=mcolors.to_rgba(pal.series, 0.15),
        linewidth=0,
        label="lowest to highest day",
    )
    ax.fill_between(
        x,
        panel["q25"],
        panel["q75"],
        color=mcolors.to_rgba(pal.series, 0.4),
        linewidth=0,
        label="middle half of the days",
    )
    ax.plot(x, panel["median"], color=pal.series, linewidth=1.6, label="median day")
    ax.set_ylabel(panel["label"])
    ax.set_xlim(*data["x_range"])
    ax.set_xticks(data["hour_ticks"], data["hour_labels"])
    if legend:
        ax.legend(loc="upper left")


@renders("time_of_day", L2)
@_themed
def mpl_time_of_day(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Time-of-day profile: one panel per measure over the hours of the day.

    Drawn into a caller's *ax*, only the first measure is drawn.
    """
    pal = theme.palette
    title = face_title("time_of_day")
    if data["too_few"]:
        fig, ax = _create_axes(ax, figsize=(12, 5))
        _too_few(ax, title, data["too_few"], pal)
        return fig
    panels = data["panels"]
    if ax is None:
        fig, axes = plt.subplots(
            len(panels),
            1,
            figsize=(12, 1.5 + 2.6 * len(panels)),
            sharex=True,
            squeeze=False,
        )
        pairs = list(zip(axes[:, 0], panels, strict=True))
    else:
        fig, ax = _create_axes(ax)
        pairs = [(ax, panels[0])]
    for i, (panel_ax, panel) in enumerate(pairs):
        _mpl_time_of_day_panel(panel_ax, panel, data, pal, legend=i == 0)
    pairs[-1][0].set_xlabel(f"Time of day ({data['tz']})")
    _set_title(pairs[0][0], title, data.get("notice"), pal)
    if ax is None:
        fig.tight_layout()
    return fig


@renders("order_lifetime", L3)
@_themed
def mpl_order_lifetime(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Order lifetime: the share of each outcome's orders per lifetime range."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 5))
    title = face_title("order_lifetime")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    edges = data["edges"]
    for share, color, label, n in (
        (data["cancelled_share"], pal.cancelled, "cancelled", data["n_cancelled"]),
        (data["filled_share"], pal.filled, "filled", data["n_filled"]),
    ):
        ax.stairs(
            share,
            edges,
            fill=True,
            color=mcolors.to_rgba(color, 0.3),
        )
        ax.stairs(
            share,
            edges,
            color=color,
            linewidth=1.5,
            label=f"{label} ({n:,} orders)",
        )
    ax.set_xscale("log")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(*data["y_range"])
    ax.set_xticks(data["x_ticks"], data["x_tick_labels"])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
    ax.set_xlabel("Lifetime, from placement to fill or cancel (log)")
    ax.set_ylabel("Share of the outcome's orders")
    _set_title(ax, title, data.get("notice"), pal)
    ax.legend(loc="upper right")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("data_quality", L2)
@renders("data_quality", L3)
@_themed
def mpl_data_quality(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Data quality: crossed book, stale orders and sequence breaks through time."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 4))
    title = face_title("data_quality")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    lanes = data["lanes"]
    for row, lane in enumerate(lanes):
        y = len(lanes) - 1 - row
        color = getattr(pal, lane["color"])
        spans = lane["spans"]
        if len(spans["start"]):
            left = mdates.date2num(spans["start"])
            right = mdates.date2num(spans["end"])
            ax.broken_barh(
                list(zip(left, right - left, strict=True)),
                (y - 0.3, 0.6),
                facecolors=mcolors.to_rgba(color, 0.7 * spans.get("strength", 1.0)),
                linewidth=0,
            )
        for mark in lane["marks"]:
            ax.scatter(
                mdates.date2num(mark["times"]),
                np.full(len(mark["times"]), y),
                marker="|",
                s=400,
                linewidths=1.5,
                color=getattr(pal, mark["color"]),
                label=mark["label"],
            )
    lo, hi = data["x_range"]
    ax.set_xlim(mdates.date2num(lo), mdates.date2num(hi))
    ax.set_ylim(-0.6, len(lanes) - 0.4)
    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels([lane["label"] for lane in reversed(lanes)])
    ax.yaxis.grid(False)
    format_time_axis(ax)
    ax.set_xlabel(time_axis_label())
    _set_title(ax, title, data.get("notice"), pal)
    if any(lane["marks"] for lane in lanes):
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    if own_figure:
        fig.tight_layout()
    return fig


@renders("order_outcome", L3)
@_themed
def mpl_order_outcome_per_order(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L3 (MBO) order outcome: the share of orders that filled, per distance bin."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 6))
    title = face_title("order_outcome", "fill rate by placement distance")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    bins = data["bins"]
    x = np.arange(len(bins))
    alpha = np.where(bins["thin"], 0.3, 0.85)
    filled = bins["filled_pct"].to_numpy()
    partial = bins["partial_pct"].to_numpy()
    for heights, bottom, color, label in (
        (filled, 0.0, pal.filled, "filled"),
        (partial, filled, pal.partial, "partial"),
    ):
        ax.bar(
            x,
            heights,
            bottom=bottom,
            width=0.8,
            color=[mcolors.to_rgba(color, a) for a in alpha],
            label=label,
        )
    top = filled + partial
    for xi, yi, n in zip(x, top, bins["n_orders"], strict=True):
        ax.annotate(
            f"{n:,}",
            (xi, yi),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize="small",
            color=pal.label,
        )
    if data.get("touch_at") is not None:
        ax.axvline(
            data["touch_at"],
            color=pal.reference_line,
            linestyle="--",
            linewidth=1,
            label="touch",
        )
    ax.set_xticks(x, bins["label"], rotation=30, ha="right")
    peak = float(top.max()) if len(top) else 0.0
    ax.set_ylim(0, peak * 1.15 if peak > 0 else 1.0)
    ax.set_xlabel(
        "Distance from the touch at placement (bps); 0 joined it, above 0 improved it"
    )
    ax.set_ylabel("Orders that traded (%)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
    _set_title(ax, title, data.get("notice"), pal)
    ax.legend(loc="upper left")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("trade_tape", L3)
@_themed
def mpl_trade_tape_per_order(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """L3 (MBO) signed-lollipop trade tape with maker resting spans.

    Same signed lollipops as the L2 tape, plus the L3 differentiator: a thin
    span from each consumed maker order's creation to its fill.  Trade prices
    are never clipped, so spike prints stay visible.  The spans are fainter
    when the tape was thinned.
    """
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 7))
    dense = data.get("dense", False)
    # Maker resting spans: faint underneath the lollipops.  Thinner/fainter when
    # dense so the span cloud reads as texture rather than a solid block.
    span_alpha = 0.12 if dense else 0.35
    span_lw = 0.5 if dense else 1.0
    for side, color in (
        (data["buys"], pal.buy),
        (data["sells"], pal.sell),
    ):
        if side.empty:
            continue
        ax.hlines(
            side["price"],
            mdates.date2num(side["created_ts"]),
            mdates.date2num(side["timestamp"]),
            colors=color,
            linewidth=span_lw,
            alpha=span_alpha,
            zorder=1,
        )

    mid = None
    mid_line = data.get("mid_line")
    if mid_line is not None and not mid_line.empty:
        (mid,) = ax.plot(
            mdates.date2num(mid_line["timestamp"]),
            mid_line["mid"].to_numpy(),
            color=pal.reference_line,
            linewidth=1.0,
            alpha=0.8,
            zorder=2,
            drawstyle="steps-post",
            label=data.get("mid_label", "mid"),
        )

    colors = {"buy": pal.buy, "sell": pal.sell}
    for side, rows in trade_tape_layers(data["lolli_buys"], data["lolli_sells"]):
        _draw_lollipops(ax, rows, colors[side], "_nolegend_", marker_alpha=0.85)

    handles: list[Any] = [
        Line2D([], [], linestyle="none", marker="o", color=colors[side], label=label)
        for side, label in (("buy", "buy (lifts ask)"), ("sell", "sell (hits bid)"))
        if not data[f"lolli_{side}s"].empty
    ]
    if mid is not None:
        handles.append(mid)
    if handles:
        handles.append(
            Line2D(
                [],
                [],
                color=pal.label,
                linewidth=span_lw,
                alpha=max(span_alpha, 0.5),
                label=MAKER_SPAN_LABEL,
            )
        )
    handles += [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=area**0.5,
            color=pal.label,
            label=label,
        )
        for label, area in data.get("size_key", [])
    ]

    format_time_axis(ax)
    y_range = data.get("y_range")
    if y_range is not None:
        ax.set_ylim(y_range)
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(price_label("Execution price"))
    ax.set_title(face_title("trade_tape", "maker order lifecycles"))
    if handles:
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=min(len(handles), 4),
            columnspacing=1.2,
            handletextpad=0.4,
        )
    if own_figure:
        fig.tight_layout()
    return fig


@renders("book_shape", L2)
@_themed
def mpl_book_shape(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Book shape: the average resting volume in each depth bin, bids left, asks right."""
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 5))
    title = face_title("book_shape")
    if data["too_few"]:
        _too_few(ax, title, data["too_few"], pal)
        return fig
    centre = data["bps"] - data["width"] / 2
    width = data["width"] * 0.85
    for sign, volume, color, label in (
        (-1, data["bid_volume"], pal.bid, "bids"),
        (1, data["ask_volume"], pal.ask, "asks"),
    ):
        ax.bar(sign * centre, volume, width=width, color=color, alpha=0.85, label=label)
    ax.axvline(0, color=pal.rule, linewidth=1)
    ax.set_xlim(*data["x_range"])
    ax.set_ylim(*data["y_range"])
    ax.set_xticks(data["x_ticks"], data["x_tick_labels"])
    ax.set_xlabel(data["x_label"])
    ax.set_ylabel(size_label("Average resting volume"))
    _set_title(ax, title, data.get("notice"), pal)
    ax.legend(loc="upper right")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("depth_bands", L2)
@_themed
def mpl_depth_bands(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Depth bands: resting size over time, stacked by distance from the best price.

    Asks stack upward from zero and bids downward, each from the best price
    outward.  The values are averages over time steps, drawn as steps.
    """
    pal = theme.palette
    asks_cumsum = data["asks_cumsum"]
    bids_cumsum_neg = data["bids_cumsum_neg"]
    colors = depth_band_colors(data["bids_cols"], data["asks_cols"], pal)
    edge: dict[str, Any] = (
        {"edgecolor": pal.rule, "linewidth": 0.3} if data["edges"] else {"linewidth": 0}
    )

    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 8))
    if asks_cumsum.empty:
        ax.set_title(face_title("depth_bands", "no data"))
        return fig

    for cols, cumsum in (
        (data["asks_cols"], asks_cumsum),
        (data["bids_cols"], bids_cumsum_neg),
    ):
        # Plot date2num floats (not the DatetimeIndex) so the axis stays off
        # matplotlib's slow date unit-converter; format_time_axis sets the ticks.
        x = mdates.date2num(cumsum.index)
        prev = np.zeros(len(cumsum))
        for band in cols:
            current = cumsum[band].to_numpy()
            ax.fill_between(
                x,
                prev,
                current,
                step="post",
                facecolor=colors[band],
                **edge,
            )
            prev = current

    if data["side_line"]:
        ax.axhline(y=0, color=pal.rule, linewidth=0.6)

    if data["y_range"] is not None:
        ax.set_ylim(data["y_range"])
        ax.set_yticks(data["y_ticks"], data["y_tick_text"])
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(size_label("Resting volume", "asks above zero, bids below"))
    format_time_axis(ax)
    _set_title(ax, face_title("depth_bands"), data.get("notice"), pal)

    # The legend lists the payload's choice of bands, not one entry per band.
    # Hue = side, luminance = distance from the best price.
    legend = ax.legend(
        handles=[
            Patch(facecolor=colors[label], label=label)
            for label, _ in data["legend_entries"]
        ],
        title=data["legend_title"],
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        ncol=1,
        borderaxespad=0.0,
    )
    legend.set_in_layout(False)
    if own_figure:
        _TIGHT_RECT[fig] = (0.0, 0.0, 0.76, 1.0)
        fig.tight_layout(rect=_TIGHT_RECT[fig])
    return fig


@renders("events_histogram", L2)
@_themed
def mpl_events_histogram(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render an events price/volume histogram.

    Each side is one outline over the payload's bins, with no fill, so where
    the bid and the ask outlines cover the same bins neither hides the other
    and no third colour appears.
    """
    pal = theme.palette
    val = data["val"]
    edges = data["edges"]

    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 7))
    if edges is None:
        ax.set_title(events_histogram_title(val, "no data"))
        return fig
    # Overlaid step outlines instead of dodged bars: dodging splits each bin
    # into side-by-side combs that misread as a finer x-resolution; layered
    # steps compare the bid and ask distributions bin-for-bin.
    for counts, color, label in (
        (data["bid_counts"], pal.bid, "bid"),
        (data["ask_counts"], pal.ask, "ask"),
    ):
        if counts is None:
            continue
        ax.stairs(counts, edges, fill=False, color=color, linewidth=1.6, label=label)
    ax.legend()
    ax.set_xlim(data["x_range"])
    ax.set_ylim(bottom=0)
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.set_title(events_histogram_title(val))
    ax.set_xlabel(events_histogram_label(val))
    ax.set_ylabel("Count")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("vpin", None)
@_themed
def mpl_vpin(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render VPIN time series."""
    pal = theme.palette
    vpin_df = data["vpin_df"]
    threshold = data["threshold"]

    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 5))
    too_few = data.get("too_few")
    if too_few:
        # Buckets of a few trades sit near 1 whatever the flow: say so, not draw.
        ax.set_axis_off()
        ax.set_title(face_title("vpin"))
        _draw_notice(ax, too_few, pal)
        return fig
    if vpin_df.empty:
        # A capture shorter than one bucket fills none; an empty datetime
        # column makes ax.bar raise, so draw the bare panel instead.
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(time_axis_label())
        ax.set_ylabel("VPIN")
        ax.set_title(face_title("vpin", "no complete buckets"))
        return fig

    ax.bar(
        vpin_df["timestamp_start"],
        vpin_df["vpin"],
        width=vpin_df["timestamp_end"] - vpin_df["timestamp_start"],
        align="edge",
        color=pal.series,
        linewidth=0,
        label="Per-bucket VPIN",
    )
    instant = vpin_df[vpin_df["timestamp_end"] == vpin_df["timestamp_start"]]
    ax.vlines(instant["timestamp_end"], 0, instant["vpin"], color=pal.series, lw=1)

    rolling = data["rolling"]
    if rolling is not None:
        ax.plot(
            rolling["timestamp"],
            rolling["vpin_avg"],
            color=pal.emphasis,
            linewidth=2,
            marker="o",
            markersize=3,
            label="VPIN (rolling avg)",
        )

    ax.axhline(
        y=threshold,
        color=pal.threshold,
        linewidth=1.5,
        linestyle="--",
        label=data["threshold_label"],
    )

    if rolling is not None:
        above = rolling["vpin_avg"] >= threshold
        ax.fill_between(
            rolling["timestamp"],
            threshold,
            rolling["vpin_avg"],
            where=above,
            color=pal.emphasis,
            alpha=0.15,
        )

    ax.set_ylim(0, 1.05)
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel("VPIN")
    ax.set_title(face_title("vpin"))
    format_time_axis(ax)
    ax.legend(loc="upper left", fontsize=9)
    if own_figure:
        fig.tight_layout()
    return fig


_HEADLINE_FIGSIZE = (7.0, 2.6)


@renders("amihud", None)
@renders("roll_spread", None)
@_themed
def mpl_window_measure(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render one value per window: the Amihud and Roll faces.

    A single window is drawn as its value, in large type, with no time axis.
    """
    pal = theme.palette
    own_figure = ax is None
    headline = data.get("headline")
    fig, ax = _create_axes(ax, figsize=_HEADLINE_FIGSIZE if headline else (12, 5))
    if headline:
        ax.set_axis_off()
        _set_title(ax, data["title"], data["notice"], pal)
        ax.text(
            0.5,
            0.55,
            headline,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=40,
            color=pal.series,
        )
        ax.text(
            0.5,
            0.12,
            data["ylabel"],
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            color=pal.reference_line,
        )
        return fig
    ax.plot(
        data["times"],
        data["values"],
        color=pal.series,
        linewidth=1.5,
        marker="o",
        markersize=4,
    )
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(data["ylabel"])
    _set_title(ax, data["title"], data["notice"], pal)
    format_time_axis(ax)
    if own_figure:
        fig.tight_layout()
    return fig


@renders("transaction_costs", None)
@_themed
def mpl_transaction_costs(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render the transaction-cost decomposition: effective, realized, impact.

    Two lines and the band between them.  The upper line is what the taker
    paid; the lower is what the liquidity provider kept; the shaded gap is
    the price impact.  Drawing the third measure as the gap rather than as a
    third line keeps it readable as a share of the whole, which is what the
    decomposition is for.
    """
    pal = theme.palette
    times = data["times"]
    effective = data["effective"]
    realized = data["realized"]
    horizon = data["horizon"]

    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 5))
    title = face_title("transaction_costs", f"realized spread at {horizon}")
    if data.get("too_few"):
        _too_few(ax, title, data["too_few"], pal)
        return fig

    ax.scatter(
        data["trade_times"],
        data["trade_effective"],
        s=6,
        color=pal.reference_line,
        alpha=0.3,
        linewidths=0,
        label="Per-trade effective spread",
        zorder=1,
    )

    ax.fill_between(
        times,
        realized,
        effective,
        color=pal.spread_fill,
        alpha=0.35,
        label="Price impact",
        zorder=2,
    )
    ax.plot(
        times,
        effective,
        color=pal.effective_spread,
        linewidth=2,
        marker="o",
        markersize=3,
        label="Effective spread",
        zorder=3,
    )
    ax.plot(
        times,
        realized,
        color=pal.realized_spread,
        linewidth=1.6,
        linestyle="--",
        marker="o",
        markersize=3,
        label="Realized spread",
        zorder=3,
    )

    ax.axhline(y=0, color=pal.rule, linewidth=0.8, alpha=0.6)
    # The prepare step framed the averaged lines, so outlying trades run off
    # the edge rather than flattening them.
    if data.get("y_range") is not None:
        ax.set_ylim(data["y_range"])
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel("Basis points")
    _set_title(ax, title, data.get("notice"), pal)
    format_time_axis(ax)
    ax.legend(loc="upper left", fontsize=9)
    if own_figure:
        fig.tight_layout()
    return fig


@renders("trade_imbalance", None)
@_themed
def mpl_trade_imbalance(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render trade imbalance bar chart."""
    pal = theme.palette
    imbalance_df = data["imbalance_df"]
    trades = data["trades"]
    too_few = data.get("too_few")
    if too_few or imbalance_df.empty:
        # An empty datetime column makes ax.bar raise: write why instead.
        fig, ax = _create_axes(ax, figsize=(12, 5))
        ax.set_axis_off()
        ax.set_title(face_title("trade_imbalance"))
        _draw_notice(ax, too_few or "No windows to draw.", pal)
        return fig
    # Bar width in matplotlib date-number units (days): 80% of the median
    # inter-bar gap. Computed here because it is backend-specific to the
    # date-number x-axis.
    median_gap = data.get("bar_gap")
    if median_gap is None and len(imbalance_df) > 1:
        median_gap = imbalance_df["timestamp"].diff().median()
    if median_gap is not None:
        bar_width = mdates.date2num(
            imbalance_df["timestamp"].iloc[0] + median_gap * 0.8
        ) - mdates.date2num(imbalance_df["timestamp"].iloc[0])
    else:
        bar_width = 0.001

    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 5))

    buying = imbalance_df["trade_imbalance"] >= 0
    for side, color, label in (
        (imbalance_df[buying], pal.buy, data["buy_label"]),
        (imbalance_df[~buying], pal.sell, data["sell_label"]),
    ):
        if side.empty:
            continue
        ax.bar(
            side["timestamp"],
            side["trade_imbalance"],
            width=bar_width,
            color=color,
            linewidth=0,
            label=label,
        )

    ax.axhline(y=0, color=pal.rule, linewidth=0.8, alpha=0.6)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel(time_axis_label())
    ax.set_ylabel("Trade imbalance")
    _set_title(ax, face_title("trade_imbalance"), data.get("notice"), pal)
    format_time_axis(ax)

    handles, labels = ax.get_legend_handles_labels()
    legend_ax = ax
    if trades is not None and "price" in trades.columns:
        ax2 = legend_ax = ax.twinx()
        (price,) = ax2.plot(
            trades["timestamp"],
            trades["price"],
            color=pal.price_line,
            linewidth=1.2,
            alpha=0.8,
            label="Price",
        )
        ax2.set_ylabel(price_label(), color=pal.price_line)
        ax2.tick_params(axis="y", labelcolor=pal.price_line)
        handles, labels = [*handles, price], [*labels, "Price"]
    legend_ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=len(handles),
        fontsize=9,
    )

    if own_figure:
        fig.tight_layout()
    return fig


@renders("trade_imbalance_by_window", None)
@_themed
def mpl_trade_imbalance_by_window(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Trade-imbalance horizon graph: several trailing windows, stacked.

    A *horizon graph* -- each window is a row that fills from its own
    baseline in the theme's buy / sell colours (net buy / net sell), with both
    fill height and colour saturation (three overlaid bands) growing with the
    size of the imbalance.  Trade imbalance is already bounded to
    ``[-1, +1]``, so every row shares one scale: short rows are jumpy (fleeting
    pressure), long rows smooth (persistent pressure), readable in a single
    compact panel.
    """
    pal = theme.palette
    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(11, 4.2))
    imbalance = data["trade_imbalance"]
    windows = data["windows"]
    title = face_title("trade_imbalance_by_window")
    if data.get("too_few") or np.isnan(imbalance).all():
        _too_few(ax, title, data.get("too_few") or "No trades to draw.", pal)
        return fig

    x = mdates.date2num(pd.to_datetime(data["times"]))
    band_h, gap = 1.0, 0.15
    for i, window in enumerate(windows):
        y0 = i * (band_h + gap)
        for b, alpha in enumerate(data["band_alphas"]):
            for bands, color in (
                (data["buy_bands"], pal.buy),
                (data["sell_bands"], pal.sell),
            ):
                height = bands[i, b] * band_h
                ax.fill_between(
                    x,
                    y0,
                    y0 + height,
                    where=height > 0,
                    color=color,
                    alpha=alpha,
                    linewidth=0,
                )
        ax.axhline(y0, color="white", linewidth=0.8)
        ax.text(
            x[0],
            y0 + band_h / 2,
            f"{window} ",
            va="center",
            ha="right",
            fontsize=9,
            color=pal.label,
        )

    ax.set_ylim(-0.2, len(windows) * (band_h + gap))
    ax.set_yticks([])
    # The bands alone cannot set the time range: a row of zeros draws none.
    # One grid step has no range of its own, so it gets a second each side.
    pad = 0.0 if x[-1] > x[0] else 1 / 86_400
    ax.set_xlim(x[0] - pad, x[-1] + pad)
    format_time_axis(ax)
    ax.set_xlabel(time_axis_label())
    _set_title(ax, title, data.get("notice"), pal)
    colors = {"buy": pal.buy, "sell": pal.sell}
    ax.legend(
        handles=[
            Patch(facecolor=colors[side], alpha=alpha, linewidth=0, label=text)
            for side, alpha, text in data["band_key"]
        ],
        title="Buys minus sells, as a share of\nthe window's volume (height and shade)",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0,
        fontsize=8,
        title_fontsize=8,
    )
    if own_figure:
        fig.tight_layout()
    return fig


@renders("kyle_lambda", None)
@_themed
def mpl_kyle_lambda(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render Kyle's Lambda regression scatter."""
    pal = theme.palette
    reg_df = data["reg_df"]

    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(8, 6))

    ax.scatter(
        reg_df["signed_volume"],
        reg_df["delta_price"],
        color=pal.series,
        alpha=0.6,
        edgecolors="white",
        linewidths=0.5,
        s=50,
        zorder=3,
    )

    fit_line = data["fit_line"]
    if fit_line is not None:
        if "y_low" in fit_line:
            ax.fill_between(
                fit_line["x"],
                fit_line["y_low"],
                fit_line["y_high"],
                color=pal.emphasis,
                alpha=0.15,
                linewidth=0,
                label=data["interval_label"],
                zorder=2,
            )
        ax.plot(
            fit_line["x"],
            fit_line["y"],
            color=pal.emphasis,
            linewidth=2,
            label=data["lambda_label"],
            zorder=4,
        )

    ax.axhline(y=0, color=pal.rule, linewidth=0.5, alpha=0.5)
    ax.axvline(x=0, color=pal.rule, linewidth=0.5, alpha=0.5)

    if data["y_range"] is not None:
        ax.set_ylim(data["y_range"])
    if data.get("x_range") is not None:
        ax.set_xlim(data["x_range"])
    ax.set_xlabel(size_label("Signed order flow", "buys minus sells"))
    ax.set_ylabel(price_label("Price change", "quote currency"))
    title = face_title("kyle_lambda")
    if data["subtitle"]:
        title += f"\n{data['subtitle']}"
    _set_title(ax, title, data.get("notice"), pal)
    if fit_line is not None:  # the fit line and its interval are the labelled artists
        ax.legend(loc="upper left", fontsize=9)
    if own_figure:
        fig.tight_layout()
    return fig


@renders("hidden_executions", L3)
@_themed
def mpl_hidden_executions(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render hidden execution volume overlaid on the trade price."""
    pal = theme.palette
    trades = data["trades"]
    hidden = data["hidden"]
    has_hidden = data["has_hidden"]

    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 6))

    if has_hidden and not hidden.empty:
        # Hue by aggressor side (bid/ask) -- size already encodes volume, so a
        # Reds-by-volume ramp double-encoded it and washed typical prints out to
        # near-white.  Fall back to a single neutral hue when no
        # direction is available.  A thin contrasting edge keeps overlapping
        # prints readable as discrete events.
        neutral = pal.neutral
        direction = data.get("direction")
        if direction is not None:
            colors = direction.map({"bid": pal.bid, "ask": pal.ask})
            colors = colors.where(colors.notna(), neutral).to_numpy()
        else:
            colors = neutral
        ax.scatter(
            mdates.date2num(hidden["timestamp"]),
            hidden["price"],
            s=data["marker_area"],
            c=colors,
            alpha=0.55,
            edgecolors="white",
            linewidths=0.4,
            zorder=2,
        )

    # Price line drawn above the markers so it stays legible against dense
    # overlapping prints.
    if not trades.empty:
        ax.step(
            mdates.date2num(trades["timestamp"]),
            trades["price"],
            where="post",
            color=pal.price_line,
            linewidth=1.0,
            alpha=0.9,
            label="Trade price",
            zorder=3,
        )

    if has_hidden and not hidden.empty:
        ax.set_title(face_title("hidden_executions"))
    else:
        ax.set_title(face_title("hidden_executions", "none to draw"))
        _draw_notice(ax, data["none_text"], pal)

    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(price_label())
    format_time_axis(ax)
    y_range = data.get("y_range")
    if y_range is not None:
        ax.set_ylim(y_range)

    handles, _labels = ax.get_legend_handles_labels()
    if has_hidden and not hidden.empty:
        if data.get("direction") is not None:
            handles += [
                Patch(facecolor=pal.bid, edgecolor="white", label="Hidden (bid)"),
                Patch(facecolor=pal.ask, edgecolor="white", label="Hidden (ask)"),
            ]
        else:
            handles.append(
                Patch(
                    facecolor=pal.neutral, edgecolor="white", label="Hidden executions"
                )
            )
    if handles:
        ax.legend(handles=handles, loc="upper left")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("trading_halts", None)
@_themed
def mpl_trading_halts(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render trade price with shaded halt periods."""
    pal = theme.palette
    trades = data["trades"]
    halt_periods = data["halt_periods"]
    has_halts = data["has_halts"]

    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 6))

    if not trades.empty:
        ax.step(
            trades["timestamp"],
            trades["price"],
            where="post",
            color=pal.series,
            linewidth=1,
            alpha=0.8,
            label="Trade price",
        )

    if has_halts and halt_periods:
        for i, (h_start, h_end) in enumerate(halt_periods):
            ax.axvspan(
                h_start,
                h_end,
                color=pal.emphasis,
                alpha=0.2,
                label="Trading halt" if i == 0 else None,
            )
        ax.set_title(face_title("trading_halts"))
    else:
        ax.set_title(face_title("trading_halts", "no halt data"))
        _draw_notice(
            ax,
            "No trading halt events\n(raw_event_type == 7)\nin this dataset",
            pal,
        )

    ax.set_xlabel(time_axis_label())
    ax.set_ylabel(price_label())
    format_time_axis(ax)
    ax.legend(loc="upper left")
    if own_figure:
        fig.tight_layout()
    return fig


@renders("bars", None)
@_themed
def mpl_bars(
    data: dict, ax: Axes | None = None, *, theme: PlotTheme = DEFAULT_THEME
) -> Figure:
    """Render bars as candlesticks over a signed-volume strip.

    Each bar is a high-low line with an open-close body, coloured by whether
    the bar closed up or down.  The strip behind them is the bar's traded
    volume, coloured by which side was the net aggressor, on a twin axis
    scaled so it occupies the lower quarter of the frame.

    Time bars are drawn on a time axis; activity bars get one slot each, with
    their closing times as tick labels (see
    :func:`~ob_analytics.visualization._data.prepare_bars_data`).
    """
    pal = theme.palette
    bars = data["bars"]
    rising = np.asarray(data["rising"])
    on_clock = data["x_axis"] == "time"

    own_figure = ax is None
    fig, ax = _create_axes(ax, figsize=(12, 6))
    if on_clock:
        x = mdates.date2num(data["x"])
        width = data["bar_width"] / pd.Timedelta(days=1)
    else:
        x = np.asarray(data["x"], dtype=float)
        width = float(data["bar_width"])

    # Volume strip first, on a twin axis, so the price candles sit above it.
    ax2 = ax.twinx()
    volume = bars["volume"].to_numpy(dtype=float)
    signed = bars["signed_volume"].to_numpy(dtype=float)
    ax2.bar(
        x,
        volume,
        width=width,
        color=[pal.buy if s >= 0 else pal.sell for s in signed],
        alpha=0.25,
        linewidth=0,
    )
    ax2.set_ylim(0, data["volume_top"])
    ax2.set_ylabel(size_label("Volume"))
    ax2.grid(False)

    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    colors = np.where(rising, pal.buy, pal.sell)
    ax.vlines(
        x,
        bars["low"].to_numpy(dtype=float),
        bars["high"].to_numpy(dtype=float),
        color=colors,
        linewidth=1.0,
    )
    open_ = bars["open"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    ax.bar(
        x,
        height=np.abs(close - open_),
        bottom=np.minimum(open_, close),
        width=width,
        color=colors,
        edgecolor=colors,
        linewidth=0.8,
    )

    ax.set_ylabel(price_label())
    if data.get("price_range") is not None:
        ax.set_ylim(data["price_range"])
    label = data.get("label", "")
    ax.set_title(face_title("bars", label))
    if on_clock:
        ax.set_xlabel(time_axis_label())
        format_time_axis(ax)
    else:
        positions, labels = data["ticks"]
        ax.set_xlabel(data["x_label"])
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        ax.set_xlim(-1, len(bars))
    ax.legend(
        handles=[
            Patch(
                facecolor=pal.buy if buy else pal.sell,
                alpha=1.0 if mark == "candle" else 0.25,
                label=text,
            )
            for mark, buy, text in BAR_LEGEND
        ],
        loc="upper left",
        fontsize=9,
        ncols=2,
    )
    if own_figure:
        fig.tight_layout()
    return fig
