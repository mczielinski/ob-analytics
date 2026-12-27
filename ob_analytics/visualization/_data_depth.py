"""Plot data for the depth faces.

The depth heatmap with its colour scale, the hidden-liquidity overlay drawn on
it, and the depth bands.
"""

from __future__ import annotations

import colorsys
import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.colors import to_rgb

from ob_analytics._utils import _UNSET
from ob_analytics.depth import (
    _mid_price,
    _readable_mid,
    _tick_bands,
    depth_bands,
    filter_depth,
    readable_quotes,
)
from ob_analytics.protocols import Level
from ob_analytics.schemas import depth_bins
from ob_analytics.visualization._data_common import (
    _SPREAD_WINDOWS,
    _clock_between,
    _duration_text,
    _plain_number,
    _span_text,
    _volume_axis,
    blank_off_axis,
    held_until,
    iceberg_chains,
    price_y_range,
    resolve_level,
    without_stub_quotes,
)
from ob_analytics.visualization._labels import (
    clock_reading,
    size_label,
    time_zone,
)
from ob_analytics.visualization._palette import (
    DEFAULT_PALETTE,
    Palette,
)
from ob_analytics.visualization._thinning import (
    SERIES_BINS,
    Thinned,
    break_at_gaps,
    join_thinned,
    thin_frame,
    thin_points,
)

REFILL_MARKER_SIZE = 5.7
"""The width of an iceberg-refill diamond, in points, when there are few."""

REFILL_MARKER_SMALL = 3.2
"""The width of a refill diamond when there are more than
:data:`REFILL_MARKERS_FEW`, so that the marks do not cover the plot under them."""

REFILL_MARKERS_FEW = 60


def refill_marker_size(count: int) -> float:
    """The width, in points, every backend draws each of *count* refill marks at."""
    return REFILL_MARKER_SIZE if count <= REFILL_MARKERS_FEW else REFILL_MARKER_SMALL


HIDDEN_TRADE_MARKER_SIZE = 7.1
"""The width of a hidden-order trade star, in points, when there are few."""

HIDDEN_TRADE_MARKER_SMALL = 3.2
"""The width of a hidden-order trade star when there are more than
:data:`REFILL_MARKERS_FEW`, so that the stars do not cover the plot under them."""


def hidden_trade_marker_size(count: int) -> float:
    """The width, in points, every backend draws each of *count* hidden-trade stars at."""
    few = count <= REFILL_MARKERS_FEW
    return HIDDEN_TRADE_MARKER_SIZE if few else HIDDEN_TRADE_MARKER_SMALL


def format_volume_tick(value: float) -> str:
    """Compact label for a depth-heatmap colorbar volume tick.

    Thousands, millions and billions take a ``k``, ``M`` or ``B`` suffix,
    so a round value stays short: ``500k``, ``2M``.  A value under one is
    written in full down to one millionth (``0.001``) and with an exponent
    below that (``1e-8``).
    """
    if not math.isfinite(value):
        return ""
    a = abs(value)
    if a == 0:
        return "0"
    for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if a >= scale:
            return f"{value / scale:.3g}{suffix}"
    if a >= 1e-6:
        return np.format_float_positional(float(f"{value:.3g}"), trim="-")
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{float(mantissa):g}e{int(exponent)}"


SCALE_LOW_QUANTILE = 0.05
SCALE_MIN_RATIO = 10.0


def _round_value(value: float, *, up: bool) -> float:
    """The nearest 1, 2 or 5 times a power of ten at or beyond *value*."""
    exponent = math.floor(math.log10(value))
    steps = (1.0, 2.0, 5.0, 10.0)
    for step in steps if up else reversed(steps):
        candidate = step * 10.0**exponent
        beyond = (
            candidate >= value * (1 - 1e-12) if up else candidate <= value * (1 + 1e-12)
        )
        if beyond:
            return float(f"{candidate:.1e}")
    return value


def color_limits(
    volume: np.ndarray | pd.Series, col_bias: float
) -> tuple[float, float] | None:
    """The volume range the depth heatmap's colours span.

    Both ends are round values: 1, 2 or 5 times a power of ten.  The top is
    the largest positive volume, rounded up.  Under a linear or power bias
    (``col_bias > 0``) the bottom is zero.  Under the log scale
    (``col_bias <= 0``) the bottom is the :data:`SCALE_LOW_QUANTILE`
    quantile of the positive volumes, rounded down, and never more than the
    top divided by :data:`SCALE_MIN_RATIO`.  So the scale always covers at
    least a factor of ten, and a book of one level whose size moves by a
    fifth does not run from the darkest colour to the brightest.

    Returns ``None`` when no volume is positive.  Every backend colours the
    heatmap between these two values.
    """
    v = np.asarray(volume, dtype=float)
    positive = v[np.isfinite(v) & (v > 0)]
    if positive.size == 0:
        return None
    top = _round_value(float(positive.max()), up=True)
    if col_bias > 0:
        return 0.0, top
    low = _round_value(float(np.quantile(positive, SCALE_LOW_QUANTILE)), up=False)
    return min(low, top / SCALE_MIN_RATIO), top


DEPTH_COLORMAP = "viridis_r"
"""The Matplotlib name of the depth heatmap's colour map, smallest size first.

The map runs from a light yellow for the smallest size to a dark purple for
the largest.  On a light background the levels with the most size are then
the ones with the most ink.
"""


def level_alpha(volume: np.ndarray, *, solid: float = 1.0) -> np.ndarray:
    """The opacity of each depth heatmap level or cell of *volume*.

    A missing volume is clear (``0``) and every other one is *solid*,
    however small it is.  So a small size takes a colour from the scale and
    only a cell with no size shows the background.  Every backend draws the
    heatmap with these values.
    """
    v = np.asarray(volume, dtype=float)
    return np.where(np.isnan(v), 0.0, solid)


def _round_ticks(vmin: float, vmax: float, position: Any, gap: float) -> list[float]:
    """Round values between two limits, at least *gap* apart on the colour bar.

    Both limits are always ticks.  Between them a power of ten is taken
    before 5 times one, and that before 2 times one; a value closer than
    *gap* to a tick already taken is left out.  *position* maps a value to
    its place on the bar, from 0 to 1.
    """
    floor = vmin if vmin > 0 else vmax * 1e-12
    exponents = range(math.floor(math.log10(floor)), math.ceil(math.log10(vmax)) + 1)
    ticks = [vmin, vmax]
    for step in (1.0, 5.0, 2.0):
        for exponent in reversed(exponents):
            value = float(f"{step * 10.0**exponent:.1e}")
            if not vmin < value < vmax:
                continue
            if all(abs(position(value) - position(t)) >= gap for t in ticks):
                ticks.append(value)
    return sorted(ticks)


def biased_color_norm(
    volume: np.ndarray,
    col_bias: float,
    n_ticks: int = 5,
    *,
    limits: tuple[float, float] | None = None,
) -> tuple[np.ndarray, list[float], list[str]]:
    """Map volumes to [0, 1] color positions under a power/log bias.

    ``col_bias <= 0`` selects the log scale, ``1.0`` is linear and
    ``0 < col_bias < 1`` is a power-law gamma that brightens low-volume
    levels.  *limits* is the ``(low, high)`` volume range of the colours,
    usually the payload's ``color_limits``; ``None`` takes
    :func:`color_limits` of *volume*.  A volume outside the limits takes the
    colour of the nearer limit.

    Returns the normalized color array plus colorbar tick positions (in
    ``[0, 1]``) and labels (in original volume units) -- empty lists when
    there are no limits.  The ticks sit on round values.  A linear scale
    has five or six, evenly spaced; the other scales have ticks at least
    ``1 / (2 * (n_ticks - 1))`` of the bar apart.  Under the log
    scale the bottom label starts with ``≤``: every smaller size has that
    colour too.
    """
    v = np.asarray(volume, dtype=float)
    if limits is None:
        limits = color_limits(v, col_bias)
    if limits is None:
        return np.zeros_like(v), [], []
    vmin, vmax = limits
    log_scale = col_bias <= 0

    if log_scale:
        lo, hi = math.log(vmin), math.log(vmax)

        def position(value: Any) -> Any:
            with np.errstate(divide="ignore", invalid="ignore"):
                return (np.log(np.clip(value, vmin, vmax)) - lo) / (hi - lo)
    else:

        def position(value: Any) -> Any:
            return ((np.clip(value, vmin, vmax) - vmin) / (vmax - vmin)) ** col_bias

    t = np.nan_to_num(position(v), nan=0.0)
    if col_bias == 1.0:
        lead = float(f"{vmax:.1e}"[0])
        count = 5 if lead == 5.0 else 4
        values = [vmin + i * (vmax - vmin) / count for i in range(count + 1)]
    else:
        values = _round_ticks(vmin, vmax, position, 1.0 / (2 * (n_ticks - 1)))
    tickvals = [float(position(value)) for value in values]
    ticktext = [format_volume_tick(value) for value in values]
    if log_scale:
        ticktext[0] = f"≤ {ticktext[0]}"
    return t, tickvals, ticktext


_LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
"""The share of red, green and blue in a colour's value in grayscale."""

_DEPTH_BAND_LUMA_AT_TOUCH = 0.285
_DEPTH_BAND_LUMA_FARTHEST = 0.915


def _hue_at_luma(colour: str, luma: float) -> tuple[float, float, float]:
    """The strongest colour with the hue of *colour* and the grayscale value *luma*.

    A gray, black or white *colour* has no hue and gives a gray.
    """
    hue, saturation, _ = colorsys.rgb_to_hsv(*to_rgb(colour))
    red, green, blue = colorsys.hsv_to_rgb(hue, 1.0 if saturation else 0.0, 1.0)
    full = sum(w * c for w, c in zip(_LUMA_WEIGHTS, (red, green, blue)))
    if luma <= full:
        shade = luma / full
        return red * shade, green * shade, blue * shade
    tint = (luma - full) / (1.0 - full)
    return (
        red + (1.0 - red) * tint,
        green + (1.0 - green) * tint,
        blue + (1.0 - blue) * tint,
    )


def _depth_band_palette(
    n: int, hue: str = DEFAULT_PALETTE.bid
) -> tuple[tuple[float, float, float, float], ...]:
    """Depth-from-touch gradient for one book side, shared by the backends.

    Distance-from-touch is ordered, so the *n* steps walk monotonically in
    luminance: index ``0`` is the near-touch band (most actionable liquidity)
    and is the *darkest*, fading outward to a pale tint at the far-depth band
    (index ``n - 1``).

    *hue* is a side colour of the theme.  Only its hue is used.  The grayscale
    value of each step is the same for every *hue*, so the two sides read the
    same in grayscale print and differ by hue alone in colour.
    """
    dark = _hue_at_luma(hue, _DEPTH_BAND_LUMA_AT_TOUCH)
    pale = _hue_at_luma(hue, _DEPTH_BAND_LUMA_FARTHEST)
    span = max(n - 1, 1)
    return tuple(
        (
            dark[0] + (pale[0] - dark[0]) * (i / span),
            dark[1] + (pale[1] - dark[1]) * (i / span),
            dark[2] + (pale[2] - dark[2]) * (i / span),
            1.0,
        )
        for i in range(n)
    )


def depth_band_colors(
    bids_cols: Sequence[str], asks_cols: Sequence[str], palette: Palette
) -> dict[str, tuple[float, float, float, float]]:
    """The colour of each depth band in *palette*'s bid and ask hues.

    *bids_cols* and *asks_cols* name each side's bands from the best price
    outward.
    """
    return {
        **dict(zip(asks_cols, _depth_band_palette(len(asks_cols), palette.ask))),
        **dict(zip(bids_cols, _depth_band_palette(len(bids_cols), palette.bid))),
    }


def depth_raster(
    depth: pd.DataFrame,
    *,
    width: int = SERIES_BINS,
    max_rows: int = 600,
    price_step: float | None = None,
) -> dict[str, Any] | None:
    """The depth heatmap as a grid of cells: price rows by time columns.

    *depth* is the ``depth`` frame of :func:`prepare_depth_heatmap_data`.
    Each price level holds its volume from one of its rows until the next
    one; a span that ends on a column edge does not reach into that
    column.  A cell holds the largest volume of any
    level in its price row while that level overlaps its time column, so
    every spike is still drawn.  A cell no level covers, or covers with no
    volume, is ``NaN``.

    There is one price row per price step, or fewer when that would make
    more than *max_rows* rows; then each row covers several steps.  The
    price step is *price_step*, or the smallest gap between two levels of
    *depth* when it is ``None``.  Pass it so that a level is one step tall
    however few levels *depth* holds: one level alone has no gap to
    measure.

    Returns ``None`` when no level has two rows.  Otherwise a dict with
    ``volume`` (the grid, ``rows`` x *width*, row 0 at the lowest price),
    ``t0`` and ``t1`` (the time span of the columns), and ``price0`` and
    ``price_step`` (the centre of row 0 and the height of a row).
    """
    if depth.empty:
        return None
    dd = depth.sort_values(["price", "timestamp"], kind="stable")
    price = dd["price"].to_numpy(dtype=float)
    t = pd.DatetimeIndex(dd["timestamp"]).asi8
    volume = dd["volume"].to_numpy(dtype=float)
    segment = price[:-1] == price[1:]
    if not segment.any():
        return None

    levels = np.unique(price)
    price0 = float(levels[0])
    price_range = float(levels[-1]) - price0
    gaps = np.diff(levels)
    step = float(gaps.min()) if gaps.size else 1.0
    if price_step is not None and price_step > 0:
        step = float(price_step)
    tick = step
    step = max(step, price_range / (max_rows - 1)) if price_range > 0 else step
    rows = round(price_range / step) + 1

    t0, t1 = int(t.min()), int(t.max())
    span = max(t1 - t0, 1)

    def column(times: np.ndarray) -> np.ndarray:
        cols = ((times - t0) / span * width).astype(np.int64)
        return np.clip(cols, 0, width - 1)

    start = column(t[:-1][segment])
    end = np.maximum(column(t[1:][segment] - 1), start)
    row = np.rint((price[:-1][segment] - price0) / step).astype(np.int64)
    vol = volume[:-1][segment]
    has_volume = ~np.isnan(vol)
    start, end, row, vol = (a[has_volume] for a in (start, end, row, vol))
    below, above = _reach_of_a_coarse_level(levels, tick)
    at = np.searchsorted(levels, price[:-1][segment][has_volume])
    low = np.rint((levels - below - price0) / step).astype(np.int64)[at]
    high = np.rint((levels + above - price0) / step).astype(np.int64)[at]
    low, high = np.minimum(low, row), np.maximum(high, row)
    tall = high - low + 1
    shift = np.arange(tall.sum()) - np.repeat(np.cumsum(tall) - tall, tall)
    row = np.clip(np.repeat(low, tall) + shift, 0, rows - 1)
    start, end, vol = (np.repeat(a, tall) for a in (start, end, vol))

    grid = np.full((rows, width), np.nan)
    if vol.size:
        lengths = end - start + 1
        cells_row = np.repeat(row, lengths)
        offsets = np.arange(lengths.sum()) - np.repeat(
            np.cumsum(lengths) - lengths, lengths
        )
        cells_col = np.repeat(start, lengths) + offsets
        flat = np.full(rows * width, -np.inf)
        np.maximum.at(flat, cells_row * width + cells_col, np.repeat(vol, lengths))
        flat[np.isneginf(flat)] = np.nan
        grid = flat.reshape(rows, width)

    return {
        "volume": grid,
        "t0": dd["timestamp"].min(),
        "t1": dd["timestamp"].max(),
        "price0": price0,
        "price_step": step,
    }


COARSE_LEVEL_MAX_STEPS = 100
"""The most price steps a level on a coarser price grid is drawn tall."""


def _reach_of_a_coarse_level(
    levels: np.ndarray, tick: float
) -> tuple[np.ndarray, np.ndarray]:
    """How far below and above its own price each level is drawn.

    Some venues quote in two price steps: Kalshi in 0.001 near 0 and 1 and
    in 0.01 between.  With rows one small step tall, the levels of the
    coarse part would be thin stripes with blank rows between them, as if
    nothing rested there.  A level is on a coarser grid when the levels next
    to it on both sides are the same number of ticks away and its price is a
    whole multiple of that distance; a level that far from such a level is
    on it too.  Such a level is drawn as tall as its own grid step, and
    never more than half the way to the next level.  Every other level is
    drawn in its own row only.

    *levels* are the price levels in rising order and *tick* the smallest
    price step.  Returns two arrays of prices, one entry per level.
    """
    count = len(levels)
    if count < 3:
        return np.zeros(count), np.zeros(count)
    units = np.rint(levels / tick).astype(np.int64)
    gap = np.maximum(np.diff(units), 1)
    grid = np.ones(count, dtype=np.int64)
    even = (gap[:-1] == gap[1:]) & (units[1:-1] % gap[:-1] == 0)
    grid[1:-1][even] = gap[:-1][even]
    wide = gap > 1
    joins_above = wide & (grid[:-1] == 1) & (grid[1:] == gap) & (units[:-1] % gap == 0)
    joins_below = wide & (grid[1:] == 1) & (grid[:-1] == gap) & (units[1:] % gap == 0)
    grid[:-1][joins_above] = gap[joins_above]
    grid[1:][joins_below] = gap[joins_below]
    grid[grid > COARSE_LEVEL_MAX_STEPS] = 1
    room_below = np.concatenate([[grid[0]], gap])
    room_above = np.concatenate([gap, [grid[-1]]])
    below = np.minimum((grid - 1) // 2, (room_below - 1) // 2)
    above = np.minimum(grid // 2, room_above // 2)
    return below * tick, above * tick


NO_DEPTH_NOTICE = "No depth data to draw."


def _price_bound(value: float) -> float | None:
    """Return *value*, or ``None`` when it is NaN.

    A bound taken from the spread or trades of an empty window is NaN, and
    filtering on NaN would drop every price level.
    """
    return None if pd.isna(value) else float(value)


def _price_range_notice(price_from: float | None, price_to: float | None) -> str:
    """Name the price range that left the depth heatmap with no level.

    Only called after the price filter emptied the frame, so at least one
    bound is set.
    """
    if price_from is not None and price_to is not None:
        return f"No price level between {price_from:.6g} and {price_to:.6g}."
    if price_from is not None:
        return f"No price level at or above {price_from:.6g}."
    return f"No price level at or below {price_to:.6g}."


def _size_label(col_bias: float) -> str:
    """The title of the depth heatmap's colour bar: what the colours measure."""
    scale = "log" if col_bias <= 0 else "linear" if col_bias == 1 else "power"
    return size_label("Resting size", f"{scale} scale")


def _blank_label(left_out: int) -> str:
    """The legend text for a blank cell of the depth heatmap.

    A blank cell has no resting size.  When *left_out* price levels that did
    not change are not drawn, their rows are blank too, and the text says so.
    """
    if left_out == 0:
        return "Blank: no size"
    levels = "1 unchanged level" if left_out == 1 else f"{left_out:,} unchanged levels"
    return f"Blank: no size, or {levels} left out"


def prepare_depth_heatmap_data(
    depth: pd.DataFrame,
    spread: pd.DataFrame | None = None,
    trades: pd.DataFrame | None = None,
    show_mp: bool = True,
    show_all_depth: bool = False,
    col_bias: float = 0.0,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
    volume_from: float | None = None,
    volume_to: float | None = None,
    price_by: float | None = None,
    iceberg_lines: pd.DataFrame | None = None,
    iceberg_refills: pd.DataFrame | None = None,
    hidden_trades: pd.DataFrame | None = None,
    *,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
    tick_size: float | None = None,
) -> dict[str, Any]:
    """Prepare data for the price-level depth heatmap.

    ``col_bias`` picks how volume maps onto the colours.  ``0`` or less
    (the default) is a log scale: sizes that differ by a factor of ten are
    the same distance apart on the colour bar, so a book whose sizes run
    from single units to thousands shows all of them.  ``1.0`` is linear
    from zero: only the largest levels are bright.  A value in ``(0, 1)``
    is the gamma of a power law (``volume ** col_bias``) between the two
    (``0.1`` matches the R package's palette bias).

    Every level with size is drawn solid in a colour of the scale, and a
    cell with no size is left blank.  The payload's ``blank_label`` is the
    legend text for a blank cell, and ``size_label`` is the title of the
    colour bar.

    A level is one price step tall.  The step is *tick_size*, or the
    smallest gap between two price levels of *depth* when it is ``None``.

    By default a price level that does not change in the window is left
    out: it would be one flat line from start to end. When no level changes
    at all, every level is kept instead, so a quiet book still draws.
    ``show_all_depth=True`` keeps every level in all cases.

    The payload's ``notice`` is ``None`` or a short sentence for the
    renderer to show on the chart: why the heatmap is empty (named by the
    first step that leaves no rows), or that no level changed.  With no
    level to draw, ``y_range`` frames the quotes and trades instead.

    ``iceberg_lines``, ``iceberg_refills`` and ``hidden_trades`` are the
    optional hidden-liquidity overlay (see :func:`prepare_hidden_liquidity_overlay`),
    already clipped to the caller's display window. ``None``
    (the default) draws the heatmap with no overlay.  The payload's
    ``iceberg_chains`` holds the lines one chain per iceberg
    (:func:`iceberg_chains`).

    ``color_limits`` is the volume range the colours span
    (:func:`color_limits`), taken from the cells of ``image``.  ``image`` is
    the levels binned into a grid of price rows by time columns, or ``None``
    when no level has two rows.  ``y_range`` takes in every price row whole,
    and the best bid and ask where they lie inside the price range.  With
    *price_by*, ``price_ticks`` are price axis ticks *price_by* apart across
    ``y_range``; otherwise it is ``None``.

    A long quote line is thinned to *time_bins* time steps by
    :func:`thin_positions`, and of the trades of one side that fall on the
    same spot of the screen the largest is kept (:func:`thin_points`).
    ``None`` keeps every row.  The payload's ``thinned`` says how many rows
    and trades were kept.

    Parameters
    ----------
    depth : pandas.DataFrame
        The depth table: ``timestamp``, ``price`` and ``volume``, one row per
        change of a price level.
    spread : pandas.DataFrame, optional
        Quotes to draw over the heatmap: ``timestamp``, ``best_bid_price`` and
        ``best_ask_price``, for example the depth summary.  ``None`` (the
        default) draws none.  A quote that cannot be read as a price, and a stub
        quote, are left out.
    trades : pandas.DataFrame, optional
        Trades to mark: ``timestamp``, ``price``, ``volume`` and ``direction``.
        ``None`` (the default) marks none.
    show_mp : bool, optional
        Add a ``midprice`` column to the quotes, for the mid line.  On by
        default; it has no effect without *spread*.
    show_all_depth : bool, optional
        Keep the price levels that do not change in the window (see above).
        Off by default.
    col_bias : float, optional
        How volume maps onto the colours (see above).  The default ``0.0`` is a
        log scale.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw.  ``None`` (the default) is the first and the last
        row of *depth*.
    price_from, price_to : float, optional
        The price range to draw.  ``None`` (the default) is 0.5% below the
        lowest best bid and 0.5% above the highest best ask of *spread* in the
        window; without *spread*, the same margins around the prices of
        *trades*; with neither, every price.
    volume_from, volume_to : float, optional
        Leave out the rows of a level whose size is below *volume_from* or
        above *volume_to*.  A row of size zero, which ends a level, is kept by
        *volume_from*.  ``None`` (the default) sets no bound.
    price_by : float, optional
        The distance between two price axis ticks.  ``None`` (the default)
        leaves the ticks to the renderer.
    iceberg_lines, iceberg_refills, hidden_trades : pandas.DataFrame, optional
        The hidden-liquidity overlay (see above).  ``None`` (the default) draws
        none.
    level : Level or str, optional
        This plot is drawn at L2 only: leave it out, or pass ``"L2"``.  ``None``
        or ``"L3"`` raises ``ConfigError``.
    time_bins : int or None, optional
        The most time steps the quote lines and the trades keep, 1000 by default.  ``None`` keeps every row.
    tick_size : float, optional
        The price step, which is how tall a level is drawn.  ``None`` (the
        default) takes the smallest gap between two price levels of *depth*.
    """
    resolve_level("depth_heatmap", level)
    depth_local = depth.copy()
    if tick_size is None and not depth_local.empty:
        gaps = np.diff(np.unique(depth_local["price"].to_numpy(dtype=float)))
        tick_size = float(gaps.min()) if gaps.size else None

    notice: str | None = NO_DEPTH_NOTICE if depth_local.empty else None
    thinned: Thinned | None = None

    if not depth_local.empty:
        if start_time is None:
            start_time = depth_local["timestamp"].iloc[0]
        if end_time is None:
            end_time = depth_local["timestamp"].iloc[-1]

    if spread is not None:
        if start_time is not None and end_time is not None:
            spread = spread[
                (spread["timestamp"] >= start_time) & (spread["timestamp"] <= end_time)
            ]
        spread = without_stub_quotes(readable_quotes(spread))
        spread = spread.sort_values("timestamp", kind="stable")
        spread = held_until(spread, end_time)
        if show_mp and {"best_bid_price", "best_ask_price"} <= set(spread.columns):
            spread = spread.assign(
                midprice=_mid_price(spread["best_bid_price"], spread["best_ask_price"])
            )
        if price_from is None:
            price_from = _price_bound(0.995 * spread["best_bid_price"].min())
        if price_to is None:
            price_to = _price_bound(1.005 * spread["best_ask_price"].max())
        spread, thinned = thin_frame(
            spread,
            "timestamp",
            ["midprice", "best_bid_price", "best_ask_price"],
            time_bins,
        )
        spread = break_at_gaps(
            spread, clock=_clock_between(start_time, end_time, depth), held=True
        )

    if trades is not None:
        if start_time is not None and end_time is not None:
            trades = trades[
                (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
            ]
        if price_from is None:
            price_from = _price_bound(0.995 * trades["price"].min())
        else:
            trades = trades[trades["price"] >= price_from]
        if price_to is None:
            price_to = _price_bound(1.005 * trades["price"].max())
        else:
            trades = trades[trades["price"] <= price_to]
        trades, trades_thinned = thin_points(
            trades,
            y="price",
            by=["direction"],
            size="volume",
            bins=time_bins,
            what="trades",
        )
        thinned = join_thinned(thinned, trades_thinned)

    if price_from is not None:
        depth_local = depth_local[depth_local["price"] >= price_from]
    if price_to is not None:
        depth_local = depth_local[depth_local["price"] <= price_to]
    if notice is None and depth_local.empty:
        notice = _price_range_notice(price_from, price_to)
    if volume_from is not None:
        depth_local = depth_local[
            (depth_local["volume"] >= volume_from) | (depth_local["volume"] == 0)
        ]
    if volume_to is not None:
        depth_local = depth_local[depth_local["volume"] <= volume_to]
    if notice is None and depth_local.empty:
        notice = "No price level in the chosen volume range."

    if depth_local.empty or start_time is None or end_time is None:
        depth_filtered = depth_local
    else:
        depth_filtered = filter_depth(
            depth_local, start_time=start_time, end_time=end_time
        )
    if notice is None and depth_filtered.empty:
        notice = "No resting orders in this time window."

    left_out = 0
    if not show_all_depth and not depth_filtered.empty:
        counts = depth_filtered.groupby("price", as_index=False)["timestamp"].agg(
            count="size",
            first_ts="min",
            last_ts="max",
        )
        unchanged = counts[
            (counts["count"] == 2)
            & (counts["first_ts"] == start_time)
            & (counts["last_ts"] == end_time)
        ]
        if len(unchanged) == len(counts):
            notice = "No price level changed in this window, so every level is drawn."
        else:
            left_out = len(unchanged)
            depth_filtered = depth_filtered[
                ~depth_filtered["price"].isin(unchanged["price"])
            ]

    depth_filtered.loc[depth_filtered["volume"] == 0, "volume"] = np.nan

    if notice is not None:
        log = logger.warning if depth_filtered.empty else logger.info
        log("Depth heatmap: {}", notice)

    image = depth_raster(depth_filtered, price_step=tick_size)
    quotes = (
        [spread[c] for c in ("best_bid_price", "best_ask_price") if c in spread]
        if spread is not None
        else []
    )
    y_range = price_y_range(depth_filtered["price"])
    if y_range is None:
        y_range = price_y_range(
            *quotes, trades["price"] if trades is not None else None
        )
    else:
        half = image["price_step"] / 2 if image is not None else 0.0
        inside = [
            q[
                (q >= (y_range[0] if price_from is None else price_from))
                & (q <= (y_range[1] if price_to is None else price_to))
            ]
            for q in quotes
        ]
        low, high = price_y_range(depth_filtered["price"], *inside) or y_range
        y_range = (low - half, high + half)

    if spread is not None:
        spread = blank_off_axis(spread, "midprice", y_range)

    limits = color_limits(
        depth_filtered["volume"] if image is None else image["volume"], col_bias
    )

    price_ticks = None
    if price_by is not None and y_range is not None:
        ymin, ymax = y_range
        price_ticks = np.arange(round(ymin), round(ymax) + price_by, price_by)

    return {
        "depth": depth_filtered,
        "spread": spread,
        "trades": trades,
        "show_mp": show_mp,
        "col_bias": col_bias,
        "color_limits": limits,
        "size_label": _size_label(col_bias),
        "blank_label": _blank_label(left_out),
        "image": image,
        "price_by": price_by,
        "price_ticks": price_ticks,
        "y_range": y_range,
        "notice": notice,
        "iceberg_lines": iceberg_lines,
        "iceberg_chains": iceberg_chains(iceberg_lines),
        "iceberg_refills": iceberg_refills,
        "hidden_trades": hidden_trades,
        "thinned": thinned,
    }


def prepare_hidden_liquidity_overlay(
    slices: pd.DataFrame,
    hidden: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
) -> dict[str, pd.DataFrame]:
    """Clip iceberg refills and hidden trades to a face's display window.

    Clips :func:`~ob_analytics.hidden_liquidity.iceberg_slices`'s rows and
    :func:`~ob_analytics.hidden_liquidity.hidden_trades`'s output to
    *start_time*/*end_time*/*price_from*/*price_to* -- the same window the
    depth heatmap and order-activity map already clip to, so a full day's
    ~900 icebergs / ~9,600 hidden trades do not flood a face meant to show a
    few minutes.

    Parameters
    ----------
    slices : pandas.DataFrame
        Output of :func:`~ob_analytics.hidden_liquidity.iceberg_slices`.
    hidden : pandas.DataFrame
        Output of :func:`~ob_analytics.hidden_liquidity.hidden_trades`.
    start_time, end_time : pandas.Timestamp, optional
        Keep only rows with a ``timestamp`` in ``[start_time, end_time]``.
        Both ends are inclusive.  ``None`` (the default) leaves that end open.
    price_from, price_to : float, optional
        Keep only rows with a ``price`` in ``[price_from, price_to]``.  Both
        ends are inclusive.  Give them in the unit of the ``price`` column of
        *slices* and *hidden*: integer ticks for a raw result, the quote
        currency for a display result.  ``None`` (the default) leaves that end
        open.

    Returns
    -------
    dict of str to pandas.DataFrame
        ``"iceberg_lines"`` -- one row per surviving slice, for icebergs with
        at least two slices left in the window (draw as a joining line).
        ``"iceberg_refills"`` -- one row per refill slice (``slice > 1``) in
        the window (draw as a marker).
        ``"hidden_trades"`` -- hidden-trade rows in the window.
    """

    def _clip(df: pd.DataFrame, price_col: str) -> pd.DataFrame:
        if start_time is not None:
            df = df[df["timestamp"] >= start_time]
        if end_time is not None:
            df = df[df["timestamp"] <= end_time]
        if price_from is not None:
            df = df[df[price_col] >= price_from]
        if price_to is not None:
            df = df[df[price_col] <= price_to]
        return df

    chain = _clip(slices, "price")
    counts = chain.groupby("iceberg")["slice"].transform("size")
    iceberg_lines = chain[counts >= 2].sort_values(["iceberg", "timestamp"])
    iceberg_refills = chain[chain["slice"] > 1]

    return {
        "iceberg_lines": iceberg_lines,
        "iceberg_refills": iceberg_refills,
        "hidden_trades": _clip(hidden, "price"),
    }


def overlay_in_window(
    overlay: Mapping[str, pd.DataFrame],
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
    time_bins: int | None = SERIES_BINS,
) -> tuple[dict[str, pd.DataFrame], Thinned | None]:
    """The hidden-liquidity overlay of a run, cut to the window one face draws.

    *overlay* is what :func:`prepare_hidden_liquidity_overlay` returns for
    the whole run.  It is cut to the times and prices the face draws, so the
    marks cover the whole time axis of the face and stop only where the face
    does.  A bound that is ``None`` is open.  An iceberg with fewer than two
    slices left in the window loses its line.

    Of the refills of one side, and of the hidden trades, that fall on the
    same spot of the screen, the largest is kept (:func:`thin_points` over
    *time_bins* time steps), so a long run does not cover the face with
    marks.  The lines are not thinned.

    Returns the overlay, with the same keys, and how the marks were thinned
    (``None`` when none was left out).  An empty *overlay* comes back empty.
    """
    if not overlay:
        return {}, None

    def clip(df: pd.DataFrame) -> pd.DataFrame:
        if start_time is not None:
            df = df[df["timestamp"] >= start_time]
        if end_time is not None:
            df = df[df["timestamp"] <= end_time]
        if price_from is not None:
            df = df[df["price"] >= price_from]
        if price_to is not None:
            df = df[df["price"] <= price_to]
        return df

    lines = clip(overlay["iceberg_lines"])
    lines = lines[lines.groupby("iceberg")["slice"].transform("size") >= 2]
    refills, refills_thinned = _largest_marks(
        clip(overlay["iceberg_refills"]), ["direction"], time_bins, "iceberg refills"
    )
    hidden, hidden_thinned = _largest_marks(
        clip(overlay["hidden_trades"]), [], time_bins, "hidden-order trades"
    )
    cut = {"iceberg_lines": lines, "iceberg_refills": refills, "hidden_trades": hidden}
    return cut, join_thinned(refills_thinned, hidden_thinned)


def _largest_marks(
    marks: pd.DataFrame, by: list[str], time_bins: int | None, what: str
) -> tuple[pd.DataFrame, Thinned | None]:
    """Of the *marks* on one spot of the screen, the one with the largest ``volume``.

    A table with no ``volume`` column comes back whole.
    """
    if "volume" not in marks.columns:
        return marks, None
    return thin_points(
        marks, y="price", by=by, size="volume", bins=time_bins, what=what
    )


DEPTH_BAND_STEPS = 600
"""The most time steps the depth bands face averages a window into."""

DEPTH_BAND_MIN_TICKS = 4
"""The fewest ticks a band of the depth bands face may be wide, when it knows the tick.

Depth bins narrower than this are added up into wider bands.  A bin holds a
whole number of ticks, so the same resting size moves between bins a tick or
two wide each time the best price moves.
"""

DEPTH_BAND_LEGEND = 5
"""The most bands of one side the depth bands face lists in its legend."""

DEPTH_BAND_EDGE_STEPS = 150
"""The most time steps at which the depth bands face draws a line between bands."""


def _depth_band_step(span: pd.Timedelta) -> pd.Timedelta:
    """The shortest round step that cuts *span* into at most :data:`DEPTH_BAND_STEPS`."""
    for step in _SPREAD_WINDOWS:
        if span <= step * DEPTH_BAND_STEPS:
            return step
    return _SPREAD_WINDOWS[-1]


def _held_average(
    times: pd.DatetimeIndex,
    values: np.ndarray,
    start: pd.Timestamp,
    end: pd.Timestamp,
    step: pd.Timedelta,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Average *values*, each held until the next of *times*, over steps of *step*.

    Row ``i`` of *values* is the state from ``times[i]`` to ``times[i + 1]``,
    and the last row holds to *end*.  A time before *start* counts as
    *start*.  Each step from *start* to *end* gets the average of the states
    it covers, weighted by how long each was held, so a step with no row
    keeps the state it began with.  Steps before the first row are left out.

    Returns the start of each step and its averages, closed by a row at *end*
    that repeats the last step, so the result draws as steps that hold their
    value to the next time.
    """
    origin = start.value
    span = end.value - origin
    knots = np.clip(times.as_unit("ns").asi8 - origin, 0, span).astype(np.float64)
    if span <= 0 or len(knots) == 0:
        return pd.DatetimeIndex([start] * min(len(knots), 1)), values[-1:]
    held = np.diff(knots, append=float(span))
    total = np.vstack(
        [np.zeros(values.shape[1]), np.cumsum(values * held[:, None], axis=0)]
    )
    knots = np.append(knots, float(span))
    if knots[-1] == knots[-2]:
        knots, total = knots[:-1], total[:-1]
    edge_ns = np.append(np.arange(0, span, step.value, dtype=np.int64), span)
    edges = edge_ns.astype(np.float64)
    at_edges = np.column_stack(
        [np.interp(edges, knots, total[:, c]) for c in range(values.shape[1])]
    )
    covered = np.diff(np.clip(edges - knots[0], 0.0, None))
    keep = covered > 0
    means = np.diff(at_edges, axis=0)[keep] / covered[keep, None]
    stamps = pd.DatetimeIndex(
        np.append(edge_ns[:-1][keep], span) + origin, tz="UTC"
    ).tz_convert(times.tz)
    return stamps, np.vstack([means, means[-1:]])


def _band_range_text(low: int, high: int) -> str:
    """The distances *low* to *high*, given in basis points: ``"0–25 bps"``, ``"5–10%"``."""
    if low % 100 == 0 and high % 100 == 0:
        return f"{low // 100}–{high // 100}%"
    return f"{low}–{high} bps"


def _tick_in_price_units(depth_summary: pd.DataFrame) -> float | None:
    """One tick in the units of *depth_summary*'s best prices, or ``None`` if unknown.

    Integer prices are ticks.  Float prices need ``tick_size`` on the frame's
    ``attrs``.
    """
    quotes = ["best_bid_price", "best_ask_price"]
    if not set(quotes) <= set(depth_summary.columns):
        return None
    if all(pd.api.types.is_integer_dtype(depth_summary[c].dtype) for c in quotes):
        return 1.0
    return depth_summary.attrs.get("tick_size") or None


def _depth_band_columns(
    window: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str], str, str]:
    """The bands the depth bands face stacks for the rows of *window*.

    Returns the volumes, one row per timestamp, the names of the bid columns
    and of the ask columns, each from the best price outward, the unit of
    distance (``"ticks"`` or ``"bps"``) and a sentence on what the bands are.
    """
    by_tick = _tick_bands(window)
    if by_tick is not None:
        count = (len(by_tick.columns) - 1) // 2
        names = {
            side: [f"best {side}"]
            + [f"{side}, {k} tick{'s' if k > 1 else ''} away" for k in range(1, count)]
            for side in ("bid", "ask")
        }
        by_tick.columns = pd.Index(["timestamp", *names["bid"], *names["ask"]])
        bins = depth_bins(window.columns, "bid")
        reach = _plain_number(bins[-1].bps / 100)
        note = (
            f"The depth bins reach {reach}% from the best price; each band is one tick."
        )
        return by_tick, names["bid"], names["ask"], "ticks", note

    bands = depth_bands(window)
    bps = [b.bps for b in depth_bins(bands.columns, "bid")]
    group = 1
    tick = _tick_in_price_units(window)
    if tick is not None:
        mid = _readable_mid(window)
        if np.isfinite(mid).any():
            ticks_per_bin = float(np.nanmedian(mid)) / tick * bps[0] / 1e4
            need = math.ceil(DEPTH_BAND_MIN_TICKS / ticks_per_bin)
            group = next(
                (g for g in range(need, len(bps)) if len(bps) % g == 0), len(bps)
            )
    edges = [0, *bps[group - 1 :: group]]
    out = {"timestamp": bands["timestamp"]}
    names = {}
    for side in ("bid", "ask"):
        columns = [b.column for b in depth_bins(bands.columns, side)]
        names[side] = [
            f"{side}, {_band_range_text(low, high)}"
            for low, high in itertools.pairwise(edges)
        ]
        for i, name in enumerate(names[side]):
            out[name] = bands[columns[i * group : (i + 1) * group]].sum(axis=1)
    note = (
        f"Each band adds up {group} depth bins, so that it is several ticks wide."
        if group > 1
        else ""
    )
    return pd.DataFrame(out), names["bid"], names["ask"], "bps", note


def _legend_picks(volumes: np.ndarray) -> list[int]:
    """Which bands of one side the legend lists: those with size, a few when many."""
    with_size = np.flatnonzero(np.nansum(volumes, axis=0) > 0)
    if len(with_size) > DEPTH_BAND_LEGEND:
        spread = np.linspace(0, len(with_size) - 1, DEPTH_BAND_LEGEND)
        with_size = with_size[np.unique(np.rint(spread).astype(int))]
    return with_size.tolist()


def prepare_depth_bands_data(
    depth_summary: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    perc_line: bool = True,
    side_line: bool = True,
    *,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare the depth bands: resting size over time, stacked by distance.

    The bands are read from the ``(bid|ask)_vol<N>bps`` columns of
    *depth_summary*, so any ``depth_bps`` / ``depth_bins`` configuration
    works.  What one band holds depends on how wide a depth bin is in ticks:

    * When every depth bin is narrower than one tick, each band is one tick:
      the best price, one tick away, two ticks away.  The depth bins hold
      exactly these volumes, in a bin that changes with the best price, so
      drawing the bins themselves would move the same resting size from band
      to band.  *depth_summary* must carry ``tick_size`` on its ``attrs``, or
      hold integer ticks, for the face to know this.
    * When a depth bin is under :data:`DEPTH_BAND_MIN_TICKS` ticks wide,
      neighbouring bins are added up until a band is at least that wide.
    * Otherwise, and when the tick is not known, each band is one depth bin.

    Each band is averaged over time steps: of the round lengths, the shortest
    that cuts the window into at most :data:`DEPTH_BAND_STEPS` steps.  The
    average weights each state of the book by how long it was held, and the
    state at *start_time* is the last row at or before it, so a window in
    which the book did not change still draws that book.  A window that
    starts after the last row has no data.  The steps are drawn as steps,
    with no line sloping between two averages.

    Each side is stacked from the best price outward, so the band nearest
    the best price sits against the zero line, in the darkest colour of its
    side's ramp (:func:`_depth_band_palette`).

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        Depth summary with ``timestamp`` and the depth bin columns.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw.  Default: the whole summary.
    perc_line : bool, optional
        Draw a thin line between bands.  The line is left out when the
        window has more than :data:`DEPTH_BAND_EDGE_STEPS` steps, where it
        would hide the bands.
    side_line : bool, optional
        Draw the zero line between the two sides.
    level : Level or str, optional
        This plot is drawn at L2 only: leave it out, or pass ``"L2"``.
        ``None`` or ``"L3"`` raises ``ConfigError``.

    Returns
    -------
    dict
        ``asks_cumsum`` / ``bids_cumsum_neg`` (the running total of each
        side's bands at each step, the bids negative, with one more row at
        the window's end that repeats the last step), ``asks_cols`` /
        ``bids_cols`` / ``all_cols`` (the band names, from the best price
        outward), ``colors_dict``, ``legend_entries`` (``(label, rgba)``
        from the farthest ask band to the farthest bid band: the bands that
        hold size, or :data:`DEPTH_BAND_LEGEND` of them a side when there
        are more; both hold the default palette's colours, and the renderers
        draw the theme's), ``legend_title``, ``unit`` (``"ticks"`` or
        ``"bps"``), ``ask_volume`` / ``bid_volume`` (the size of all of a
        side's bands together at each step, as positive numbers), ``max_ask`` /
        ``max_bid`` (the largest of each), ``y_range``, ``y_ticks`` /
        ``y_tick_text`` (the volume axis, labelled without a sign),
        ``step``, ``notice`` (the window, the step and what a band is),
        ``edges`` (whether to draw the lines between bands) and
        ``side_line``.  A window with no rows gives empty frames that keep
        the band columns; the renderers draw a "no data" figure.
    """
    resolve_level("depth_bands", level)
    if start_time is None:
        start_time = depth_summary["timestamp"].iloc[0]
    if end_time is None:
        end_time = depth_summary["timestamp"].iloc[-1]

    stamps = depth_summary["timestamp"]
    inside = (stamps >= start_time) & (stamps <= end_time)
    before = stamps < start_time
    held_open = before.any() and start_time <= stamps.max()
    opening = stamps == stamps[before].max() if held_open else False
    window = depth_summary.loc[inside | opening]
    span = end_time - start_time
    step = _depth_band_step(span)

    bands, bids_cols, asks_cols, unit, band_note = _depth_band_columns(window)
    all_cols = asks_cols + bids_cols
    index, means = _held_average(
        pd.DatetimeIndex(bands["timestamp"]),
        bands[bids_cols + asks_cols].to_numpy(dtype=np.float64),
        start_time,
        end_time,
        step,
    )
    count = len(bids_cols)
    bid_means, ask_means = means[:, :count], means[:, count:]
    asks_cumsum = pd.DataFrame(
        np.cumsum(ask_means, axis=1), index=index, columns=asks_cols
    ).rename_axis(index="timestamp")
    bids_cumsum_neg = pd.DataFrame(
        -np.cumsum(bid_means, axis=1), index=index, columns=bids_cols
    ).rename_axis(index="timestamp")

    colors_dict = depth_band_colors(bids_cols, asks_cols, DEFAULT_PALETTE)
    listed = [asks_cols[i] for i in reversed(_legend_picks(ask_means))]
    listed += [bids_cols[i] for i in _legend_picks(bid_means)]
    legend_entries = [(band, colors_dict[band]) for band in listed]

    max_ask = float(asks_cumsum.iloc[:, -1].max()) if len(index) else float("nan")
    max_bid = float(-bids_cumsum_neg.iloc[:, -1].min()) if len(index) else float("nan")
    y_range, y_ticks, y_tick_text = None, [], []
    largest = np.nanmax([max_ask, max_bid, 0.0])
    above_axis = ""
    if largest > 0:
        from ob_analytics.visualization._data_quotes import axis_top

        top_ask, ask_above = axis_top(asks_cumsum.iloc[:, -1].to_numpy())
        top_bid, bid_above = axis_top(-bids_cumsum_neg.iloc[:, -1].to_numpy())
        if ask_above or bid_above:
            steps = ask_above + bid_above
            held = "1 time step is" if steps == 1 else f"{steps:,} time steps are"
            above_axis = (
                f"The axis ends near the usual size: {held} beyond it, and the "
                f"largest total is {_plain_number(float(f'{largest:.3g}'))}."
            )
        room = 0.05 * max(top_ask, top_bid)
        y_range = (-max(top_bid, 0.0) - room, max(top_ask, 0.0) + room)
        y_ticks, y_tick_text = _volume_axis(*y_range)

    notice = ""
    if len(index):
        clock = "%H:%M:%S" if span < pd.Timedelta("1D") else "%Y-%m-%d %H:%M"
        notice = (
            f"{clock_reading(start_time, clock)} to "
            f"{clock_reading(end_time, clock)} {time_zone()} "
            f"({_span_text(span)}), averaged over steps of {_duration_text(step)}."
        )
        notice = " ".join(filter(None, [notice, band_note, above_axis]))
    legend_title = "Distance from the best price"
    tick_size = depth_summary.attrs.get("tick_size")
    if unit == "ticks" and tick_size:
        legend_title = f"{legend_title}\n(1 tick = {_plain_number(tick_size)})"

    return {
        "asks_cumsum": asks_cumsum,
        "bids_cumsum_neg": bids_cumsum_neg,
        "asks_cols": asks_cols,
        "bids_cols": bids_cols,
        "all_cols": all_cols,
        "colors_dict": colors_dict,
        "legend_entries": legend_entries,
        "legend_title": legend_title,
        "unit": unit,
        "ask_volume": asks_cumsum.iloc[:, -1].to_numpy(),
        "bid_volume": -bids_cumsum_neg.iloc[:, -1].to_numpy(),
        "max_ask": max_ask,
        "max_bid": max_bid,
        "y_range": y_range,
        "y_ticks": y_ticks,
        "y_tick_text": y_tick_text,
        "step": step,
        "notice": notice,
        "edges": perc_line and len(index) <= DEPTH_BAND_EDGE_STEPS,
        "perc_line": perc_line,
        "side_line": side_line,
    }
