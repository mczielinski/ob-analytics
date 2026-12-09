"""Backend-agnostic data preparation for visualization.

Each ``prepare_*()`` function extracts, filters, and transforms raw
DataFrames into plain dicts consumable by **any** rendering backend
(matplotlib, Plotly, Bokeh, …).  No rendering imports live here.
"""

from __future__ import annotations

import colorsys
import itertools
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.colors import to_rgb

from ob_analytics._utils import (
    _UNSET,
    epoch_ns,
    require_per_order_events,
    size_scale,
)
from ob_analytics.book import BookSnapshot
from ob_analytics.cost import transaction_costs_by_window
from ob_analytics.depth import (
    _mid_price,
    _readable_mid,
    _tick_bands,
    book_imbalance,
    depth_bands,
    filter_depth,
    imbalance_levels,
    micro_price,
    price_level_changes,
    price_level_snapshots,
    readable_quotes,
)
from ob_analytics.exceptions import ConfigError
from ob_analytics.flow_toxicity import (
    KYLE_MIN_WINDOWS,
    TRADE_IMBALANCE_WINDOWS,
    KyleLambdaResult,
    VpinResult,
    trade_imbalance_by_window,
)
from ob_analytics.protocols import Level, SequenceKind
from ob_analytics.quality import DataQualitySummary
from ob_analytics.schemas import depth_bins, validate_columns
from ob_analytics.trade_sign import mid_before, resolve_direction
from ob_analytics.visualization import _levels
from ob_analytics.visualization._labels import format_number, size_label
from ob_analytics.visualization._palette import (
    DEFAULT_PALETTE,
    Palette,
    iceberg_opacity,
)
from ob_analytics.visualization._thinning import (
    SERIES_BINS,
    Thinned,
    break_at_gaps,
    join_thinned,
    thin_frame,
    thin_payload,
    thin_points,
)


@dataclass(frozen=True)
class FocusWindow:
    """The price band that the gallery's clipped faces share.

    One clipping decision, made once per gallery build, instead of every
    face inventing its own (raw-price percentiles here, ±kσ there): faces
    that receive the same bounds stay comparable on shared axes.  ``None``
    on either side means no clipping there.  The time window is
    :func:`busiest_window`.
    """

    price_from: float | None = None
    price_to: float | None = None


def focus_window(trades: pd.DataFrame, *, k_sigma: float = 3.0) -> FocusWindow:
    """Mid-anchored :class:`FocusWindow`: trades-median ± *k_sigma*·σ.

    Trades happen at the touch, so their median anchors the window where
    the action is; the σ band keeps far-from-touch cancelled orders from
    stretching the price axis.  Degenerate tapes (empty, or zero/NaN price
    dispersion) yield an unclipped price axis.
    """
    if trades.empty:
        return FocusWindow()
    mid = float(trades["price"].median())
    std = float(trades["price"].std())
    if not math.isfinite(std) or std <= 0:
        return FocusWindow()
    return FocusWindow(max(0.0, mid - k_sigma * std), mid + k_sigma * std)


def busiest_window(
    frame: pd.DataFrame, width: str | timedelta = "10min"
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The *width*-long time window that holds the most rows of *frame*.

    Pass the trades to get the busiest stretch of trading, so a face drawn
    over a short window has something to show.  The window starts at a row's
    timestamp; of two equally busy windows, the earlier one is chosen.  A
    window that would run past the last row is moved back to end at the last
    row, which keeps every row it held, but never to start before the first
    row.

    Parameters
    ----------
    frame : pandas.DataFrame
        Any frame with a ``timestamp`` column, e.g. the trades.
    width : str or timedelta
        The length of the window, e.g. ``"10min"``.

    Returns
    -------
    tuple of pandas.Timestamp
        ``(start, end)``, with ``end - start == width``.

    Raises
    ------
    ConfigError
        If *frame* has no rows, or *width* is not positive.
    """
    span = pd.Timedelta(width)
    if span <= pd.Timedelta(0):
        raise ConfigError(f"The window width must be positive, got {width!r}.")
    ts = frame["timestamp"].dropna().sort_values().reset_index(drop=True)
    if ts.empty:
        raise ConfigError("busiest_window needs at least one timestamp.")
    counts = ts.searchsorted(ts + span, side="left") - np.arange(len(ts))
    start = ts.iloc[int(np.argmax(counts))]
    start = max(ts.iloc[0], min(start, ts.iloc[-1] - span))
    return start, start + span


def price_y_range(*series: pd.Series | None) -> tuple[float, float] | None:
    """Shared (ymin, ymax) from one or more price columns."""
    parts: list[pd.Series] = []
    for s in series:
        if s is not None and not s.empty:
            parts.append(s.dropna())
    if not parts:
        return None
    prices = pd.concat(parts)
    return float(prices.min()), float(prices.max())


def padded_range(
    span: tuple[float, float] | None, fraction: float = 0.04
) -> tuple[float, float] | None:
    """Widen *span* by *fraction* of its length on each side.

    A marker drawn at the edge of an unpadded range is cut in half; the
    padding keeps it whole.  A zero-length span is widened by 1.0 on each
    side instead.  ``None`` (nothing to frame) stays ``None``.
    """
    if span is None:
        return None
    lo, hi = span
    pad = (hi - lo) * fraction or 1.0
    return lo - pad, hi + pad


def normalized_marker_areas(
    volume: pd.Series | np.ndarray,
    *,
    lo: float = 10.0,
    hi: float = 120.0,
    ref_quantile: float = 0.95,
) -> np.ndarray:
    """Bounded, outlier-robust matplotlib scatter ``s`` values.

    Area proportional to raw volume is unbounded, and degenerate when one
    whale order is 10,000x the median.  This maps volume *linearly* into
    ``[lo, hi]`` against its *ref_quantile*: anything at or above that
    reference saturates at *hi*, and everything below scales down toward *lo*
    (volume ``0`` lands exactly on *lo*, so no point is invisible).  Suited to
    the dense L3 per-order scatters that draw one marker per order across a
    heavy-tailed volume range.
    """
    arr = np.asarray(volume, dtype=float)
    if arr.size == 0:
        return np.empty(0, dtype=float)
    ref = float(np.nanquantile(arr, ref_quantile))
    if not np.isfinite(ref) or ref <= 0:
        return np.full(arr.shape, lo, dtype=float)
    frac = np.clip(arr / ref, 0.0, 1.0)
    return lo + frac * (hi - lo)


def lollipop_marker_areas(
    volume: pd.Series | np.ndarray,
    *,
    lo: float = 14.0,
    hi: float = 90.0,
    ref_quantile: float = 0.95,
) -> np.ndarray:
    """Rank-3 (cube-root) matplotlib scatter ``s`` values for the trade tape.

    The trade tape's whole point is that one whale print should *pop* without
    drowning the small ones.  :func:`normalized_marker_areas` is linear, so a
    median print and a 10x print look nearly identical at the bottom of the
    ``[lo, hi]`` band; raw area (rank-5) goes the other way and visually
    compresses everything large.  This sits between them: the marker *diameter*
    scales as the cube root of volume (a "rank-3" encoding in the bundle's
    taxonomy), i.e. area as ``volume**(2/3)``, mapped into ``[lo, hi]`` against
    *ref_quantile* so the tail saturates rather than blowing up the axis.
    """
    arr = np.asarray(volume, dtype=float)
    if arr.size == 0:
        return np.empty(0, dtype=float)
    ref = float(np.nanquantile(arr, ref_quantile))
    if not np.isfinite(ref) or ref <= 0:
        return np.full(arr.shape, lo, dtype=float)
    frac = np.clip(np.cbrt(np.clip(arr, 0.0, None) / ref), 0.0, 1.0)
    return lo + frac * (hi - lo)


def mpl_marker_area_to_plotly_size(area: np.ndarray) -> np.ndarray:
    """Convert matplotlib scatter areas (pt²) to plotly marker diameters (px)."""
    return np.sqrt(np.maximum(area, 0.0)) * 0.8


QUEUE_WAIT_OFFSETS = {"filled": -0.2, "cancelled": 0.2}
"""Where each outcome's box sits on the queue-position face, left or right of
its rank."""

QUEUE_WAIT_BOX_WIDTH = 0.36
"""The width of one box of the queue-position face, in ranks."""

REFILL_MARKER_SIZE = 5.7
"""The width of an iceberg-refill diamond, in points, when there are few."""

REFILL_MARKER_SMALL = 3.2
"""The width of a refill diamond when there are more than
:data:`REFILL_MARKERS_FEW`, so that the marks do not cover the plot under them."""

REFILL_MARKERS_FEW = 60


def refill_marker_size(count: int) -> float:
    """The width, in points, every backend draws each of *count* refill marks at."""
    return REFILL_MARKER_SIZE if count <= REFILL_MARKERS_FEW else REFILL_MARKER_SMALL


def events_histogram_title(val: str, detail: str = "") -> str:
    """The title of the events histogram of *val*, ``"price"`` or ``"volume"``."""
    from ob_analytics.visualization._concepts import face_title

    title = face_title("events_histogram").replace("(price)", f"({val})")
    return f"{title}: {detail}" if detail else title


def events_histogram_label(val: str) -> str:
    """The x label of the events histogram of *val*; a volume names its unit."""
    return size_label("Volume") if val == "volume" else val.capitalize()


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


def _default_start_end(
    df: pd.DataFrame,
    start_time: pd.Timestamp | None,
    end_time: pd.Timestamp | None,
    col: str = "timestamp",
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Fill *None* start/end with the min/max of *col*."""
    if start_time is None:
        start_time = df[col].min()
    if end_time is None:
        end_time = df[col].max()
    return start_time, end_time  # type: ignore[return-value]


def _price_axis_breaks(
    price_min: float,
    price_max: float,
) -> tuple[float, np.ndarray]:
    """Compute tick step and break array for a price axis.

    A range that is not positive (zero, negative, or NaN from a frame with
    no rows) gives one break at *price_min*.
    """
    price_range = price_max - price_min
    if not price_range > 0:
        return 1.0, np.array([price_min])
    price_by = 10 ** round(np.log10(price_range) - 1)
    y_breaks = np.arange(
        round(price_min / price_by) * price_by,
        round(price_max / price_by) * price_by,
        step=price_by,
    )
    return price_by, y_breaks


def rounded_price_ticks(
    lo: float, hi: float, price_by: float, *, max_ticks: int = 12
) -> np.ndarray:
    """Round-number price ticks spanning ``[lo, hi]``, thinned to <= ``max_ticks``.

    The base grid steps by ``price_by``; when that would place more than
    ``max_ticks`` ticks the step is widened to the next integer multiple of
    ``price_by`` so the labels stay legible (the dense L3 Gantt and the event
    map otherwise stacked one label per level into an unreadable smear).
    """
    if price_by <= 0:
        return np.array([lo])
    start = round(lo / price_by) * price_by
    stop = round(hi / price_by) * price_by
    n_steps = max(1, round((stop - start) / price_by))
    factor = max(1, math.ceil(n_steps / max_ticks))
    return np.arange(start, stop, price_by * factor)


def histogram_edges(
    values: np.ndarray, bw: float | None, max_bins: int = 1000
) -> np.ndarray:
    """Bin edges for *values*: of width *bw*, or the Freedman-Diaconis width.

    The number of bins is capped at *max_bins*, so a heavy tail or a tiny
    *bw* cannot make millions of bins.  The last edge lies past the largest
    value, so rounding cannot leave that value out.
    """
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.array([0.0, 1.0])
    lo, hi = float(values.min()), float(values.max())
    if not hi > lo:
        return np.array([lo - 0.5, hi + 0.5])
    if bw is None or not bw > 0:
        q75, q25 = np.percentile(values, [75, 25])
        bw = 2 * (q75 - q25) * values.size ** (-1 / 3)
        sturges = (hi - lo) / (np.log2(values.size) + 1)
        bw = min(bw, sturges) if bw > 0 else sturges
    n_bins = min(max_bins, max(1, math.ceil((hi - lo) / bw)))
    if n_bins == max_bins:
        return np.linspace(lo, hi, n_bins + 1)
    start = math.floor(lo / bw) * bw
    return start + bw * np.arange(math.floor((hi - start) / bw) + 2)


def iceberg_chains(lines: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Each suspected iceberg of *lines* as one chain to draw.

    *lines* is the ``iceberg_lines`` frame of
    :func:`prepare_hidden_liquidity_overlay`.  Each chain is a dict with the
    ``timestamp`` and ``price`` of its slices, its side (``direction``,
    ``"bid"`` or ``"ask"``) and the ``opacity`` its confidence is drawn at.
    Returns an empty list when there are no lines.
    """
    if lines is None or lines.empty:
        return []
    return [
        {
            "timestamp": g["timestamp"],
            "price": g["price"],
            "direction": g["direction"].iloc[0],
            "opacity": iceberg_opacity(g["confidence"].iloc[0]),
        }
        for _, g in lines.groupby("iceberg", sort=False)
    ]


def resolve_level(concept: str, level: Level | str | None) -> Level | None:
    """Return the level a prepare function builds *concept*'s payload for.

    The rule of :func:`~ob_analytics.visualization.plot`: a *level* left out
    resolves to the only level *concept* is drawn at (``None`` for a
    level-less plot), and a *level* given must be one it is drawn at.

    Raises
    ------
    ConfigError
        If *level* was left out and *concept* is drawn at both L2 and L3, or
        *concept* is not drawn at *level*.
    """
    levels = tuple(dict.fromkeys(lvl for lvl, _ in _levels.placements(concept)))
    if not levels:
        raise ConfigError(f"No backend draws plot concept {concept!r}.")
    resolved = _levels.pick_level(concept, level, "", levels)
    if resolved not in levels:
        if levels == (None,):
            hint = "it is level-less, so leave level out"
        else:
            hint = "it is drawn at " + " and ".join(str(lvl) for lvl in levels)
        raise ConfigError(
            f"Plot concept {concept!r} has no plot at level={level!r}; {hint}."
        )
    return resolved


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


def prepare_time_series_data(
    timestamp: pd.Series,
    series: pd.Series,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    title: str = "time series",
    y_label: str = "series",
    *,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Prepare data for a generic time-series step plot.

    A long series is thinned to *time_bins* time steps by
    :func:`thin_positions`; ``None`` keeps every row.  The payload's
    ``thinned`` says how many rows were kept.
    """
    resolve_level("time_series", level)
    if len(timestamp) != len(series):
        raise ConfigError("Length of timestamp and series must be the same.")

    df = pd.DataFrame({"ts": timestamp, "val": series})
    start_time, end_time = _default_start_end(df, start_time, end_time, col="ts")
    df = df[(df["ts"] >= start_time) & (df["ts"] <= end_time)]
    df, thinned = thin_frame(df, "ts", ["val"], time_bins)
    return {"df": df, "title": title, "y_label": y_label, "thinned": thinned}


def _has_book_mid(spread: pd.DataFrame | None) -> bool:
    """Whether any quote of *spread* can be read as a mid price."""
    return (
        spread is not None
        and not spread.empty
        and bool(np.isfinite(_readable_mid(spread)).any())
    )


def _trade_tape_mid(
    trades: pd.DataFrame,
    spread: pd.DataFrame | None,
) -> pd.DataFrame:
    """The value each trade's stem starts from, one row per row of *trades*.

    With a *spread* frame (``best_bid_price`` / ``best_ask_price``) that holds
    a readable quote, this is the mid each trade arrived into
    (:func:`~ob_analytics.trade_sign.mid_before`): the last readable mid
    strictly before the trade, so a trade does not move the mid it is compared
    with.  A trade with no quote before it gets ``NaN``.  Without such a frame
    it is a rolling median of the trade prices, which is not the mid.
    """
    out = trades[["timestamp"]].copy()
    if spread is not None and _has_book_mid(spread):
        out["mid"] = mid_before(trades, spread, context="trade_tape")
        return out
    n = len(out)
    window = max(3, min(21, n // 5 or 1))
    out["mid"] = (
        trades["price"]
        .rolling(window=window, center=True, min_periods=1)
        .median()
        .to_numpy()
    )
    return out


def _book_mid_line(
    spread: pd.DataFrame,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
) -> pd.DataFrame:
    """The mid of the book from *start_time* to *end_time*, to draw as steps.

    One row where the mid changes, starting with the mid standing at
    *start_time* and ending at *end_time*.  A quote that cannot be read as a
    price (:func:`~ob_analytics.depth.readable_quotes`) is skipped, so the
    line holds the last readable mid, as the stems do.
    """
    quotes = spread.assign(mid=_readable_mid(spread))[["timestamp", "mid"]]
    quotes = quotes.dropna().sort_values("timestamp", kind="stable")
    times = quotes["timestamp"]
    line = pd.concat(
        [
            quotes[times < start_time].tail(1).assign(timestamp=start_time),
            quotes[(times >= start_time) & (times <= end_time)],
        ]
    )
    if not line.empty and line["timestamp"].iloc[-1] < end_time:
        line = pd.concat([line, line.tail(1).assign(timestamp=end_time)])
    line = line.reset_index(drop=True)
    changed = line["mid"] != line["mid"].shift()
    changed.iloc[-1:] = True
    return line[changed]


def _trade_size_key(volume: pd.Series) -> list[tuple[str, float]]:
    """Legend entries for the marker sizes of :func:`lollipop_marker_areas`.

    Up to three ``(label, marker area)`` pairs, smallest first.  The largest
    marker stands for every trade at or above the 95th percentile of *volume*.
    """
    arr = np.asarray(volume, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return []
    top = float(np.quantile(arr, 0.95))
    if not top > 0:
        return []
    step = 10.0 ** (math.floor(math.log10(top)) - 1)
    rounded = (float(f"{q:.2g}") for q in np.quantile(arr, [0.1, 0.5]))
    smaller = [value for value in rounded if 0 < value < top]
    areas = lollipop_marker_areas(np.array([*smaller, top]), ref_quantile=1.0)
    capped = bool(arr.max() > top)
    shown = math.ceil(top / step - 1e-9) * step if capped else float(f"{top:.2g}")
    key = [("size ≥ " if capped else "size ", shown, float(areas[-1]))]
    for value, area in zip(reversed(smaller), reversed(areas[:-1]), strict=True):
        if key[0][2] - area >= 8.0:
            key.insert(0, ("size ", value, float(area)))
    return [
        (prefix + f"{value:,.10f}".rstrip("0").rstrip("."), area)
        for prefix, value, area in key
    ]


def trade_tape_layers(
    buys: pd.DataFrame, sells: pd.DataFrame, batches: int = 8
) -> list[tuple[str, pd.DataFrame]]:
    """The order to draw the markers in, so that neither side covers the other.

    Each side is split into *batches* parts that run over the whole window.
    The parts are returned as ``(side, rows)`` pairs, and the side drawn first
    changes from one batch to the next.
    """
    layers: list[tuple[str, pd.DataFrame]] = []
    for batch in range(batches):
        pair = (("buy", buys), ("sell", sells))
        for side, rows in pair if batch % 2 == 0 else pair[::-1]:
            part = rows.iloc[batch::batches]
            if not part.empty:
                layers.append((side, part))
    return layers


def prepare_trade_tape_l2_data(
    trades: pd.DataFrame,
    spread: pd.DataFrame | None = None,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    *,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Prepare data for the L2 signed-lollipop trade tape.

    Each trade is one lollipop: a stem from a reference line to the execution
    price, tipped by a marker whose size encodes the trade volume on a
    rank-3 (cube-root) scale.  The price axis is padded to the *data extent*
    within the time window -- trade prices are **never** quantile-clipped, so a
    rare spike print stays fully visible.

    Pass *spread* (e.g. :func:`ob_analytics.depth.get_spread`) to draw the mid
    of the book as the line, with each stem starting at the mid the trade
    arrived into.  Without it, or when no quote of it can be read, the line is
    a rolling median of the trade prices, which is not the mid.  The payload's
    ``mid_label`` says which of the two ``mid_line`` is, and ``size_key``
    lists ``(label, marker area)`` pairs for the legend.

    A long tape is thinned to *time_bins* time steps: of the trades of one
    side that fall on the same spot of the screen, the largest is kept
    (:func:`thin_points`), and the mid line keeps its lowest and highest
    value in each step (:func:`thin_positions`).  ``None`` keeps every trade.
    The payload's ``thinned`` says how many trades were kept.
    """
    start_time, end_time = _default_start_end(trades, start_time, end_time)
    filtered = trades[
        (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
    ]
    _, y_breaks = _price_axis_breaks(
        filtered["price"].min() if not filtered.empty else 0.0,
        filtered["price"].max() if not filtered.empty else 1.0,
    )

    mid_at_trade = _trade_tape_mid(filtered, spread)
    tape = filtered[["timestamp", "price", "volume", "direction"]].copy()
    tape["mid"] = mid_at_trade["mid"].to_numpy()
    tape["marker_area"] = lollipop_marker_areas(tape["volume"])
    from_book = _has_book_mid(spread)
    if spread is not None and from_book and not filtered.empty:
        mid_line = _book_mid_line(spread, start_time, end_time)
    else:
        mid_line = mid_at_trade.sort_values("timestamp", kind="stable")
    tape, tape_thinned = thin_points(
        tape, y="price", by=["direction"], size="volume", bins=time_bins, what="trades"
    )
    mid_line, mid_thinned = thin_frame(
        mid_line, "timestamp", ["mid"], time_bins, what="reference-line points"
    )
    thinned = join_thinned(tape_thinned, mid_thinned)
    mid_line = break_at_gaps(
        mid_line,
        clock=_clock_between(start_time, end_time, filtered, spread),
        held=True,
    )

    y_range = padded_range(
        price_y_range(filtered["price"], mid_at_trade["mid"])
        if not filtered.empty
        else None
    )

    return {
        "filtered_trades": filtered,
        "y_breaks": y_breaks,
        "buys": tape[tape["direction"] == "buy"],
        "sells": tape[tape["direction"] == "sell"],
        "mid_line": mid_line,
        "mid_label": "mid" if from_book else "rolling median of trade prices",
        "size_key": _trade_size_key(filtered["volume"]),
        "y_range": y_range,
        "thinned": thinned,
    }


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
        spread = readable_quotes(spread).sort_values("timestamp", kind="stable")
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


def _clock_between(
    start_time: pd.Timestamp | None,
    end_time: pd.Timestamp | None,
    *tables: pd.DataFrame | None,
) -> pd.Series:
    """The times of *tables* from *start_time* to *end_time*, as one series.

    This is the clock a face hands to :func:`break_at_gaps` for a line that
    holds only some of the samples of its tables.  A table that is ``None``
    is left out, and a bound that is ``None`` is open.
    """
    times = [table["timestamp"] for table in tables if table is not None]
    if not times:
        return pd.Series([], dtype="datetime64[ns]")
    clock = pd.concat(times, ignore_index=True)
    if start_time is not None:
        clock = clock[clock >= start_time]
    if end_time is not None:
        clock = clock[clock <= end_time]
    return clock


ACTIVITY_TIME_BINS = 240
"""The time columns the L2 order-activity grid is cut into."""

ACTIVITY_PRICE_BINS = 80
"""The price rows the L2 order-activity grid is cut into."""


def prepare_order_activity_l2_data(
    depth: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
    volume_from: float | None = None,
    volume_to: float | None = None,
    *,
    time_bins: int = ACTIVITY_TIME_BINS,
    price_bins: int = ACTIVITY_PRICE_BINS,
) -> dict[str, Any]:
    """Prepare a map of where the book changed: changes counted per time and price cell.

    The changes come from the depth table (:func:`price_level_changes`), so
    the map needs no per-order events: each is size added to or removed
    from one price level.  A removal can be a cancel or a fill.

    A busy book makes tens of thousands of changes, far more than dots a
    reader can tell apart, so the face counts them instead: the window is
    cut into *time_bins* columns and the price range into *price_bins* rows,
    and each cell counts the changes in it.  The price range runs from
    *price_from* to *price_to*, by default the 1st to the 99th percentile of
    the changed prices.  Changes outside the price range, or whose size is
    outside *volume_from* to *volume_to*, are left out.

    The payload holds ``time_edges`` and ``price_edges`` (the cell edges, one
    more than the cells), ``counts`` (one row per price row and one column
    per time column, ``NaN`` where a cell holds no change), ``count_range``
    (the smallest and largest count, the range the colours span),
    ``n_changes`` (the changes counted) and ``price_ticks`` (the price axis
    ticks, :func:`rounded_price_ticks`).  When no change is left to count,
    ``too_few`` says so, the grid fields are ``None``, and the face draws
    that message in place of the map.
    """
    events = price_level_changes(depth)
    start_time, end_time = _default_start_end(events, start_time, end_time)
    events = events[
        (events["timestamp"] >= start_time) & (events["timestamp"] <= end_time)
    ]
    if volume_from is not None:
        events = events[events["volume"] >= volume_from]
    if volume_to is not None:
        events = events[events["volume"] <= volume_to]
    prices = events["price"]
    p_lo = float(prices.quantile(0.01)) if price_from is None else float(price_from)
    p_hi = float(prices.quantile(0.99)) if price_to is None else float(price_to)
    events = events[(prices >= p_lo) & (prices <= p_hi)]

    payload: dict[str, Any] = {
        "time_edges": None,
        "price_edges": None,
        "counts": None,
        "count_range": None,
        "n_changes": len(events),
        "price_ticks": None,
        "too_few": "",
    }
    if events.empty:
        payload["too_few"] = (
            "No changes to draw.\nNo price level changed size in this window."
        )
        return payload

    t = pd.DatetimeIndex(events["timestamp"]).as_unit("ns").asi8.astype(np.float64)
    t0 = float(pd.Timestamp(start_time).as_unit("ns").value)
    t1 = float(pd.Timestamp(end_time).as_unit("ns").value)
    if not t1 > t0:
        t0, t1 = t0 - 5e8, t1 + 5e8
    if not p_hi > p_lo:
        p_lo, p_hi = p_lo - 0.5, p_hi + 0.5
    time_edges = np.linspace(t0, t1, time_bins + 1)
    price_edges = np.linspace(p_lo, p_hi, price_bins + 1)
    counts, _, _ = np.histogram2d(
        events["price"].to_numpy(dtype=np.float64),
        t,
        bins=[price_edges, time_edges],
    )
    price_by, _ = _price_axis_breaks(p_lo, p_hi)
    payload.update(
        time_edges=pd.to_datetime(time_edges.astype(np.int64), utc=True)
        .floor("us")
        .tz_convert(pd.DatetimeIndex(events["timestamp"]).tz),
        price_edges=price_edges,
        counts=np.where(counts == 0, np.nan, counts),
        count_range=(1.0, max(float(counts.max()), 1.0)),
        price_ticks=rounded_price_ticks(p_lo, p_hi, price_by),
    )
    return payload


def _lifecycles_of(
    events: pd.DataFrame, lifecycles: pd.DataFrame | None
) -> pd.DataFrame:
    """*lifecycles* when the caller has them, else ``order_lifecycles(events)``."""
    from ob_analytics.book import order_lifecycles

    return lifecycles if lifecycles is not None else order_lifecycles(events)


def prepare_order_activity_l3_data(
    events: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
    marker_threshold: int = 300,
    iceberg_lines: pd.DataFrame | None = None,
    iceberg_refills: pd.DataFrame | None = None,
    hidden_trades: pd.DataFrame | None = None,
    *,
    time_bins: int | None = SERIES_BINS,
    lifecycles: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Per-order lifecycle Gantt: each order one span place -> outcome, by fate.

    The L3 (MBO) counterpart to the ``order_activity`` event map.  Where the L2
    map scatters *decoupled* created/deleted events, this links each order's
    events by ``id`` into a single horizontal span -- from creation to removal --
    placed at the order's price and split by terminal **outcome**:

    - **filled** (``filled``/``partial``): the order executed; the span ends at
      the fill-exhaustion time.
    - **cancelled**: placed and pulled without executing; ends at the delete.
    - **resting**: still on the book at window end; the span extends to
      *end_time* to show it had not yet terminated.

    The price axis is clipped to the 1st--99th percentile (like the event map)
    unless *price_from* / *price_to* are given.  Line **width encodes size** and
    the terminal **marker** (x filled, o cancelled) is drawn only when few
    enough spans survive (``marker_threshold``).

    A dense book (LOBSTER emits 10^4--10^5 lifelines) is thinned to
    *time_bins* time steps (:func:`thin_points`): of the spans of one fate
    that start, end and sit on the same spots of the screen, the one with
    the largest size is kept.  ``None`` keeps every span.  The payload's
    ``thinned`` says how many spans were kept, and ``shown_of`` holds the
    same two counts for the renderer's annotation.

    Spans come from :func:`~ob_analytics.book.order_lifecycles`, so an
    order ends when it is deleted **or fully executed** (LOBSTER fills never
    emit a delete); only genuinely still-resting orders extend to the window
    end.  Lifecycles overlapping the window are clipped to it.

    ``iceberg_lines``, ``iceberg_refills`` and ``hidden_trades`` are the
    optional hidden-liquidity overlay (see :func:`prepare_hidden_liquidity_overlay`),
    already clipped to the caller's display window. ``None``
    (the default) draws the Gantt with no overlay.  The payload's
    ``iceberg_chains`` holds the lines one chain per iceberg
    (:func:`iceberg_chains`), and ``price_ticks`` the price axis ticks
    (:func:`rounded_price_ticks`).

    *lifecycles* is ``order_lifecycles(events)`` when the caller already has
    it; ``None`` (the default) builds it here.
    """
    start_time, end_time = _default_start_end(events, start_time, end_time)

    life = _lifecycles_of(events, lifecycles)
    life = life[life["type"].isin(["cancelled-limit", "resting-limit"])]

    overlaps = (life["placed_ts"] <= end_time) & (
        life["end_ts"].isna() | (life["end_ts"] >= start_time)
    )
    spans = life[overlaps].copy()
    placed = spans["placed_ts"]
    spans["start_ts"] = placed.where(placed >= start_time, start_time)
    ended = spans["end_ts"].fillna(end_time)
    spans["end_ts"] = ended.where(ended <= end_time, end_time)
    spans = spans.rename(columns={"placed_vol": "volume"})

    if not spans.empty:
        if price_from is None:
            price_from = float(spans["price"].quantile(0.01))
        if price_to is None:
            price_to = float(spans["price"].quantile(0.99))
        spans = spans[(spans["price"] >= price_from) & (spans["price"] <= price_to)]

    spans = spans.assign(
        fate=spans["outcome"].map(
            {
                "filled": "filled",
                "partial": "filled",
                "cancelled": "cancelled",
                "resting": "resting",
            }
        )
    )

    n_total = len(spans)
    spans, thinned = thin_points(
        spans,
        x="start_ts",
        x_end="end_ts",
        y="price",
        by=["fate"],
        size="volume",
        bins=time_bins,
        what="orders",
    )
    shown_of = None if thinned is None else (thinned.shown, thinned.total)

    if spans.empty:
        price_by, y_range = 1.0, None
    else:
        price_by, _ = _price_axis_breaks(spans["price"].min(), spans["price"].max())
        y_range = (float(spans["price"].min()), float(spans["price"].max()))

    vmax = spans["volume"].max() if not spans.empty else 0.0
    if vmax > 0:
        spans = spans.assign(linewidth=0.5 + 4.0 * (spans["volume"] / vmax))
    else:
        spans = spans.assign(linewidth=1.0)

    price_ticks = None if y_range is None else rounded_price_ticks(*y_range, price_by)

    return {
        "filled": spans[spans["fate"] == "filled"],
        "cancelled": spans[spans["fate"] == "cancelled"],
        "resting": spans[spans["fate"] == "resting"],
        "price_by": price_by,
        "price_ticks": price_ticks,
        "y_range": y_range,
        "shown_of": shown_of,
        "thinned": thinned,
        "show_markers": n_total <= marker_threshold,
        "iceberg_lines": iceberg_lines,
        "iceberg_chains": iceberg_chains(iceberg_lines),
        "iceberg_refills": iceberg_refills,
        "hidden_trades": hidden_trades,
    }


MIN_BOX_ORDERS = 5
"""The fewest orders a group of the queue-wait face needs to be drawn as a box.

A group of fewer is drawn as one dot per order.
"""


def _wait_group(waits: np.ndarray) -> dict[str, float]:
    """The quantiles a queue-wait box draws, from the waits of one group."""
    p10, p25, p50, p75, p90 = np.quantile(waits, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {"p10": p10, "p25": p25, "median": p50, "p75": p75, "p90": p90}


def prepare_queue_position_data(
    events: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    ranks: int = 10,
    min_box_orders: int = MIN_BOX_ORDERS,
    wait_floor_s: float | None = None,
    level: Level | str | None = _UNSET,
    queue: pd.DataFrame | None = None,
    lifecycles: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """L3 (MBO) queue waits: how long touch orders waited, by the rank they joined at.

    The waits come from :func:`~ob_analytics.queue.queue_waits`: each order
    that joined the touch queue between *start_time* and *end_time*, the
    rank it joined at, and the seconds from joining until it filled or was
    cancelled.  Orders still resting are left out.  Visible-only: hidden
    orders and market orders never join the queue.  *events* must be
    classified (the ``type`` column of
    :func:`~ob_analytics.analytics.set_order_types`) and carry ``fill``.

    Orders are grouped by their starting rank, ``1`` to ``ranks - 1`` each
    on its own and every rank from *ranks* on in one group, and by how they
    ended: ``filled`` (in full or in part) or ``cancelled``.  Each group is
    a box: ``boxes`` holds one row per group with ``rank_group`` (the
    position of its rank group on the x axis, from 0), ``fate``, ``n_orders`` and the 10th,
    25th, 50th, 75th and 90th percentiles of its waits (``p10``, ``p25``,
    ``median``, ``p75``, ``p90``, in seconds).  A group of fewer than
    *min_box_orders* orders has no box; its orders are in ``dots``, one row
    each with ``rank_group``, ``fate`` and ``wait_s``.  ``rank_labels``
    names each rank group.

    Waits span many powers of ten, so the face draws them on a log axis.  A
    wait below *wait_floor_s* (most often zero: the order ended at the
    instant it joined) is drawn at *wait_floor_s*; ``notice`` says so.
    With ``None`` (the default) the floor is the step of the data's clock:
    the finest unit, from one nanosecond to one second, that every time an
    order joined or left the queue is a whole number of.  So a nanosecond
    clock keeps its microsecond waits, and only the waits the clock cannot
    tell from zero are drawn at the floor.  ``wait_floor_s`` in the payload
    is the floor used.

    ``y_range`` covers what is drawn, the whiskers and the dots, and not a
    longest wait that lies beyond a whisker.  ``y_ticks`` and
    ``y_tick_labels`` are the ticks of the wait axis, one per power of ten;
    when a box or a dot sits at the floor, the tick there reads "<" and
    the floor.  ``too_few`` says why the face is empty when no order's wait
    ended.

    *queue* is ``queue_positions(events, levels="touch")`` and *lifecycles*
    is ``order_lifecycles(events)``, when the caller already has them;
    ``None`` (the default) builds each here.
    """
    resolve_level("queue_position", level)
    from ob_analytics.queue import queue_positions, queue_waits

    if int(ranks) < 2:
        raise ConfigError(f"queue_position: ranks must be at least 2, not {ranks}.")
    q = queue if queue is not None else queue_positions(events, levels="touch")
    waits = queue_waits(q, _lifecycles_of(events, lifecycles))
    start_time, end_time = _default_start_end(
        waits.rename(columns={"joined": "timestamp"}), start_time, end_time
    )
    waits = waits[(waits["joined"] >= start_time) & (waits["joined"] <= end_time)]
    labels = [str(r) for r in range(1, ranks)] + [f"{ranks}+"]
    empty_boxes = pd.DataFrame(
        columns=["rank_group", "fate", "n_orders", "p10", "p25", "median", "p75", "p90"]
    )
    payload: dict[str, Any] = {
        "boxes": empty_boxes,
        "dots": pd.DataFrame(columns=["rank_group", "fate", "wait_s"]),
        "rank_labels": labels,
        "wait_floor_s": wait_floor_s,
        "y_range": None,
        "y_ticks": None,
        "y_tick_labels": None,
        "notice": "",
        "too_few": "",
    }
    if waits.empty:
        payload["too_few"] = (
            "No queue waits to draw.\nNo order joined the touch queue and then "
            "filled or was cancelled."
        )
        return payload

    if wait_floor_s is None:
        ended = waits["joined"] + pd.to_timedelta(waits["wait_s"], unit="s")
        wait_floor_s = _clock_step_s(pd.concat([waits["joined"], ended]))
        payload["wait_floor_s"] = wait_floor_s
    frame = pd.DataFrame(
        {
            "rank_group": np.minimum(waits["start_rank"].to_numpy(), ranks) - 1,
            "fate": np.where(waits["outcome"] == "cancelled", "cancelled", "filled"),
            "wait_s": np.maximum(waits["wait_s"].to_numpy(dtype=float), wait_floor_s),
        }
    )
    boxes = []
    dots = []
    for (_, fate), group in frame.groupby(["rank_group", "fate"], sort=True):
        if len(group) < min_box_orders:
            dots.append(group)
            continue
        boxes.append(
            {
                "rank_group": int(group["rank_group"].iloc[0]),
                "fate": fate,
                "n_orders": len(group),
                **_wait_group(group["wait_s"].to_numpy()),
            }
        )
    floored = int((waits["wait_s"] < wait_floor_s).sum())
    payload["boxes"] = pd.DataFrame(boxes) if boxes else empty_boxes
    if dots:
        payload["dots"] = pd.concat(dots, ignore_index=True)
    drawn = np.concatenate(
        [
            payload["boxes"][["p10", "p90"]].to_numpy(dtype=float).ravel(),
            payload["dots"]["wait_s"].to_numpy(dtype=float),
        ]
    )
    low, high = float(drawn.min()), float(drawn.max())
    payload["y_range"] = (low / 2, high * 3)
    ticks = _decades(low / 2, high * 3, most=12)
    at_floor = low <= wait_floor_s
    floor_text = seconds_label(wait_floor_s)
    payload["y_ticks"] = ticks
    payload["y_tick_labels"] = [
        f"< {floor_text}"
        if at_floor and math.isclose(tick, wait_floor_s)
        else seconds_label(tick)
        for tick in ticks
    ]
    if at_floor and not any(math.isclose(tick, wait_floor_s) for tick in ticks):
        payload["y_ticks"] = [wait_floor_s, *ticks]
        payload["y_tick_labels"] = [f"< {floor_text}", *payload["y_tick_labels"]]
    if floored:
        payload["notice"] = (
            f"{floored:,} of {len(waits):,} orders ended within {floor_text} "
            f"of joining; they are drawn at {floor_text}"
        )
    return payload


AXIS_OUTLIER_FACTOR = 3.0
"""How far the largest value may be above the usual ones and still set the axis.

An axis that starts at zero ends at its largest value, unless that is more
than this many times the 99th percentile.
"""

AXIS_ROOM_OVER_USUAL = 1.25
"""Where an axis cut short ends, as a multiple of the 99th percentile."""


def axis_top(values: np.ndarray) -> tuple[float, int]:
    """Where an axis from zero ends, and how many of *values* lie above that.

    One instant with an empty book, or one very large order, can be a hundred
    times the usual value.  On a linear axis that reaches it, every other
    value is a line on the floor.  So when the largest value is more than
    :data:`AXIS_OUTLIER_FACTOR` times the 99th percentile, the axis ends at
    :data:`AXIS_ROOM_OVER_USUAL` times the 99th percentile, and the face says
    how many values are above it (:func:`_above_axis_notice`).  Otherwise
    the axis ends at the largest value and the count is 0.  The values drawn
    are not changed: a line that goes above the axis leaves the frame.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 0
    largest = float(finite.max())
    usual = float(np.quantile(finite, 0.99))
    if usual <= 0 or largest <= AXIS_OUTLIER_FACTOR * usual:
        return largest, 0
    top = AXIS_ROOM_OVER_USUAL * usual
    return top, int((finite > top).sum())


def _above_axis_notice(top: float, above: int, largest: float, what: str) -> str:
    """The sentence a face shows when its axis ends below its largest value."""
    points = "1 point is" if above == 1 else f"{above:,} points are"
    return (
        f"The axis ends at {format_number(top, 3)}: {points} above it, "
        f"and the largest {what} is {format_number(largest, 3)}."
    )


def _event_rug(
    events: pd.DataFrame | None,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    bins: int | None = None,
) -> dict[str, np.ndarray] | None:
    """Tick times per event class (created / cancelled / filled) in the window.

    The rug under the liquidity series shows *when* the book churned -- bursts
    of adds, cancels, and fills the aggregate best-size line alone hides.
    With *bins*, each class keeps one tick per time bin: the ticks in one
    bin would draw on top of each other.
    """
    if events is None or events.empty:
        return None
    win = events[
        (events["timestamp"] >= start_time) & (events["timestamp"] <= end_time)
    ]
    fill = win["fill"] if "fill" in win.columns else pd.Series(0.0, index=win.index)
    rug = {
        "created": win.loc[win["action"] == "created", "timestamp"],
        "cancelled": win.loc[win["action"] == "deleted", "timestamp"],
        "filled": win.loc[fill > 0, "timestamp"],
    }
    if bins is not None and end_time > start_time:
        span = end_time - start_time
        rug = {
            k: t[~((t - start_time) / span * bins).astype(int).duplicated()]
            for k, t in rug.items()
        }
    return {k: t.to_numpy() for k, t in rug.items()}


TOUCH_RUG_ROOM = 0.2
"""Room under the bid side of the liquidity-at-the-touch axis, as a share of
the axis above zero.  The event rug is drawn there, clear of the bid line."""


def prepare_liquidity_at_touch_l2_data(
    depth_summary: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    events: pd.DataFrame | None = None,
    *,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """L2 (MBP) liquidity at the touch: best bid/ask resting size over time.

    Two aggregate time series read straight from the depth summary -- the volume
    resting at the best bid (``best_bid_vol``) and at the best ask
    (``best_ask_vol``).  Size at a price level carries no order identity, so this
    is an L2 quantity by construction; the per-order L3 counterpart is the
    queue-composition strip (:func:`prepare_liquidity_at_touch_l3_data`).

    Pass *events* to add an **event rug** beneath the series -- created /
    cancelled / filled tick marks showing when the book churned.

    A long series is thinned to *time_bins* time steps by
    :func:`thin_positions`; ``None`` keeps every row.  The payload's
    ``thinned`` says how many rows were kept.

    The face draws the ask size above zero and the bid size below it, so the
    two lines do not cross.  ``y_range`` is that axis, with room under the
    bid side for the event rug (:data:`TOUCH_RUG_ROOM`); ``y_ticks`` and
    ``y_tick_text`` label it without a sign.  One very large size does not
    set the axis (:func:`axis_top`); ``notice`` then says where the axis
    ends and how many sizes are above it.
    """
    start_time, end_time = _default_start_end(depth_summary, start_time, end_time)
    win = depth_summary[
        (depth_summary["timestamp"] >= start_time)
        & (depth_summary["timestamp"] <= end_time)
    ]
    rug = _event_rug(events, start_time, end_time, time_bins)
    payload = {
        "rug": rug,
        "timestamp": win["timestamp"].reset_index(drop=True),
        "bid_vol": win["best_bid_vol"].reset_index(drop=True),
        "ask_vol": win["best_ask_vol"].reset_index(drop=True),
    }
    payload = thin_payload(payload, time_bins)
    sizes = np.concatenate(
        [
            np.asarray(payload["bid_vol"], dtype=float),
            np.asarray(payload["ask_vol"], dtype=float),
        ]
    )
    top, above = axis_top(sizes)
    payload["notice"] = (
        _above_axis_notice(top, above, float(np.nanmax(sizes)), "size") if above else ""
    )
    payload["y_range"], payload["y_ticks"], payload["y_tick_text"] = None, [], []
    if top > 0:
        room = 1.0 if above else 1.05
        payload["y_range"] = (-top * (1.0 + TOUCH_RUG_ROOM), top * room)
        payload["y_ticks"], payload["y_tick_text"] = _volume_axis(-top, top)
    return payload


def prepare_liquidity_at_touch_l3_data(
    events: pd.DataFrame,
    *,
    side: str = "bid",
    n_time: int = 200,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    max_ranks: int | None = 300,
    both_sides: bool = False,
) -> dict[str, Any]:
    """L3 (MBO) queue composition at the touch: order age by FIFO rank over time.

    The per-order counterpart to the L2 best-size step line: the FIFO queue
    engine (:func:`ob_analytics.queue.queue_age_grid`) snapshots the touch
    queue at *n_time* instants, and each cell is the age of the order at that
    rank -- pale columns are recent churn, dark are sticky liquidity, the front
    (rank 1) is the HFT queue-position frontier.  Visible-only: hidden orders
    and market orders are absent.  *events* must be classified (the ``type``
    column of :func:`~ob_analytics.analytics.set_order_types`) and carry
    ``fill``.  The check for per-order events looks at the whole run, not
    the window: a window with no events gives an empty grid, but a run with
    none is an L2 run, which has no queue to compose.

    A deep queue keeps only its first *max_ranks* ranks, the ones nearest
    the front; ``None`` keeps every rank.  The payload's ``thinned`` says
    how many ranks were kept.

    With *both_sides*, the payload also holds ``opposite``: the same payload
    for the other side of the book, which the face draws in a second panel.

    One order that has rested for hours would set the colour scale and leave
    every other cell pale.  So ``age_top`` is where the scale ends
    (:func:`axis_top`, over both sides when there are two), and a cell above
    it takes the darkest colour.

    Returns ``ages`` (a ``max_rank`` x ``n_time`` array, NaN where the queue is
    short), ``times`` (column timestamps), ``max_rank``, ``side``,
    ``age_top``, ``opposite`` (``None`` without *both_sides*) and ``thinned``.
    """
    from ob_analytics.queue import _empty_age_grid, queue_age_grid

    require_per_order_events(events, "queue composition")
    start_time, end_time = _default_start_end(events, start_time, end_time)
    win = events[
        (events["timestamp"] >= start_time) & (events["timestamp"] <= end_time)
    ]
    if win.empty:
        grid = _empty_age_grid()
    else:
        grid = queue_age_grid(win, side=side, n_time=n_time)
    thinned = None
    if max_ranks is not None and len(grid) > max_ranks:
        thinned = Thinned(max_ranks, len(grid), n_time, kind="ranks", what="ranks")
        grid = grid.iloc[:max_ranks]
    payload = {
        "ages": grid.to_numpy(dtype=float),
        "times": grid.columns.to_numpy(),
        "max_rank": len(grid),
        "side": side,
        "opposite": None,
        "thinned": thinned,
    }
    ages = [payload["ages"].ravel()]
    if both_sides:
        payload["opposite"] = prepare_liquidity_at_touch_l3_data(
            events,
            side="ask" if side == "bid" else "bid",
            n_time=n_time,
            start_time=start_time,
            end_time=end_time,
            max_ranks=max_ranks,
        )
        ages.append(payload["opposite"]["ages"].ravel())
    payload["age_top"] = axis_top(np.concatenate(ages))[0]
    if payload["opposite"] is not None:
        payload["opposite"]["age_top"] = payload["age_top"]
    return payload


def prepare_price_view_data(
    depth_summary: pd.DataFrame,
    trades: pd.DataFrame | None = None,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """L2 price view: the spread ribbon plus the volume-weighted microprice.

    Reads ``best_bid_price`` / ``best_ask_price`` / ``best_bid_vol`` /
    ``best_ask_vol`` from the depth summary and derives the **microprice**
    ``(bid * ask_vol + ask * bid_vol) / (bid_vol + ask_vol)``
    (:func:`~ob_analytics.depth.micro_price`) -- which leans toward the side
    with the heavier *opposite* book, i.e. the direction price is likely to
    move -- and the plain mid.  A quote that cannot be read as a price
    (:func:`~ob_analytics.depth.readable_quotes`: an empty side or a crossed
    book) has no mid of either kind, so neither line is drawn there.  A
    readable quote with no size at the touch draws its plain mid in place
    of the microprice.
    Optionally overlays executions (buy/sell dots at trade price) when
    *trades* is given.

    A long series is thinned to *time_bins* time steps by
    :func:`thin_positions`, and of the trades of one side that fall on the
    same spot of the screen the largest is kept (:func:`thin_points`), by
    ``volume`` when the trades have it.  ``None`` keeps every row.  The
    payload's ``thinned`` says how many rows and trades were kept.

    ``y_range`` covers the best bid and the best ask of the window, with
    room above and below (:func:`_with_room`), so that on a book one tick
    wide the quotes and the trades at them are off the frame.
    """
    resolve_level("price_view", level)
    start_time, end_time = _default_start_end(depth_summary, start_time, end_time)
    win = depth_summary[
        (depth_summary["timestamp"] >= start_time)
        & (depth_summary["timestamp"] <= end_time)
    ]
    bid = win["best_bid_price"].to_numpy(dtype=float)
    ask = win["best_ask_price"].to_numpy(dtype=float)
    mid = _readable_mid(win)
    micro = micro_price(win).to_numpy(dtype=float)
    micro = np.where(np.isnan(micro), mid, micro)

    out_trades, trades_thinned = None, None
    if trades is not None and not trades.empty:
        size = "volume" if "volume" in trades.columns else "price"
        out_trades, trades_thinned = thin_points(
            trades.loc[
                (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time),
                list(dict.fromkeys(["timestamp", "price", size, "direction"])),
            ],
            y="price",
            by=["direction"],
            size=size,
            bins=time_bins,
            what="trades",
        )

    payload = {
        "timestamp": win["timestamp"].reset_index(drop=True),
        "best_bid_price": bid,
        "best_ask_price": ask,
        "mid": mid,
        "microprice": micro,
        "trades": out_trades,
        "y_range": _with_room(
            price_y_range(win["best_bid_price"], win["best_ask_price"]),
            _price_step(win["best_bid_price"], win["best_ask_price"]),
        ),
    }
    payload = thin_payload(payload, time_bins)
    payload["thinned"] = join_thinned(payload["thinned"], trades_thinned)
    return payload


_SPREAD_WINDOWS = tuple(
    pd.Timedelta(w)
    for w in (
        "1s",
        "2s",
        "5s",
        "10s",
        "15s",
        "30s",
        "1min",
        "2min",
        "5min",
        "10min",
        "15min",
        "30min",
        "1h",
        "2h",
        "6h",
        "1D",
    )
)
"""Window lengths the spread face can average over, shortest first: a window
of round length reads more easily than one of 7.3 seconds."""


def _duration_text(step: pd.Timedelta) -> str:
    """*step* in words: ``"10 s"``, ``"5 min"``, ``"1 h"``."""
    seconds = int(step.total_seconds())
    for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
        if seconds >= size and seconds % size == 0:
            return f"{seconds // size} {unit}"
    return f"{seconds} s"


def prepare_spread_data(
    depth_summary: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Spread through time: best ask minus best bid, from the depth summary.

    The spread comes from :func:`~ob_analytics.depth.quoted_spread`, so only
    quotes that can be read as a price count.  When the window holds more
    than four quotes per time bin, the face draws one point per window of
    round length (at least the window's span divided by *time_bins*): the
    mean spread over the window, weighted by time, with a band from the
    smallest to the largest spread in it, so every spike is still drawn.
    Otherwise it draws every quote as a step line.  ``None`` keeps every
    quote.

    The payload holds ``timestamp``, ``spread`` (in the quote currency),
    ``spread_min`` and ``spread_max`` (the band, or ``None`` when every quote
    is drawn), ``window`` (the window length, or ``None``), ``y_range``,
    ``notice`` and ``too_few``.  A windowed series ends with one more point,
    at the end of the last window, so the last window is drawn its full
    length.  With no readable quote, ``too_few`` says so and the face draws
    that message in place of the line.

    Where the depth summary has no row for much longer than usual, as while
    a market is closed, the line and the band stop at the last quote before
    the gap and start again after it (:func:`break_at_gaps`).  In the gap
    ``spread`` is missing and the band has no height: a filled band cannot
    hold a missing value in every backend.
    """
    from ob_analytics.depth import quoted_spread

    resolve_level("spread", level)
    start_time, end_time = _default_start_end(depth_summary, start_time, end_time)
    win = depth_summary[
        (depth_summary["timestamp"] >= start_time)
        & (depth_summary["timestamp"] <= end_time)
    ]
    raw = quoted_spread(win)
    payload: dict[str, Any] = {
        "timestamp": raw["timestamp"],
        "spread": raw["spread"].to_numpy(),
        "spread_min": None,
        "spread_max": None,
        "window": None,
        "y_range": None,
        "notice": None,
        "too_few": "",
    }
    if raw.empty:
        payload["too_few"] = (
            "No spread to draw.\nNo quote in this window has both a bid and "
            "an ask below it."
        )
        return payload
    if time_bins is not None and len(raw) > 4 * time_bins:
        span = raw["timestamp"].iloc[-1] - raw["timestamp"].iloc[0]
        step = next(
            (w for w in _SPREAD_WINDOWS if w >= span / time_bins), _SPREAD_WINDOWS[-1]
        )
        windowed = quoted_spread(win, window=step)
        closing = windowed.iloc[-1:].assign(
            timestamp=windowed["timestamp"].iloc[-1] + step
        )
        windowed = pd.concat([windowed, closing], ignore_index=True)
        payload.update(
            timestamp=windowed["timestamp"],
            spread=windowed["spread"].to_numpy(),
            spread_min=windowed["spread_min"].to_numpy(),
            spread_max=windowed["spread_max"].to_numpy(),
            window=step,
            notice=(
                f"Mean per {_duration_text(step)}, weighted by time. "
                "The band is its range."
            ),
        )
    windowed_keys = [] if payload["window"] is None else ["spread_min", "spread_max"]
    lines = break_at_gaps(
        pd.DataFrame(
            {key: payload[key] for key in ("timestamp", "spread", *windowed_keys)}
        ),
        clock=win["timestamp"],
        held=payload["window"] is None,
        window=payload["window"],
    )
    payload["timestamp"] = lines["timestamp"]
    payload["spread"] = lines["spread"].to_numpy(dtype=float)
    payload.update({key: lines[key].fillna(0.0).to_numpy() for key in windowed_keys})
    highest = payload["spread_max"]
    drawn = np.asarray(payload["spread"] if highest is None else highest, dtype=float)
    top, above = axis_top(drawn)
    if above:
        payload["notice"] = " ".join(
            filter(
                None,
                [
                    payload["notice"],
                    _above_axis_notice(top, above, float(np.nanmax(drawn)), "spread"),
                ],
            )
        )
    room = 1.0 if above else 1.08
    payload["y_range"] = (0.0, top * room if top > 0 else 1.0)
    return payload


EVENT_RATE_BINS = 300
"""The most windows the event-rate face counts in.

The window is the shortest round length that keeps the count at or below this.
"""

_EVENT_RATE_COLORS = {
    "created": "series",
    "changed": "partial",
    "deleted": "cancelled",
}
"""The colour of each action on the event-rate face, as a palette field."""


def _event_rate_payload(
    changes: pd.DataFrame,
    labels: Mapping[str, str],
    *,
    start_time: pd.Timestamp | None,
    end_time: pd.Timestamp | None,
    time_bins: int,
    what: str,
    left_out: str = "",
) -> dict[str, Any]:
    """The event-rate payload of *changes*, one stacked layer per action in *labels*.

    *left_out* is a sentence on the rows the caller removed from *changes*;
    it is added to the notice.
    """
    from ob_analytics.analytics import event_rate

    start_time, end_time = _default_start_end(changes, start_time, end_time)
    win = changes[
        (changes["timestamp"] >= start_time) & (changes["timestamp"] <= end_time)
    ]
    payload: dict[str, Any] = {
        "times": np.array([], dtype="datetime64[ns]"),
        "layers": [],
        "window": None,
        "y_range": None,
        "notice": "",
        "too_few": "",
    }
    if win.empty:
        payload["too_few"] = f"No {what} to draw.\nNo {what} in this window."
        return payload
    span = win["timestamp"].max() - win["timestamp"].min()
    step = next(
        (w for w in _SPREAD_WINDOWS if w >= span / max(int(time_bins), 1)),
        _SPREAD_WINDOWS[-1],
    )
    rates = event_rate(win, window=step)
    seconds = step.total_seconds()
    start = pd.DatetimeIndex(rates["timestamp"])
    times = np.repeat(start.append(start[-1:] + step), 2)[1:-1]
    bottom = np.zeros(len(rates))
    layers = []
    for action, label in labels.items():
        rate = rates[action].to_numpy(dtype=np.float64) / seconds
        if not rate.any():
            continue
        top = bottom + rate
        layers.append(
            {
                "action": action,
                "label": label,
                "color": _EVENT_RATE_COLORS[action],
                "bottom": np.repeat(bottom, 2),
                "top": np.repeat(top, 2),
            }
        )
        bottom = top
    peak = float(bottom.max())
    payload.update(
        times=times,
        layers=layers,
        window=step,
        y_range=(0.0, peak * 1.08 if peak > 0 else 1.0),
        notice=(
            f"{len(win):,} {what}, counted per {_duration_text(step)}. "
            f"Median {float(np.median(bottom)):,.0f} a second; busiest "
            f"{peak:,.0f}.{left_out}"
        ),
    )
    return payload


def _capture_edge_note(opening: int, closing: int, what: str) -> str:
    """The sentence of the event-rate notice on the rows left out, or ``""``."""
    parts = []
    if opening:
        parts.append(f"{opening:,} opening-book {what}")
    if closing:
        parts.append(f"{closing:,} closing {what}")
    return f" Left out: {', '.join(parts)}." if parts else ""


def prepare_event_rate_l2_data(
    depth: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    time_bins: int = EVENT_RATE_BINS,
    events: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """L2 (MBP) event rate: how many times a second the price levels changed size.

    The changes come from the depth table
    (:func:`~ob_analytics.depth.price_level_changes`) and are counted by
    :func:`~ob_analytics.analytics.event_rate`, split into size added and
    size removed.  The window is the shortest round length (``1s``,
    ``2s``, ``5s``, ...) that cuts the time from the first change to the
    last into about *time_bins* windows; windows count from the Unix epoch.
    Each window's count is divided by its length in seconds.  Only the
    changes from *start_time* to *end_time* are counted.

    The opening book is not a change, so the depth table's first instant is
    never counted.  *events* is the per-order events the depth table was
    built from, when there are any.  The changes at the instants of its
    opening-book rows and of the rows the capture wrote when it stopped
    (see :func:`prepare_event_rate_l3_data`) are then left out too, and the
    notice says how many.

    The payload holds ``times`` (each window's start and end, so the face
    draws steps), ``layers`` (one dict per action that happened: ``action``,
    ``label``, ``color``, the palette field it is drawn in, and ``bottom``
    and ``top``, the stacked edges in changes per second, one value per
    point of ``times``), ``window``, ``y_range`` and ``notice``.  With no
    change in the window, ``too_few`` says so and the face draws that
    message in place of the chart.
    """
    from ob_analytics._capture_edges import closing_rows, opening_rows

    changes = price_level_changes(depth)
    left_out = ""
    if events is not None and not events.empty and not changes.empty:
        at_edge = [
            changes["timestamp"].isin(events["timestamp"][rows].unique()).to_numpy()
            for rows in (opening_rows(events), closing_rows(events))
        ]
        left_out = _capture_edge_note(
            int(at_edge[0].sum()), int((at_edge[1] & ~at_edge[0]).sum()), "changes"
        )
        changes = changes[~(at_edge[0] | at_edge[1])]
    return _event_rate_payload(
        changes,
        {"created": "size added", "deleted": "size removed"},
        start_time=start_time,
        end_time=end_time,
        time_bins=time_bins,
        what="price-level changes",
        left_out=left_out,
    )


def prepare_event_rate_l3_data(
    events: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    time_bins: int = EVENT_RATE_BINS,
) -> dict[str, Any]:
    """L3 (MBO) event rate: how many order events arrived each second.

    The events are counted by :func:`~ob_analytics.analytics.event_rate`,
    split by action: orders created, changed and deleted.  The windows and
    the payload are those of :func:`prepare_event_rate_l2_data`.

    Two kinds of rows are not market activity and are left out: the opening
    book (one ``created`` row per order that was already resting when the
    data starts) and the ``deleted`` rows a capture writes for the orders
    still open when it stops.  Both arrive at one instant, thousands at a
    time.  The notice says how many rows of each kind were left out.
    """
    from ob_analytics._capture_edges import closing_rows, opening_rows

    opening, closing = opening_rows(events), closing_rows(events)
    return _event_rate_payload(
        events.loc[~(opening | closing), ["timestamp", "action"]],
        {"created": "created", "changed": "changed", "deleted": "deleted"},
        start_time=start_time,
        end_time=end_time,
        time_bins=time_bins,
        what="order events",
        left_out=_capture_edge_note(int(opening.sum()), int(closing.sum()), "rows"),
    )


TIME_OF_DAY_MIN_DAYS = 2
"""The fewest days the time-of-day face draws a profile from."""

_TIME_OF_DAY_LABELS = {
    "spread": "Spread (quote currency)",
    "volume": "Volume per {window}",
    "event_rate": "Level changes per second",
}
"""The y-axis label of each time-of-day panel."""

_TIME_OF_DAY_TICK_HOURS = (1 / 12, 0.25, 0.5, 1.0, 2.0, 3.0)
"""The tick spacings of the time-of-day axis, in hours; the face takes the
smallest that puts at most nine ticks on the axis."""


def _time_of_day_panel(
    rows: pd.DataFrame, step: pd.Timedelta, label: str
) -> dict[str, Any]:
    """One measure's rows as steps over the hours of the day.

    Windows from the first to the last are all drawn.  A window that no day
    has a value for is a gap (``NaN``) in every series.
    """
    first, last = rows["time_of_day"].min(), rows["time_of_day"].max()
    grid = pd.timedelta_range(first, last, freq=step)
    held = rows.set_index("time_of_day").reindex(grid)
    edges = np.append(
        grid / pd.Timedelta(hours=1), (last + step) / pd.Timedelta(hours=1)
    )
    panel: dict[str, Any] = {
        "measure": rows["measure"].iloc[0],
        "label": label,
        "hours": np.repeat(edges, 2)[1:-1],
        "n_days": held["n_days"].fillna(0).astype(int).to_numpy(),
    }
    for name in ("median", "q25", "q75", "min", "max"):
        panel[name] = np.repeat(held[name].to_numpy(dtype=np.float64), 2)
    return panel


def prepare_time_of_day_data(
    depth_summary: pd.DataFrame,
    *,
    trades: pd.DataFrame | None = None,
    depth: pd.DataFrame | None = None,
    window: str | pd.Timedelta = "30min",
    tz: str = "UTC",
) -> dict[str, Any]:
    """Time-of-day profile: the spread, volume and event rate by time of day.

    The profile comes from
    :func:`~ob_analytics.analytics.time_of_day_profile`: the spread from
    *depth_summary*, the volume from *trades* and the event rate from the
    changes to each price level of *depth*
    (:func:`~ob_analytics.depth.price_level_changes`).  A table left out or
    empty leaves its panel out.

    The time of day is read on the clock of *tz*, and is UTC unless *tz* is
    given.  For an equity run, pass the exchange's zone, for example
    ``"America/New_York"``: on the UTC clock the session is shifted, and it
    moves by an hour at each daylight-saving change.

    The payload holds ``panels``, one dict per measure with rows: ``measure``,
    ``label`` (the y-axis label), ``hours`` (each window's start and end in
    hours from midnight, so the face draws steps), ``median``, ``q25``,
    ``q75``, ``min`` and ``max`` (two values per window, one per point of
    ``hours``, ``NaN`` in a window no day has a value for) and ``n_days``
    (one value per window).  It also holds ``window``, ``tz``, ``n_days``
    (the most days any window has a value for), ``x_range`` (in hours),
    ``hour_ticks`` and ``hour_labels`` (the x-axis ticks, in hours and as
    text such as ``"09:30"``) and ``notice``.  With fewer than
    :data:`TIME_OF_DAY_MIN_DAYS` days, ``too_few`` says so and the face draws
    that message in place of the chart.
    """
    from ob_analytics.analytics import time_of_day_profile

    changes = None if depth is None or depth.empty else price_level_changes(depth)
    profile = time_of_day_profile(depth_summary, trades, changes, window=window, tz=tz)
    step = pd.Timedelta(window)
    n_days = int(profile["n_days"].max()) if not profile.empty else 0
    payload: dict[str, Any] = {
        "panels": [],
        "window": step,
        "tz": tz,
        "n_days": n_days,
        "x_range": None,
        "hour_ticks": [],
        "hour_labels": [],
        "notice": "",
        "too_few": "",
    }
    if n_days < TIME_OF_DAY_MIN_DAYS:
        covered = "1 day" if n_days == 1 else f"{n_days} days"
        payload["too_few"] = (
            f"A time-of-day profile needs {TIME_OF_DAY_MIN_DAYS} days or more.\n"
            f"No time of day in this run is covered on more than {covered} "
            f"on the {tz} clock."
        )
        return payload
    window_text = _duration_text(step)
    panels = [
        _time_of_day_panel(
            rows,
            step,
            _TIME_OF_DAY_LABELS[str(measure)].format(window=window_text),
        )
        for measure, rows in profile.groupby("measure", sort=False)
    ]
    starts = min(float(p["hours"][0]) for p in panels)
    ends = max(float(p["hours"][-1]) for p in panels)
    clock = (
        "UTC clock; pass tz with the exchange's zone for an equity run"
        if tz == "UTC"
        else f"{tz} clock"
    )
    every = next(
        (h for h in _TIME_OF_DAY_TICK_HOURS if (ends - starts) / h <= 8),
        _TIME_OF_DAY_TICK_HOURS[-1],
    )
    ticks = [
        k * every
        for k in range(
            math.ceil(starts / every - 1e-9), math.floor(ends / every + 1e-9) + 1
        )
    ]
    payload.update(
        panels=panels,
        x_range=(starts, ends),
        hour_ticks=ticks,
        hour_labels=[
            f"{m // 60:02d}:{m % 60:02d}" for m in (round(h * 60) for h in ticks)
        ],
        notice=(
            f"{n_days} days, in windows of {window_text}, on the {clock}. "
            f"Line: median across days; dark band: middle half; light band: "
            f"lowest to highest."
        ),
    )
    return payload


def prepare_order_lifetime_data(
    events: pd.DataFrame,
    *,
    lifetime_bins: int = 30,
    level: Level | str | None = _UNSET,
    lifecycles: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """L3 (MBO) order lifetime: how long orders lived, for those that filled and those cancelled.

    The bins come from :func:`~ob_analytics.book.outcomes_by_lifetime`:
    *lifetime_bins* bins evenly spaced on a log scale, each counting the
    orders whose life (placement to fill or cancel) ended in it.  Orders
    that filled in full or in part count as filled.  Each outcome is drawn
    as its share of all orders of that outcome, so the rare filled orders
    and the many cancelled ones compare on one axis.  An order still
    resting when the data ended has no lifetime yet and is left out; that
    includes every order a capture closed only because it stopped.

    The payload holds ``edges`` (the bin edges in seconds, as drawn: a first
    bin that starts at zero is drawn one bin width below its upper edge,
    since a log axis has no zero), ``filled_share`` and
    ``cancelled_share`` (each bin's share of that outcome's orders, in
    percent), ``n_filled`` and ``n_cancelled`` (the orders of each
    outcome), ``n_resting`` (the orders left out because they were still
    resting), ``y_range`` and ``notice``.  With no order whose life ended,
    ``too_few`` says so and the face draws that message in place of the
    chart.

    *lifecycles* is ``order_lifecycles(events)`` when the caller already has
    it; ``None`` (the default) builds it here.
    """
    from ob_analytics.book import outcomes_by_lifetime

    resolve_level("order_lifetime", level)
    life = _lifecycles_of(events, lifecycles)
    bins = outcomes_by_lifetime(life, lifetime_bins=lifetime_bins)
    n_resting = int((life["outcome"] == "resting").sum())
    payload: dict[str, Any] = {
        "edges": None,
        "filled_share": None,
        "cancelled_share": None,
        "n_filled": 0,
        "n_cancelled": 0,
        "n_resting": n_resting,
        "y_range": None,
        "notice": "",
        "too_few": "",
    }
    if bins.empty or bins["n_orders"].sum() == 0:
        payload["too_few"] = (
            "No order lifetimes to draw.\nNo order filled or was cancelled."
        )
        return payload
    edges = np.r_[bins["lifetime_low"].to_numpy(), bins["lifetime_high"].iloc[-1]]
    notice = ""
    if edges[0] == 0.0:
        ratio = edges[2] / edges[1] if len(edges) > 2 and edges[1] > 0 else 10.0
        edges = edges.copy()
        edges[0] = edges[1] / ratio
        notice = (
            f"The first bar also holds orders that ended at the instant they "
            f"were placed (lifetime 0, up to {_plain_number(edges[1] * 1e3, 2)} ms)."
        )
    if n_resting:
        notice = f"{notice} Left out: {n_resting:,} orders still resting.".strip()
    filled = (bins["n_filled"] + bins["n_partial"]).to_numpy(dtype=np.float64)
    cancelled = bins["n_cancelled"].to_numpy(dtype=np.float64)
    n_filled, n_cancelled = int(filled.sum()), int(cancelled.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        filled_share = 100 * filled / n_filled if n_filled else np.zeros_like(filled)
        cancelled_share = (
            100 * cancelled / n_cancelled if n_cancelled else np.zeros_like(cancelled)
        )
    peak = float(max(filled_share.max(), cancelled_share.max()))
    payload.update(
        edges=edges,
        filled_share=filled_share,
        cancelled_share=cancelled_share,
        n_filled=n_filled,
        n_cancelled=n_cancelled,
        y_range=(0.0, peak * 1.1 if peak > 0 else 1.0),
        notice=notice,
    )
    return payload


def prepare_l1_ticker_data(
    l1: pd.DataFrame,
    *,
    at: pd.Timestamp | str | None = None,
    symbol: str = "",
    start_time: pd.Timestamp | str | None = None,
    end_time: pd.Timestamp | str | None = None,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """The Level 1 quote: best bid, best ask and last trade.

    *l1* is the ``l1_ticker`` metric's table (see
    :class:`~ob_analytics.metrics.L1TickerMetric`).  The face draws one of two
    pictures:

    * With *at*, the quote card for that instant: the last row at or before
      *at*.  *symbol* names the instrument on the card.
    * Without *at*, the three prices over time, from *start_time* to
      *end_time* (default: the whole table).  The price axis covers every
      trade and the 1st to 99th percentile of the quotes, with room above
      and below so that no line lies on the frame.  A quote outside the axis
      is marked where it leaves.

    A time with no time zone (*at*, *start_time*, *end_time*) is read in the
    data's time zone.  The card's payload is plain numbers, so a card can also
    be drawn without a result: ``plot("l1_ticker", bid=99, ask=101, last=100)``.

    Returns
    -------
    dict
        For the card: ``bid`` / ``ask`` / ``last`` (prices),
        ``bid_size`` / ``ask_size`` / ``last_size``, ``at`` and ``symbol``;
        a value the table does not have yet is ``None``.  For the prices over
        time: ``timestamp``, ``best_bid_price``, ``best_ask_price``,
        ``last_price`` and ``y_range``, with only the rows where a price
        changes (a size change alone does not count, and two missing
        prices, as for ``last_price`` before the first trade, count as the
        same), and ``thinned``.  ``y_range`` comes from every row of the
        window, not only the changes.  A long series is thinned to
        *time_bins* time steps by :func:`thin_positions`; ``None`` keeps
        every row.  ``thinned`` says how many rows were kept.
        ``last_held_time`` / ``last_held_price`` are the last trade price as
        level lines with a break at each change (:func:`_held_segments`).
        ``clipped`` lists where a quote leaves the price axis
        (:func:`_clipped_quotes`), and ``notice`` says so when it does.
        Where the table has no row for much longer than usual, as while a
        market is closed, each line stops at the last row before the gap and
        starts again at the first row after it (:func:`break_at_gaps`).
    """
    resolve_level("l1_ticker", level)
    tz = getattr(l1["timestamp"].dtype, "tz", None)

    def in_data_tz(t: pd.Timestamp | str | None) -> pd.Timestamp | None:
        """Read *t* as a time, in the data's time zone when it names none."""
        if t is None:
            return None
        t = pd.Timestamp(t)
        return t.tz_localize(tz) if t.tzinfo is None and tz is not None else t

    if at is not None:
        at = in_data_tz(at)
        before = l1[l1["timestamp"] <= at]
        row = before.iloc[-1] if not before.empty else pd.Series(dtype=float)

        def value(column: str) -> float | None:
            v = row.get(column)
            return None if v is None or pd.isna(v) else float(v)

        return {
            "bid": value("best_bid_price"),
            "ask": value("best_ask_price"),
            "last": value("last_price"),
            "bid_size": value("best_bid_vol"),
            "ask_size": value("best_ask_vol"),
            "last_size": value("last_volume"),
            "at": at,
            "symbol": symbol,
        }

    start_time, end_time = _default_start_end(
        l1, in_data_tz(start_time), in_data_tz(end_time)
    )
    win = l1[(l1["timestamp"] >= start_time) & (l1["timestamp"] <= end_time)]
    prices = win[["best_bid_price", "best_ask_price", "last_price"]]
    previous = prices.shift()
    same = prices.eq(previous) | (prices.isna() & previous.isna())
    lines = win[~same.all(axis=1)]
    payload = {
        "timestamp": lines["timestamp"].reset_index(drop=True),
        "best_bid_price": lines["best_bid_price"].to_numpy(dtype=float),
        "best_ask_price": lines["best_ask_price"].to_numpy(dtype=float),
        "last_price": lines["last_price"].to_numpy(dtype=float),
        "y_range": _l1_y_range(win),
    }
    payload = thin_payload(payload, time_bins)
    series = ["best_bid_price", "best_ask_price", "last_price"]
    lines = break_at_gaps(
        pd.DataFrame({key: payload[key] for key in ("timestamp", *series)}),
        clock=win["timestamp"],
        held=True,
    )
    payload["timestamp"] = lines["timestamp"]
    payload.update({key: lines[key].to_numpy(dtype=float) for key in series})
    payload["last_held_time"], payload["last_held_price"] = _held_segments(
        payload["timestamp"], payload["last_price"]
    )
    payload["clipped"] = _clipped_quotes(payload)
    payload["notice"] = ""
    if len(payload["clipped"]):
        payload["notice"] = (
            "The axis covers the 1st to 99th percentile of the quotes; a "
            f"triangle marks where a quote leaves it ({len(payload['clipped'])} "
            "times)."
        )
    return payload


@dataclass(frozen=True)
class CardText:
    """One piece of text on the L1 quote card, placed in axes fractions.

    *color* names a :class:`~ob_analytics.visualization.Palette` field, so
    each backend colours the card from the theme it is given.
    """

    x: float
    y: float
    text: str
    size: float
    color: str
    align: str = "center"
    bold: bool = False


def _card_number(value: float | None, digits: int) -> str:
    """Format a card number; a missing one is a dash."""
    return "—" if value is None else f"{value:,.{digits}g}"


def l1_card_texts(data: Mapping[str, Any]) -> list[CardText]:
    """Lay out the L1 quote card: the heading row, then bid, ask and last.

    *data* is the card payload of :func:`prepare_l1_ticker_data`.  Sizes are
    in points for a card about 4.6 inches wide; a long price gets a smaller
    font so the three columns do not run into each other.  The font size
    takes a bold digit as about 0.7 em wide and a column as about 95 pt.
    """
    symbol = data.get("symbol") or ""
    at = data.get("at")
    heading = symbol or "Level 1 quote"
    note = "Level 1 quote" if symbol else ""
    if at is not None:
        stamp = pd.Timestamp(at).strftime("%Y-%m-%d %H:%M:%S")
        note = f"{note} · {stamp}" if note else stamp
    texts = [CardText(0.06, 0.80, heading, 12, "price_line", "left", bold=True)]
    if note:
        texts.append(CardText(0.94, 0.80, note, 7.5, "label", "right"))

    columns = (
        ("BID", "bid", "bid_size", "bid"),
        ("ASK", "ask", "ask_size", "ask"),
        ("LAST", "last", "last_size", "price_line"),
    )
    prices = [_card_number(data.get(key), 10) for _, key, _, _ in columns]
    longest = max(len(p) for p in prices)
    price_size = min(16.0, 90.0 / (0.7 * longest))
    for x, (label, _, size_key, color), price in zip(
        (0.20, 0.50, 0.80), columns, prices
    ):
        texts.append(CardText(x, 0.60, label, 8, "label"))
        texts.append(CardText(x, 0.38, price, price_size, color, bold=True))
        size = data.get(size_key)
        if size is not None:
            texts.append(CardText(x, 0.17, f"× {_card_number(size, 6)}", 7.5, "label"))
    return texts


def _l1_y_range(l1: pd.DataFrame) -> tuple[float, float] | None:
    """The price axis for the L1 lines: every trade and most of the quotes.

    A few resting orders far from the market can be the best quote when the
    book is thin, for example as a capture's book empties at its end.  Taking
    the quotes' 1st to 99th percentile keeps them from flattening the lines;
    every trade price stays in view.  The range has room above and below
    (:func:`_with_room`), so no line lies on the frame.
    """
    quotes = pd.concat([l1["best_bid_price"], l1["best_ask_price"]]).dropna()
    step = _price_step(quotes, l1["last_price"])
    if not quotes.empty:
        quotes = quotes.quantile([0.01, 0.99])
    return _with_room(price_y_range(quotes, l1["last_price"]), step)


PRICE_AXIS_ROOM = 0.08
"""The share of its span a price axis is widened by on each side."""


def _price_step(*series: pd.Series | np.ndarray | None) -> float:
    """The smallest gap between two different prices in *series*, or ``0.0``."""
    parts = [np.asarray(s, dtype=float) for s in series if s is not None]
    prices = np.unique(np.concatenate(parts)) if parts else np.empty(0)
    gaps = np.diff(prices[np.isfinite(prices)])
    return float(gaps.min()) if gaps.size else 0.0


def _with_room(
    span: tuple[float, float] | None, step: float = 0.0
) -> tuple[float, float] | None:
    """Widen the price range *span* so that a line at its edge is off the frame.

    Each side gains :data:`PRICE_AXIS_ROOM` of the span, and at least half of
    *step*, the smallest price gap in the data: on a market one tick wide the
    bid and the ask then sit a quarter of the way in from the frame.  A span
    of no length gains half a percent of the price.  ``None`` stays ``None``.
    """
    if span is None:
        return None
    low, high = span
    room = max((high - low) * PRICE_AXIS_ROOM, 0.5 * step)
    if room <= 0:
        room = abs(high) * 0.005 or 1.0
    return low - room, high + room


def _held_segments(
    timestamp: pd.Series, values: np.ndarray
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """*values* as level lines: each held to the next time, with a break at each change.

    A price drawn as steps has a vertical line at every change.  When it
    moves back and forth between two prices, those lines cover the plot.
    Here a change is a break (a ``NaT`` time and a ``NaN`` value) in place of
    the vertical line, so only the level lines are drawn.
    """
    stamps = pd.DatetimeIndex(timestamp)
    times = stamps.as_unit("ns").asi8
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return stamps, values
    changed = np.flatnonzero(
        (values[1:] != values[:-1]) & ~(np.isnan(values[1:]) & np.isnan(values[:-1]))
    )
    at = np.repeat(changed + 1, 2)
    out_times = np.insert(times, at, np.repeat(times[changed + 1], 2))
    out_values = np.insert(values, at, np.repeat(values[changed], 2))
    breaks = changed + 1 + 2 * np.arange(len(changed)) + 1
    out_times[breaks] = pd.NaT.value
    out_values[breaks] = np.nan
    held = pd.DatetimeIndex(out_times.astype("datetime64[ns]"))
    if stamps.tz is not None:
        held = held.tz_localize("UTC").tz_convert(stamps.tz)
    return held, out_values


def _clipped_quotes(payload: Mapping[str, Any]) -> pd.DataFrame:
    """Where the quote lines of an L1 payload leave its ``y_range``.

    One row for each time a best bid or best ask moves from inside the range
    to outside it (or starts outside): ``timestamp``, ``side`` (``"bid"`` or
    ``"ask"``) and ``edge`` (``"high"`` or ``"low"``, the edge it left by).
    """
    rows = []
    y_range = payload.get("y_range")
    if y_range is not None:
        low, high = y_range
        stamps = pd.Series(payload["timestamp"]).reset_index(drop=True)
        for side in ("bid", "ask"):
            price = np.asarray(payload[f"best_{side}_price"], dtype=float)
            for edge, outside in (("high", price > high), ("low", price < low)):
                starts = outside & ~np.r_[False, outside[:-1]]
                rows.append(
                    pd.DataFrame(
                        {"timestamp": stamps[starts], "side": side, "edge": edge}
                    )
                )
    if not rows:
        return pd.DataFrame({"timestamp": [], "side": [], "edge": []})
    return pd.concat(rows).sort_values("timestamp", kind="stable", ignore_index=True)


def _obi_strip(
    timestamp: pd.Series, obi: np.ndarray, columns: int | None = SERIES_BINS
) -> dict[str, Any]:
    """The touch OBI as two stepped strips split at zero, one value per time.

    ``above`` holds the OBI where it is positive and ``below`` where it is
    negative, so a renderer can fill them in two colours.  At each time one
    of the two is zero.

    A series of more than *columns* rows is reduced to *columns* equal time
    steps.  Each step holds the mean of the OBI over the step, weighted by
    how long each value stood, and ``averaged`` is true.  A step with no
    readable OBI is zero.  A shorter series, or ``columns=None``, comes back
    row for row.  ``label`` is the legend text; it says when the fill is a
    mean.  A renderer that fills one bar per row runs out of memory on a
    long depth summary.
    """
    times = pd.DatetimeIndex(timestamp).as_unit("ns")
    x = times.asi8.astype(np.float64)
    obi = np.asarray(obi, dtype=float)
    averaged = False
    if columns is not None and len(x) > columns and x[-1] > x[0]:
        averaged = True
        held = np.diff(x)
        readable = np.isfinite(obi[:-1])
        area = np.concatenate(
            [[0.0], np.cumsum(np.where(readable, obi[:-1], 0.0) * held)]
        )
        time = np.concatenate([[0.0], np.cumsum(np.where(readable, held, 0.0))])
        edges = np.linspace(x[0], x[-1], columns + 1)
        step_area = np.diff(np.interp(edges, x, area))
        step_time = np.diff(np.interp(edges, x, time))
        mean = np.divide(
            step_area, step_time, out=np.zeros(columns), where=step_time > 0
        )
        obi = np.clip(np.append(mean, mean[-1]), -1.0, 1.0)
        times = pd.DatetimeIndex(edges.astype(np.int64), tz="UTC").tz_convert(times.tz)
    return {
        "timestamp": times,
        "above": np.fmax(obi, 0.0),
        "below": np.fmin(obi, 0.0),
        "averaged": averaged,
        "label": "OBI, best quotes (mean per time step)"
        if averaged
        else "OBI, best quotes",
    }


def _book_signals_y_range(
    bid: np.ndarray, ask: np.ndarray
) -> tuple[float, float] | None:
    """The price axis for the book signals: the bulk of the quotes.

    *bid* and *ask* are the best quotes, ``NaN`` where they cannot be read.
    The range runs from the bids' 0.5th percentile to the asks' 99.5th,
    widened on each side by half its own length, and never past the lowest
    bid or the highest ask.  A few far quotes from a book that is still
    filling are then left outside and do not flatten the price line; a
    series with no such quotes keeps its full range.
    """
    bid = bid[np.isfinite(bid)]
    ask = ask[np.isfinite(ask)]
    if not len(bid) or not len(ask):
        return None
    low, high = float(np.quantile(bid, 0.005)), float(np.quantile(ask, 0.995))
    reach = 0.5 * (high - low)
    return max(float(bid.min()), low - reach), min(float(ask.max()), high + reach)


def _past_axis(
    timestamp: pd.Series,
    bid: np.ndarray,
    ask: np.ndarray,
    y_range: tuple[float, float] | None,
) -> dict[str, pd.DatetimeIndex]:
    """The times at which a best quote lies outside *y_range*.

    ``above`` holds the times with a best ask over the range and ``below``
    those with a best bid under it.  A renderer marks them at the edge of
    the price axis.
    """
    times = pd.DatetimeIndex(timestamp)
    if y_range is None:
        return {"above": times[:0], "below": times[:0]}
    low, high = y_range
    with np.errstate(invalid="ignore"):
        return {"above": times[ask > high], "below": times[bid < low]}


def stepped_band(
    timestamp: pd.Series | pd.DatetimeIndex, low: np.ndarray, high: np.ndarray
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """The outline of the band between two stepped series, as closed shapes.

    *low* and *high* each hold from their row's time to the next row's.
    The result is the ``(times, values)`` of one outline per run of rows
    where both are finite, the runs separated by a ``NaT`` and a ``NaN``.
    Plotly (``fill="toself"``) and Bokeh (``patch``) fill each shape on
    its own, so the fill does not run across a gap in the quotes as their
    fills between two lines do.
    """
    times = pd.DatetimeIndex(timestamp)
    x = times.as_unit("ns").asi8
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    held = np.isfinite(low) & np.isfinite(high)
    until = np.append(x[1:], x[-1:])
    starts = np.flatnonzero(held & ~np.append(False, held[:-1]))
    ends = np.flatnonzero(held & ~np.append(held[1:], False)) + 1
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for a, b in zip(starts, ends, strict=True):
        along = np.column_stack([x[a:b], until[a:b]]).ravel()
        xs += [along, along[::-1], np.array([pd.NaT.value])]
        ys += [
            np.repeat(high[a:b], 2),
            np.repeat(low[a:b], 2)[::-1],
            np.array([np.nan]),
        ]
    if not xs:
        return times[:0], np.empty(0)
    outline = pd.DatetimeIndex(np.concatenate(xs).astype("datetime64[ns]"))
    if times.tz is not None:
        outline = outline.tz_localize("UTC").tz_convert(times.tz)
    return outline, np.concatenate(ys)


def prepare_book_signals_data(
    depth_summary: pd.DataFrame,
    *,
    levels: int = 5,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Predictive touch signals: micro-price vs mid, plus order-book imbalance.

    Reads the touch (best bid/ask price and size) and the bps depth-bin volume
    columns from *depth_summary* and derives, per timestamp, the plain mid, the
    size-weighted micro-price (:func:`~ob_analytics.depth.micro_price`), the
    touch OBI and the cumulative-depth OBI over *levels*
    (:func:`~ob_analytics.depth.book_imbalance`).  *levels* is clamped to the
    depth bins actually present so a summary with fewer bins does not raise.
    A quote that cannot be read as a price
    (:func:`~ob_analytics.depth.readable_quotes`) has no mid of either kind,
    no spread, and no part in the price range: an empty side is a price of
    0, which would stretch the axis down to zero.

    ``y_range`` is the price range to show, the bulk of the readable quotes:
    from the bids' 0.5th percentile to the asks' 99.5th, widened on each
    side by half its own length, and never past the lowest bid or the
    highest ask.  ``y_axis`` is that range with a margin, for the axis
    limits.  ``past_axis`` holds the times at which
    a kept quote lies outside ``y_range``, for a mark at the axis edge.

    A long series is thinned to *time_bins* time steps by
    :func:`thin_positions`; ``None`` keeps every row.  The payload's
    ``thinned`` says how many rows were kept.  ``obi_strip`` is the touch
    OBI as two stepped fills, one above zero and one below, with one value
    per time: over *time_bins* rows it is the mean per time step.  It is
    made from every row, before the thinning.
    """
    resolve_level("book_signals", level)
    start_time, end_time = _default_start_end(depth_summary, start_time, end_time)
    win = depth_summary[
        (depth_summary["timestamp"] >= start_time)
        & (depth_summary["timestamp"] <= end_time)
    ]

    mid = _readable_mid(win)
    readable = ~np.isnan(mid)
    bid = np.where(readable, win["best_bid_price"].to_numpy(dtype=float), np.nan)
    ask = np.where(readable, win["best_ask_price"].to_numpy(dtype=float), np.nan)

    levels = imbalance_levels(win, levels)

    micro = micro_price(win).to_numpy(dtype=float)
    obi = book_imbalance(win, levels=1).to_numpy(dtype=float)
    obi_depth = book_imbalance(win, levels=levels).to_numpy(dtype=float)

    y_range = _book_signals_y_range(bid, ask)
    payload = {
        "timestamp": win["timestamp"].reset_index(drop=True),
        "obi_strip": _obi_strip(win["timestamp"], obi, time_bins),
        "best_bid_price": bid,
        "best_ask_price": ask,
        "mid": mid,
        "microprice": micro,
        "obi": obi,
        "obi_depth": obi_depth,
        "levels": levels,
        "y_range": y_range,
        "y_axis": padded_range(y_range),
    }
    payload = thin_payload(payload, time_bins)
    payload["past_axis"] = _past_axis(
        payload["timestamp"],
        payload["best_bid_price"],
        payload["best_ask_price"],
        y_range,
    )
    return payload


def _plain_number(value: float, digits: int | None = None) -> str:
    """*value* written out in full, with no exponent and no trailing zeros.

    A comma goes between thousands: ``1,500``, ``0.0025``.

    With *digits*, rounded to that many significant figures first.
    """
    if not math.isfinite(value):
        return str(value)
    if digits is not None:
        value = float(f"{value:.{digits}g}")
    text = np.format_float_positional(float(value), unique=True, trim="-")
    whole, dot, decimals = text.partition(".")
    sign = "-" if whole.startswith("-") else ""
    return f"{sign}{int(whole.lstrip('-') or 0):,}{dot}{decimals}"


def _nice_step(span: float, ticks: int = 4) -> float:
    """A round step (1, 2 or 5 times a power of ten) that cuts *span* into about *ticks*."""
    if not span > 0:
        return 1.0
    raw = span / ticks
    power = 10 ** math.floor(math.log10(raw))
    return next(m * power for m in (1, 2, 5, 10) if m * power >= raw)


def _log_ticks(lo: float, hi: float) -> tuple[list[float], list[str]]:
    """Ticks for a log axis from ``10**lo`` to ``10**hi``, with plain labels.

    One tick per power of ten; when the range holds fewer than two, the 2s
    and 5s between them too; and when it holds fewer than two of those,
    round steps between its ends.
    """
    decades = range(math.floor(lo), math.ceil(hi) + 1)
    values = [10.0**d for d in decades]
    if sum(lo <= math.log10(v) <= hi for v in values) < 2:
        values = [m * 10.0**d for d in decades for m in (1, 2, 5)]
    inside = [v for v in values if lo - 1e-9 <= math.log10(v) <= hi + 1e-9]
    if len(inside) < 2:
        first, last = 10.0**lo, 10.0**hi
        step = _nice_step(last - first, 3)
        start = math.ceil(first / step) * step
        inside = [float(f"{v:.12g}") for v in np.arange(start, last + step / 2, step)]
    return inside, [_plain_number(v, 6) for v in inside]


def _horizon_text(step: pd.Timedelta) -> str:
    """*step* in words, in milliseconds below a second: ``"100 ms"``, ``"5 s"``."""
    if step < pd.Timedelta("1s"):
        return f"{_plain_number(step.total_seconds() * 1e3, 3)} ms"
    if step.total_seconds() != int(step.total_seconds()):
        return f"{_plain_number(step.total_seconds(), 3)} s"
    return _duration_text(step)


def prepare_mid_response_data(
    trades: pd.DataFrame,
    depth_summary: pd.DataFrame,
    *,
    level: Level | str | None = _UNSET,
    horizons: str | pd.Timedelta | Sequence[str | pd.Timedelta] | None = None,
    min_trades: int | None = None,
) -> dict[str, Any]:
    """Mid response: the mean move of the mid price after buys and after sells.

    The moves come from :func:`~ob_analytics.analytics.mid_response`, at
    each of *horizons* (``None`` takes its default waits), in basis points
    of the mid before the trade.  Each side is drawn as its mean move at
    each horizon, with a band of 1.96 standard errors either side (a 95%
    interval for the mean).  The horizons are drawn evenly spaced, in
    order, not to scale.

    The payload holds ``x`` (the position of each horizon), ``x_labels``
    (each horizon in words), ``sides`` (one dict per side: ``side``,
    ``label``, ``mean``, ``low`` and ``high``, in bps, one value per
    horizon), ``y_range``, ``notice`` (the mean move of each side at the
    longest horizon, in one sentence) and ``too_few``.  With fewer than
    *min_trades* trades measured at the shortest horizon (default
    :data:`MIN_TRADES`; taker orders when the trades name them),
    ``too_few`` says so and the face draws that message in place of the
    chart.
    """
    from ob_analytics.analytics import mid_response

    resolve_level("mid_response", level)
    min_trades = MIN_TRADES if min_trades is None else min_trades
    payload: dict[str, Any] = {
        "x": None,
        "x_labels": [],
        "sides": [],
        "y_range": None,
        "notice": "",
        "too_few": "",
    }
    if trades.empty:
        payload["too_few"] = _too_few_trades(0, min_trades, "the mid response")
        return payload
    kwargs = {} if horizons is None else {"horizons": horizons}
    moves = mid_response(trades, depth_summary, **kwargs)
    count, one, many = _trade_count(moves) or ("n_trades", "trade", "trades")
    steps = pd.TimedeltaIndex(moves["horizon"].unique())
    measured = int(moves.loc[moves["horizon"] == steps[0], count].sum())
    if measured < min_trades:
        if measured == 0:
            payload["too_few"] = (
                "No trades to draw.\nNo trade has a quote before it and one "
                "after the shortest wait."
            )
        else:
            payload["too_few"] = (
                f"Too few {many} to draw.\n{measured:,} "
                f"{one if measured == 1 else many}; the mid "
                f"response needs {min_trades:,}."
            )
        return payload
    sides = []
    for side, verb in (("buy", "buys"), ("sell", "sells")):
        rows = moves[moves["direction"] == side]
        mean = rows["mid_move_bps"].to_numpy(dtype=np.float64)
        half = 1.96 * rows["mid_move_bps_sem"].to_numpy(dtype=np.float64)
        n = int(rows[count].max())
        sides.append(
            {
                "side": side,
                "label": f"after {verb} ({n:,} {one if n == 1 else many})",
                "mean": mean,
                "low": mean - half,
                "high": mean + half,
            }
        )
    edges = np.concatenate(
        [np.r_[0.0], *[np.r_[d["low"], d["high"], d["mean"]] for d in sides]]
    )
    edges = edges[np.isfinite(edges)]
    lo, hi = float(edges.min()), float(edges.max())
    pad = 0.1 * (hi - lo) if hi > lo else 1.0
    last = _horizon_text(steps[-1])
    words = []
    for d, verb in zip(sides, ("a buy", "a sell")):
        value = d["mean"][-1]
        if not np.isfinite(value):
            words.append(f"after {verb} it was not measured")
            continue
        value = round(float(value), 1)
        if value == 0:
            words.append(f"after {verb} it moved less than 0.05 bps")
            continue
        way = "rose" if value > 0 else "fell"
        words.append(f"after {verb} it {way} {abs(value):.1f} bps")
    payload.update(
        x=np.arange(len(steps), dtype=np.float64),
        x_labels=[_horizon_text(step) for step in steps],
        sides=sides,
        y_range=(lo - pad, hi + pad),
        notice=f"Mean mid move {last} after the trade: {'; '.join(words)}.",
    )
    return payload


def _too_few_trades(count: int, needed: int, what: str) -> str:
    """The card text of a trade face with *count* trades, when *what* needs *needed*."""
    if count == 0:
        return "No trades to draw.\nNo trade in this window."
    return f"Too few trades to draw.\n{count:,} trades; {what} needs {needed:,}."


TRADE_SIZE_BINS = 30
"""How many bars the trade-size distribution draws on each side."""

TRADE_SIZE_LOW_QUANTILE = 0.01
"""The share of the smallest trades the trade-size axis starts above, so a few
tiny trades do not stretch it across many powers of ten."""


def prepare_trade_size_data(
    trades: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    level: Level | str | None = _UNSET,
    size_bins: int = TRADE_SIZE_BINS,
    min_trades: int | None = None,
) -> dict[str, Any]:
    """Trade-size distribution: how many trades fell in each size range, by side.

    Trade sizes are heavy-tailed, so the bins are of equal width in the
    logarithm of the size, and the axis is drawn in powers of ten with the
    sizes written out in full, in the instrument's units whether the trades
    hold integer lots or display sizes.  The axis starts at the size of the
    smallest 1% of trades (:data:`TRADE_SIZE_LOW_QUANTILE`), so a few one-lot
    trades do not stretch it.  That start is the size of a real trade, so
    no more than 1% of trades fall below it; they are left out, and
    ``notice`` says how many.  When every trade has the same size, the axis
    spans 0.05 powers of ten either side of it.  Buys are drawn above the zero line and sells
    below it, so the two distributions can be compared bar by bar.  A trade
    of size zero is left out, since zero has no logarithm.  A trade
    with no aggressor side gets one from the tick rule
    (:func:`~ob_analytics.trade_sign.resolve_direction`).

    The payload holds ``size_edges`` (the *size_bins* + 1 bin edges, in the
    instrument's units), ``buy_counts`` and ``sell_counts`` (trades per bin),
    ``x_ticks`` / ``x_tick_labels`` (tick sizes and their plain labels),
    ``y_ticks`` / ``y_tick_labels`` (count positions, sells negative, and
    their labels without a sign), ``y_range``, ``x_range`` (the first and
    last edge with half a bin of room beyond each, so no bar touches the
    frame), ``notice`` and ``too_few``.
    With fewer than *min_trades* trades (default :data:`MIN_TRADES`),
    ``too_few`` says so and the face draws that message in place of the bars.
    """
    resolve_level("trade_size", level)
    start_time, end_time = _default_start_end(trades, start_time, end_time)
    win = trades[
        (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
    ]
    win = win[win["volume"] > 0]
    min_trades = MIN_TRADES if min_trades is None else min_trades
    sizes = size_scale(trades, "trade_size")
    payload: dict[str, Any] = {
        "size_edges": None,
        "buy_counts": None,
        "sell_counts": None,
        "x_ticks": [],
        "x_tick_labels": [],
        "y_ticks": [],
        "y_tick_labels": [],
        "notice": None,
        "too_few": "",
    }
    if len(win) < min_trades:
        payload["too_few"] = _too_few_trades(len(win), min_trades, "the distribution")
        return payload
    win = resolve_direction(win, sign_method=None, quotes=None, context="trade_size")
    size = np.log10(win["volume"].to_numpy(dtype=float) / sizes)
    lo = float(np.quantile(size, TRADE_SIZE_LOW_QUANTILE, method="lower"))
    hi = float(size.max())
    if not hi > lo:
        lo, hi = lo - 0.05, hi + 0.05
    edges = np.linspace(lo, hi, size_bins + 1)
    margin = (hi - lo) / size_bins / 2
    below = int((size < lo).sum())
    shown = size >= lo
    buy = (win["direction"] == "buy").to_numpy()
    sell = (win["direction"] == "sell").to_numpy()
    buy_counts = np.histogram(size[buy & shown], edges)[0]
    sell_counts = np.histogram(size[sell & shown], edges)[0]
    peak = int(max(buy_counts.max(initial=0), sell_counts.max(initial=0), 1))
    step = max(1, int(_nice_step(peak, 3)))
    up = np.arange(0, peak + step, step)
    y_ticks = [-int(v) for v in up[:0:-1]] + [int(v) for v in up]
    x_ticks, x_labels = _log_ticks(lo, hi)
    if below:
        payload["notice"] = (
            f"{below:,} {'trade' if below == 1 else 'trades'} smaller than "
            f"{_plain_number(10**lo, 2)} left out."
        )
    payload.update(
        size_edges=10.0**edges,
        buy_counts=buy_counts,
        sell_counts=sell_counts,
        x_ticks=x_ticks,
        x_tick_labels=x_labels,
        y_ticks=y_ticks,
        y_tick_labels=[f"{abs(v):,}" for v in y_ticks],
        y_range=(-peak * 1.1, peak * 1.1),
        x_range=(10.0 ** (lo - margin), 10.0 ** (hi + margin)),
    )
    return payload


def prepare_volume_profile_data(
    trades: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    level: Level | str | None = _UNSET,
    price_bins: int = 50,
    min_trades: int = 1,
) -> dict[str, Any]:
    """Volume profile: the size traded at each price, buys and sells stacked.

    The bins come from :func:`~ob_analytics.bars.volume_profile`, which cuts
    the traded price range into at most *price_bins* bins, each a whole
    number of price steps.  The payload holds ``profile`` (that table, with
    ``price_mid``, the middle of the prices a bin holds, and ``price_last``,
    the highest of them), ``bin_height`` (the width of a bin in price),
    ``y_range`` and ``too_few``.  A bar is drawn ``bin_height`` tall and
    centred on ``price_mid``, so the bar of a bin that holds one price is
    centred on that price.  ``y_range`` is at least ten bins tall, so one or
    two bars do not fill the panel, and does not go below zero.  With fewer
    than *min_trades* trades (by default, none), ``too_few`` says so and the
    face draws that message in place of the bars.
    """
    from ob_analytics._utils import price_scale
    from ob_analytics.bars import _price_step, volume_profile

    resolve_level("volume_profile", level)
    start_time, end_time = _default_start_end(trades, start_time, end_time)
    win = trades[
        (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
    ]
    if len(win) < min_trades:
        return {
            "profile": None,
            "bin_height": None,
            "y_range": None,
            "too_few": (_too_few_trades(len(win), min_trades, "the profile")),
        }
    profile = volume_profile(win, price_bins=price_bins)
    step = _price_step(win, win["price"].to_numpy(dtype=np.float64)) / price_scale(
        win, "volume_profile"
    )
    height = float(profile["price_high"].iloc[0] - profile["price_low"].iloc[0])
    profile["price_last"] = profile["price_high"] - step
    profile["price_mid"] = (profile["price_low"] + profile["price_last"]) / 2
    lo = float(profile["price_low"].iloc[0]) - step / 2
    hi = float(profile["price_high"].iloc[-1]) - step / 2
    spare = max(0.0, 10 * height - (hi - lo)) / 2
    low, high = (lo - spare) - 0.02 * (hi - lo), (hi + spare) + 0.02 * (hi - lo)
    return {
        "profile": profile,
        "bin_height": height,
        "y_range": (max(low, min(lo, 0.0)), high),
        "too_few": "",
    }


MIN_BIN_ORDERS = 30
"""The fewest ended orders a placement-distance bin of the order outcome
needs before its bar is drawn at full strength; a bar of fewer is faded."""


_ABOVE_ZERO = float(np.nextafter(0.0, 1.0))
"""The smallest distance above 0: the upper edge of the bin that holds only 0."""


def _distance_label(low: float, high: float) -> str:
    """The x label of one placement-distance bin, in basis points.

    A bin holds distances from *low* up to, but not including, *high*.  The
    bin that holds only 0 is labelled ``0``, and the bin that starts just
    above 0 says so.
    """
    if low == 0.0 and high == _ABOVE_ZERO:
        return "0"
    if low == _ABOVE_ZERO:
        return "> 0" if np.isinf(high) else f"> 0 to {_plain_number(high, 6)}"
    if np.isinf(low):
        return f"< {_plain_number(high, 6)}"
    if np.isinf(high):
        return f"\u2265 {_plain_number(low, 6)}"
    return f"{_plain_number(low, 6)} to {_plain_number(high, 6)}"


def _round_cuts(values: np.ndarray, bins: int) -> np.ndarray:
    """Up to ``bins - 1`` round edges that cut *values* into bins of similar size.

    Each edge is the place where an equal share of *values* would fall,
    rounded to two significant figures.  Edges that round to the same number
    merge, and an edge at or beyond the smallest or largest value is dropped,
    so there can be fewer.
    """
    if values.size == 0 or bins < 2:
        return np.empty(0)
    cuts = np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1])
    rounded = np.unique([float(f"{cut:.2g}") for cut in cuts])
    return rounded[(rounded > values.min()) & (rounded < values.max())]


def _distance_edges(distance: np.ndarray, bins: int) -> np.ndarray:
    """The edges between the placement-distance bins of the order outcome face.

    A distance of exactly 0 (the order joined the touch) gets a bin of its
    own, so it is never mixed with orders placed behind the touch or with
    orders that improved it.  The other bins are shared between the two
    sides of 0 by how many orders each side holds, and cut by
    :func:`_round_cuts`.
    """
    below, above = distance[distance < 0], distance[distance > 0]
    spare = max(int(bins) - int((distance == 0).any()), 0)
    sides = int(below.size > 0) + int(above.size > 0)
    if sides == 2:
        share = below.size / (below.size + above.size)
        n_below = min(max(round(spare * share), 1), max(spare - 1, 1))
        n_above = max(spare - n_below, 1)
    else:
        n_below = n_above = max(spare, 1)
    return np.r_[
        _round_cuts(below, n_below), 0.0, _ABOVE_ZERO, _round_cuts(above, n_above)
    ]


def prepare_order_outcome_data(
    events: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    *,
    level: Level | str | None = _UNSET,
    distance_bins: int | Sequence[float] = 10,
    min_bin_orders: int = MIN_BIN_ORDERS,
    lifecycles: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """L3 (MBO) order outcome: how often orders filled, by placement distance.

    Takes every order placed in the window whose life has ended, from
    :func:`~ob_analytics.book.order_lifecycles`, and groups it by placement
    distance (``aggressiveness_bps``: the distance from the best price on
    its own side at placement, positive when it improved the touch) with
    :func:`~ob_analytics.book.fill_rate_by_distance`.  Each bar is one
    distance bin: the share of its orders that filled in full, with the
    share that filled in part stacked on top.  The rest were cancelled.
    Orders still resting when the data ended are left out, and so is every
    order a capture closed only because it stopped: their outcome is not
    known.

    When *distance_bins* is an int of three or more it is the most bins to
    draw.  Orders that joined the touch (a distance of exactly 0) get a bar
    of their own, labelled ``0``.  The other bars are shared between the
    orders placed behind the touch and those that improved it, by how many
    orders each side holds.  Their edges are cut where each bar would hold the same
    number of orders and then rounded to two significant figures, so the
    bars do not hold equal numbers: many orders share one distance, a
    whole number of ticks from the touch.  A sequence gives the edges
    themselves, and an int below three leaves no room for a bar at 0:
    :func:`~ob_analytics.book.fill_rate_by_distance` takes both as they
    are.

    The payload holds ``bins`` (the
    :func:`~ob_analytics.book.fill_rate_by_distance` table, with ``label``,
    the bin's x label, ``filled_pct`` and ``partial_pct``, the two shares in
    percent, and ``thin``, whether the bin holds fewer than *min_bin_orders*
    orders), ``min_bin_orders``, ``touch_at`` (the x position of the bin
    edge at a distance of 0, between two bars, or ``None`` when no edge is
    at 0 or the touch has a bar of its own), ``notice`` and ``too_few``.
    A thin bar is
    drawn faded, and every bar is labelled with its number of orders, so a
    high rate from a few orders is not over-read.  With fewer than
    *min_bin_orders* orders in all, ``too_few`` says so and the face draws
    that message in place of the bars.

    *lifecycles* is ``order_lifecycles(events)`` when the caller already has
    it; ``None`` (the default) builds it here.
    """
    from ob_analytics.book import fill_rate_by_distance

    resolve_level("order_outcome", level)
    start_time, end_time = _default_start_end(events, start_time, end_time)
    life = _lifecycles_of(events, lifecycles)
    placed = life[(life["placed_ts"] >= start_time) & (life["placed_ts"] <= end_time)]
    own_touch_bin = False
    if isinstance(distance_bins, (int, np.integer)) and distance_bins >= 3:
        own_touch_bin = True
        ended = placed["outcome"].isin(("filled", "partial", "cancelled"))
        distance = placed.loc[ended, "aggressiveness_bps"].to_numpy(dtype=np.float64)
        distance_bins = _distance_edges(
            distance[np.isfinite(distance)], int(distance_bins)
        ).tolist()
    bins = fill_rate_by_distance(placed, distance_bins=distance_bins)
    total = int(bins["n_orders"].sum())
    payload: dict[str, Any] = {
        "bins": None,
        "min_bin_orders": min_bin_orders,
        "touch_at": None,
        "notice": None,
        "too_few": "",
    }
    if total < min_bin_orders:
        payload["too_few"] = (
            f"Too few orders to draw.\n{total:,} orders ended in this window; "
            f"the fill rates need {min_bin_orders:,}."
        )
        return payload
    bins = bins[bins["n_orders"] > 0].reset_index(drop=True)
    bins["label"] = [
        _distance_label(lo, hi)
        for lo, hi in zip(bins["distance_low"], bins["distance_high"], strict=True)
    ]
    bins["filled_pct"] = 100 * bins["fill_rate"]
    bins["partial_pct"] = 100 * bins["partial_rate"]
    bins["thin"] = bins["n_orders"] < min_bin_orders
    at_touch = np.flatnonzero(bins["distance_low"].to_numpy() == 0)
    if at_touch.size and not own_touch_bin:
        payload["touch_at"] = float(at_touch[0]) - 0.5
    if bins["thin"].any():
        payload["notice"] = (
            f"Faded bars hold fewer than {min_bin_orders} orders, too few to "
            "read a rate from."
        )
    payload["bins"] = bins
    return payload


def prepare_trade_tape_l3_data(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    spread: pd.DataFrame | None = None,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
    *,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """L3 (MBO) signed-lollipop trade tape with maker resting spans.

    The L2 tape shows each execution as a signed lollipop (stem from the mid to
    the price, marker sized by volume, coloured by aggressor side).  The L3 face
    keeps those lollipops and adds, for every execution, the life of the *maker*
    order it consumed: a thin horizontal span from that order's creation to the
    fill, drawn at the maker's price -- the L3 differentiator, revealing how long
    the resting liquidity behind each trade had waited.  The maker times come
    from :func:`~ob_analytics.analytics.maker_resting_times`.

    Trade prices are **never** quantile-clipped: the y-axis is
    padded to the data extent within the time window, so spike prints stay fully
    visible.  Pass explicit *price_from*/*price_to* only to crop deliberately.

    A long tape is thinned to *time_bins* time steps (:func:`thin_points`).
    A trade is kept when its lollipop is the largest of its side on its spot
    of the screen, or when its maker span is the largest of its side among
    the spans that start, end and sit on the same spots.  The mid line keeps
    its lowest and highest value in each step.  ``None`` keeps every trade.
    The payload's ``thinned`` says how many trades were kept, and ``dense``
    is true when the tape was thinned, so the spans are drawn fainter.
    The mid line breaks where the gap between two trades is much longer than
    usual, as while a market is closed (:func:`break_at_gaps`).
    """
    from ob_analytics.analytics import maker_resting_times

    start_time, end_time = _default_start_end(trades, start_time, end_time)
    tr = maker_resting_times(
        events,
        trades[(trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)],
    )

    if not tr.empty:
        if price_from is not None:
            tr = tr[tr["price"] >= price_from]
        if price_to is not None:
            tr = tr[tr["price"] <= price_to]

    tr = tr.reset_index(drop=True)

    mid_line = _trade_tape_mid(tr, spread)
    tr["mid"] = mid_line["mid"].to_numpy()
    tr["marker_area"] = lollipop_marker_areas(tr["volume"])

    y_range = padded_range(
        price_y_range(tr["price"], mid_line["mid"]) if not tr.empty else None
    )

    tr, tape_thinned = _thin_trade_tape_l3(tr, time_bins)
    mid_line, mid_thinned = thin_frame(
        mid_line.sort_values("timestamp", kind="stable"),
        "timestamp",
        ["mid"],
        time_bins,
        what="mid-line points",
    )
    mid_line = break_at_gaps(mid_line)
    thinned = join_thinned(tape_thinned, mid_thinned)
    buys = tr[tr["direction"] == "buy"]
    sells = tr[tr["direction"] == "sell"]
    return {
        "buys": buys,
        "sells": sells,
        "lolli_buys": buys,
        "lolli_sells": sells,
        "mid_line": mid_line,
        "dense": tape_thinned is not None,
        "y_range": y_range,
        "thinned": thinned,
    }


def _thin_trade_tape_l3(
    tr: pd.DataFrame, time_bins: int | None
) -> tuple[pd.DataFrame, Thinned | None]:
    """Keep the trades whose lollipop or maker span shows on the screen.

    *tr* has a plain range index.  See :func:`prepare_trade_tape_l3_data`.
    """
    lollipops, by_lollipop = thin_points(
        tr, y="price", by=["direction"], size="volume", bins=time_bins
    )
    spans, by_span = thin_points(
        tr,
        x="created_ts",
        x_end="timestamp",
        y="price",
        by=["direction"],
        size="volume",
        bins=time_bins,
    )
    if by_lollipop is None or by_span is None:
        return tr, None
    kept = tr.loc[lollipops.index.union(spans.index)]
    return kept, Thinned(
        len(kept), len(tr), by_lollipop.bins, kind="points", what="trades"
    )


def prepare_cancellations_l3_data(
    events: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    age_floor_s: float | None = None,
    tick_size: float | None = None,
    distance_cap_bps: float = 1_000.0,
    bins: int = 30,
    *,
    lifecycles: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Per-order cancellations: cancelled orders counted by age and placement.

    The L3 (MBO) counterpart to the ``cancellations`` volume map.  Where the L2
    map aggregates cancelled *volume* over price and time, this counts the
    cancelled orders, one grid per side, by ``age_s`` (the seconds an order
    rested between creation and deletion) and by where it was placed against
    the best price on its own side.

    Cancellations are deleted *cancelled-limit* orders, matching the L2 face.
    The table comes from :func:`~ob_analytics.analytics.cancelled_orders`;
    this step keeps the orders cancelled inside the window.

    Both measures come in whole steps and span several powers of ten.  An age
    is a whole number of steps of the data's clock: the step is
    *age_floor_s*, or with ``None`` (the default) the finest unit, from one
    nanosecond to one second, that every timestamp of *events* is a whole
    number of.  A placement is a whole number of ticks: the tick is
    *tick_size*, or with ``None`` the ``tick_size`` on the ``attrs`` of
    *events*, or without one the smallest gap between two prices of the
    cancelled orders.  The cells hold whole steps and grow evenly on a log
    scale, about *bins* of them along each axis, so no cell falls between
    two steps.

    A log scale has no place for zero, so an age of less than one clock step
    and a placement at the touch each get a cell of their own.  Orders placed
    inside the spread (they improved the best price) are counted above the
    touch row and orders placed behind the touch below it, each on its own
    log scale away from the touch.  *distance_cap_bps* leaves out orders
    placed further than that from the touch: they are priced against a
    near-empty book, not resting depth.

    ``bids`` and ``asks`` hold the orders of each side, with ``age_s``,
    ``distance_from_touch`` (the placement in basis points, without its
    sign), ``age_steps`` (the age in clock steps) and ``ticks_from_touch``
    (the placement in ticks, positive inside the spread and negative behind
    the touch).

    Both sides share one grid, so the two panels compare cell for cell.
    ``age_edges`` are the column edges in seconds, for a log axis, and
    ``distance_edges`` the row edges, for a plain axis on which zero is the
    middle of the touch row.  ``age_ticks``, ``age_tick_labels``,
    ``distance_ticks`` and ``distance_tick_labels`` are the ticks of each
    axis: the tick of the first age column reads "<" and the clock step when
    that column holds the ages under one step, and the placement ticks are
    in basis points with a plus inside the spread and a minus behind the
    touch.  ``age_cells`` and ``distance_cells`` name each column and row,
    ``touch_band`` is the two edges of the touch row and ``distance_label``
    the title of the placement axis.  ``bid_counts``, ``ask_counts`` and
    ``counts`` (both sides together) are the counts, one row per placement
    cell and one column per age cell, ``NaN`` where a cell holds no order,
    and ``count_range`` is the range the colours span.  All are ``None``
    when no order is left to count.

    *lifecycles* is ``order_lifecycles(events)`` when the caller already has
    it; ``None`` (the default) builds it here.
    """
    from ob_analytics.analytics import cancelled_orders

    start_time, end_time = _default_start_end(events, start_time, end_time)
    cancels = cancelled_orders(events, lifecycles=lifecycles).dropna(
        subset=["distance_bps"]
    )
    cancels = cancels[
        (cancels["timestamp"] >= start_time)
        & (cancels["timestamp"] <= end_time)
        & (cancels["age_s"] >= 0)
    ].copy()
    cancels["distance_from_touch"] = cancels["distance_bps"].abs()
    cancels = cancels[cancels["distance_from_touch"] <= distance_cap_bps]

    step_s = (
        float(age_floor_s)
        if age_floor_s is not None
        else _clock_step_s(events["timestamp"])
    )
    price = cancels["price"].to_numpy(dtype=float)
    tick = float(tick_size) if tick_size is not None else _price_tick(events, price)
    signed_bps = cancels["distance_bps"].to_numpy(dtype=float)
    side = np.where(cancels["direction"] == "bid", 1.0, -1.0)
    best = price / (1.0 + side * signed_bps / 1e4)
    cancels["age_steps"] = _whole_steps(cancels["age_s"], step_s)
    cancels["ticks_from_touch"] = np.rint(signed_bps / 1e4 * best / tick).astype(
        np.int64
    )
    tick_bps = float(np.median(tick / best * 1e4)) if len(cancels) else 0.0

    bids = cancels[cancels["direction"] == "bid"]
    asks = cancels[cancels["direction"] == "ask"]
    return {
        "bids": bids,
        "asks": asks,
        **_cancel_density(bids, asks, bins, step_s=step_s, tick_bps=tick_bps),
    }


def _clock_step_s(timestamps: pd.Series) -> float:
    """The step of the clock that wrote *timestamps*, in seconds.

    The largest of one second, one millisecond, one microsecond and the
    other powers of ten down to one nanosecond that every timestamp is a
    whole number of.  One nanosecond when there is no timestamp.
    """
    stamps = pd.Series(timestamps).dropna()
    if stamps.empty:
        return 1e-9
    nanos = epoch_ns(stamps)
    for power in range(9, 0, -1):
        if not (nanos % 10**power).any():
            return 10.0 ** (power - 9)
    return 1e-9


def _whole_steps(seconds: pd.Series, step_s: float) -> np.ndarray:
    """How many whole steps of *step_s* each of *seconds* holds."""
    steps = seconds.to_numpy(dtype=float) / step_s
    return np.floor(steps + 1e-6).astype(np.int64)


def _price_tick(frame: pd.DataFrame, prices: np.ndarray) -> float:
    """The price step of *prices*, in their own units.

    One for integer ticks; the ``tick_size`` on the ``attrs`` of *frame* for
    display prices when it has one.  Otherwise the smallest gap between two
    of *prices*, or, for a single price, a ten-thousandth of its size.
    """
    if np.issubdtype(np.asarray(prices).dtype, np.integer):
        return 1.0
    tick = frame.attrs.get("tick_size")
    if tick is not None and float(tick) > 0:
        return float(tick)
    prices = np.asarray(prices, dtype=float)
    distinct = np.unique(prices[np.isfinite(prices)])
    distinct = np.unique([float(f"{p:.12g}") for p in distinct])
    gaps = np.diff(distinct)
    if gaps.size:
        return float(gaps.min())
    size = abs(float(distinct[0])) if distinct.size else 0.0
    return 10.0 ** (math.floor(math.log10(size)) - 4) if size > 0 else 1.0


def seconds_label(seconds: float) -> str:
    """*seconds* in the largest of s, ms, µs and ns that keeps it at one or more."""
    units = (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6))
    unit, size = next(
        (pair for pair in units if seconds >= pair[1] * (1 - 1e-9)), ("ns", 1e-9)
    )
    value = float(f"{seconds / size:.3g}")
    text = f"{value:,.0f}" if value >= 1000 else _plain_number(value)
    return f"{text} {unit}"


def _whole_step_bounds(lowest: int, highest: int, bins: int) -> np.ndarray:
    """Where cells of whole steps start, from *lowest* to *highest* steps.

    At most *bins* cells, growing evenly on a log scale.  Cell ``i`` holds
    the steps from ``bounds[i]`` to ``bounds[i + 1] - 1``, so every cell holds
    a whole number of steps and no cell falls between two steps.
    """
    spaced = np.geomspace(float(lowest), float(highest) + 1.0, int(bins) + 1)
    bounds = np.unique(np.rint(spaced).astype(np.int64))
    bounds[0], bounds[-1] = lowest, highest + 1
    return bounds


def _decades(low: float, high: float, most: int = 6) -> list[float]:
    """The powers of ten from *low* to *high*, thinned evenly to at most *most*."""
    if not (low > 0 and high >= low):
        return []
    first = math.ceil(math.log10(low) - 1e-9)
    last = math.floor(math.log10(high) + 1e-9)
    powers = list(range(first, last + 1))
    stride = max(1, -(-len(powers) // most))
    return [10.0**p for p in powers[::stride]]


def _age_axis(steps: np.ndarray, step_s: float, bins: int) -> dict[str, Any]:
    """The age axis of the cancellations grid, for ages of *steps* clock steps.

    ``edges`` are the cell edges in seconds, for a log axis.  ``column`` is
    the cell of each age.  ``cells`` names each cell, ``ticks`` and
    ``tick_labels`` are the axis ticks.  Ages of no whole step share the
    first cell, named and labelled as less than one step.  When the shortest
    age of one step or more is longer than one step, an empty cell (named
    ``""``) sets the first cell apart from the rest.
    """
    positive = steps[steps > 0]
    has_zero = bool((steps == 0).any())
    if positive.size:
        bounds = _whole_step_bounds(int(positive.min()), int(positive.max()), bins)
        edges = (bounds - 0.5) * step_s
        cell = float(np.log10(edges[-1] / edges[0])) / (len(bounds) - 1)
    else:
        bounds = np.array([1], dtype=np.int64)
        edges = np.array([0.5 * step_s])
        cell = 1.0
    cells = [
        seconds_label(low * step_s)
        if high == low
        else f"{seconds_label(low * step_s)} to {seconds_label(high * step_s)}"
        for low, high in zip(bounds[:-1], bounds[1:] - 1, strict=True)
    ]
    ticks = _decades(float(bounds[0]) * step_s, float(bounds[-1] - 1) * step_s)
    if not ticks and positive.size:
        ticks = sorted({float(bounds[0]) * step_s, float(bounds[-1] - 1) * step_s})
    tick_labels = [seconds_label(t) for t in ticks]
    column = np.searchsorted(bounds, steps, side="right") - 1
    if has_zero:
        apart = positive.size > 0 and int(bounds[0]) > 1
        gap = cell / 2 if apart else 0.0
        first = math.log10(edges[0])
        floor_edges = 10.0 ** np.array([first - gap - cell, first - gap])
        lead = 2 if apart else 1
        edges = np.concatenate([floor_edges[:lead], edges])
        cells = [f"less than {seconds_label(step_s)}", ""][:lead] + cells
        column = np.where(steps == 0, 0, column + lead)
        floor_tick = float(np.sqrt(floor_edges[0] * floor_edges[1]))
        span = math.log10(edges[-1] / edges[0])
        kept = [
            (t, label)
            for t, label in zip(ticks, tick_labels, strict=True)
            if math.log10(t / floor_tick) > 0.09 * span
        ]
        ticks = [floor_tick] + [t for t, _ in kept]
        tick_labels = [f"< {seconds_label(step_s)}"] + [label for _, label in kept]
    return {
        "edges": edges,
        "column": column,
        "cells": cells,
        "ticks": ticks,
        "tick_labels": tick_labels,
    }


def _distance_axis(ticks: np.ndarray, tick_bps: float, bins: int) -> dict[str, Any]:
    """The placement axis of the cancellations grid, for placements of *ticks*.

    *ticks* is positive inside the spread, zero at the touch and negative
    behind it.  The rows run from the furthest behind the touch at the
    bottom, through the row of the touch, to the furthest inside the spread
    at the top.  ``edges`` are the row edges on a plain axis: zero is the
    middle of the touch row, and each side of it is a log scale of the ticks
    from the touch.  ``row`` is the row of each placement.  ``cells`` names
    each row, ``ticks`` and ``tick_labels`` are the axis ticks, in basis
    points with a plus inside the spread and a minus behind the touch.
    ``touch_band`` is the edges of the touch row.
    """
    behind_reach = int(-ticks.min()) if ticks.size and ticks.min() < 0 else 0
    inside_reach = int(ticks.max()) if ticks.size and ticks.max() > 0 else 0
    reach = max(behind_reach, inside_reach)
    bounds = _whole_step_bounds(1, max(reach, 1), bins)
    height = float(np.log10(2 * bounds[-1] - 1)) / (len(bounds) - 1)
    half = height / 2

    def rows_of(zone_reach: int) -> int:
        if zone_reach == 0:
            return 0
        return int(np.searchsorted(bounds, zone_reach, side="right"))

    def position(count: float) -> float:
        return half + math.log10(2 * count)

    behind, inside = rows_of(behind_reach), rows_of(inside_reach)
    behind_edges = -(half + np.log10(2.0 * bounds[: behind + 1] - 1))[::-1]
    inside_edges = half + np.log10(2.0 * bounds[: inside + 1] - 1)
    edges = np.concatenate(
        [
            behind_edges if behind else np.array([-half]),
            inside_edges if inside else np.array([half]),
        ]
    )

    def name(low: int, high: int, where: str) -> str:
        if high == low:
            count = "1 tick" if low == 1 else f"{low:,} ticks"
            bps = _plain_number(low * tick_bps, 3)
        else:
            count = f"{low:,} to {high:,} ticks"
            bps = (
                f"{_plain_number(low * tick_bps, 3)} to "
                f"{_plain_number(high * tick_bps, 3)}"
            )
        return f"{count} {where} ({bps} bps)"

    def names(zone_rows: int, where: str) -> list[str]:
        return [
            name(int(bounds[i]), int(bounds[i + 1] - 1), where)
            for i in range(zone_rows)
        ]

    cells = (
        names(behind, "behind the touch")[::-1]
        + ["at the touch"]
        + names(inside, "inside the spread")
    )
    step = np.searchsorted(bounds, np.abs(ticks), side="right") - 1
    row = np.where(
        ticks == 0, behind, np.where(ticks < 0, behind - 1 - step, behind + 1 + step)
    )

    def zone_ticks(zone_rows: int, sign: int) -> list[tuple[float, str]]:
        if zone_rows == 0 or not tick_bps > 0:
            return []
        last = int(bounds[zone_rows] - 1)
        marks = _decades(tick_bps, last * tick_bps, most=5)
        if len(marks) < 2:
            marks = sorted({float(f"{tick_bps:.2g}"), float(f"{last * tick_bps:.2g}")})
        prefix = "+" if sign > 0 else "−"
        return [
            (sign * position(max(mark / tick_bps, 0.5)), prefix + _plain_number(mark))
            for mark in marks
        ]

    marks = sorted(
        zone_ticks(behind, -1) + [(0.0, "0")] + zone_ticks(inside, 1),
        key=lambda mark: mark[0],
    )
    return {
        "edges": edges,
        "row": row,
        "cells": cells,
        "ticks": [at for at, _ in marks],
        "tick_labels": [label for _, label in marks],
        "touch_band": (-half, half),
    }


def _cancel_density(
    bids: pd.DataFrame,
    asks: pd.DataFrame,
    bins: int,
    *,
    step_s: float,
    tick_bps: float,
) -> dict[str, Any]:
    """Count the cancelled orders in a grid of age by placement from the touch.

    Both sides share the grid, so the two panels compare cell for cell.  The
    orders carry ``age_steps`` (the age in clock steps of *step_s* seconds)
    and ``ticks_from_touch`` (the placement in ticks of about *tick_bps*
    basis points each).  Every cell holds whole steps: see
    :func:`_age_axis` and :func:`_distance_axis`.

    ``age_edges`` are the column edges in seconds, for a log axis, and
    ``distance_edges`` the row edges, for a plain axis.  ``age_ticks``,
    ``age_tick_labels``, ``distance_ticks`` and ``distance_tick_labels`` are
    the ticks of each axis; the tick of the first age column reads "<" and
    the clock step when that column holds the ages under one clock step.
    ``age_cells`` and ``distance_cells`` name each column and row.
    ``touch_band`` is the two edges of the row of orders placed at the
    touch, and ``distance_label`` the title of the placement axis.
    ``bid_counts``, ``ask_counts`` and ``counts`` (both sides together) are
    the counts, one row per placement cell and one column per age cell,
    ``NaN`` where a cell holds no order.  ``count_range`` is the smallest and
    largest count of any cell of the three grids, the range the colours
    span.  All are ``None`` when no order is left to count.
    """
    keys = (
        "age_edges",
        "distance_edges",
        "age_ticks",
        "age_tick_labels",
        "distance_ticks",
        "distance_tick_labels",
        "age_cells",
        "distance_cells",
        "touch_band",
        "distance_label",
        "bid_counts",
        "ask_counts",
        "counts",
        "count_range",
    )
    both = pd.concat([bids, asks], ignore_index=True)
    if both.empty:
        return dict.fromkeys(keys)

    age = _age_axis(both["age_steps"].to_numpy(dtype=np.int64), step_s, bins)
    distance = _distance_axis(
        both["ticks_from_touch"].to_numpy(dtype=np.int64), tick_bps, bins
    )
    n_rows, n_columns = len(distance["cells"]), len(age["cells"])
    is_bid = np.arange(len(both)) < len(bids)

    def grid(mask: np.ndarray) -> np.ndarray:
        """The counts of the orders in *mask*, placement rows by age columns."""
        cell = distance["row"][mask] * n_columns + age["column"][mask]
        counts = np.bincount(cell, minlength=n_rows * n_columns)
        return counts.reshape(n_rows, n_columns).astype(float)

    bid, ask = grid(is_bid), grid(~is_bid)
    total = bid + ask
    return {
        "age_edges": age["edges"],
        "distance_edges": distance["edges"],
        "age_ticks": age["ticks"],
        "age_tick_labels": age["tick_labels"],
        "distance_ticks": distance["ticks"],
        "distance_tick_labels": distance["tick_labels"],
        "age_cells": age["cells"],
        "distance_cells": distance["cells"],
        "touch_band": distance["touch_band"],
        "distance_label": (
            "Placed from the touch (bps, log each way)\n"
            "+ inside the spread, − behind the touch; "
            f"1 tick ≈ {_plain_number(tick_bps, 2)} bps"
        ),
        "bid_counts": np.where(bid == 0, np.nan, bid),
        "ask_counts": np.where(ask == 0, np.nan, ask),
        "counts": np.where(total == 0, np.nan, total),
        "count_range": (1.0, float(total.max())),
    }


def _book_side(side: pd.DataFrame, *, ascending: bool, per_order: bool) -> pd.DataFrame:
    """Best-first side frame with stacking bounds + cumulative liquidity.

    *ascending* is the price sort that places the touch first (asks ascending,
    bids descending).  ``per_order=False`` sums every order at a price into one
    row (L2 / MBP); ``per_order=True`` keeps each order with within-level
    ``seg_lo``/``seg_hi`` stacking bounds (L3 / MBO).  Within a level the
    largest order comes first, so it starts at the axis: one large order
    reads as one long segment, and many small ones as a run of short ones.
    """
    cols = ["price", "volume", "liquidity", "seg_lo", "seg_hi"]
    if side.empty:
        return pd.DataFrame(columns=cols)

    price = side["price"].to_numpy()
    volume = side["volume"].to_numpy()
    by_price = price if ascending else -price
    order = (
        np.lexsort((-volume, by_price))
        if per_order
        else np.argsort(by_price, kind="stable")
    )
    price, volume = price[order], volume[order]
    starts = np.flatnonzero(np.r_[True, price[1:] != price[:-1]])
    if per_order:
        level = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(price)]))
        seg_hi = pd.Series(volume).groupby(level).cumsum().to_numpy()
        out = pd.DataFrame(
            {
                "price": price,
                "volume": volume,
                "seg_lo": seg_hi - volume,
                "seg_hi": seg_hi,
            }
        )
    else:
        level_volume = np.add.reduceat(volume, starts)
        out = pd.DataFrame(
            {
                "price": price[starts],
                "volume": level_volume,
                "seg_lo": np.zeros(len(level_volume)),
                "seg_hi": level_volume.copy(),
            }
        )
    out["liquidity"] = out["volume"].cumsum()
    return out


def _high_volume_prices(
    side: pd.DataFrame, q: float = 0.99, max_n: int = 3
) -> pd.Series:
    """Up to *max_n* prices whose *level* volume is at or above the *q* quantile.

    Volume is aggregated per price first, so a per-order (L3) side does not emit
    one guide line per order row -- only the genuinely heavy levels, capped at
    *max_n* so the snapshot never drowns under full-height guides.
    """
    if side.empty:
        return pd.Series(dtype=float)
    agg = side.groupby("price", as_index=False)["volume"].sum()
    hot = agg[agg["volume"] >= agg["volume"].quantile(q)]
    return hot.sort_values("volume", ascending=False)["price"].head(max_n)


def _window_levels(side: pd.DataFrame, top_n: int | None) -> pd.DataFrame:
    """Keep the rows of a best-first side at its *top_n* nearest price levels.

    Counts distinct price *levels*, not order rows, so an L3 side keeps every
    order resting at the kept levels.  Windowing to the touch is what keeps the
    ladder's bars tall enough that per-order separators stay legible.
    """
    if top_n is None or side.empty:
        return side
    keep = side["price"].drop_duplicates().head(top_n)
    return side[side["price"].isin(keep)]


def book_mid(bids: pd.DataFrame, asks: pd.DataFrame) -> float | None:
    """Midprice between the best bid and best ask, or ``None`` if there is none.

    The touch is the highest bid and the lowest ask.  The book has no mid when
    it fails :func:`~ob_analytics.depth.readable_quotes`: a side is empty, or
    the book is crossed.  A locked book, bid equal to ask, has a mid.  Every
    backend draws this as the ladder's mid line, and the replay sets its price
    range around it.
    """
    touch = pd.DataFrame(
        {
            "best_bid_price": [bids["price"].max() if len(bids) else 0.0],
            "best_ask_price": [asks["price"].min() if len(asks) else 0.0],
        }
    )
    mid = float(_readable_mid(touch)[0])
    return None if math.isnan(mid) else mid


def book_bar_thickness(*sides: pd.DataFrame) -> float:
    """Smallest positive gap between distinct prices across *sides*.

    The ``book_snapshot`` payload's ``bar_thickness`` (price units), which
    every backend draws the ladder's bars from; windowing to the touch keeps this gap roughly the tick
    size, so bars stay tall and contiguous.
    """
    arrays = [s["price"].to_numpy() for s in sides if not s.empty]
    if not arrays:
        return 1.0
    uniq = np.unique(np.concatenate(arrays))
    diffs = np.diff(uniq)
    diffs = diffs[diffs > 0]
    return float(np.min(diffs)) if diffs.size else 1.0


def check_book_payload_level(data: dict[str, Any], *, per_order: bool) -> None:
    """Reject a book payload whose resolution contradicts the renderer's level.

    :func:`prepare_book_snapshot_data` stamps its payload with the
    ``per_order`` flag it was built at.  An L3 renderer fed an aggregated L2
    payload (or vice versa) would otherwise silently draw the wrong
    resolution -- e.g. L2 bars dressed with L3's white separators.  Both
    backends call this from their ``book_snapshot`` / ``depth_chart``
    renderers; payloads without the flag are left unchecked.
    """
    payload_per_order = data.get("per_order")
    if payload_per_order is None or bool(payload_per_order) is per_order:
        return
    want, got = ("L3", "L2") if per_order else ("L2", "L3")
    raise ConfigError(
        f"{want} renderer received an {got} book payload "
        f"(per_order={payload_per_order}); pass per_order={per_order} to "
        f"prepare.book_snapshot, or render at level={got}."
    )


def prepare_book_snapshot_data(
    order_book: BookSnapshot,
    show_quantiles: bool = False,
    top_n: int | None = 40,
    *,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare an order-book snapshot at one resolution.

    Feeds both the ``book_snapshot`` ladder and the ``depth_chart`` curve
    (see :func:`prepare_depth_chart_data`).  ``level`` is required:
    ``level="L2"`` collapses each price level to one row (Market-By-Price);
    ``level="L3"`` keeps every order as its own row with within-level stacking
    bounds (Market-By-Order).

    ``top_n`` windows each side to its *N* nearest price levels (``None`` =
    whole book); the default keeps the touch region where bars stay tall enough
    that per-order separators read.  ``show_quantiles`` overlays up to three
    heavy-level guide lines per side and is off by default.

    The book is drawn as it is given.  For the L2 face, a book from
    :func:`~ob_analytics.depth.price_level_snapshots` reads the depth table
    and is never crossed.  For the L3 face, a per-order book from
    :func:`~ob_analytics.book.order_book` can be crossed; to draw a
    clean ``best_bid < best_ask`` ladder from it, pass the book
    ``order_book(..., uncross=True)`` returns.

    Returns ``bids``/``asks`` frames ordered best-first with columns ``price,
    volume, liquidity, seg_lo, seg_hi`` (sizes in the instrument's units),
    the same rows in rising price order as ``bid_curve``/``ask_curve`` for the
    depth curve, the ``mid`` (see :func:`book_mid`), the ladder's
    ``bar_thickness`` (see :func:`book_bar_thickness`), high-volume
    ``*_quantiles`` price marks, ``timestamp``, and the ``per_order`` flag
    (``True`` at L3).
    """
    per_order = resolve_level("book_snapshot", level) is Level.L3
    return _book_snapshot(order_book, per_order, show_quantiles, top_n)


def _book_snapshot(
    order_book: BookSnapshot,
    per_order: bool,
    show_quantiles: bool,
    top_n: int | None,
) -> dict[str, Any]:
    """The book snapshot payload, at a level already checked."""
    bid_side = _window_levels(
        _book_side(order_book.bids, ascending=False, per_order=per_order), top_n
    )
    ask_side = _window_levels(
        _book_side(order_book.asks, ascending=True, per_order=per_order), top_n
    )

    bid_quantiles = pd.Series(dtype=float)
    ask_quantiles = pd.Series(dtype=float)
    if show_quantiles:
        bid_quantiles = _high_volume_prices(bid_side)
        ask_quantiles = _high_volume_prices(ask_side)

    timestamp = pd.to_datetime(order_book.timestamp, unit="s", utc=True)

    return {
        "bids": bid_side,
        "asks": ask_side,
        "bid_quantiles": bid_quantiles,
        "ask_quantiles": ask_quantiles,
        "bid_curve": bid_side.sort_values("price", kind="stable"),
        "ask_curve": ask_side.sort_values("price", kind="stable"),
        "mid": book_mid(bid_side, ask_side),
        "bar_thickness": book_bar_thickness(bid_side, ask_side),
        "show_quantiles": show_quantiles,
        "per_order": per_order,
        "timestamp": timestamp,
    }


def prepare_depth_chart_data(
    order_book: BookSnapshot,
    *,
    level: Level | str | None = _UNSET,
    **options: Any,
) -> dict[str, Any]:
    """Prepare a depth chart: the payload of :func:`prepare_book_snapshot_data`.

    The depth chart draws the same book as the book snapshot, as a cumulative
    curve, so it takes the same arguments.
    """
    resolve_level("depth_chart", level)
    return prepare_book_snapshot_data(order_book, level=level, **options)


def _replay_price_range(
    books: list[BookSnapshot], price_levels: int
) -> tuple[float, float] | None:
    """One price range for every frame of a replay, or ``None`` if none has two sides.

    It covers the path of the mid, widened on each side by the median distance
    from the mid to the *price_levels*-th price level of the further side.  So
    a typical frame shows about *price_levels* price levels per side, and the
    range does not move while the replay plays.

    A frame with both sides but no mid (see :func:`book_mid`), such as a
    crossed book, adds its best bid and best ask to the path in place of a
    mid, with the distance measured from each side's best price.  So the range still shows
    the orders that cross, and a replay in which every frame is crossed still
    has a range.
    """
    two_sided = [b for b in books if not (b.bids.empty or b.asks.empty)]
    levels = [
        (
            np.unique(book.bids["price"].to_numpy())[::-1],
            np.unique(book.asks["price"].to_numpy()),
        )
        for book in two_sided
    ]
    mids = _readable_mid(
        pd.DataFrame(
            {
                "best_bid_price": [float(bid[0]) for bid, _ in levels],
                "best_ask_price": [float(ask[0]) for _, ask in levels],
            }
        )
    )
    path: list[float] = []
    reach: list[float] = []
    for (bid_prices, ask_prices), mid in zip(levels, mids, strict=True):
        best_bid, best_ask = float(bid_prices[0]), float(ask_prices[0])
        far_bid = float(bid_prices[min(price_levels, bid_prices.size) - 1])
        far_ask = float(ask_prices[min(price_levels, ask_prices.size) - 1])
        if math.isnan(mid):
            path.extend((best_ask, best_bid))
            reach.append(max(best_bid - far_bid, far_ask - best_ask))
        else:
            path.append(float(mid))
            reach.append(max(mid - far_bid, far_ask - mid))
    if not path:
        return None
    half = float(np.median(reach))
    return min(path) - half, max(path) + half


def _rows_between(side: pd.DataFrame, low: float, high: float) -> pd.DataFrame:
    """The rows of *side* priced from *low* to *high*, both included."""
    price = side["price"].to_numpy()
    return side.iloc[np.flatnonzero((price >= low) & (price <= high))]


def prepare_book_replay_data(
    depth: pd.DataFrame | None = None,
    trades: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    interval: str | timedelta = "1s",
    max_frames: int = 600,
    price_levels: int = 20,
    speeds: tuple[float, ...] = (1, 5, 20),
    uncross: bool = True,
    *,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare the book at one instant per *interval*, for a replay.

    Each frame is a :func:`prepare_book_snapshot_data` payload, so a replay
    frame draws exactly as a ``book_snapshot`` does at that instant.

    ``level="L2"`` replays *depth* with
    :func:`~ob_analytics.depth.price_level_snapshots`: one bar per price level,
    and a touch equal to the depth summary's at every frame.  ``level="L3"``
    rebuilds the book from *events* at each frame, as
    :func:`~ob_analytics.book.order_book` does: one segment per order.  The
    events are read once for all the frames.

    Both faces show the book with stale crossed orders removed.  The L2 face
    gets this from the depth table, replayed as the depth summary replays it:
    of two crossed price levels, the one updated less recently is left out.
    The L3 face gets it from ``uncross=True``, the default here, which applies
    the same rule order by order.  The two faces
    then show the same market, and the trades sit around the mid on both.
    Pass ``uncross=False`` to replay the faithful L3 book instead; on a diff
    feed with stale orders, its touch can sit far from the trades.

    Every frame keeps the same price range: the path of the mid, widened so a
    typical frame shows about *price_levels* price levels per side.  A crossed
    frame has no mid; it adds its best bid and best ask to the path instead,
    so a faithful replay still shows the orders that cross.  Each frame holds
    every price level inside that range, so a bar leaves the plot only when
    its price level leaves the book or the range.

    Parameters
    ----------
    depth : pandas.DataFrame, optional
        The depth table.  Required at L2.
    trades : pandas.DataFrame, optional
        The trades table; the replay shows every trade between the first and
        last frame.  ``None`` shows none.
    events : pandas.DataFrame, optional
        The events table, classified (it needs the ``type`` column).  Required
        at L3.
    start_time, end_time : pandas.Timestamp, optional
        The first and last frame.  Default to the first and last timestamp of
        the table the face replays.
    interval : str or datetime.timedelta
        The time between frames, as a pandas offset string or a duration.
    max_frames : int
        The most frames to build, at least 1.  Each frame is a book snapshot
        held in the payload and in the figure, so this caps their size.  When
        *interval* would need more, the interval is widened to fit, and a
        warning says so.
    price_levels : int
        About how many price levels per side a typical frame shows; it sets
        the width of the price range.
    speeds : tuple of float
        The playback speeds offered, as multiples of real time; each gets a
        play button.  A frame is shown for *interval* divided by the speed, so
        a speed is smooth only when that is short (about 50 ms or less) and
        steps visibly otherwise.  The fastest speeds run a little slower than
        stated, by the time the browser takes to draw each frame.
    uncross : bool
        L3 only: evict crossed resting orders before the price range is
        chosen, as ``order_book(uncross=True)`` does.  ``True`` by default, to
        match the L2 face; the L2 face is uncrossed by the depth table and
        ignores it.
    level : Level or str
        ``"L2"`` for the L2 face, ``"L3"`` for the L3 face.  Required.

    Returns
    -------
    dict
        ``snapshots`` (one book-snapshot payload per frame, in time order),
        ``price_range`` (the ``(low, high)`` price range every frame shares,
        or ``None`` when no frame has both sides), ``interval`` (the time
        between frames, as a :class:`pandas.Timedelta`), ``speeds``,
        ``trades`` (``timestamp``, ``price``, ``volume`` and ``direction``,
        from the first frame to the last), ``per_order`` (``True`` at L3),
        ``bar_thickness`` (one bar thickness for every frame, the smallest of
        the frames' :func:`book_bar_thickness`), ``size_max`` (the longest
        bar of any frame, so every frame shares one size axis) and
        ``view_range`` (``price_range`` widened by a bar thickness each side,
        so the bars at its edges are drawn whole; ``None`` with it).

    Raises
    ------
    ConfigError
        If *level* is left out or is not L2 or L3, the table the face replays
        is missing or empty, *interval* is not
        positive, *max_frames* or *price_levels* is less than 1, *speeds* is
        empty or holds a speed that is not positive, or *end_time* is before
        *start_time*.
    """
    face = resolve_level("book_replay", level)
    per_order = face is Level.L3
    step = pd.Timedelta(interval)
    if step <= pd.Timedelta(0):
        raise ConfigError(f"The replay interval must be positive, got {interval!r}.")
    if max_frames < 1 or price_levels < 1:
        raise ConfigError(
            "A book replay needs max_frames and price_levels of at least 1, got "
            f"{max_frames} and {price_levels}."
        )
    if not speeds or any(speed <= 0 for speed in speeds):
        raise ConfigError(
            f"A book replay needs one or more positive speeds, got {speeds!r}."
        )
    table, name = (events, "events") if per_order else (depth, "depth")
    if table is None or table.empty:
        raise ConfigError(
            f"The {face} book replay needs the {name} table, and it is "
            f"{'missing' if table is None else 'empty'}."
        )
    start_time, end_time = _default_start_end(table, start_time, end_time)
    span = pd.Timestamp(end_time) - pd.Timestamp(start_time)
    if span < pd.Timedelta(0):
        raise ConfigError(
            f"The replay ends ({end_time}) before it starts ({start_time})."
        )
    needed = span // step + 1
    if needed > max_frames:
        widened = span / max(max_frames - 1, 1)
        warnings.warn(
            f"A replay of {span} at one frame per {step} needs {needed} frames, "
            f"more than max_frames={max_frames}; using one frame per {widened} "
            "instead.",
            UserWarning,
            stacklevel=2,
        )
        step = widened
    instants = (
        pd.DatetimeIndex([start_time])
        if max_frames == 1
        else pd.date_range(start_time, end_time, freq=step)
    )

    if per_order:
        from ob_analytics.book import _order_books

        books = _order_books(table, instants, uncross=uncross)
    else:
        books = price_level_snapshots(table, times=instants)

    price_range = _replay_price_range(books, price_levels)
    if price_range is not None:
        low, high = price_range
        books = [
            replace(
                book,
                bids=_rows_between(book.bids, low, high),
                asks=_rows_between(book.asks, low, high),
            )
            for book in books
        ]

    if trades is None:
        shown = pd.DataFrame(columns=["timestamp", "price", "volume", "direction"])
    else:
        validate_columns(
            trades,
            {"timestamp", "price", "volume", "direction"},
            "prepare_book_replay_data",
        )
        in_range = trades["timestamp"].between(instants[0], instants[-1])
        shown = trades.loc[
            in_range, ["timestamp", "price", "volume", "direction"]
        ].sort_values("timestamp", kind="stable")

    snapshots = [
        _book_snapshot(book, per_order, show_quantiles=False, top_n=None)
        for book in books
    ]
    thickness = min((s["bar_thickness"] for s in snapshots), default=1.0)
    size_max = max(
        (
            float(side["seg_hi"].max())
            for s in snapshots
            for side in (s["bids"], s["asks"])
            if not side.empty
        ),
        default=1.0,
    )
    return {
        "snapshots": snapshots,
        "price_range": price_range,
        "bar_thickness": thickness,
        "size_max": size_max,
        "view_range": None
        if price_range is None
        else (price_range[0] - thickness, price_range[1] + thickness),
        "interval": step,
        "speeds": tuple(speeds),
        "trades": shown.reset_index(drop=True),
        "per_order": per_order,
    }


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


def _volume_axis(low: float, high: float) -> tuple[list[float], list[str]]:
    """Round ticks from *low* (at or below zero) to *high*, labelled without a sign."""
    step = _nice_step(high - low, 8)
    ticks = [
        k * step for k in range(math.ceil(low / step), math.floor(high / step) + 1)
    ]
    return ticks, [f"{abs(t):,.10g}" for t in ticks]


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
    if largest > 0:
        room = 0.05 * largest
        y_range = (-max(max_bid, 0.0) - room, max(max_ask, 0.0) + room)
        y_ticks, y_tick_text = _volume_axis(*y_range)

    notice = ""
    if len(index):
        clock = "%H:%M:%S" if span < pd.Timedelta("1D") else "%Y-%m-%d %H:%M"
        notice = (
            f"{start_time.strftime(clock)} to {end_time.strftime(clock)} "
            f"({_span_text(span)}), averaged over steps of {_duration_text(step)}."
        )
        if band_note:
            notice = f"{notice} {band_note}"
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


def _span_text(span: pd.Timedelta) -> str:
    """*span* in words, rounded: ``"40 s"``, ``"25 min"``, ``"6.5 h"``."""
    seconds = span.total_seconds()
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _bin_text(bps: np.ndarray, i: int) -> str:
    """Bin *i* of the depth bins reaching *bps*, in words: ``"25 to 50 bps"``."""
    low = int(bps[i - 1]) if i > 0 else 0
    return f"{low} to {int(bps[i])} bps"


def _book_shape_notice(
    span: pd.Timedelta, bps: np.ndarray, bid: np.ndarray, ask: np.ndarray
) -> str:
    """The book-shape notice: how long it averages over and where most volume rests."""
    bid_peak, ask_peak = int(np.argmax(bid)), int(np.argmax(ask))
    if bid_peak == ask_peak:
        where = f"most volume on each side rests {_bin_text(bps, bid_peak)} out"
    else:
        where = (
            f"most bids rest {_bin_text(bps, bid_peak)} out, most asks "
            f"{_bin_text(bps, ask_peak)}"
        )
    return f"Average over {_span_text(span)}, weighted by time; {where}."


def _held_window(
    depth_summary: pd.DataFrame, start_time: pd.Timestamp, end_time: pd.Timestamp
) -> pd.DataFrame:
    """The rows of *depth_summary* that held from *start_time* to *end_time*.

    The row in force at *start_time* is stamped there, and the last row is
    repeated at *end_time*, so each row counts for the time it held inside
    the window.
    """
    stamps = depth_summary["timestamp"]
    held = depth_summary[stamps <= start_time].tail(1).assign(timestamp=start_time)
    inside = depth_summary[(stamps > start_time) & (stamps <= end_time)]
    rows = pd.concat([held, inside])
    window = pd.concat([rows, rows.tail(1).assign(timestamp=end_time)])
    window.attrs = dict(depth_summary.attrs)
    return window.reset_index(drop=True)


def prepare_book_shape_data(
    depth_summary: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    *,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare the book shape: the average resting volume at each distance from the touch.

    The volumes come from :func:`~ob_analytics.depth.book_shape`, averaged
    over the time from *start_time* to *end_time* and weighted by how long
    each state of the book held.  The window is cut to the time the summary
    covers, and is the whole summary by default.  Each side's bins are
    measured from the best price on that side.

    The payload holds ``bps`` (how far each bin reaches, the same on both
    sides), ``width`` (each bin's width in bps), ``bid_volume`` and
    ``ask_volume`` (the average volume in each bin, from the touch
    outward), ``x_range``, ``x_ticks`` (signed: bids below zero, asks
    above), ``x_tick_labels`` (the distances, unsigned), ``y_range`` and
    ``notice``.  With no rows in the window, or a book that stayed empty,
    ``too_few`` says so and the face draws that message in place of the
    chart.
    """
    from ob_analytics.depth import book_shape

    resolve_level("book_shape", level)
    payload: dict[str, Any] = {
        "bps": np.array([], dtype=np.int64),
        "width": np.array([], dtype=np.float64),
        "bid_volume": np.array([], dtype=np.float64),
        "ask_volume": np.array([], dtype=np.float64),
        "x_range": None,
        "x_ticks": [],
        "x_tick_labels": [],
        "y_range": None,
        "notice": "",
        "too_few": "",
    }
    if depth_summary.empty:
        payload["too_few"] = "No book shape to draw.\nThe depth summary has no rows."
        return payload
    first, last = depth_summary["timestamp"].min(), depth_summary["timestamp"].max()
    start_time = first if start_time is None else max(start_time, first)
    end_time = last if end_time is None else min(end_time, last)
    if start_time > end_time:
        payload["too_few"] = (
            "No book shape to draw.\nThe depth summary has no rows in this window."
        )
        return payload
    shape = book_shape(_held_window(depth_summary, start_time, end_time))
    bid = shape[shape["side"] == "bid"]
    ask = shape[shape["side"] == "ask"]
    bid_volume = bid["volume"].to_numpy(dtype=np.float64)
    ask_volume = ask["volume"].to_numpy(dtype=np.float64)
    peak = float(np.nanmax(np.r_[bid_volume, ask_volume], initial=0.0))
    if not peak > 0:
        payload["too_few"] = (
            "No book shape to draw.\nNo volume rested in the depth bins in this window."
        )
        return payload
    bps = bid["bps"].to_numpy(dtype=np.int64)
    width = np.diff(np.r_[0, bps]).astype(np.float64)
    edge = float(bps[-1])
    step = _nice_step(edge, ticks=4)
    half = np.arange(0.0, edge + step / 2, step)
    ticks = np.r_[-half[:0:-1], half]
    payload.update(
        bps=bps,
        width=width,
        bid_volume=bid_volume,
        ask_volume=ask_volume,
        x_range=(-edge, edge),
        x_ticks=ticks.tolist(),
        x_tick_labels=[_plain_number(abs(t)) for t in ticks],
        y_range=(0.0, peak * 1.08),
        notice=_book_shape_notice(end_time - start_time, bps, bid_volume, ask_volume),
    )
    return payload


def prepare_events_histogram_data(
    events: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    val: str = "volume",
    bw: float | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
    *,
    tick_size: float | None = None,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare data for an events price/volume histogram.

    ``price_from``/``price_to`` clip the events to a price window before
    binning.  Without it the price face collapses to a single 1px spike: even
    the 1st-99th percentile of a heavy-tailed book still spans the far-from-
    touch cancelled orders, so the caller passes a mid-anchored focus window (the
    same one the depth heatmap uses) to keep the near-touch distribution legible.

    The events are binned here, for every backend: ``edges`` are the bin
    edges, and ``bid_counts`` and ``ask_counts`` the events of each side per
    bin, ``None`` for a side with no events.  ``edges`` is ``None`` when no
    event is left.

    Prices come in whole ticks, so a price bin holds a whole number of
    ticks and its edges lie half a tick outside its lowest and highest
    price: a bin of one tick is centred on its price, and no bin lies below
    zero.  The tick is *tick_size*, or with ``None`` one for integer ticks,
    the ``tick_size`` on the ``attrs`` of *events* for display prices, or
    without one the smallest gap between two prices.  A bin is as many ticks
    as come nearest to *bw*, and at least one; with *bw* ``None`` the bins
    are the fewest ticks that keep the face to 100 bins.  Volumes are binned
    at width *bw*, or a width chosen from the data when *bw* is ``None``;
    see :func:`histogram_edges`.

    ``x_range`` is the range of the value axis: the bins with a little room
    on each side, widened to at least ten bin widths so that a single bin is
    drawn as a bar with room around it, and never below zero.
    """
    resolve_level("events_histogram", level)
    if val not in ("volume", "price"):
        raise ConfigError(f"val must be 'volume' or 'price', got {val!r}")
    start_time, end_time = _default_start_end(events, start_time, end_time)
    filtered = events[
        (events["timestamp"] >= start_time) & (events["timestamp"] <= end_time)
    ]
    if price_from is not None:
        filtered = filtered[filtered["price"] >= price_from]
    if price_to is not None:
        filtered = filtered[filtered["price"] <= price_to]
    edges = None
    x_range = None
    counts: dict[str, np.ndarray | None] = {"bid": None, "ask": None}
    if not filtered.empty:
        values = filtered[val].to_numpy(dtype=float)
        if val == "price":
            tick = (
                float(tick_size)
                if tick_size is not None
                else _price_tick(events, filtered[val].to_numpy())
            )
            edges, index = _whole_tick_bins(values, tick, bw)
        else:
            edges = histogram_edges(values, bw)
            if values.min() >= 0:
                edges[0] = max(edges[0], 0.0)
            index = np.clip(
                np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2
            )
        for direction in counts:
            side = (filtered["direction"] == direction).to_numpy()
            if side.any():
                counts[direction] = np.bincount(index[side], minlength=len(edges) - 1)
        width = float(np.diff(edges).max())
        reach = float(edges[-1] - edges[0])
        spare = max(0.02 * reach, (10 * width - reach) / 2)
        low = float(edges[0]) - spare
        if values.min() >= 0:
            low = max(low, 0.0)
        x_range = (low, float(edges[-1]) + spare)
    return {
        "events": filtered,
        "val": val,
        "bw": bw,
        "edges": edges,
        "bid_counts": counts["bid"],
        "ask_counts": counts["ask"],
        "x_range": x_range,
    }


def _whole_tick_bins(
    prices: np.ndarray, tick: float, bw: float | None, max_bins: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Bins of whole ticks for *prices*: the bin edges and the bin of each price.

    A bin holds as many ticks as come nearest to *bw*, and at least one; with
    *bw* ``None``, or when that would make more than ten times *max_bins*
    bins, the fewest ticks that keep the bins to *max_bins*.  The first edge
    lies half a tick below the lowest price and the last half a tick above
    the highest price of the last bin, so a bin of one tick is centred on its
    price.  An edge that would lie below zero is drawn at zero.
    """
    ticks = np.rint(prices / tick).astype(np.int64)
    lowest = int(ticks.min())
    span = int(ticks.max()) - lowest + 1
    fewest = -(-span // max_bins)
    per_bin = fewest
    if bw is not None and bw > 0:
        per_bin = max(1, round(bw / tick), -(-span // (10 * max_bins)))
    count = -(-span // per_bin)
    edges = (lowest - 0.5 + per_bin * np.arange(count + 1)) * tick
    if lowest >= 0:
        edges[0] = max(edges[0], 0.0)
    return edges, (ticks - lowest) // per_bin


MIN_TRADES = 10
"""The fewest trades a VPIN bucket or a trade-imbalance window needs
before its card draws it.  With only a few trades, one side often takes
all of them, so the value sits at its limit and says little.  When the
table has an ``n_takers`` column, the floor applies to taker orders, since
one taker order that fills many resting orders is many trades but one
decision."""


def _trade_count(table: pd.DataFrame) -> tuple[str, str, str] | None:
    """The column that counts a table's trades, and what a card calls one and many.

    ``n_takers`` (taker orders) when the table has it, else ``n_trades``
    (trades), else ``None``.
    """
    if "n_takers" in table.columns:
        return "n_takers", "taker order", "taker orders"
    if "n_trades" in table.columns:
        return "n_trades", "trade", "trades"
    return None


def prepare_vpin_data(
    vpin_result: VpinResult,
    threshold: float = 0.7,
    *,
    min_trades: int = MIN_TRADES,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare data for a VPIN time-series chart.

    *vpin_result* is what :func:`~ob_analytics.flow_toxicity.vpin` returns.
    Each bucket is drawn as a bar from its ``timestamp_start`` to its
    ``timestamp_end``, so a bar is as wide as the time the bucket took to
    fill and no two bars overlap.  A bucket that filled in a single instant
    has no width, so it is drawn as a thin line.  ``rolling`` is the rolling
    average as a line with a point at each bucket's end, broken where the
    gap between two buckets is much longer than usual
    (:func:`_vpin_rolling_line`).  ``threshold_label`` names
    the *threshold* line in the legend.  The payload's ``note`` says how to
    read the bars and the line, and, when ``bucket_volume="fit"`` sized the
    buckets from the total volume, how big they are.  The gallery shows it
    under the card.

    When the median bucket holds fewer than *min_trades* trades (the
    ``n_trades`` column of :func:`~ob_analytics.flow_toxicity.vpin`), the
    payload's ``too_few`` says so and the face draws that message in place
    of the chart.  Otherwise ``too_few`` is empty.  When the table has an
    ``n_takers`` column, the floor counts taker orders instead of trades,
    and the message says so.
    """
    resolve_level("vpin", level)
    vpin_df = vpin_result.table
    too_few = ""
    count = _trade_count(vpin_df)
    if not vpin_df.empty and count is not None:
        column, one, what = count
        per_bucket = float(vpin_df[column].median())
        if per_bucket < min_trades:
            held = one if per_bucket == 1 else what
            too_few = (
                f"Too few {what} to draw.\nA bucket holds about {per_bucket:g} "
                f"{held}; the chart needs at least {min_trades}."
            )
    reading = (
        f"Each bar spans the time its bucket took to fill. The dashed line at "
        f"{threshold:g} is a rule-of-thumb alert level, not a statistical test."
    )
    if not vpin_df.empty:
        instant = int((vpin_df["timestamp_end"] == vpin_df["timestamp_start"]).sum())
        if instant:
            held = "bucket" if instant == 1 else "buckets"
            reading += (
                f" {instant} {held} filled in a single instant and are drawn as "
                "thin lines; buckets that end at the same instant are drawn on "
                "top of each other."
            )
    return {
        "vpin_df": vpin_df,
        "rolling": _vpin_rolling_line(vpin_df),
        "threshold": threshold,
        "threshold_label": f"Alert level {threshold:g} (rule of thumb)",
        "note": " ".join(filter(None, (_vpin_note(vpin_result), reading))),
        "too_few": too_few,
    }


def _vpin_rolling_line(vpin_df: pd.DataFrame) -> pd.DataFrame | None:
    """The rolling VPIN as a line: ``timestamp`` (a bucket's end) and ``vpin_avg``.

    The line breaks where the gap between the ends of two buckets is much
    longer than usual (:func:`break_at_gaps`).  ``None`` when the table has
    no ``vpin_avg`` column.
    """
    if "vpin_avg" not in vpin_df.columns:
        return None
    line = vpin_df[["timestamp_end", "vpin_avg"]].rename(
        columns={"timestamp_end": "timestamp"}
    )
    return break_at_gaps(line.sort_values("timestamp", kind="stable"))


def _vpin_note(vpin_result: VpinResult) -> str:
    """Say how ``bucket_volume="fit"`` sized the buckets, or return ``""``."""
    rule = vpin_result.bucket_volume_rule
    if not rule.startswith("total/"):
        return ""
    divisor = rule.removeprefix("total/")
    size = vpin_result.bucket_volume
    n_buckets = vpin_result.n_buckets
    return (
        f"Each bucket holds {format_number(size)} of volume: the capture's total ÷ "
        f"{divisor}. The usual size, a day's volume ÷ 50, fills fewer than "
        f"{n_buckets} buckets on this capture."
    )


def prepare_transaction_costs_data(
    costs: pd.DataFrame,
    *,
    window: str = "1min",
    min_trades: int = MIN_TRADES,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Prepare the transaction-cost decomposition for plotting.

    The face shows where a taker's cost went: the effective spread is the
    whole of it, the realized spread is the part the liquidity provider kept,
    and the gap between the two lines is the price impact.  Because they add
    up row by row, drawing them as two lines makes the third readable as the
    band between them, with no third line to follow.

    Per-trade costs are far too noisy to read directly, so they are averaged
    onto *window* by :func:`~ob_analytics.cost.transaction_costs_by_window`,
    weighted by trade size the same way
    :func:`~ob_analytics.cost.cost_summary` weights the session figure.  The
    raw per-trade effective spread is passed through as well, for a faint
    scatter behind the lines that shows the spread of what was averaged.

    Parameters
    ----------
    costs : pandas.DataFrame
        A :func:`~ob_analytics.cost.transaction_costs` frame.
    window : str, optional
        Length of the averaging window, a fixed duration such as ``"1min"``;
        windows count from the Unix epoch.  Default ``"1min"``.
    min_trades : int, optional
        The fewest trades a window must hold for its average to be drawn.
        A window of fewer is a gap in the lines, and ``notice`` says how
        many windows were left out.  When no window holds enough,
        ``too_few`` says so and the face draws that message in place of the
        chart.  Default :data:`MIN_TRADES`.  The cost table names no taker
        orders, so this floor counts trades.
    time_bins : int or None, optional
        The scatter keeps one trade per spot of the screen, in a plot
        *time_bins* columns wide (:func:`thin_points`).  ``None`` keeps every
        trade.

    Returns
    -------
    dict
        ``times`` / ``effective`` / ``realized`` / ``impact`` (the windowed
        series, in basis points, as steps: each window holds its value from
        its start to its end, and a ``NaN`` point breaks the steps where a
        window is missing), ``trade_times`` / ``trade_effective`` (the
        raw per-trade scatter), ``horizon`` (the realized-spread horizon
        the costs were measured at, for the title), ``y_range`` (the two
        averaged series and zero, with a margin) and ``thinned`` (how many
        trades the scatter kept).  ``impact`` is carried for
        a backend that wants to draw it outright; the two shipped faces read
        it off the chart as the band between the other two lines.  ``notice``
        and ``too_few`` are as *min_trades* says; ``notice`` also gives the
        median effective spread in price when it is large in basis points
        (:func:`_cost_in_price`).
    """
    resolve_level("transaction_costs", level)
    binned = transaction_costs_by_window(costs, window=window)
    thin = binned["n_trades"].to_numpy() < min_trades
    notice, too_few = "", ""
    if len(binned) and thin.all():
        too_few = (
            f"Too few trades to draw.\nNo {window} window holds {min_trades} "
            "trades; a longer window holds more."
        )
    elif thin.any():
        notice = (
            f"{int(thin.sum())} of {len(binned)} windows left out: fewer than "
            f"{min_trades} trades each"
        )
    steps = _window_steps(
        binned[~thin],
        pd.Timedelta(window),
        ("effective_spread_bps", "realized_spread_bps", "price_impact_bps"),
    )
    effective = steps["effective_spread_bps"].to_numpy()
    realized = steps["realized_spread_bps"].to_numpy()
    scatter = pd.DataFrame(
        {
            "timestamp": costs["timestamp"].to_numpy(),
            "effective": costs["effective_spread_bps"].to_numpy(dtype=np.float64),
        }
    )
    scatter, thinned = thin_points(
        scatter, y="effective", by=[], size="effective", bins=time_bins, what="trades"
    )
    return {
        "times": steps["timestamp"].to_numpy(),
        "effective": effective,
        "realized": realized,
        "impact": steps["price_impact_bps"].to_numpy(),
        "trade_times": scatter["timestamp"].to_numpy(),
        "trade_effective": scatter["effective"].to_numpy(),
        "horizon": str(costs.attrs.get("horizon", "")),
        "y_range": _band_range(effective, realized, np.zeros(1)),
        "thinned": thinned,
        "notice": ". ".join(part for part in (notice, _cost_in_price(costs)) if part),
        "too_few": too_few,
    }


COST_IN_PRICE_FROM_BPS = 100.0
"""The median effective spread, in basis points, from which the cost face gives it in price too."""


def _cost_in_price(costs: pd.DataFrame) -> str:
    """A sentence giving the median effective spread in price, where basis points mislead.

    A basis point is a share of the price.  On a market priced near zero one
    tick is hundreds of basis points, so a cost of one tick reads as a very
    large number.  When the median effective spread is at least
    :data:`COST_IN_PRICE_FROM_BPS` basis points and *costs* has the
    ``effective_spread`` and ``mid_price`` columns, the sentence gives the
    same cost in price, with the mid-price it is a share of.  Otherwise it
    is empty.
    """
    if not {"effective_spread", "mid_price"} <= set(costs.columns):
        return ""
    bps = costs["effective_spread_bps"].median()
    if not bps >= COST_IN_PRICE_FROM_BPS:
        return ""
    spread = _plain_number(costs["effective_spread"].median(), 3)
    mid = _plain_number(costs["mid_price"].median(), 3)
    return (
        f"The median effective spread is {spread} in price: "
        f"{_plain_number(bps, 3)} bps of a mid-price near {mid}."
    )


def _window_steps(
    frame: pd.DataFrame, step: pd.Timedelta, columns: tuple[str, ...]
) -> pd.DataFrame:
    """*frame*'s windows as steps: each value held from its window's start to its end.

    Each row of *frame* (a window starting at ``timestamp``) becomes two
    points, at its start and its end, so a window between two missing ones
    still draws as a short line.  Where the next window does not start at
    this one's end, a point with ``NaN`` values breaks the line.
    """
    start = pd.DatetimeIndex(frame["timestamp"])
    end = start + step
    values = frame[list(columns)].to_numpy(dtype=np.float64)
    broken = np.r_[start[1:] != end[:-1], True] if len(frame) else np.empty(0, bool)
    times: list[pd.Timestamp] = []
    rows: list[np.ndarray] = []
    gap = np.full(len(columns), np.nan)
    for i in range(len(frame)):
        times += [start[i], end[i]]
        rows += [values[i], values[i]]
        if broken[i] and i < len(frame) - 1:
            times.append(end[i])
            rows.append(gap)
    out = pd.DataFrame(np.array(rows).reshape(-1, len(columns)), columns=list(columns))
    out.insert(0, "timestamp", pd.DatetimeIndex(times, tz=start.tz))
    return out


COST_TO_TRADE_SAMPLES = 500
"""About how many sample times the cost-to-trade face reads the book at.

The time between samples is the shortest round length that keeps the count
near or below this.
"""

COST_TO_TRADE_QUANTILE = 0.99
"""The trade-size quantile the cost-to-trade face trades when no size is given."""


def prepare_cost_to_trade_data(
    depth: pd.DataFrame,
    *,
    size: float | None = None,
    trades: pd.DataFrame | None = None,
    samples: int = COST_TO_TRADE_SAMPLES,
) -> dict[str, Any]:
    """Prepare the cost of buying and of selling one size at once, through the run.

    The costs come from :func:`~ob_analytics.cost.cost_to_trade`, sampled
    at the shortest round length (``1s``, ``2s``, ``5s``, ...) that cuts the
    run into no more than about *samples* samples.  With no *size*, the face trades the
    99th percentile of the trade sizes in *trades*, rounded to two
    significant figures: a size the market did trade, but a large one.

    The payload holds ``timestamp``, ``buy_bps`` and ``sell_bps`` (one value
    per sample, ``NaN`` where the book held less than the size or had an
    empty side), ``size``, ``every`` (the time between samples),
    ``y_range``, ``notice`` and ``too_few``.  With no sample time inside the
    run, or none at which either side could fill the size, ``too_few`` says
    so and the face draws that message in place of the lines.

    Raises
    ------
    ConfigError
        If *size* is ``None`` and *trades* is missing or empty, or *size* or
        *samples* is not positive.
    """
    from ob_analytics.cost import cost_to_trade

    if samples < 1:
        raise ConfigError(
            f"The cost-to-trade face needs samples of at least 1, got {samples}."
        )
    if size is None:
        if trades is None or trades.empty:
            raise ConfigError(
                "The cost-to-trade face needs a size, or the trades to choose one from."
            )
        validate_columns(trades, {"volume"}, "cost_to_trade")
        sizes = trades["volume"].to_numpy(dtype=np.float64)
        sizes = sizes / size_scale(trades, "cost_to_trade")
        size = float(f"{np.quantile(sizes, COST_TO_TRADE_QUANTILE):.2g}")
    payload: dict[str, Any] = {
        "timestamp": depth["timestamp"].iloc[:0],
        "buy_bps": np.empty(0),
        "sell_bps": np.empty(0),
        "size": size,
        "every": None,
        "y_range": None,
        "notice": "",
        "too_few": "",
    }
    if depth.empty:
        payload["too_few"] = "No book to trade against.\nThe depth table is empty."
        return payload
    span = depth["timestamp"].max() - depth["timestamp"].min()
    step = next(
        (w for w in _SPREAD_WINDOWS if w >= span / samples), _SPREAD_WINDOWS[-1]
    )
    costs = cost_to_trade(depth, size=size, every=step)
    buy = costs["buy_bps"].to_numpy(dtype=np.float64)
    sell = costs["sell_bps"].to_numpy(dtype=np.float64)
    payload.update(timestamp=costs["timestamp"], buy_bps=buy, sell_bps=sell, every=step)
    if costs.empty:
        payload["too_few"] = (
            "No cost to draw.\nThe run is too short to hold a sample time, "
            f"one every {_duration_text(step)}."
        )
        return payload
    filled = ~np.isnan(buy) | ~np.isnan(sell)
    if not filled.any():
        payload["too_few"] = (
            f"No cost to draw.\nNeither side of the book could fill "
            f"{format_number(size)} "
            f"at any sample time, one every {_duration_text(step)}."
        )
        return payload
    top = float(np.nanmax(np.r_[buy, sell]))
    medians = [
        f"{np.nanmedian(values):,.2f} bps to {side}"
        for values, side in ((buy, "buy"), (sell, "sell"))
        if not np.isnan(values).all()
    ]
    notice = (
        f"Buying or selling {format_number(size)} at once, against the book every "
        f"{_duration_text(step)}. Median {', '.join(medians)}."
    )
    thin = int(np.isnan(buy).sum() + np.isnan(sell).sum())
    if thin:
        notice += (
            f" {thin:,} of {2 * len(costs):,} side samples are gaps: that "
            "side held less than the size, or a side was empty."
        )
    payload.update(y_range=(0.0, top * 1.08 if top > 0 else 1.0), notice=notice)
    return payload


def prepare_amihud_data(
    amihud_df: pd.DataFrame, *, level: Level | str | None = _UNSET
) -> dict[str, Any]:
    """Prepare an :func:`~ob_analytics.cost.amihud` table for its face.

    The face draws one point per window, joined by a line, or the one value
    as a number when there is a single window.  The payload is the shared
    window-measure shape: ``times``, ``values``, ``title``, ``ylabel``,
    ``notice``, a note for the title (the number of windows, and how many
    have no value), and ``headline``, the single value as text (empty when
    there are several windows).
    """
    resolve_level("amihud", level)
    validate_columns(amihud_df, {"timestamp", "amihud"}, "prepare_amihud_data")
    return _window_measure(
        amihud_df,
        "amihud",
        title="Amihud Illiquidity",
        ylabel="|return| per unit of turnover",
    )


def prepare_roll_spread_data(
    roll_df: pd.DataFrame, *, level: Level | str | None = _UNSET
) -> dict[str, Any]:
    """Prepare a :func:`~ob_analytics.cost.roll_spread` table for its face.

    The face draws the implied spread, in the quote currency, one point per
    window, or the one value as a number when there is a single window.  The
    note says how many windows the model could not measure, and
    the median lag-1 autocorrelation of the price changes, which Roll's
    model puts at ``-0.5``.
    """
    resolve_level("roll_spread", level)
    validate_columns(
        roll_df,
        {"timestamp", "roll_spread", "autocorrelation"},
        "prepare_roll_spread_data",
    )
    data = _window_measure(
        roll_df,
        "roll_spread",
        title="Roll Spread",
        ylabel="Implied spread (quote currency)",
    )
    autocorrelation = roll_df["autocorrelation"].dropna()
    if not autocorrelation.empty:
        data["notice"] += (
            f"; median autocorrelation {autocorrelation.median():.2f} "
            "(the model expects -0.50)"
        )
    return data


def _window_measure(
    frame: pd.DataFrame, column: str, *, title: str, ylabel: str
) -> dict[str, Any]:
    """The payload of a face that draws one value per window of *frame*.

    A single window has no line to draw, so ``headline`` holds its value as
    text, and the face shows that number in place of a time axis.
    """
    values = frame[column].to_numpy(dtype=np.float64)
    missing = int(np.isnan(values).sum())
    headline = ""
    if len(frame) == 1:
        value = values[0]
        headline = format_number(value) if np.isfinite(value) else "No value"
        notice = "One window holds every trade"
    else:
        notice = f"{len(frame)} windows"
        if missing:
            notice += f", {missing} with no value"
    return {
        "times": frame["timestamp"].to_numpy(),
        "values": values,
        "title": title,
        "ylabel": ylabel,
        "notice": notice,
        "headline": headline,
    }


def _band_range(*series: np.ndarray, floor: float = 3.0) -> tuple[float, float] | None:
    """A y-range around the finite values of *series*, widened by a quarter.

    The per-trade scatter of the cost plot is much wider than its averaged
    lines; framing the averages keeps the lines readable while outlying
    trades run off the edge.  The margin is at least *floor* each side.
    ``None`` when *series* holds no finite value.
    """
    finite = np.concatenate([s[np.isfinite(s)] for s in series])
    if finite.size == 0:
        return None
    low, high = float(finite.min()), float(finite.max())
    margin = max((high - low) * 0.25, floor)
    return low - margin, high + margin


def _trade_price_line(trades: pd.DataFrame | None) -> pd.DataFrame | None:
    """The ``timestamp`` and ``price`` of *trades* as a line with a break at each long gap.

    The line breaks where the gap between two trades is much longer than
    usual, as while a market is closed (:func:`break_at_gaps`).  *trades*
    comes back as it is when it is ``None`` or has no ``price`` column.
    """
    if trades is None or "price" not in trades.columns:
        return trades
    line = trades[["timestamp", "price"]].sort_values("timestamp", kind="stable")
    return break_at_gaps(line)


def prepare_trade_imbalance_data(
    imbalance_df: pd.DataFrame,
    trades: pd.DataFrame | None = None,
    *,
    min_trades: int = MIN_TRADES,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare data for a trade-imbalance bar chart.

    Bar colours (the theme's buy / sell split on the sign of the trade
    imbalance) and bar *width* (which depends on the renderer's x-axis units;
    matplotlib uses date numbers) are chosen by each backend rather than here.

    A window with fewer than *min_trades* trades (the ``n_trades`` column of
    :func:`~ob_analytics.flow_toxicity.trade_imbalance`) is left out of
    ``imbalance_df``, and ``notice`` says how many were.  When the table has an
    ``n_takers`` column, the floor counts taker orders instead of trades,
    and the messages say so.  When no window is left, ``too_few`` says so
    and the face draws that message in place of the bars.  A table with
    neither column is drawn whole.  ``bar_gap``
    is the median time between windows before any are left out, so a bar
    stays as wide as its window; it is ``None`` for fewer than two windows.
    ``buy_label`` and ``sell_label`` name the two bar colours in the legend.
    ``trades`` holds the ``timestamp`` and ``price`` of *trades* for the
    price line, with a break at each long gap (:func:`_trade_price_line`).
    """
    resolve_level("trade_imbalance", level)
    bar_gap = (
        imbalance_df["timestamp"].diff().median() if len(imbalance_df) > 1 else None
    )
    notice = ""
    too_few = ""
    count = _trade_count(imbalance_df)
    if count is not None and not imbalance_df.empty:
        column, _, what = count
        enough = imbalance_df[column] >= min_trades
        left_out = int((~enough).sum())
        if not enough.any():
            too_few = (
                f"Too few {what} to draw.\nNo window holds {min_trades} {what}; "
                "a longer window holds more."
            )
        elif left_out:
            notice = (
                f"{left_out} of {len(imbalance_df)} windows left out: "
                f"fewer than {min_trades} {what} each"
            )
        imbalance_df = imbalance_df[enough]
    return {
        "imbalance_df": imbalance_df,
        "trades": _trade_price_line(trades),
        "notice": notice,
        "too_few": too_few,
        "bar_gap": bar_gap,
        "buy_label": "More buy volume",
        "sell_label": "More sell volume",
    }


def prepare_cumulative_signed_volume_data(
    trades: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    level: Level | str | None = _UNSET,
    min_trades: int = 1,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Cumulative signed volume: the running sum of buy volume minus sell volume.

    The running sum comes from
    :func:`~ob_analytics.flow_toxicity.cumulative_signed_volume`, which
    infers the aggressor side of a trade that has none.  The sum starts at
    zero at the start of the window.  A long series is thinned to
    *time_bins* time steps by :func:`thin_positions`, which keeps the lowest
    and highest value of each step; ``None`` keeps every trade.

    The payload holds ``timestamp`` and ``cumulative_signed_volume`` (in the
    instrument's own units), ``thinned``, ``y_range`` and ``too_few``.  With
    fewer than *min_trades* trades (by default, none), ``too_few`` says so and
    the face draws that message in place of the line.
    """
    from ob_analytics.flow_toxicity import cumulative_signed_volume

    resolve_level("cumulative_signed_volume", level)
    start_time, end_time = _default_start_end(trades, start_time, end_time)
    win = trades[
        (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
    ]
    if len(win) < min_trades:
        return {
            "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
            "cumulative_signed_volume": np.empty(0),
            "thinned": None,
            "y_range": None,
            "too_few": (_too_few_trades(len(win), min_trades, "the running sum")),
        }
    flow = cumulative_signed_volume(win)
    timestamp = pd.concat(
        [flow["timestamp"].iloc[:1], flow["timestamp"]], ignore_index=True
    )
    cumulative = np.r_[0.0, flow["cumulative_signed_volume"].to_numpy()]
    payload = thin_payload(
        {"timestamp": timestamp, "cumulative_signed_volume": cumulative, "too_few": ""},
        time_bins,
    )
    lo, hi = float(min(cumulative.min(), 0.0)), float(max(cumulative.max(), 0.0))
    payload["y_range"] = padded_range((lo, hi), 0.06)
    return payload


def prepare_trade_imbalance_by_window_data(
    trades: pd.DataFrame,
    *,
    windows: tuple[str, ...] = TRADE_IMBALANCE_WINDOWS,
    grid: str = "5s",
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    min_trades: int = MIN_TRADES,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Trade imbalance over several trailing windows, for the horizon graph.

    A single trade imbalance line shows one window; this computes trade
    imbalance over several trailing *windows* on one *grid*
    (:func:`~ob_analytics.flow_toxicity.trade_imbalance_by_window`) from the
    trades between *start_time* and *end_time*, so pressure over short and
    long windows can be compared at a glance.  Each row is a window; the value
    is trade imbalance in ``[-1, +1]`` (buy pressure positive), rendered as a
    stacked horizon-graph band per row.

    Returns ``trade_imbalance`` (a ``len(windows)`` x ``n_grid`` array, longest window
    last so it plots at the top), ``times`` (grid timestamps), ``windows``,
    and the fill of each colour band: ``band_alphas``, ``buy_bands`` and
    ``sell_bands``, the height of each band as a fraction of its row.  A long
    grid is thinned to *time_bins* steps as
    :func:`prepare_trade_imbalance_by_window_grid_data` does; ``thinned``
    says how many steps were kept.

    A trailing window with fewer than *min_trades* trades (taker orders when
    the trades name them) has no value and is left blank; ``notice`` says
    so.  When no window has a value, ``too_few`` says so and the face draws
    that message in place of the chart.
    """
    resolve_level("trade_imbalance_by_window", level)
    start_time, end_time = _default_start_end(trades, start_time, end_time)
    tr = trades[(trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)]
    if tr.empty:
        return {
            "trade_imbalance": np.empty((0, 0)),
            "times": np.array([], dtype="datetime64[ns]"),
            "windows": list(windows),
            "thinned": None,
            "notice": "",
            "too_few": "No trades to draw.\nNo trade in this window.",
            **_horizon_bands(np.empty((0, 0))),
        }
    return prepare_trade_imbalance_by_window_grid_data(
        trade_imbalance_by_window(
            tr, windows=windows, grid=grid, min_trades=min_trades
        ),
        time_bins=time_bins,
    )


def prepare_trade_imbalance_by_window_grid_data(
    grid: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """The trade imbalance horizon graph payload from an already computed grid.

    *grid* is a :func:`~ob_analytics.flow_toxicity.trade_imbalance_by_window` table:
    ``timestamp`` and one column per window.  Returns the same payload as
    :func:`prepare_trade_imbalance_by_window_data`, for the grid steps between
    *start_time* and *end_time*.

    A grid of more than *time_bins* steps is cut into groups of equal
    length, and each group shows the value furthest from zero in it, so
    every spike is still drawn.  ``None`` keeps every step.  The payload's
    ``thinned`` says how many steps were kept.

    When the grid was computed with a floor (its ``attrs["min_trades"]``
    above one), ``notice`` says that a blank stretch is a window with too
    few trades, and ``too_few`` says so when every value is blank; the face
    then draws that message in place of the chart.
    """
    start_time, end_time = _default_start_end(grid, start_time, end_time)
    rows = grid[(grid["timestamp"] >= start_time) & (grid["timestamp"] <= end_time)]
    windows = [c for c in grid.columns if c != "timestamp"]
    imbalance = rows[windows].to_numpy(dtype=float).T.reshape(len(windows), -1)
    times = pd.DatetimeIndex(rows["timestamp"]).to_numpy()
    imbalance, times, thinned = _strongest_per_step(imbalance, times, time_bins)
    floor = int(grid.attrs.get("min_trades", 1))
    counted = grid.attrs.get("counted", "trades")
    notice, too_few = "", ""
    if np.isnan(imbalance).all():
        too_few = "No trades to draw.\nNo trade in this window."
        if floor > 1:
            too_few = f"Too few {counted} to draw.\nNo window holds {floor} {counted}."
    elif floor > 1:
        notice = f"Blank where a window holds fewer than {floor} {counted}"
    return {
        "trade_imbalance": imbalance,
        "times": times,
        "windows": windows,
        "thinned": thinned,
        "notice": notice,
        "too_few": too_few,
        **_horizon_bands(imbalance),
    }


def _strongest_per_step(
    values: np.ndarray, times: np.ndarray, steps: int | None
) -> tuple[np.ndarray, np.ndarray, Thinned | None]:
    """Cut the columns of *values* into at most *steps* groups and keep the strongest.

    Each group of columns becomes one column, at the time of its first
    column, holding in each row the value furthest from zero, or ``NaN``
    when the group has none.
    """
    n = values.shape[1]
    if steps is None or n <= steps:
        return values, times, None
    width = -(-n // steps)
    groups = -(-n // width)
    padded = np.full((values.shape[0], groups * width), np.nan)
    padded[:, :n] = values
    blocks = padded.reshape(values.shape[0], groups, width)
    magnitude = np.where(np.isnan(blocks), -1.0, np.abs(blocks))
    pick = magnitude.argmax(axis=2)[..., None]
    strongest = np.take_along_axis(blocks, pick, axis=2)[..., 0]
    thinned = Thinned(groups, n, groups, kind="steps", what="time steps")
    return strongest, times[::width], thinned


HORIZON_BANDS = 3
"""The horizon graph splits each side of a row into this many colour bands."""


def _horizon_bands(imbalance: np.ndarray) -> dict[str, Any]:
    """The fill of each colour band of the trade imbalance horizon graph.

    A horizon graph folds a row's value into :data:`HORIZON_BANDS` bands of
    equal width that are drawn on top of each other, each darker than the
    one below.  Band *b* holds the part of ``|imbalance|`` between ``b / n`` and
    ``(b + 1) / n``, stretched to the full row height, so the row is filled
    as far as the value reaches and the colour darkens as it grows.

    Returns ``band_key`` (the face's key: for each side and band, the side,
    the opacity the stacked bands show at that depth, and the range of the
    imbalance in words), ``band_alphas`` (the opacity of each band, lightest first), and
    ``buy_bands`` and ``sell_bands``: arrays of shape ``(rows, bands,
    steps)`` with each band's height as a fraction of the row, for net
    buying (positive trade imbalance) and net selling.
    """
    n = HORIZON_BANDS
    value = np.clip(np.nan_to_num(imbalance), -1.0, 1.0)
    lows = np.arange(n) / n

    def fill(signed: np.ndarray) -> np.ndarray:
        stacked = np.clip(signed[:, None, :], lows[:, None], (lows + 1 / n)[:, None])
        return (stacked - lows[:, None]) * n

    alphas = tuple(0.25 + 0.25 * b for b in range(n))
    shown = 1.0 - np.cumprod([1.0 - a for a in alphas])
    edges = [round(100 * b / n) for b in range(n + 1)]
    return {
        "band_key": [
            (side, float(shown[b]), f"{text}, {edges[b]} to {edges[b + 1]}%")
            for side, text in (("buy", "more bought"), ("sell", "more sold"))
            for b in range(n)
        ],
        "band_alphas": alphas,
        "buy_bands": fill(value),
        "sell_bands": fill(np.negative(value)),
    }


def prepare_kyle_lambda_data(
    kyle_result: KyleLambdaResult,
    *,
    min_windows: int = KYLE_MIN_WINDOWS,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Prepare data for Kyle's Lambda regression scatter.

    ``fit_line`` is a frame of the ``x`` and ``y`` of the fitted line across
    the signed order flow, through the mean of the points with slope
    ``lambda_``; it is ``None`` when there is no fit.  The fit is made from
    every window.

    A fit through fewer than *min_windows* windows says little, so the face
    draws the windows with no fit line: ``fit_line`` is ``None`` and
    ``notice`` says why.  When the fit is drawn, ``lambda_label`` gives λ to
    three significant figures with its unit, ``subtitle`` the fit's R², t and
    number of windows, and, when the result has a bootstrap interval,
    ``fit_line`` also holds ``y_low`` and ``y_high``, the lines through the
    same point with the interval's two slopes, and ``interval_label`` names
    them.  ``y_range`` frames the windows and the fit line, not the
    interval, which can be far wider.  ``note`` names the one window whose
    removal would move λ by more than a quarter of itself, and is empty when
    there is none.  The default *min_windows* is
    :data:`~ob_analytics.flow_toxicity.KYLE_MIN_WINDOWS`, the floor below
    which :attr:`~ob_analytics.flow_toxicity.KyleLambdaResult.diagnostics`
    says the fit means little.  ``notice`` is empty when the line is drawn.

    A scatter of more than *time_bins* windows keeps one window per spot of
    the screen, in a plot *time_bins* columns wide: the one with the largest
    order flow either way (:func:`thin_points`).  ``None`` keeps every
    window.  The payload's ``thinned`` says how many windows were kept.
    """
    resolve_level("kyle_lambda", level)
    reg_df = kyle_result.table
    lambda_ = kyle_result.lambda_
    fit_line = None
    notice = ""
    if len(reg_df) < min_windows:
        held = "window" if len(reg_df) == 1 else "windows"
        notice = (
            f"No fit line: {len(reg_df)} {held}; a fit needs at least {min_windows}."
        )
    elif not np.isnan(lambda_):
        flow = reg_df["signed_volume"]
        x = np.linspace(flow.min(), flow.max(), 100)
        centre_x, centre_y = flow.mean(), reg_df["delta_price"].mean()
        fit_line = pd.DataFrame({"x": x, "y": centre_y + lambda_ * (x - centre_x)})
        if np.isfinite(kyle_result.ci_low) and np.isfinite(kyle_result.ci_high):
            fit_line["y_low"] = centre_y + kyle_result.ci_low * (x - centre_x)
            fit_line["y_high"] = centre_y + kyle_result.ci_high * (x - centre_x)
    lambda_label = ""
    interval_label = ""
    subtitle = ""
    note = ""
    if fit_line is not None:
        lambda_label = f"λ = {_three_figures(lambda_)} ΔPrice per unit of net volume"
        if "y_low" in fit_line:
            interval_label = (
                f"{kyle_result.ci_level:.0%} interval: λ from "
                f"{_three_figures(kyle_result.ci_low)} to "
                f"{_three_figures(kyle_result.ci_high)}"
            )
        parts = [f"{len(reg_df):,} windows"]
        if not np.isnan(kyle_result.r_squared):
            parts = [
                f"R² = {kyle_result.r_squared:.3f}",
                f"t = {kyle_result.t_stat:.2f}",
                *parts,
            ]
        subtitle = ", ".join(parts)
        note = _kyle_influence_note(reg_df, lambda_)
    y_range = None
    if not reg_df.empty:
        heights = reg_df["delta_price"]
        if fit_line is not None:
            heights = pd.concat([heights, fit_line["y"]])
        y_range = padded_range((float(heights.min()), float(heights.max())), 0.06)
    shown, thinned = thin_points(
        reg_df.assign(_flow=reg_df["signed_volume"].abs()),
        x="signed_volume",
        y="delta_price",
        by=[],
        size="_flow",
        bins=time_bins,
        what="windows",
    )
    return {
        "reg_df": reg_df if thinned is None else shown.drop(columns="_flow"),
        "thinned": thinned,
        "lambda_": lambda_,
        "r_squared": kyle_result.r_squared,
        "t_stat": kyle_result.t_stat,
        "fit_line": fit_line,
        "lambda_label": lambda_label,
        "interval_label": interval_label,
        "subtitle": subtitle,
        "note": note,
        "notice": notice,
        "y_range": y_range,
    }


def _three_figures(value: float) -> str:
    """*value* to three significant figures, with a power of ten when it is very small or large."""
    mantissa, exponent = f"{value:.2e}".split("e")
    power = int(exponent)
    if -3 <= power <= 3:
        return f"{float(mantissa) * 10.0**power:.{max(2 - power, 0)}f}"
    return f"{mantissa}×10{str(power).translate(_SUPERSCRIPT)}"


_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

_KYLE_ONE_WINDOW_SHIFT = 0.25


def _kyle_influence_note(reg_df: pd.DataFrame, lambda_: float) -> str:
    """Name the window whose removal moves λ most, when it moves λ a lot, or return ``""``."""
    n = len(reg_df)
    if n < 3 or lambda_ == 0:
        return ""
    x = reg_df["signed_volume"].to_numpy(dtype=np.float64)
    y = reg_df["delta_price"].to_numpy(dtype=np.float64)
    m = n - 1
    sx, sy = x.sum() - x, y.sum() - y
    sxx, sxy = (x * x).sum() - x * x, (x * y).sum() - x * y
    denominator = m * sxx - sx * sx
    with np.errstate(divide="ignore", invalid="ignore"):
        without = np.where(denominator > 0, (m * sxy - sx * sy) / denominator, np.nan)
    shift = np.abs(without - lambda_)
    if not np.isfinite(shift).any():
        return ""
    worst = int(np.nanargmax(shift))
    if shift[worst] < _KYLE_ONE_WINDOW_SHIFT * abs(lambda_):
        return ""
    when = pd.Timestamp(reg_df["timestamp"].iloc[worst])
    flow = float(f"{x[worst]:.3g}")
    flow_text = f"{flow:,.0f}" if abs(flow) >= 1000 else _plain_number(flow)
    return (
        f"One window carries much of the fit: without the window at "
        f"{when:%Y-%m-%d %H:%M %Z} (net volume {flow_text}), "
        f"λ would be {_three_figures(float(without[worst]))}."
    )


LOBSTER_HIDDEN_EXECUTION = 5
"""The ``raw_event_type`` LOBSTER gives an execution against a hidden order."""


def _feed_marked_hidden(events: pd.DataFrame) -> pd.DataFrame:
    """The events the feed itself marks as executions against hidden orders.

    Only LOBSTER marks them (:data:`LOBSTER_HIDDEN_EXECUTION`).  Empty for
    any other feed, whose ``raw_event_type`` holds other codes or none.
    """
    if "raw_event_type" not in events.columns:
        return events.iloc[:0]
    codes = pd.to_numeric(events["raw_event_type"].astype(object), errors="coerce")
    return events[codes == LOBSTER_HIDDEN_EXECUTION].copy()


def _resting_side(hidden_trades: pd.DataFrame) -> pd.DataFrame:
    """*hidden_trades* with ``direction`` as the side of the resting hidden order.

    A trade's ``direction`` is its aggressor side.  A buy lifted a hidden
    ask and a sell hit a hidden bid.  A trade with no known aggressor side
    gets no side.
    """
    if "direction" not in hidden_trades.columns:
        return hidden_trades.copy()
    side = hidden_trades["direction"].astype(object).map({"buy": "ask", "sell": "bid"})
    return hidden_trades.assign(direction=side)


def prepare_hidden_executions_data(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    *,
    hidden_trades: pd.DataFrame | None = None,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Prepare data for a hidden-executions overlay chart.

    Shows executions against hidden orders scattered over the trade price
    line.  Which executions those are depends on *hidden_trades*:

    * With *hidden_trades*, the ``table`` of
      :func:`~ob_analytics.hidden_liquidity.hidden_trades` in the units of
      *trades*, they are the trades that printed inside the visible spread.
      They are the trades the depth heatmap marks with stars, so the two
      plots show the same trades.  The table needs ``timestamp``, ``price``
      and ``volume`` columns.
    * Without it, they are the executions the feed itself marks as hidden.
      Only LOBSTER marks them.

    When there is none to draw, the payload's ``none_text`` says so in
    words, and the face draws the trade price line alone with that message.
    ``source`` is ``"inside_spread"`` or ``"feed"``.

    The trade price line breaks where the gap between two trades is much
    longer than usual, as while a market is closed (:func:`break_at_gaps`).

    A long run is thinned to *time_bins* time steps: the trade price line
    keeps its lowest and highest price in each step (:func:`thin_frame`),
    and of the hidden executions of one side that fall on the same spot of
    the screen the largest is kept (:func:`thin_points`).  ``None`` keeps
    every row.  The payload's ``thinned`` says how many were kept.

    ``marker_area`` sizes each hidden execution with
    :func:`normalized_marker_areas`, since hidden volumes are heavy-tailed.
    ``direction`` is the side of the resting hidden order, so a renderer
    colours by side and does not encode volume twice.
    """
    resolve_level("hidden_executions", level)
    if hidden_trades is not None:
        source = "inside_spread"
        hidden = _resting_side(hidden_trades)
        none_text = "No trade printed inside the spread\nin this window"
    else:
        source = "feed"
        hidden = _feed_marked_hidden(events)
        none_text = "This feed does not mark executions\nagainst hidden orders"
        if not hidden.empty:
            none_text = "No execution against a hidden order\nin this window"
    has_hidden = not hidden.empty

    start_time, end_time = _default_start_end(trades, start_time, end_time)
    trades_f = trades[
        (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
    ]
    if not hidden.empty:
        hidden = hidden[
            (hidden["timestamp"] >= start_time) & (hidden["timestamp"] <= end_time)
        ]

    price_series: list[pd.Series] = []
    if not trades_f.empty:
        price_series.append(trades_f["price"])
    if not hidden.empty:
        price_series.append(hidden["price"])
    y_range = price_y_range(*price_series)

    trades_f, trades_thinned = thin_frame(
        trades_f.sort_values("timestamp", kind="stable"),
        "timestamp",
        ["price"],
        time_bins,
        what="trades",
    )
    hidden_thinned = None
    if not hidden.empty:
        hidden, hidden_thinned = thin_points(
            hidden,
            y="price",
            by=["direction"] if "direction" in hidden.columns else [],
            size="volume",
            bins=time_bins,
            what="hidden executions",
        )

    return {
        "trades": break_at_gaps(trades_f),
        "hidden": hidden,
        "has_hidden": has_hidden and not hidden.empty,
        "source": source,
        "none_text": none_text,
        "y_range": y_range,
        "thinned": join_thinned(trades_thinned, hidden_thinned),
        "marker_area": normalized_marker_areas(hidden["volume"])
        if not hidden.empty
        else np.array([]),
        "direction": hidden["direction"]
        if not hidden.empty and "direction" in hidden.columns
        else None,
    }


def _halt_periods(
    halts: pd.DataFrame, start_time: pd.Timestamp, end_time: pd.Timestamp
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return the halt periods that overlap ``start_time`` to ``end_time``, cut to it.

    A halts table with a ``halt_code`` column has LOBSTER's codes: ``-1``
    starts a halt, ``0`` is a quoting period that is still part of it, and
    ``1`` ends it.  Each start is paired with the next end.  A start with no
    end runs to ``end_time``, and an end with no start covers the time from
    ``start_time``.  Without the column the rows carry no start or end, so
    each row is drawn as a band of 30 seconds each side.
    """
    ordered = halts.sort_values("timestamp")
    periods: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if "halt_code" not in ordered.columns:
        half = pd.Timedelta(seconds=30)
        periods = [(ts - half, ts + half) for ts in ordered["timestamp"]]
    else:
        opened: pd.Timestamp | None = None
        for ts, code in zip(ordered["timestamp"], ordered["halt_code"], strict=True):
            if code < 0:
                opened = ts if opened is None else opened
            elif code > 0:
                periods.append((start_time if opened is None else opened, ts))
                opened = None
        if opened is not None:
            periods.append((opened, end_time))
    return [
        (max(a, start_time), min(b, end_time))
        for a, b in periods
        if b >= start_time and a <= end_time
    ]


def prepare_trading_halts_data(
    trades: pd.DataFrame,
    halts: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    *,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Prepare data for a trading-halts overlay chart.

    Draws vertical shaded bands on the trade price chart for halt
    periods.  Accepts either a halts DataFrame directly or extracts
    halt events (``raw_event_type == 7``) from the events DataFrame.

    A long price line is thinned to *time_bins* time steps by
    :func:`thin_frame`; ``None`` keeps every trade.  The payload's
    ``thinned`` says how many trades were kept.
    """
    resolve_level("trading_halts", level)
    if (
        halts is None
        and events is not None
        and (
            "raw_event_type" in events.columns
            and events["raw_event_type"].notna().any()
            and (events["raw_event_type"] == 7).any()
        )
    ):
        halts = events[events["raw_event_type"] == 7].copy()

    has_halts = halts is not None and not halts.empty

    start_time, end_time = _default_start_end(trades, start_time, end_time)
    trades_f = trades[
        (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
    ]

    halt_periods: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if has_halts:
        assert halts is not None
        halt_periods = _halt_periods(halts, start_time, end_time)

    trades_f, thinned = thin_frame(
        trades_f.sort_values("timestamp", kind="stable"),
        "timestamp",
        ["price"],
        time_bins,
        what="trades",
    )
    return {
        "trades": trades_f,
        "halt_periods": halt_periods,
        "has_halts": has_halts,
        "thinned": thinned,
    }


def bars_label(bars: pd.DataFrame) -> str:
    """Describe the rule and threshold :func:`~ob_analytics.bars.bars` recorded.

    Returns an empty string for a frame that carries neither, e.g. one rebuilt
    by hand.
    """
    rule = bars.attrs.get("bar_rule")
    threshold = bars.attrs.get("bar_threshold")
    if rule is None:
        return ""
    if isinstance(threshold, pd.Timedelta):
        seconds = threshold.total_seconds()
        whole = seconds >= 1 and float(seconds).is_integer()
        return (
            f"{rule}, {_duration_text(threshold) if whole else seconds_label(seconds)}"
        )
    if isinstance(threshold, (int, float)):
        return f"{rule}, {format_number(threshold)}"
    return str(rule)


def _bar_tick_labels(closes: pd.Series, count: int = 8) -> tuple[list[int], list[str]]:
    """Pick about *count* evenly spaced bars and format their closing times.

    The format follows the span: a capture of minutes gets seconds, one of
    hours gets minutes, one of days gets the date too.
    """
    n = len(closes)
    step = max(1, n // count)
    positions = list(range(0, n, step))
    span = closes.iloc[-1] - closes.iloc[0] if n > 1 else pd.Timedelta(0)
    if span >= pd.Timedelta(days=1):
        fmt = "%m-%d %H:%M"
    elif span >= pd.Timedelta(hours=1):
        fmt = "%H:%M"
    else:
        fmt = "%H:%M:%S"
    return positions, [closes.iloc[i].strftime(fmt) for i in positions]


BARS_STRIP_SHARE = 0.25
"""The share of the bars face, from the bottom, that the volume strip fills."""

BAR_AXIS_LABEL = "Bar number, in order (each label is a bar's close time, UTC)"
"""The x label of bars that are not cut by time.  The bars are evenly spaced
whatever time each took, so the axis is not a time axis."""

BAR_LEGEND = (
    ("candle", True, "candle: close at or above open"),
    ("candle", False, "candle: close below open"),
    ("strip", True, "volume strip: more bought than sold"),
    ("strip", False, "volume strip: more sold than bought"),
)
"""The key of the bars face: the mark, whether it takes the buy colour, and
its text.  A candle's colour says how the price moved and a strip's says who
took more volume; the two can differ, so each has its own entries."""


def _price_range_over_strip(bars: pd.DataFrame) -> tuple[float, float] | None:
    """A price axis that keeps the candles above the volume strip.

    The strip fills the bottom :data:`BARS_STRIP_SHARE` of the frame on its
    own axis.  The price axis reaches far enough below the lowest low that no
    candle is drawn over it.  ``None`` when the bars hold no price.
    """
    low = float(bars["low"].min()) if len(bars) else float("nan")
    high = float(bars["high"].max()) if len(bars) else float("nan")
    if not (np.isfinite(low) and np.isfinite(high)):
        return None
    span = (high - low) or abs(high) * 0.01 or 1.0
    top = high + 0.05 * span
    candles = top - (low - 0.03 * span)
    return top - candles / (1.0 - BARS_STRIP_SHARE), top


def prepare_bars_data(
    bars: pd.DataFrame,
    label: str = "",
    *,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare data for a candlestick chart with a signed-volume strip.

    *bars* is a table from :func:`ob_analytics.bars.bars`.  *label* names the
    rule and threshold it was cut with; the default reads them off the frame.

    **The x axis follows the rule.**  Time bars occupy equal spans of time, so
    they are drawn on a real time axis, each centred in its own span: a stretch
    with no trading shows as the gap it was.  Bars cut by trading activity
    (tick, volume, dollar, imbalance) occupy wildly unequal spans — a burst can
    close several inside a second — so a time axis would pile them on top of
    one another.  They are drawn one to a slot instead, evenly spaced, with
    their closing times as the tick labels.  That even spacing *is* the point
    of an activity bar: it is what puts the same amount of market in each one.

    ``price_range`` is the price axis: it keeps every candle above the
    volume strip (:func:`_price_range_over_strip`).

    The payload says which axis it built in ``x_axis`` (``"time"`` or
    ``"ordinal"``); ``x`` and ``bar_width`` are in that axis's own units, and
    ``ticks`` carries the ``(positions, labels)`` an ordinal axis needs.
    ``volume_top`` is the top of the volume axis: four times the tallest
    volume bar, so the volume strip stays a footer under the candles.
    """
    resolve_level("bars", level)
    label = label or bars_label(bars)
    closes = bars["timestamp_end"]
    volume = bars["volume"].to_numpy(dtype=float)
    payload: dict[str, Any] = {
        "bars": bars,
        "label": label,
        "rising": (bars["close"] >= bars["open"]).to_numpy(),
        "volume_top": float(volume.max()) * 4
        if volume.size and volume.max() > 0
        else 1.0,
        "price_range": _price_range_over_strip(bars),
    }

    step = bars.attrs.get("bar_threshold")
    if bars.attrs.get("bar_rule") == "time" and isinstance(step, pd.Timedelta):
        return {
            **payload,
            "x_axis": "time",
            "x": closes.dt.floor(step) + step / 2,
            "bar_width": step * 0.8,
            "ticks": None,
        }

    return {
        **payload,
        "x_axis": "ordinal",
        "x": np.arange(len(bars), dtype=float),
        "bar_width": 0.8,
        "ticks": _bar_tick_labels(closes),
    }


DATA_QUALITY_SLOTS = 1_000


def _merged_spans(
    start_ns: np.ndarray, end_ns: np.ndarray, min_width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Spans drawn at least *min_width* wide, with those that then touch merged.

    Returns the start, end, number of spans and summed length (in ns) of
    each merged span, in time order.
    """
    order = np.argsort(start_ns, kind="stable")
    start = start_ns[order]
    length = end_ns[order] - start
    end = np.maximum(start + length, start + min_width)
    reach = np.maximum.accumulate(end)
    first = np.ones(start.size, dtype=bool)
    first[1:] = start[1:] > reach[:-1]
    group = np.cumsum(first) - 1
    heads = np.flatnonzero(first)
    return (
        start[heads],
        np.maximum.reduceat(end, heads),
        np.bincount(group),
        np.bincount(group, weights=length),
    )


def _binned_marks(
    times_ns: np.ndarray, weights: np.ndarray, origin: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Marks at the first time in each slot of *width* ns, with counts and summed *weights*."""
    slot = (times_ns - origin) // width
    order = np.argsort(times_ns, kind="stable")
    slot, times_ns, weights = slot[order], times_ns[order], weights[order]
    first = np.ones(slot.size, dtype=bool)
    first[1:] = slot[1:] != slot[:-1]
    group = np.cumsum(first) - 1
    return (
        times_ns[first],
        np.bincount(group),
        np.bincount(group, weights=weights),
    )


def _plural(n: int, word: str) -> str:
    """*n* and *word*, with an ``s`` unless *n* is 1."""
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _in_window(
    start: pd.Series, end: pd.Series, lo: pd.Timestamp, hi: pd.Timestamp
) -> tuple[np.ndarray, np.ndarray]:
    """The spans that overlap ``[lo, hi]``, clipped to it, in UTC ns."""
    keep = ((end >= lo) & (start <= hi)).to_numpy()
    lo_ns, hi_ns = pd.Timestamp(lo).value, pd.Timestamp(hi).value
    s = np.clip(epoch_ns(start)[keep], lo_ns, hi_ns)
    e = np.clip(epoch_ns(end)[keep], lo_ns, hi_ns)
    return s, e


def prepare_data_quality_data(
    summary: DataQualitySummary,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Data quality through time: when the audit found each problem.

    *summary* is a :class:`~ob_analytics.quality.DataQualitySummary`, as
    :meth:`~ob_analytics.pipeline.PipelineResult.audit` returns it.  The face
    draws three lanes on one time axis, each from one field of the summary:

    - Crossed book, from ``crossed_intervals``: each interval in which the
      book was crossed.
    - Stale orders, from ``stale_orders``: each stale order, from the trade
      that showed it was gone to its next event, or to the end of the
      capture (``stale_seconds``).
    - Sequence gaps, from ``sequence_breaks``: a mark at each sequence
      break, one kind for skipped numbers and one for steps back.

    Each lane's label gives the audit's own count, or says the check did
    not run.  A *start_time* or *end_time* with no time zone is read in the
    data's time zone.  When the stale check
    put trades in order by the venue's time, the stale orders are on that
    clock, and their label says so.  The time axis runs from
    *start_time* to *end_time*, by default from the first to the last time
    any lane holds.  Spans are drawn at least one thousandth of the axis
    wide, so a crossing of a millisecond still shows, and spans that then
    touch are drawn as one; marks in the same thousandth are drawn as one.
    The hover text gives what each drawn span or mark holds.

    The payload holds ``lanes`` (top first: each a ``label``, a ``color``
    name of the palette, ``spans`` with ``start``, ``end`` and ``text``, and
    ``marks``, a list of ``label``, ``color``, ``times`` and ``text``),
    ``x_range`` and ``notice``.  When neither a lane nor the arguments give
    a time, ``too_few`` says there is nothing to place, and the face draws
    that message in place of the chart.
    """
    crossed = summary.crossed_intervals
    stale = summary.stale_orders
    gaps = summary.sequence_breaks
    stale_end = stale["disproved_at"] + pd.to_timedelta(stale["stale_seconds"], "s")
    gap_times = gaps["timestamp"].dropna()
    found = [
        t
        for t in (
            crossed["start"],
            crossed["end"],
            stale["disproved_at"],
            stale_end,
            gap_times,
        )
        if not t.empty
    ]
    tz = getattr(crossed["start"].dtype, "tz", None)
    start_time, end_time = (
        t.tz_localize(tz) if t is not None and t.tzinfo is None and tz else t
        for t in (
            None if start_time is None else pd.Timestamp(start_time),
            None if end_time is None else pd.Timestamp(end_time),
        )
    )
    lo = (
        start_time
        if start_time is not None
        else min((t.min() for t in found), default=None)
    )
    hi = (
        end_time
        if end_time is not None
        else max((t.max() for t in found), default=None)
    )
    payload: dict[str, Any] = {
        "lanes": [],
        "x_range": None,
        "notice": "",
        "too_few": "",
    }
    if lo is None or hi is None:
        payload["too_few"] = (
            "No data quality problem to place in time.\n"
            "The audit found no sequence gap, stale order or crossed book."
        )
        return payload
    lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
    if hi <= lo:
        hi = lo + pd.Timedelta(seconds=1)
    width = max((hi - lo).value // DATA_QUALITY_SLOTS, 1)
    tz = lo.tz
    none = np.array([], dtype=np.int64)
    merged = False

    def stamps(ns: np.ndarray) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime(ns, unit="ns", utc=True)).tz_convert(tz)

    def spans(
        s: np.ndarray, e: np.ndarray, describe: Callable[[int, float], str]
    ) -> dict[str, Any]:
        nonlocal merged
        if s.size == 0:
            return {"start": stamps(s), "end": stamps(e), "text": []}
        start, end, count, length = _merged_spans(s, e, width)
        merged = merged or bool((count > 1).any())
        return {
            "start": stamps(start),
            "end": stamps(end),
            "text": [describe(int(n), ns / 1e9) for n, ns in zip(count, length)],
        }

    s, e = _in_window(crossed["start"], crossed["end"], lo, hi)
    crossed_detail = (
        f"{summary.crossed_pct:.1f}% of the time, "
        f"{_plural(summary.crossed_episodes, 'episode')}"
        if summary.crossed_episodes
        else "never crossed"
    )
    crossed_lane = {
        "label": f"Crossed book\n{crossed_detail}",
        "color": "emphasis",
        "spans": spans(
            s,
            e,
            lambda n, sec: (
                f"{_plural(n, 'crossed interval')}, crossed for "
                f"{_plain_number(sec, 3)} s"
            ),
        ),
        "marks": [],
    }

    s, e = _in_window(stale["disproved_at"], stale_end, lo, hi)
    if summary.n_events == 0:
        stale_detail = "not checked: no per-order events"
    elif summary.n_trades == 0:
        stale_detail = "not checked: no trades"
    elif "clock" not in stale.attrs:
        stale_detail = "not checked"
    elif stale.empty:
        stale_detail = "none"
    else:
        stale_detail = _plural(len(stale), "order")
        if stale.attrs.get("clock") == "exchange_timestamp":
            stale_detail += ", on the venue's clock"
    stale_lane = {
        "label": f"Stale orders\n{stale_detail}",
        "color": "cancelled",
        "spans": spans(
            s,
            e,
            lambda n, sec: (
                f"{_plural(n, 'stale order')}, stale for "
                f"{_plain_number(sec, 3)} s in all"
            ),
        ),
        "marks": [],
    }

    gap_lane: dict[str, Any] = {
        "label": "Sequence gaps\nnot checked: no venue sequence",
        "color": "imbalance",
        "spans": spans(none, none, lambda n, sec: ""),
        "marks": [],
    }
    if summary.events_with_sequence:
        missing = (
            f"{summary.sequence_gaps:,} missing"
            if summary.sequence_kind is SequenceKind.CONTIGUOUS
            else "gaps not checked (sequence only rises)"
        )
        detail = f"{missing}, {summary.sequence_out_of_order:,} out of order"
        if summary.sequence_restarts:
            detail += f", {summary.sequence_restarts:,} restarts"
        gap_lane["label"] = f"Sequence gaps\n{detail}"
        rows = gaps[gaps["timestamp"].notna()]
        rows = rows[(rows["timestamp"] >= lo) & (rows["timestamp"] <= hi)]
        for label, color, part, describe in (
            (
                "skipped numbers",
                "imbalance",
                rows[~rows["out_of_order"]],
                lambda n, w: (
                    f"{_plural(int(w), 'message')} missing in {_plural(n, 'gap')}"
                ),
            ),
            (
                "steps back",
                "threshold",
                rows[rows["out_of_order"]],
                lambda n, w: f"{_plural(n, 'step')} back",
            ),
        ):
            if part.empty:
                continue
            times, count, weight = _binned_marks(
                epoch_ns(part["timestamp"]),
                part["missing"].to_numpy(dtype=np.float64),
                lo.value,
                width,
            )
            merged = merged or bool((count > 1).any())
            gap_lane["marks"].append(
                {
                    "label": label,
                    "color": color,
                    "times": stamps(times),
                    "text": [describe(int(n), w) for n, w in zip(count, weight)],
                }
            )

    lanes = [crossed_lane, stale_lane, gap_lane]
    notice = ""
    if merged:
        notice = (
            f"Problems less than {_duration_text_fine(pd.Timedelta(width))} apart "
            "are drawn as one."
        )
    payload.update(lanes=lanes, x_range=(lo, hi), notice=notice)
    return payload


def _duration_text_fine(step: pd.Timedelta) -> str:
    """*step* in words, to the millisecond below a second."""
    seconds = step.total_seconds()
    if seconds >= 1:
        return f"{_plain_number(seconds, 2)} s"
    return f"{_plain_number(seconds * 1e3, 2)} ms"
