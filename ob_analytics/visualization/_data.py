"""Backend-agnostic data preparation for visualization.

Each ``prepare_*()`` function extracts, filters, and transforms raw
DataFrames into plain dicts consumable by **any** rendering backend
(matplotlib, Plotly, Bokeh, …).  No rendering imports live here.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from ob_analytics._utils import (
    _UNSET,
    require_per_order_events,
    size_scale,
    window_start,
)
from ob_analytics.book import BookSnapshot
from ob_analytics.depth import (
    _mid_price,
    _readable_mid,
    book_imbalance,
    depth_bands,
    filter_depth,
    imbalance_levels,
    micro_price,
    price_level_snapshots,
    readable_quotes,
)
from ob_analytics.exceptions import ConfigError
from ob_analytics.flow_toxicity import (
    TRADE_IMBALANCE_WINDOWS,
    KyleLambdaResult,
    VpinResult,
    trade_imbalance_by_window,
)
from ob_analytics.protocols import Level
from ob_analytics.schemas import depth_bin_name, depth_bins, validate_columns
from ob_analytics.trade_sign import resolve_direction
from ob_analytics.visualization._palette import iceberg_opacity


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


def format_volume_tick(value: float) -> str:
    """Compact label for a depth-heatmap colorbar volume tick."""
    if not math.isfinite(value):
        return ""
    a = abs(value)
    if a != 0 and (a < 1e-3 or a >= 1e6):
        return f"{value:.1e}"
    if a >= 1000:
        return f"{value:,.0f}"
    if a >= 1:
        return f"{value:.1f}"
    return f"{value:.3g}"


def color_limits(
    volume: np.ndarray | pd.Series, col_bias: float
) -> tuple[float, float] | None:
    """The volume range the depth heatmap's colours span.

    The smallest and largest finite volume; under a log bias
    (``col_bias <= 0``) only positive volumes count.  When they are equal,
    the top is one unit higher, so the range is never empty.  Returns
    ``None`` when no volume counts.  Every backend colours the heatmap
    between these two values.
    """
    v = np.asarray(volume, dtype=float)
    keep = np.isfinite(v) & (v > 0) if col_bias <= 0 else np.isfinite(v)
    finite = v[keep]
    if finite.size == 0:
        return None
    vmin = float(finite.min())
    vmax = float(finite.max())
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax


def biased_color_norm(
    volume: np.ndarray,
    col_bias: float,
    n_ticks: int = 5,
    *,
    limits: tuple[float, float] | None = None,
) -> tuple[np.ndarray, list[float], list[str]]:
    """Map volumes to [0, 1] color positions under a power/log bias.

    ``col_bias`` of ``1.0`` is linear, ``0 < col_bias < 1`` is a power-law
    gamma that brightens low-volume levels, and ``col_bias <= 0`` selects
    log10.  *limits* is the ``(low, high)`` volume range of the colours,
    usually the payload's ``color_limits``; ``None`` takes
    :func:`color_limits` of *volume*.  Returns the normalized color array
    plus colorbar tick positions (in ``[0, 1]``) and labels (in original
    volume units) -- empty lists when there are no limits.
    """
    v = np.asarray(volume, dtype=float)
    if limits is None:
        limits = color_limits(v, col_bias)
    if limits is None:
        return np.zeros_like(v), [], []
    vmin, vmax = limits

    if col_bias <= 0:
        lo, hi = math.log(vmin), math.log(vmax)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (np.log(np.clip(v, vmin, vmax)) - lo) / (hi - lo)

        def inv(tt: float) -> float:
            return math.exp(lo + tt * (hi - lo))
    else:
        gamma = col_bias
        base = (np.clip(v, vmin, vmax) - vmin) / (vmax - vmin)
        t = base**gamma

        def inv(tt: float) -> float:
            return vmin + (tt ** (1.0 / gamma)) * (vmax - vmin)

    t = np.nan_to_num(t, nan=0.0)
    tickvals = [i / (n_ticks - 1) for i in range(n_ticks)]
    ticktext = [format_volume_tick(inv(tv)) for tv in tickvals]
    return t, tickvals, ticktext


# Per-side (dark touch anchor, pale far anchor) for the depth ramp.  The two
# anchors of each family sit at near-identical luminance to their counterpart
# in the other family (Δlum ≤ 0.02 across the whole ramp), so the *luminance*
# ramp is shared — both sides read dark→light from touch outward in grayscale —
# while the *hue* (Okabe–Ito blue vs vermillion, CVD-safe) tells asks from bids.
_VP_HUE_ANCHORS: dict[
    str, tuple[tuple[float, float, float], tuple[float, float, float]]
] = {
    # asks — blue family (#08519C → #DEEBF7)
    "blue": ((0.031, 0.318, 0.612), (0.871, 0.921, 0.969)),
    # bids — vermillion/orange family (#A63603 → #FDE7CE)
    "orange": ((0.651, 0.212, 0.012), (0.992, 0.906, 0.808)),
}


def _depth_band_palette(
    n: int, hue: str = "blue"
) -> tuple[tuple[float, float, float, float], ...]:
    """Depth-from-touch gradient for one book side, shared by every backend.

    Distance-from-touch is ordered, so the *n* steps walk monotonically in
    luminance — but **importance ↦ salience**: index ``0`` is the near-touch
    band (most actionable liquidity) and is the *darkest*/most saturated,
    fading outward to a pale tint at the far-depth band (index ``n - 1``).
    This inverts the legacy pale-at-touch ramp.

    *hue* selects the colour family (``"blue"`` for bids, ``"orange"`` for
    asks -- the package-wide CVD convention).  Both families share a luminance
    ramp so the two sides stay distinguishable in grayscale print while
    remaining CVD-safe in colour.
    """
    dark, pale = _VP_HUE_ANCHORS.get(hue, _VP_HUE_ANCHORS["blue"])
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
    """Compute tick step and break array for a price axis."""
    price_range = price_max - price_min
    # ``not > 0`` (rather than ``<= 0``) also catches NaN, the range of zero rows.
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
    *bw* cannot make millions of bins.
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
    # One edge past the largest value, so rounding cannot leave it out.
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
    # Imported here: the concept table imports this module.
    from ob_analytics.visualization import _concepts, _resolve_level

    levels = tuple(dict.fromkeys(lvl for lvl, _ in _concepts.placements(concept)))
    if not levels:
        raise ConfigError(f"No backend draws plot concept {concept!r}.")
    resolved = _resolve_level(concept, level, "", levels)
    if resolved not in levels:
        if levels == (None,):
            hint = "it is level-less, so leave level out"
        else:
            hint = "it is drawn at " + " and ".join(str(lvl) for lvl in levels)
        raise ConfigError(
            f"Plot concept {concept!r} has no plot at level={level!r}; {hint}."
        )
    return resolved


# ---------------------------------------------------------------------------
# Thinning: long series cut down to what a screen can show
# ---------------------------------------------------------------------------

#: The number of time bins a long series is thinned to: about one bin per
#: pixel column of a wide plot.
SERIES_BINS = 1000


@dataclass(frozen=True)
class Thinned:
    """A payload whose series were thinned: *shown* of *total* rows kept.

    The rows were kept by :func:`thin_positions` over *bins* time bins, by
    :func:`thin_points` when *points* is true, or by :func:`thin_order_lines`
    when *orders* is true.
    """

    shown: int
    total: int
    bins: int
    points: bool = False
    orders: bool = False

    @property
    def note(self) -> str:
        """One sentence for the card under the plot."""
        if self.points:
            return (
                f"The plot shows {self.shown:,} of {self.total:,} events. "
                "Where several events fall on the same spot of the screen, "
                "it shows the largest one."
            )
        if self.orders:
            return (
                f"The lines show {self.shown:,} of {self.total:,} rows. "
                f"In each of {self.bins:,} time steps, each order keeps its "
                "lowest, highest and last rank."
            )
        return (
            f"The lines show {self.shown:,} of {self.total:,} rows. "
            f"Each of {self.bins:,} time steps keeps its first, last, lowest "
            "and highest value, so every spike is still drawn."
        )


def thin_positions(
    timestamp: pd.Series | pd.DatetimeIndex | np.ndarray,
    *series: pd.Series | np.ndarray,
    bins: int | None = SERIES_BINS,
) -> np.ndarray | None:
    """The row positions a plot *bins* columns wide needs to draw *series*.

    Splits the time span of *timestamp* into *bins* equal bins.  In each bin
    it keeps the first and the last row, and the rows that hold the lowest
    and the highest value of each of *series*.  A line through the kept rows
    has the same lowest and highest value in every bin as a line through all
    the rows, so every spike is still drawn.  It also keeps the rows where a
    series starts or stops having values, so the gaps in a line stay where
    they are.

    Returns the positions in increasing order, or ``None`` when there is
    nothing to thin: *bins* is ``None``, there are no more than four rows
    per bin, the times are not in order, or they span no time.
    """
    n = len(timestamp)
    if bins is None or n <= 4 * bins:
        return None
    t = pd.DatetimeIndex(timestamp).asi8
    span = t[-1] - t[0]
    if span <= 0 or (np.diff(t) < 0).any():
        return None
    b = np.minimum(((t - t[0]) / span * bins).astype(np.int64), bins - 1)
    starts = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    keep = np.zeros(n, dtype=bool)
    keep[starts] = True
    keep[np.r_[starts[1:] - 1, n - 1]] = True
    for values in series:
        v = np.asarray(values, dtype=float)
        if len(v) != n:
            raise ConfigError("Each series must have one value per timestamp.")
        missing = np.isnan(v)
        if missing.all():
            continue
        # The bins are in order, so after a sort by (bin, value) the first
        # row of each bin is that bin's lowest value.
        for key in (np.where(missing, np.inf, v), np.where(missing, np.inf, -v)):
            keep[np.lexsort((key, b))[starts]] = True
        edges = np.flatnonzero(missing[1:] != missing[:-1])
        keep[edges] = True
        keep[edges + 1] = True
    return np.flatnonzero(keep)


def thin_payload(payload: dict[str, Any], bins: int | None) -> dict[str, Any]:
    """Thin every series of *payload* that runs along ``payload["timestamp"]``.

    A series is a NumPy array or a pandas Series with one value per
    timestamp.  The lowest and highest values are kept by
    :func:`thin_positions` over all the numeric series at once, so the
    series stay aligned.  The payload gains ``"thinned"``: a
    :class:`Thinned`, or ``None`` when nothing was thinned.
    """
    timestamp = payload["timestamp"]
    n = len(timestamp)
    keys = [
        key
        for key, value in payload.items()
        if key != "timestamp"
        and isinstance(value, pd.Series | np.ndarray)
        and value.ndim == 1
        and len(value) == n
    ]
    numeric = [
        pd.Series(payload[k]).to_numpy(dtype=float, na_value=np.nan)
        for k in keys
        if pd.api.types.is_numeric_dtype(payload[k])
    ]
    keep = thin_positions(timestamp, *numeric, bins=bins)
    if keep is None or bins is None:
        return {**payload, "thinned": None}
    out = dict(payload)
    for key in ("timestamp", *keys):
        value = payload[key]
        out[key] = (
            value.iloc[keep].reset_index(drop=True)
            if isinstance(value, pd.Series)
            else value[keep]
        )
    out["thinned"] = Thinned(len(keep), n, bins)
    return out


def thin_frame(
    df: pd.DataFrame, time_col: str, columns: list[str], bins: int | None
) -> tuple[pd.DataFrame, Thinned | None]:
    """Thin the rows of *df* by :func:`thin_positions` over *columns*.

    Columns of *columns* that *df* does not have are skipped.
    """
    present = [c for c in columns if c in df.columns]
    keep = thin_positions(df[time_col], *(df[c] for c in present), bins=bins)
    if keep is None or bins is None:
        return df, None
    return df.iloc[keep], Thinned(len(keep), len(df), bins)


def thin_points(
    df: pd.DataFrame,
    *,
    y: str,
    by: list[str],
    size: str,
    bins: int | None = SERIES_BINS,
    rows: int = 300,
    x: str = "timestamp",
    log_y: bool = False,
) -> tuple[pd.DataFrame, Thinned | None]:
    """Keep one point of *df* per spot of the screen: the one with the largest *size*.

    The plot's *x* axis (by default ``timestamp``) is split into *bins*
    columns and the *y* axis into *rows* rows.  With *log_y*, the rows are
    cut on the log of *y*, as a log axis draws them.  In each cell, for each
    group of *by*, only the row with the largest *size* is kept, so the
    largest marker still shows.  Returns *df* unchanged and ``None`` when
    there are no more rows than *bins*, or *bins* is ``None``.
    """
    if bins is None or len(df) <= bins:
        return df, None
    if pd.api.types.is_datetime64_any_dtype(df[x]):
        u = pd.DatetimeIndex(df[x]).asi8.astype(float)
    else:
        u = df[x].to_numpy(dtype=float)
    v = df[y].to_numpy(dtype=float)
    if log_y:
        # A log axis does not draw values at or below zero.
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(v > 0, np.log10(v), np.nan)

    # Positions, not index labels: an index may repeat a label.
    cells = df.reset_index(drop=True).assign(
        _col=_screen_cells(u, bins), _row=_screen_cells(v, rows)
    )
    keep = np.sort(
        cells.sort_values(size, ascending=False, kind="stable")
        .drop_duplicates([*by, "_col", "_row"])
        .index.to_numpy()
    )
    if len(keep) == len(df):
        return df, None
    return df.iloc[keep], Thinned(len(keep), len(df), bins, points=True)


def _screen_cells(values: np.ndarray, count: int) -> np.ndarray:
    """The cell, from 0 to *count* - 1, of each of *values* on an axis that spans them.

    A missing value gets cell -1.
    """
    cells = np.full(len(values), -1, dtype=np.int64)
    present = ~np.isnan(values)
    if not present.any():
        return cells
    lo, hi = values[present].min(), values[present].max()
    if hi > lo:
        cells[present] = np.minimum(
            ((values[present] - lo) / (hi - lo) * count).astype(np.int64), count - 1
        )
    else:
        cells[present] = 0
    return cells


def thin_order_lines(
    df: pd.DataFrame,
    *,
    y: str,
    order: str = "id",
    bins: int | None = SERIES_BINS,
) -> tuple[pd.DataFrame, Thinned | None]:
    """Thin the rows of *df* that draw one line per *order* along ``timestamp``.

    The time span of *df* is split into *bins* columns.  In each column,
    each order keeps the row with its lowest and the row with its highest
    *y*: a line through the kept rows covers the same span of *y* in every
    column as a line through all the rows.  Of rows with the same *y*, the
    latest is kept.  Each order also keeps its last row in each column, so
    its line leaves the column at the right *y* and ends where it ends.
    The rows stay in their order.

    Returns *df* unchanged and ``None`` when there are no more rows than
    *bins*, *bins* is ``None``, or no row can be dropped.
    """
    n = len(df)
    if bins is None or n <= bins:
        return df, None
    col = _screen_cells(pd.DatetimeIndex(df["timestamp"]).asi8.astype(float), bins)
    code = pd.factorize(df[order])[0]
    v = df[y].to_numpy(dtype=float)
    pos = np.arange(n)
    keep = np.zeros(n, dtype=bool)
    # After a sort by (order, column, value, latest first), the first row of
    # each (order, column) is the latest row with its extreme value.  With
    # no value, it is the latest row.
    for key in (v, -v, np.zeros(n)):
        o = np.lexsort((-pos, key, col, code))
        c, k = code[o], col[o]
        keep[o[np.r_[True, (c[1:] != c[:-1]) | (k[1:] != k[:-1])]]] = True
    if keep.all():
        return df, None
    kept = np.flatnonzero(keep)
    return df.iloc[kept], Thinned(len(kept), n, bins, orders=True)


def depth_raster(
    depth: pd.DataFrame,
    *,
    width: int = SERIES_BINS,
    max_rows: int = 600,
) -> dict[str, Any] | None:
    """The depth heatmap as a grid of cells: price rows by time columns.

    *depth* is the ``depth`` frame of :func:`prepare_depth_heatmap_data`.
    Each price level holds its volume from one of its rows until the next
    one, as the heatmap's lines do.  A cell holds the largest volume of any
    level in its price row while that level overlaps its time column, so
    every spike is still drawn.  A cell no level covers, or covers with no
    volume, is ``NaN``.

    There is one price row per price step, or fewer when that would make
    more than *max_rows* rows; then each row covers several steps.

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
    step = max(step, price_range / (max_rows - 1)) if price_range > 0 else step
    rows = round(price_range / step) + 1

    t0, t1 = int(t.min()), int(t.max())
    span = max(t1 - t0, 1)

    def column(times: np.ndarray) -> np.ndarray:
        cols = ((times - t0) / span * width).astype(np.int64)
        return np.clip(cols, 0, width - 1)

    # Segment i holds volume[i] from t[i] until t[i + 1] at price[i].
    start = column(t[:-1][segment])
    # A segment that ends on a column edge does not reach into that column.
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


# ---------------------------------------------------------------------------
# Prepare functions — one per plot face
# ---------------------------------------------------------------------------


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


def _trade_tape_mid(
    trades: pd.DataFrame,
    spread: pd.DataFrame | None,
) -> pd.DataFrame:
    """Reference mid line for the trade tape, one row per trade timestamp.

    Lollipop stems hang off a mid/microprice line.  When a *spread* frame is
    available (``best_bid_price`` / ``best_ask_price``), the anchor is the true
    ``(bid + ask) / 2`` sampled as-of each trade, from the quotes that can be
    read as a price (:func:`~ob_analytics.depth.readable_quotes`).  Otherwise
    the tape is self-contained and the anchor is a rolling-median proxy of the
    trade price itself -- a smooth spine that still lets buys sit above and
    sells below without pretending to be the book mid.
    """
    out = trades[["timestamp"]].copy()
    if spread is not None and not spread.empty:
        sp = spread[["timestamp", "best_bid_price", "best_ask_price"]].dropna()
        sp = sp.assign(mid=_readable_mid(sp)).dropna(subset=["mid"])
        if not sp.empty:
            sp = sp.sort_values("timestamp", kind="stable")
            merged = pd.merge_asof(
                out.sort_values("timestamp", kind="stable"),
                sp[["timestamp", "mid"]],
                on="timestamp",
                direction="nearest",
            )
            out["mid"] = merged.set_index(out.sort_values("timestamp").index)["mid"]
            if out["mid"].notna().any():
                return out
    # Fallback: rolling median of trade price (centered, robust to the spike).
    n = len(out)
    window = max(3, min(21, n // 5 or 1))
    out["mid"] = (
        trades["price"]
        .rolling(window=window, center=True, min_periods=1)
        .median()
        .to_numpy()
    )
    return out


def prepare_trade_tape_l2_data(
    trades: pd.DataFrame,
    spread: pd.DataFrame | None = None,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Prepare data for the L2 signed-lollipop trade tape.

    Each trade is one lollipop: a stem from the mid/microprice line up to the
    execution price (buys lift the ask, so they sit above; sells hit the bid,
    below), tipped by a marker whose size encodes the trade volume on a
    rank-3 (cube-root) scale.  The price axis is padded to the *data extent*
    within the time window -- trade prices are **never** quantile-clipped, so a
    rare spike print stays fully visible.

    Pass *spread* (e.g. :func:`ob_analytics.depth.get_spread`) to anchor stems
    on the true book mid; without it, a rolling-median price proxy is used.
    """
    start_time, end_time = _default_start_end(trades, start_time, end_time)
    filtered = trades[
        (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
    ]
    _, y_breaks = _price_axis_breaks(
        filtered["price"].min() if not filtered.empty else 0.0,
        filtered["price"].max() if not filtered.empty else 1.0,
    )

    mid_line = _trade_tape_mid(filtered, spread)
    tape = filtered[["timestamp", "price", "volume", "direction"]].copy()
    tape["mid"] = mid_line["mid"].to_numpy()
    tape["marker_area"] = lollipop_marker_areas(tape["volume"])

    # No clipping: the y-range is the full price extent within the window,
    # padded, so the prints a tape exists to show (spikes) are never cut
    # mid-marker.
    y_range = padded_range(
        price_y_range(filtered["price"]) if not filtered.empty else None
    )

    return {
        "filtered_trades": filtered,
        "y_breaks": y_breaks,
        "buys": tape[tape["direction"] == "buy"],
        "sells": tape[tape["direction"] == "sell"],
        "mid_line": mid_line.sort_values("timestamp", kind="stable"),
        "y_range": y_range,
    }


#: What the depth heatmap shows when it is given no depth rows at all.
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


def prepare_depth_heatmap_data(
    depth: pd.DataFrame,
    spread: pd.DataFrame | None = None,
    trades: pd.DataFrame | None = None,
    show_mp: bool = True,
    show_all_depth: bool = False,
    col_bias: float = 1.0,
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
) -> dict[str, Any]:
    """Prepare data for the price-level depth heatmap.

    ``col_bias`` is the gamma of a power-law color normalization
    (``volume ** col_bias`` mapped onto the colormap). ``1.0`` (the
    default) is linear: high-volume walls stand out against a dark
    field. Values in ``(0, 1)`` progressively brighten low-volume
    levels, revealing near-touch structure in heavy-tailed books
    (``0.1`` matches the R package's palette bias). Values ``<= 0``
    select a log10 scale.

    By default a price level that does not change in the window is left
    out: it would be one flat line from start to end. When no level changes
    at all, every level is kept instead, so a quiet book still draws.
    ``show_all_depth=True`` keeps every level in all cases.

    The payload's ``notice`` is ``None`` or a short sentence for the
    renderer to show on the chart: why the heatmap is empty, or that no
    level changed.

    ``iceberg_lines``, ``iceberg_refills`` and ``hidden_trades`` are the
    optional hidden-liquidity overlay (see :func:`prepare_hidden_liquidity_overlay`),
    already clipped to the caller's display window. ``None``
    (the default) draws the heatmap with no overlay.  The payload's
    ``iceberg_chains`` holds the lines one chain per iceberg
    (:func:`iceberg_chains`).

    ``color_limits`` is the volume range the colours span
    (:func:`color_limits`).  With *price_by*, ``price_ticks`` are price axis
    ticks *price_by* apart across ``y_range``; otherwise it is ``None``.

    A long quote line is thinned to *time_bins* time steps by
    :func:`thin_positions`; ``None`` keeps every row.  The payload's
    ``thinned`` says how many rows were kept.
    """
    resolve_level("depth_heatmap", level)
    depth_local = depth.copy()

    # The first step that leaves no rows names the reason the heatmap is empty.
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
        # Only an empty depth frame leaves the window unset.
        depth_filtered = depth_local
    else:
        depth_filtered = filter_depth(
            depth_local, start_time=start_time, end_time=end_time
        )
    if notice is None and depth_filtered.empty:
        notice = "No resting orders in this time window."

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
            # Leaving out every level would draw an empty chart; the flat
            # lines are what a quiet book has to show.
            notice = "No price level changed in this window, so every level is drawn."
        else:
            depth_filtered = depth_filtered[
                ~depth_filtered["price"].isin(unchanged["price"])
            ]

    depth_filtered.loc[depth_filtered["volume"] == 0, "volume"] = np.nan

    if notice is not None:
        log = logger.warning if depth_filtered.empty else logger.info
        log("Depth heatmap: {}", notice)

    y_range = price_y_range(depth_filtered["price"])
    if y_range is None:
        # Nothing to draw from the book: frame the midprice and trades instead.
        y_range = price_y_range(
            spread["best_bid_price"] if spread is not None else None,
            spread["best_ask_price"] if spread is not None else None,
            trades["price"] if trades is not None else None,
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
        "color_limits": color_limits(depth_filtered["volume"], col_bias),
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


def price_level_changes(depth: pd.DataFrame) -> pd.DataFrame:
    """The size added to and removed from each price level, one row per change.

    *depth* holds one row per price-level update with the level's new
    resting size.  Each row here is the change from the level's previous
    size: ``action`` is ``"created"`` when size was added and ``"deleted"``
    when it was removed, and ``volume`` is the size of the change.  The
    opening book (the rows at the table's first timestamp) is the starting
    point, not a change, and updates that do not change the size are left
    out.

    A price level has no order identity, so a removal can be a cancel or a
    fill.

    Returns
    -------
    pandas.DataFrame
        ``timestamp``, ``price``, ``volume``, ``direction`` and ``action``,
        in time order.
    """
    columns = ["timestamp", "price", "volume", "direction", "action"]
    if depth.empty:
        return depth[columns[:4]].assign(action=pd.Series(dtype=object))
    ordered = depth.sort_values("timestamp", kind="stable")
    keys = [ordered["direction"].astype(str), ordered["price"]]
    previous = ordered.groupby(keys, sort=False)["volume"].shift(fill_value=0)
    change = ordered["volume"] - previous
    keep = (ordered["timestamp"] > ordered["timestamp"].iloc[0]) & (change != 0)
    changes = ordered.loc[keep, columns[:4]].copy()
    changes["volume"] = change[keep].abs()
    changes["action"] = np.where(change[keep] > 0, "created", "deleted")
    return changes.reset_index(drop=True)


def prepare_order_activity_l2_data(
    depth: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
    volume_from: float | None = None,
    volume_to: float | None = None,
    *,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Prepare data for a map of the size added to and removed from each price level.

    The changes come from the depth table (:func:`price_level_changes`), so
    the map needs no per-order events: ``created`` holds the size added to a
    level and ``deleted`` the size removed from it.

    Many changes can fall on one spot of the screen.  With *time_bins*, the
    time axis is split into that many columns and the price axis into rows,
    and each spot keeps only its largest change of each side and action
    (:func:`thin_points`); ``None`` keeps every change.  The payload's
    ``thinned`` says how many changes were kept.

    Each change has a ``marker_area``, its dot's area in points squared from
    :func:`normalized_marker_areas`, and ``price_ticks`` holds the price axis
    ticks (:func:`rounded_price_ticks`).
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

    if price_from is None:
        price_from = float(events["price"].quantile(0.01))
    if price_to is None:
        price_to = float(events["price"].quantile(0.99))

    events = events[(events["price"] >= price_from) & (events["price"] <= price_to)]
    events, thinned = thin_points(
        events,
        y="price",
        by=["action", "direction"],
        size="volume",
        bins=time_bins,
    )

    # One size rule for the added and the removed dots, so they compare:
    # linear up to the largest change, so the many small changes stay small.
    events = events.assign(
        marker_area=normalized_marker_areas(
            events["volume"], lo=20.0, hi=200.0, ref_quantile=1.0
        )
    )
    created = events[events["action"] == "created"]
    deleted = events[events["action"] == "deleted"]

    price_lo, price_hi = events["price"].min(), events["price"].max()
    price_by, _ = _price_axis_breaks(price_lo, price_hi)
    price_ticks = (
        rounded_price_ticks(price_lo, price_hi, price_by) if len(events) else None
    )

    return {
        "events": events,
        "created": created,
        "deleted": deleted,
        "price_by": price_by,
        "price_ticks": price_ticks,
        "thinned": thinned,
    }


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
    max_spans: int = 2000,
    marker_threshold: int = 300,
    iceberg_lines: pd.DataFrame | None = None,
    iceberg_refills: pd.DataFrame | None = None,
    hidden_trades: pd.DataFrame | None = None,
    *,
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

    Dense books (LOBSTER emits 10^4--10^5 lifelines) are degraded by density:
    above *max_spans* total spans, every fill/partial/resting span is kept and
    only the cancellation flood is sampled, with a ``shown_of`` ratio the
    renderer annotates.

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

    # Lifecycles overlapping the window, clipped to it for display.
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

    # Three terminal fates; filled/partial collapse to "filled".  Colour and the
    # end-marker encode fate; line width encodes size.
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

    # Degrade by density: keep every fill (the rare, telling outcome) and
    # sample the cancelled/resting flood down to the remaining budget so all
    # three fates stay represented; report the ratio for an annotation.
    n_total = len(spans)
    shown_of = None
    if n_total > max_spans:
        keep = spans[spans["fate"] == "filled"]
        flood = spans[spans["fate"] != "filled"]
        budget = max(0, max_spans - len(keep))
        if len(flood) > budget:
            flood = flood.sample(n=budget, random_state=0)
        spans = pd.concat([keep, flood]).sort_index()
        shown_of = (len(spans), n_total)

    if spans.empty:
        price_by, y_range = 1.0, None
    else:
        price_by, _ = _price_axis_breaks(spans["price"].min(), spans["price"].max())
        y_range = (float(spans["price"].min()), float(spans["price"].max()))

    # Line width encodes size: lw = 0.5 + 4*(size / max size).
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
        "show_markers": n_total <= marker_threshold,
        "iceberg_lines": iceberg_lines,
        "iceberg_chains": iceberg_chains(iceberg_lines),
        "iceberg_refills": iceberg_refills,
        "hidden_trades": hidden_trades,
    }


def prepare_queue_position_data(
    events: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    marker_threshold: int = 400,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
    queue: pd.DataFrame | None = None,
    lifecycles: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """L3 (MBO) queue position: each touch order's FIFO rank over time, by fate.

    Consumes the queue engine (:func:`ob_analytics.queue.queue_positions` at the
    touch) and joins each order's terminal outcome
    (:func:`~ob_analytics.book.order_lifecycles`), so a trajectory traces an
    order marching toward the front (rank 1) as the orders ahead fill or cancel,
    coloured by how it ended.  Visible-only: hidden orders and market orders
    are absent.  *events* must be classified (the ``type`` column of
    :func:`~ob_analytics.analytics.set_order_types`) and carry ``fill``.

    Returns one frame per fate (``filled`` / ``cancelled`` / ``resting``) with
    ``timestamp``, ``id``, ``rank``, ``age_s``, in time order; ``ends``, the
    last row of each filled and each cancelled order (where its terminal
    mark goes);
    ``max_rank`` for the (inverted) y-axis; and ``show_markers`` (terminal
    × / ○ only when few enough orders).

    With *time_bins*, each order's line is thinned to its lowest, highest
    and last rank in each of that many time steps (:func:`thin_order_lines`); ``None``
    keeps every row.  The payload's ``thinned`` says how many rows were kept.

    *queue* is ``queue_positions(events, levels="touch")`` and *lifecycles*
    is ``order_lifecycles(events)``, when the caller already has them;
    ``None`` (the default) builds each here.
    """
    resolve_level("queue_position", level)
    from ob_analytics.queue import queue_positions

    start_time, end_time = _default_start_end(events, start_time, end_time)
    q = queue if queue is not None else queue_positions(events, levels="touch")
    q = q[(q["timestamp"] >= start_time) & (q["timestamp"] <= end_time)]

    fate_map = {
        "filled": "filled",
        "partial": "filled",
        "cancelled": "cancelled",
        "resting": "resting",
    }
    life = _lifecycles_of(events, lifecycles)[["id", "outcome"]]
    q = q.merge(life, on="id", how="left")
    q["fate"] = q["outcome"].map(fate_map).fillna("resting")
    # Time order, so each order's rows already run along its trajectory.
    q = q.sort_values("timestamp", kind="stable")

    max_rank = int(q["rank"].max()) if not q.empty else 1
    show_markers = q["id"].nunique() <= marker_threshold
    q, thinned = thin_order_lines(q, y="rank", bins=time_bins)
    fates = {fate: q[q["fate"] == fate] for fate in ("filled", "cancelled", "resting")}
    return {
        **fates,
        # A still-resting order has no end mark.
        "ends": {
            fate: fates[fate].groupby("id", sort=False).tail(1)
            for fate in ("filled", "cancelled")
        },
        "max_rank": max_rank,
        "show_markers": show_markers,
        "thinned": thinned,
    }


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
    return thin_payload(payload, time_bins)


def prepare_liquidity_at_touch_l3_data(
    events: pd.DataFrame,
    *,
    side: str = "bid",
    n_time: int = 200,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """L3 (MBO) queue composition at the touch: order age by FIFO rank over time.

    The per-order counterpart to the L2 best-size step line: the FIFO queue
    engine (:func:`ob_analytics.queue.queue_age_grid`) snapshots the touch
    queue at *n_time* instants, and each cell is the age of the order at that
    rank -- pale columns are recent churn, dark are sticky liquidity, the front
    (rank 1) is the HFT queue-position frontier.  Visible-only: hidden orders
    and market orders are absent.  *events* must be classified (the ``type``
    column of :func:`~ob_analytics.analytics.set_order_types`) and carry
    ``fill``.

    Returns ``ages`` (a ``max_rank`` x ``n_time`` array, NaN where the queue is
    short), ``times`` (column timestamps), ``max_rank`` and ``side``.
    """
    from ob_analytics.queue import _empty_age_grid, queue_age_grid

    # Checked on the whole run: a window with no events is an empty grid, but
    # a run with none is an L2 run, which has no queue to compose.
    require_per_order_events(events, "queue composition")
    start_time, end_time = _default_start_end(events, start_time, end_time)
    win = events[
        (events["timestamp"] >= start_time) & (events["timestamp"] <= end_time)
    ]
    if win.empty:
        grid = _empty_age_grid()
    else:
        grid = queue_age_grid(win, side=side, n_time=n_time)
    return {
        "ages": grid.to_numpy(dtype=float),
        "times": grid.columns.to_numpy(),
        "max_rank": len(grid),
        "side": side,
    }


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
    book) has no mid of either kind, so neither line is drawn there.
    Optionally overlays executions (buy/sell dots at trade price) when
    *trades* is given.

    A long series is thinned to *time_bins* time steps by
    :func:`thin_positions`; ``None`` keeps every row.  The payload's
    ``thinned`` says how many rows were kept.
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
    # A readable quote with no size at the touch draws its plain mid.
    micro = micro_price(win).to_numpy(dtype=float)
    micro = np.where(np.isnan(micro), mid, micro)

    out_trades = None
    if trades is not None and not trades.empty:
        out_trades = trades[
            (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
        ][["timestamp", "price", "direction"]]

    payload = {
        "timestamp": win["timestamp"].reset_index(drop=True),
        "best_bid_price": bid,
        "best_ask_price": ask,
        "mid": mid,
        "microprice": micro,
        "trades": out_trades,
        "y_range": price_y_range(win["best_bid_price"], win["best_ask_price"]),
    }
    return thin_payload(payload, time_bins)


#: Window lengths the spread face can average over, shortest first: a
#: window of round length reads more easily than one of 7.3 seconds.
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
        # A closing point at the end of the last window, holding its values,
        # so the steps draw that window its full length.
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
                f"Each point is the mean spread over {_duration_text(step)}, "
                "weighted by time; the band runs from the smallest to the "
                "largest spread."
            ),
        )
    highest = payload["spread_max"]
    top = float(np.nanmax(payload["spread"] if highest is None else highest))
    payload["y_range"] = (0.0, top * 1.08 if top > 0 else 1.0)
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
      trade and the 1st to 99th percentile of the quotes.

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
        changes, and ``thinned``.  A long series is thinned to *time_bins*
        time steps by :func:`thin_positions`; ``None`` keeps every row.
        ``thinned`` says how many rows were kept.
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
    # The table also changes when only a size changes; the lines do not.
    # Two missing values count as the same (last_price before the first trade).
    previous = prices.shift()
    same = prices.eq(previous) | (prices.isna() & previous.isna())
    lines = win[~same.all(axis=1)]
    payload = {
        "timestamp": lines["timestamp"].reset_index(drop=True),
        "best_bid_price": lines["best_bid_price"].to_numpy(dtype=float),
        "best_ask_price": lines["best_ask_price"].to_numpy(dtype=float),
        "last_price": lines["last_price"].to_numpy(dtype=float),
        # From every row, not just the changes: one far quote is one change.
        "y_range": _l1_y_range(win),
    }
    return thin_payload(payload, time_bins)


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
    font so the three columns do not run into each other.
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
    # About 0.7 em per bold digit; each column is about 95 pt wide.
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
    every trade price stays in view.
    """
    quotes = pd.concat([l1["best_bid_price"], l1["best_ask_price"]]).dropna()
    if not quotes.empty:
        quotes = quotes.quantile([0.01, 0.99])
    return price_y_range(quotes, l1["last_price"])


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
    no spread, and no part in the price range.

    A long series is thinned to *time_bins* time steps by
    :func:`thin_positions`; ``None`` keeps every row.  The payload's
    ``thinned`` says how many rows were kept.
    """
    resolve_level("book_signals", level)
    start_time, end_time = _default_start_end(depth_summary, start_time, end_time)
    win = depth_summary[
        (depth_summary["timestamp"] >= start_time)
        & (depth_summary["timestamp"] <= end_time)
    ]

    mid = _readable_mid(win)
    # An empty side is a price of 0: in the spread or the range it would
    # stretch the axis down to zero and flatten the lines at the top.
    readable = ~np.isnan(mid)
    bid = np.where(readable, win["best_bid_price"].to_numpy(dtype=float), np.nan)
    ask = np.where(readable, win["best_ask_price"].to_numpy(dtype=float), np.nan)
    quotes = win[readable]

    levels = imbalance_levels(win, levels)

    micro = micro_price(win).to_numpy(dtype=float)
    obi = book_imbalance(win, levels=1).to_numpy(dtype=float)
    obi_depth = book_imbalance(win, levels=levels).to_numpy(dtype=float)

    payload = {
        "timestamp": win["timestamp"].reset_index(drop=True),
        "best_bid_price": bid,
        "best_ask_price": ask,
        "mid": mid,
        "microprice": micro,
        "obi": obi,
        "obi_depth": obi_depth,
        "levels": levels,
        "y_range": price_y_range(quotes["best_bid_price"], quotes["best_ask_price"]),
    }
    return thin_payload(payload, time_bins)


def _plain_number(value: float, digits: int | None = None) -> str:
    """*value* written out in full, with no exponent and no trailing zeros.

    With *digits*, rounded to that many significant figures first.
    """
    if digits is not None:
        value = float(f"{value:.{digits}g}")
    return np.format_float_positional(float(value), unique=True, trim="-")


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


def _too_few_trades(count: int, needed: int, what: str) -> str:
    """The card text of a trade face with *count* trades, when *what* needs *needed*."""
    if count == 0:
        return "No trades to draw.\nNo trade in this window."
    return f"Too few trades to draw.\n{count:,} trades; {what} needs {needed:,}."


#: How many bars the trade-size distribution draws on each side.
TRADE_SIZE_BINS = 30

#: The share of the smallest trades the trade-size axis starts above, so a few
#: tiny trades do not stretch it across many powers of ten.
TRADE_SIZE_LOW_QUANTILE = 0.01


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
    trades do not stretch it; trades below that size are left out, and
    ``notice`` says how many.  Buys are drawn above the zero line and sells
    below it, so the two distributions can be compared bar by bar.  A trade
    with no aggressor side gets one from the tick rule
    (:func:`~ob_analytics.trade_sign.resolve_direction`).

    The payload holds ``size_edges`` (the *size_bins* + 1 bin edges, in the
    instrument's units), ``buy_counts`` and ``sell_counts`` (trades per bin),
    ``x_ticks`` / ``x_tick_labels`` (tick sizes and their plain labels),
    ``y_ticks`` / ``y_tick_labels`` (count positions, sells negative, and
    their labels without a sign), ``y_range``, ``notice`` and ``too_few``.
    With fewer than *min_trades* trades (default :data:`MIN_TRADES`),
    ``too_few`` says so and the face draws that message in place of the bars.
    """
    resolve_level("trade_size", level)
    start_time, end_time = _default_start_end(trades, start_time, end_time)
    win = trades[
        (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
    ]
    win = win[win["volume"] > 0]  # a size of zero has no logarithm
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
    # "lower" picks a size that some trade has, so no more than 1% fall below.
    lo = float(np.quantile(size, TRADE_SIZE_LOW_QUANTILE, method="lower"))
    hi = float(size.max())
    if not hi > lo:  # every trade the same size
        lo, hi = lo - 0.05, hi + 0.05
    edges = np.linspace(lo, hi, size_bins + 1)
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
    the traded price range into at most *price_bins* bins.  The payload holds
    ``profile`` (that table, with ``price_mid``, the centre of each bin),
    ``bin_height`` (the width of a bin in price), ``y_range`` and
    ``too_few``.  With fewer than *min_trades* trades (by default, none),
    ``too_few`` says so and the face draws that message in place of the bars.
    """
    from ob_analytics.bars import volume_profile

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
    profile["price_mid"] = (profile["price_low"] + profile["price_high"]) / 2
    lo = float(profile["price_low"].iloc[0])
    hi = float(profile["price_high"].iloc[-1])
    return {
        "profile": profile,
        "bin_height": float(profile["price_high"].iloc[0] - lo),
        "y_range": padded_range((lo, hi), 0.02),
        "too_few": "",
    }


#: The fewest ended orders a placement-distance bin of the order outcome
#: needs before its bar is drawn at full strength; a bar of fewer is faded.
MIN_BIN_ORDERS = 30


def _distance_label(low: float, high: float) -> str:
    """The x label of one placement-distance bin, in basis points."""
    if np.isinf(low):
        return f"< {high:g}"
    if np.isinf(high):
        return f"\u2265 {low:g}"
    return f"{low:g} to {high:g}"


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
    Orders still resting are left out.

    The payload holds ``bins`` (the
    :func:`~ob_analytics.book.fill_rate_by_distance` table, with ``label``,
    the bin's x label, ``filled_pct`` and ``partial_pct``, the two shares in
    percent, and ``thin``, whether the bin holds fewer than *min_bin_orders*
    orders), ``min_bin_orders``, ``touch_at`` (the x position of the bin
    edge at a distance of 0, between two bars, or ``None`` when no edge is
    at 0), ``notice`` and ``too_few``.  A thin bar is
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
    # The touch sits on the edge at 0 between two bars, when one is there.
    at_touch = np.flatnonzero(bins["distance_low"].to_numpy() == 0)
    payload["touch_at"] = float(at_touch[0]) - 0.5 if at_touch.size else None
    if bins["thin"].any():
        payload["notice"] = (
            f"Faded bars hold fewer than {min_bin_orders} orders, too few to "
            "read a rate from."
        )
    payload["bins"] = bins
    return payload


def _per_second_vwap(tr: pd.DataFrame) -> pd.DataFrame:
    """Collapse a tape to one volume-weighted lollipop per (second, side).

    Dense tapes (LOBSTER: tens of thousands of prints) saturate into an
    unreadable smear of overlapping markers.  Bucketing to one-second VWAPs
    keeps the shape of the tape -- when and on which side size traded -- while
    cutting the marker count by one to two orders of magnitude.  ``mid`` and
    ``marker_area`` are recomputed downstream against the aggregated rows.
    """
    if tr.empty:
        return tr.iloc[0:0][["timestamp", "price", "volume", "direction"]]
    g = tr.assign(_sec=tr["timestamp"].dt.floor("1s"))
    g = g.assign(_pv=g["price"] * g["volume"])
    agg = (
        g.groupby(["_sec", "direction"], observed=True)
        .agg(volume=("volume", "sum"), pv=("_pv", "sum"))
        .reset_index()
    )
    agg = agg[agg["volume"] > 0]
    agg["price"] = agg["pv"] / agg["volume"]
    agg = agg.rename(columns={"_sec": "timestamp"}).drop(columns="pv")
    return agg[["timestamp", "price", "volume", "direction"]]


def prepare_trade_tape_l3_data(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    spread: pd.DataFrame | None = None,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
    density_threshold: int = 1500,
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

    When the window holds more than *density_threshold* executions the lollipops
    are aggregated to one-second VWAPs (``dense=True``); the per-trade maker
    spans are still returned so the renderer can draw them thin underneath.
    """
    from ob_analytics.analytics import maker_resting_times

    start_time, end_time = _default_start_end(trades, start_time, end_time)
    tr = maker_resting_times(
        events,
        trades[(trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)],
    )

    # Optional deliberate price crop only; default keeps every print on-axis.
    if not tr.empty:
        if price_from is not None:
            tr = tr[tr["price"] >= price_from]
        if price_to is not None:
            tr = tr[tr["price"] <= price_to]

    tr = tr.copy()

    mid_line = _trade_tape_mid(tr, spread)
    tr["mid"] = mid_line["mid"].to_numpy()
    tr["marker_area"] = lollipop_marker_areas(tr["volume"])

    dense = len(tr) > density_threshold
    if dense:
        agg = _per_second_vwap(tr)
        agg_mid = _trade_tape_mid(agg, spread)
        agg["mid"] = agg_mid["mid"].to_numpy()
        agg["marker_area"] = lollipop_marker_areas(agg["volume"])
        lolli_buys = agg[agg["direction"] == "buy"]
        lolli_sells = agg[agg["direction"] == "sell"]
    else:
        lolli_buys = tr[tr["direction"] == "buy"]
        lolli_sells = tr[tr["direction"] == "sell"]

    # y-range spans every print (and its mid), padded, never a quantile clip.
    y_range = padded_range(
        price_y_range(tr["price"], mid_line["mid"]) if not tr.empty else None
    )

    return {
        "buys": tr[tr["direction"] == "buy"],
        "sells": tr[tr["direction"] == "sell"],
        "lolli_buys": lolli_buys,
        "lolli_sells": lolli_sells,
        "mid_line": mid_line.sort_values("timestamp", kind="stable"),
        "dense": dense,
        "y_range": y_range,
    }


def prepare_cancellations_l3_data(
    events: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    age_floor_s: float = 1e-3,
    distance_floor_bps: float = 0.05,
    distance_cap_bps: float = 1_000.0,
    bins: int = 30,
    *,
    lifecycles: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Per-order cancellations: each cancelled order as one age x distance point.

    The L3 (MBO) counterpart to the ``cancellations`` volume map.  Where the L2
    map aggregates cancelled *volume* over price and time, this keeps each
    cancelled order as a distinct point: ``age_s`` (seconds it rested between
    creation and deletion) against ``distance_from_touch`` (absolute bps from
    the prevailing best at creation), split by side.

    Cancellations are deleted *cancelled-limit* orders, matching the L2 face.
    The table comes from :func:`~ob_analytics.analytics.cancelled_orders`;
    this step keeps the orders cancelled inside the window and puts both axes
    on a log scale.
    Both axes are heavy-tailed and span several orders of magnitude -- the
    latent populations (fleeting sub-100ms fishing at the touch, patient
    human-scale orders, deep orders pulled later) only separate on **log-log**
    axes, so the face is a per-side density, not a linear scatter: each side's
    orders counted in a *bins* x *bins* grid of cells, evenly spaced on both
    log axes and shared by the two sides.
    Instead of clipping the tails (which also clips the structure) the floors
    *age_floor_s* / *distance_floor_bps* keep instant cancels and at-touch
    placements on-scale (log cannot show zero).  *distance_cap_bps* drops only
    the degenerate aggressiveness values (orders priced against a near-empty
    opposite best, which blow up to absurd bps) -- not real resting depth.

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

    # Floor onto the log scale instead of quantile-clipping the tails: instant
    # cancels land in a thin "age floor" band, at-touch placements in a
    # "distance floor" band, and the deep/patient structure is preserved.
    cancels["age_s"] = cancels["age_s"].clip(lower=age_floor_s)
    cancels["distance_from_touch"] = (
        cancels["distance_bps"].abs().clip(lower=distance_floor_bps)
    )
    cancels = cancels[cancels["distance_from_touch"] <= distance_cap_bps]

    bids = cancels[cancels["direction"] == "bid"]
    asks = cancels[cancels["direction"] == "ask"]
    return {"bids": bids, "asks": asks, **_cancel_density(bids, asks, bins)}


def _cancel_density(
    bids: pd.DataFrame, asks: pd.DataFrame, bins: int
) -> dict[str, Any]:
    """Count the cancelled orders in a *bins* x *bins* grid of log age x log distance.

    Both sides share the grid, so the two panels compare cell for cell.
    ``age_edges`` and ``distance_edges`` are the cell edges in seconds and
    bps, evenly spaced on a log scale.  ``bid_counts``, ``ask_counts`` and
    ``counts`` (both sides together) are the counts, one row per distance
    cell and one column per age cell, ``NaN`` where a cell holds no order.
    ``count_range`` is the smallest and largest count of any cell of the
    three grids, the range the colours span.  An order with an age or a
    distance of zero has no place on a log axis and is not counted.  All are
    ``None`` when no order is left to count.
    """
    empty: dict[str, Any] = {
        "age_edges": None,
        "distance_edges": None,
        "bid_counts": None,
        "ask_counts": None,
        "counts": None,
        "count_range": None,
    }

    def on_log_axes(side: pd.DataFrame) -> pd.DataFrame:
        return side[(side["age_s"] > 0) & (side["distance_from_touch"] > 0)]

    bids, asks = on_log_axes(bids), on_log_axes(asks)
    both = pd.concat([bids, asks], ignore_index=True)
    if both.empty:
        return empty

    def log_edges(values: pd.Series) -> np.ndarray:
        logs = np.log10(values.to_numpy(dtype=float))
        lo, hi = float(logs.min()), float(logs.max())
        if not hi > lo:
            lo, hi = lo - 0.5, hi + 0.5
        return np.linspace(lo, hi, bins + 1)

    age_edges = log_edges(both["age_s"])
    distance_edges = log_edges(both["distance_from_touch"])

    def grid(side: pd.DataFrame) -> np.ndarray:
        counts, _, _ = np.histogram2d(
            np.log10(side["age_s"].to_numpy(dtype=float)),
            np.log10(side["distance_from_touch"].to_numpy(dtype=float)),
            bins=[age_edges, distance_edges],
        )
        # Rows are distance cells, columns age cells: y by x, as drawn.
        return counts.T

    bid, ask = grid(bids), grid(asks)
    total = bid + ask
    return {
        "age_edges": 10.0**age_edges,
        "distance_edges": 10.0**distance_edges,
        "bid_counts": np.where(bid == 0, np.nan, bid),
        "ask_counts": np.where(ask == 0, np.nan, ask),
        "counts": np.where(total == 0, np.nan, total),
        "count_range": (1.0, float(total.max())),
    }


def _as_book_side_frame(side: pd.DataFrame) -> pd.DataFrame:
    """Copy one order-book side, which has at least ``price`` and ``volume``.

    :func:`ob_analytics.book.order_book` hands back per-order frames
    carrying ``id`` and ``bps``, and
    :func:`ob_analytics.depth.price_level_snapshots` one row per price level.
    """
    return side.copy()


def _book_side(side: pd.DataFrame, *, ascending: bool, per_order: bool) -> pd.DataFrame:
    """Best-first side frame with stacking bounds + cumulative liquidity.

    *ascending* is the price sort that places the touch first (asks ascending,
    bids descending).  ``per_order=False`` sums every order at a price into one
    row (L2 / MBP); ``per_order=True`` keeps each order with within-level
    ``seg_lo``/``seg_hi`` stacking bounds (L3 / MBO).
    """
    cols = ["price", "volume", "liquidity", "seg_lo", "seg_hi"]
    if side.empty:
        return pd.DataFrame(columns=cols)

    s = side.sort_values("price", ascending=ascending, kind="stable")
    if per_order:
        # Biggest order first within each level: the largest order anchors at
        # the axis (seg_lo=0), so a whale level reads as one long segment and a
        # crowd of small orders reads as a dashed run of short ones.
        s = s.sort_values(
            ["price", "volume"], ascending=[ascending, False], kind="stable"
        )
        seg_hi = s.groupby("price", sort=False)["volume"].cumsum()
        out = pd.DataFrame(
            {
                "price": s["price"].to_numpy(),
                "volume": s["volume"].to_numpy(),
                "seg_lo": (seg_hi - s["volume"]).to_numpy(),
                "seg_hi": seg_hi.to_numpy(),
            }
        )
    else:
        agg = s.groupby("price", sort=False, as_index=False)["volume"].sum()
        vol = agg["volume"].to_numpy()
        out = pd.DataFrame(
            {
                "price": agg["price"].to_numpy(),
                "volume": vol,
                "seg_lo": np.zeros(len(vol)),
                "seg_hi": vol.copy(),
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
    bids = _as_book_side_frame(order_book.bids)
    asks = _as_book_side_frame(order_book.asks)

    bid_side = _window_levels(
        _book_side(bids, ascending=False, per_order=per_order), top_n
    )
    ask_side = _window_levels(
        _book_side(asks, ascending=True, per_order=per_order), top_n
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
    path: list[float] = []
    reach: list[float] = []
    for book in books:
        bids, asks = book.bids, book.asks
        if bids.empty or asks.empty:
            continue
        bid_prices = np.unique(bids["price"].to_numpy())[::-1]
        ask_prices = np.unique(asks["price"].to_numpy())
        best_bid, best_ask = float(bid_prices[0]), float(ask_prices[0])
        far_bid = float(bid_prices[min(price_levels, bid_prices.size) - 1])
        far_ask = float(ask_prices[min(price_levels, ask_prices.size) - 1])
        mid = book_mid(bids, asks)
        if mid is None:
            path.extend((best_ask, best_bid))
            reach.append(max(best_bid - far_bid, far_ask - best_ask))
        else:
            path.append(mid)
            reach.append(max(mid - far_bid, far_ask - mid))
    if not path:
        return None
    half = float(np.median(reach))
    return min(path) - half, max(path) + half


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
    rebuilds the book from *events* at each frame with
    :func:`~ob_analytics.book.order_book`: one segment per order.  The
    L3 rebuild reads the whole event table once per frame, so it is the slower
    of the two.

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
        from ob_analytics.book import order_book

        # Uncross before the price range is chosen, so the range follows the
        # mid of the book the frames show.
        books = [order_book(table, at=t, uncross=uncross) for t in instants]
    else:
        books = price_level_snapshots(table, times=instants)

    price_range = _replay_price_range(books, price_levels)
    if price_range is not None:
        low, high = price_range
        books = [
            replace(
                book,
                bids=book.bids[book.bids["price"].between(low, high)],
                asks=book.asks[book.asks["price"].between(low, high)],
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
    # One thickness for every frame, so the bars keep one height as it plays.
    thickness = min((s["bar_thickness"] for s in snapshots), default=1.0)
    # One size scale for every frame, so bar lengths compare as it plays.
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


def prepare_depth_bands_data(
    depth_summary: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    perc_line: bool = True,
    side_line: bool = True,
    *,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare data for depth-band stacked area chart.

    The volume in each band comes from :func:`~ob_analytics.depth.depth_bands`,
    averaged over seconds, or over minutes for a window longer than 15
    minutes.  The bands are read from the ``(bid|ask)_vol<N>bps`` columns of
    *depth_summary*, so any ``depth_bps`` / ``depth_bins`` configuration
    works.  A window with no rows gives empty ``asks_cumsum`` /
    ``bids_cumsum_neg`` frames that keep the bin columns; the renderers draw a
    "no data" figure.
    """
    resolve_level("depth_bands", level)
    if start_time is None:
        start_time = depth_summary["timestamp"].iloc[0]
    if end_time is None:
        end_time = depth_summary["timestamp"].iloc[-1]

    # Average over seconds, or over minutes for a window longer than 15
    # minutes, so the stacked areas stay readable.
    td = round((end_time - start_time).total_seconds())
    interval = "1min" if td > 900 else "1s"
    mask = (depth_summary["timestamp"] >= (start_time - pd.Timedelta(interval))) & (
        depth_summary["timestamp"] <= end_time
    )
    ob = depth_bands(depth_summary.loc[mask], interval=interval)
    bps_levels = [b.bps for b in depth_bins(ob.columns, "bid")]

    # Zero-padded names, so the band labels sort in distance order.
    pad = max(3, len(str(bps_levels[-1])))
    bid_names_fmt = [depth_bin_name("bid", f"{b:0{pad}d}") for b in bps_levels]
    ask_names_fmt = [depth_bin_name("ask", f"{b:0{pad}d}") for b in bps_levels]
    ob.columns = pd.Index(["timestamp"] + bid_names_fmt + ask_names_fmt)

    max_ask = ob[ask_names_fmt].sum(axis=1).max()
    max_bid = ob[bid_names_fmt].sum(axis=1).max()

    melted_asks = ob.melt(
        id_vars="timestamp",
        value_vars=ask_names_fmt,
        var_name="percentile",
        value_name="liquidity",
    )
    melted_asks["percentile"] = pd.Categorical(
        melted_asks["percentile"],
        categories=ask_names_fmt,
        ordered=True,
    )

    melted_bids = ob.melt(
        id_vars="timestamp",
        value_vars=bid_names_fmt,
        var_name="percentile",
        value_name="liquidity",
    )
    melted_bids["percentile"] = pd.Categorical(
        melted_bids["percentile"],
        categories=bid_names_fmt,
        ordered=True,
    )

    # One ramp per side, both indexed touch (0, darkest) -> far (light).  The
    # ask/bid columns below are ordered touch-first to match, so the near-touch
    # band sits against the zero line and is the most salient.
    n_bps = len(bps_levels)
    # Match the package CVD palette used by every other face: bid = blue,
    # ask = orange (was inverted here, the lone exception).
    ask_pal = list(_depth_band_palette(n_bps, hue="orange"))
    bid_pal = list(_depth_band_palette(n_bps, hue="blue"))

    asks_pivot = melted_asks.pivot(
        index="timestamp",
        columns="percentile",
        values="liquidity",
    )
    bids_pivot = melted_bids.pivot(
        index="timestamp",
        columns="percentile",
        values="liquidity",
    )
    # Touch -> far ordering: cumsum then stacks the near-touch bin first
    # (adjacent to y=0) and accumulates outward.  reindex (not []) keeps the
    # columns when the window holds no rows: pivoting an empty frame gives none.
    asks_pivot = asks_pivot.reindex(columns=ask_names_fmt)
    bids_pivot = bids_pivot.reindex(columns=bid_names_fmt)

    asks_cumsum = asks_pivot.cumsum(axis=1)
    bids_cumsum = bids_pivot.cumsum(axis=1)
    bids_cumsum_neg = -bids_cumsum

    asks_cols = asks_cumsum.columns.tolist()
    bids_cols = bids_cumsum.columns.tolist()
    all_cols = asks_cols + bids_cols
    colors_dict = dict(zip(asks_cols, ask_pal))
    colors_dict.update(zip(bids_cols, bid_pal))

    # Collapsed legend: instead of 2N entries, three representative depths per
    # side (touch / mid / far) -> 6 swatches that show both the per-side hue
    # and the touch->far luminance fade.  Each entry is (label, rgba).
    rep_idx = sorted({0, n_bps // 2, n_bps - 1})
    legend_entries = [(f"+{bps_levels[i]:0{pad}d}bps", ask_pal[i]) for i in rep_idx] + [
        (f"-{bps_levels[i]:0{pad}d}bps", bid_pal[i]) for i in rep_idx
    ]
    # Back-compat: the flat label list (renderers prefer ``legend_entries``).
    legend_names = [label for label, _ in legend_entries]

    return {
        "asks_cumsum": asks_cumsum,
        "bids_cumsum_neg": bids_cumsum_neg,
        "asks_cols": asks_cols,
        "bids_cols": bids_cols,
        "all_cols": all_cols,
        "colors_dict": colors_dict,
        "legend_entries": legend_entries,
        "legend_names": legend_names,
        "max_ask": max_ask,
        "max_bid": max_bid,
        "perc_line": perc_line,
        "side_line": side_line,
    }


def prepare_events_histogram_data(
    events: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    val: str = "volume",
    bw: float | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
    *,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare data for an events price/volume histogram.

    ``price_from``/``price_to`` clip the events to a price window before
    binning.  Without it the price face collapses to a single 1px spike: even
    the 1st-99th percentile of a heavy-tailed book still spans the far-from-
    touch cancelled orders, so the caller passes a mid-anchored focus window (the
    same one the depth heatmap uses) to keep the near-touch distribution legible.

    The events are binned here, for every backend: ``edges`` are the bin
    edges (of width *bw*, or a width chosen from the data when *bw* is
    ``None``; see :func:`histogram_edges`), and ``bid_counts`` and
    ``ask_counts`` the events of each side per bin, ``None`` for a side with
    no events.  ``edges`` is ``None`` when no event is left.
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
    counts: dict[str, np.ndarray | None] = {"bid": None, "ask": None}
    if not filtered.empty:
        edges = histogram_edges(filtered[val].to_numpy(dtype=float), bw)
        for direction in counts:
            side = filtered.loc[filtered["direction"] == direction, val]
            if len(side):
                counts[direction], _ = np.histogram(
                    side.to_numpy(dtype=float), bins=edges
                )
    return {
        "events": filtered,
        "val": val,
        "bw": bw,
        "edges": edges,
        "bid_counts": counts["bid"],
        "ask_counts": counts["ask"],
    }


#: The fewest trades a VPIN bucket or a trade-imbalance window needs
#: before its card draws it.  With only a few trades, one side often takes
#: all of them, so the value sits at its limit and says little.  When the
#: table has an ``n_takers`` column, the floor applies to taker orders, since
#: one taker order that fills many resting orders is many trades but one
#: decision.
MIN_TRADES = 10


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
    The payload's ``note`` says how the buckets were sized when
    ``bucket_volume="fit"`` sized them from the total volume, and is empty
    otherwise.  The gallery shows it under the card.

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
    if len(vpin_df) > 1:
        bar_width = 0.6 * (
            (vpin_df["timestamp_end"].iloc[-1] - vpin_df["timestamp_end"].iloc[0])
            / max(len(vpin_df) - 1, 1)
        )
    else:
        bar_width = 0.001
    return {
        "vpin_df": vpin_df,
        "threshold": threshold,
        "bar_width": bar_width,
        "note": _vpin_note(vpin_result),
        "too_few": too_few,
    }


def _vpin_note(vpin_result: VpinResult) -> str:
    """Say how ``bucket_volume="fit"`` sized the buckets, or return ``""``."""
    rule = vpin_result.bucket_volume_rule
    if not rule.startswith("total/"):
        return ""
    divisor = rule.removeprefix("total/")
    size = vpin_result.bucket_volume
    n_buckets = vpin_result.n_buckets
    return (
        f"Each bucket holds {size:,.4g} of volume: the capture's total ÷ "
        f"{divisor}. The usual size, a day's volume ÷ 50, fills fewer than "
        f"{n_buckets} buckets on this capture."
    )


def prepare_transaction_costs_data(
    costs: pd.DataFrame,
    *,
    window: str = "1min",
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare the transaction-cost decomposition for plotting.

    The face shows where a taker's cost went: the effective spread is the
    whole of it, the realized spread is the part the liquidity provider kept,
    and the gap between the two lines is the price impact.  Because they add
    up row by row, drawing them as two lines makes the third readable as the
    band between them, with no third line to follow.

    Per-trade costs are far too noisy to read directly, so they are averaged
    onto *window*, weighted by trade size the same way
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

    Returns
    -------
    dict
        ``times`` / ``effective`` / ``realized`` / ``impact`` (the windowed
        series, in basis points), ``trade_times`` / ``trade_effective`` (the
        raw per-trade scatter), and ``horizon`` (the realized-spread horizon
        the costs were measured at, for the title).  ``impact`` is carried for
        a backend that wants to draw it outright; the two shipped faces read
        it off the chart as the band between the other two lines.
    """
    resolve_level("transaction_costs", level)
    validate_columns(
        costs,
        {
            "timestamp",
            "volume",
            "effective_spread_bps",
            "realized_spread_bps",
            "price_impact_bps",
        },
        "prepare_transaction_costs_data",
    )
    weight = costs["volume"].to_numpy(dtype=np.float64)
    frame = costs.assign(_weight=weight)
    for column in ("effective_spread_bps", "realized_spread_bps", "price_impact_bps"):
        values = frame[column].to_numpy(dtype=np.float64)
        # NaN * weight stays NaN, which would poison the window's sum; a
        # missing measure must drop out of both numerator and denominator.
        frame["_w_" + column] = values * weight
        frame["_d_" + column] = np.where(np.isnan(values), 0.0, weight)

    starts = window_start(
        frame["timestamp"], window, "prepare_transaction_costs_data: window"
    )
    grouped = frame.groupby(starts)
    binned = grouped.agg(
        w_effective=("_w_effective_spread_bps", "sum"),
        d_effective=("_d_effective_spread_bps", "sum"),
        w_realized=("_w_realized_spread_bps", "sum"),
        d_realized=("_d_realized_spread_bps", "sum"),
        w_impact=("_w_price_impact_bps", "sum"),
        d_impact=("_d_price_impact_bps", "sum"),
    )
    binned = binned.reset_index()

    def ratio(numerator: str, denominator: str) -> np.ndarray:
        num = binned[numerator].to_numpy(dtype=np.float64)
        den = binned[denominator].to_numpy(dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    effective = ratio("w_effective", "d_effective")
    realized = ratio("w_realized", "d_realized")
    return {
        "times": binned["timestamp"].to_numpy(),
        "effective": effective,
        "realized": realized,
        "impact": ratio("w_impact", "d_impact"),
        "trade_times": costs["timestamp"].to_numpy(),
        "trade_effective": costs["effective_spread_bps"].to_numpy(dtype=np.float64),
        "horizon": str(costs.attrs.get("horizon", "")),
        "y_range": _band_range(effective, realized),
    }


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
        headline = f"{value:.4g}" if np.isfinite(value) else "No value"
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
    """
    resolve_level("trade_imbalance", level)
    # Taken before thin windows go: the gaps they leave would widen the bars.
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
        "trades": trades,
        "notice": notice,
        "too_few": too_few,
        "bar_gap": bar_gap,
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
    # The line starts from zero at the first trade, not at its size.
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
    level: Level | str | None = _UNSET,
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
    ``sell_bands``, the height of each band as a fraction of its row.
    """
    resolve_level("trade_imbalance_by_window", level)
    start_time, end_time = _default_start_end(trades, start_time, end_time)
    tr = trades[(trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)]
    if tr.empty:
        return {
            "trade_imbalance": np.empty((0, 0)),
            "times": np.array([], dtype="datetime64[ns]"),
            "windows": list(windows),
            **_horizon_bands(np.empty((0, 0))),
        }
    return prepare_trade_imbalance_by_window_grid_data(
        trade_imbalance_by_window(tr, windows=windows, grid=grid)
    )


def prepare_trade_imbalance_by_window_grid_data(
    grid: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """The trade imbalance horizon graph payload from an already computed grid.

    *grid* is a :func:`~ob_analytics.flow_toxicity.trade_imbalance_by_window` table:
    ``timestamp`` and one column per window.  Returns the same payload as
    :func:`prepare_trade_imbalance_by_window_data`, for the grid steps between
    *start_time* and *end_time*.
    """
    start_time, end_time = _default_start_end(grid, start_time, end_time)
    rows = grid[(grid["timestamp"] >= start_time) & (grid["timestamp"] <= end_time)]
    windows = [c for c in grid.columns if c != "timestamp"]
    imbalance = rows[windows].to_numpy(dtype=float).T.reshape(len(windows), -1)
    return {
        "trade_imbalance": imbalance,
        "times": pd.DatetimeIndex(rows["timestamp"]).to_numpy(),
        "windows": windows,
        **_horizon_bands(imbalance),
    }


#: The horizon graph splits each side of a row into this many colour bands.
HORIZON_BANDS = 3


def _horizon_bands(imbalance: np.ndarray) -> dict[str, Any]:
    """The fill of each colour band of the trade imbalance horizon graph.

    A horizon graph folds a row's value into :data:`HORIZON_BANDS` bands of
    equal width that are drawn on top of each other, each darker than the
    one below.  Band *b* holds the part of ``|imbalance|`` between ``b / n`` and
    ``(b + 1) / n``, stretched to the full row height, so the row is filled
    as far as the value reaches and the colour darkens as it grows.

    Returns ``band_alphas`` (the opacity of each band, lightest first), and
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

    return {
        "band_alphas": tuple(0.25 + 0.25 * b for b in range(n)),
        "buy_bands": fill(value),
        "sell_bands": fill(np.negative(value)),
    }


def prepare_kyle_lambda_data(
    kyle_result: KyleLambdaResult, *, level: Level | str | None = _UNSET
) -> dict[str, Any]:
    """Prepare data for Kyle's Lambda regression scatter.

    ``fit_line`` is a frame of the ``x`` and ``y`` of the fitted line across
    the signed order flow, through the mean of the points with slope
    ``lambda_``; it is ``None`` when there is no fit.
    """
    resolve_level("kyle_lambda", level)
    reg_df = kyle_result.table
    lambda_ = kyle_result.lambda_
    fit_line = None
    if not np.isnan(lambda_) and not reg_df.empty:
        flow = reg_df["signed_volume"]
        x = np.linspace(flow.min(), flow.max(), 100)
        intercept = reg_df["delta_price"].mean() - lambda_ * flow.mean()
        fit_line = pd.DataFrame({"x": x, "y": intercept + lambda_ * x})
    return {
        "reg_df": reg_df,
        "lambda_": lambda_,
        "r_squared": kyle_result.r_squared,
        "t_stat": kyle_result.t_stat,
        "fit_line": fit_line,
    }


# ---------------------------------------------------------------------------
# LOBSTER-enriched plots (gracefully degrade for non-LOBSTER data)
# ---------------------------------------------------------------------------


def prepare_hidden_executions_data(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    *,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare data for a hidden-executions overlay chart.

    Shows hidden execution volume (``raw_event_type == 5``) scattered
    over the trade price time series.  Degrades to an empty plot with a
    message when no hidden execution data is present.
    """
    resolve_level("hidden_executions", level)
    has_hidden = (
        "raw_event_type" in events.columns
        and events["raw_event_type"].notna().any()
        and (events["raw_event_type"] == 5).any()
    )

    if has_hidden:
        hidden = events[events["raw_event_type"] == 5].copy()
    else:
        hidden = pd.DataFrame(columns=events.columns)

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

    return {
        "trades": trades_f,
        "hidden": hidden,
        "has_hidden": has_hidden and not hidden.empty,
        "y_range": price_y_range(*price_series),
        # Bounded, outlier-robust sizes: hidden share volumes are heavy-tailed
        # (one whale print dwarfs the median), so raw ``volume * scale`` blew up
        # into page-filling blobs.  ``normalized_marker_areas`` caps the spread
        # so every print reads as a discrete marker.
        "marker_area": normalized_marker_areas(hidden["volume"])
        if not hidden.empty
        else np.array([]),
        # Aggressor side of the resting hidden order, so renderers can hue by
        # side (bid/ask) instead of double-encoding volume in colour.
        "direction": hidden["direction"]
        if not hidden.empty and "direction" in hidden.columns
        else None,
    }


def prepare_trading_halts_data(
    trades: pd.DataFrame,
    halts: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    *,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare data for a trading-halts overlay chart.

    Draws vertical shaded bands on the trade price chart for halt
    periods.  Accepts either a halts DataFrame directly or extracts
    halt events (``raw_event_type == 7``) from the events DataFrame.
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
        halts_f = halts[
            (halts["timestamp"] >= start_time) & (halts["timestamp"] <= end_time)
        ].sort_values("timestamp")
        # Group consecutive halt events into periods.
        # Halts come in pairs: start (direction == -1 or price == -1)
        # and end (direction == 1 or next non-halt event).
        # Simple heuristic: treat each halt timestamp as a point and
        # create thin bands around them.
        for _, row in halts_f.iterrows():
            ts = row["timestamp"]
            half = pd.Timedelta(seconds=30)
            halt_periods.append((ts - half, ts + half))

    return {
        "trades": trades_f,
        "halt_periods": halt_periods,
        "has_halts": has_halts,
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
        return f"{rule}, {threshold.total_seconds():.4g}s"
    if isinstance(threshold, (int, float)):
        return f"{rule}, {threshold:,.4g}"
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

    The payload says which axis it built in ``x_axis`` (``"time"`` or
    ``"ordinal"``); ``x`` and ``bar_width`` are in that axis's own units, and
    ``ticks`` carries the ``(positions, labels)`` an ordinal axis needs.
    ``volume_top`` is the top of the volume axis.
    """
    resolve_level("bars", level)
    label = label or bars_label(bars)
    closes = bars["timestamp_end"]
    volume = bars["volume"].to_numpy(dtype=float)
    payload: dict[str, Any] = {
        "bars": bars,
        "label": label,
        "rising": (bars["close"] >= bars["open"]).to_numpy(),
        # Four times the tallest bar: the volume strip reads as a footer
        # under the candles rather than competing with them.
        "volume_top": float(volume.max()) * 4
        if volume.size and volume.max() > 0
        else 1.0,
    }

    step = bars.attrs.get("bar_threshold")
    if bars.attrs.get("bar_rule") == "time" and isinstance(step, pd.Timedelta):
        return {
            **payload,
            "x_axis": "time",
            # The span's midpoint, so a candle sits over the span it covers
            # rather than at the last trade inside it.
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
