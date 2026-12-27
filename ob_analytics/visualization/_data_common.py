"""Helpers the plot-data modules share.

Windows, axis ranges, marker sizes, tick steps, number and duration text, and
the level a call means.  Each ``_data_*`` family module imports from here, and
this module imports from none of them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from ob_analytics.depth import _readable_mid
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import Level
from ob_analytics.visualization import _levels
from ob_analytics.visualization._palette import iceberg_opacity


@dataclass(frozen=True)
class FocusWindow:
    """The price band that the gallery's clipped faces share.

    One clipping decision, made once per gallery build, instead of every
    face inventing its own (raw-price percentiles here, ±kσ there): faces
    that receive the same bounds stay comparable on shared axes.  ``None``
    on either side means no clipping there.  The time window is
    :func:`busiest_window`.

    Parameters
    ----------
    price_from : float, optional
        The lowest price a clipped face shows.  ``None`` (the default) does not
        clip below.
    price_to : float, optional
        The highest price a clipped face shows.  ``None`` (the default) does not
        clip above.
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


WIDE_TICK_BPS = 10.0
"""A tick of this many basis points of the price or more is a wide tick."""


def wide_tick_note(tick: float | None, price: float | None) -> str:
    """A sentence on how many basis points one tick is, when that is many.

    A measure in basis points of the price is hard to read where the price
    is small against its tick, as on a prediction market priced between 0
    and 1: one tick at a price of 0.008 is 1,250 bps.  When a tick of
    *tick* is :data:`WIDE_TICK_BPS` or more of *price*, the sentence gives
    the number, so that the reader can turn the basis points back into
    ticks.  Otherwise, and when either value is not known, it is ``""``.
    """
    if not tick or price is None or not np.isfinite(price) or not price > 0:
        return ""
    bps = 1e4 * tick / price
    if bps < WIDE_TICK_BPS:
        return ""
    return (
        f"One tick ({_plain_number(tick)}) is about "
        f"{_plain_number(float(f'{bps:.2g}'))} bps at this run's usual price "
        f"({_plain_number(float(f'{price:.2g}'))})."
    )


def held_until(
    frame: pd.DataFrame, end_time: pd.Timestamp | None, on: str = "timestamp"
) -> pd.DataFrame:
    """*frame* with its last row repeated at *end_time*.

    A table with one row per change of a held value ends at the last
    change.  The repeated row makes a step line through it run level to the
    end of the plot's window.  Returns *frame* itself when it is empty or
    already reaches *end_time*.
    """
    if end_time is None or frame.empty or not frame[on].iloc[-1] < end_time:
        return frame
    return pd.concat([frame, frame.tail(1).assign(**{on: end_time})], ignore_index=True)


def blank_off_axis(
    line: pd.DataFrame, column: str, y_range: tuple[float, float] | None
) -> pd.DataFrame:
    """*line* with *column* blank where its value is outside *y_range*.

    A quote far from the prices a plot shows, such as a stub quote before a
    market opens, would be drawn as a vertical line to the edge of the
    plot.  A blank value breaks the line there, so the plot draws only the
    values its axis holds.  Returns *line* itself when nothing is outside.
    """
    if y_range is None or line is None or line.empty or column not in line:
        return line
    value = line[column]
    outside = (value < y_range[0]) | (value > y_range[1])
    if not outside.any():
        return line
    return line.assign(**{column: value.where(~outside)})


STUB_QUOTE_SPREADS = 30.0
"""A quote this many times wider than the run's usual spread is a stub quote."""


def without_stub_quotes(spread: pd.DataFrame) -> pd.DataFrame:
    """*spread* without the quotes far wider than the run's usual one.

    A market maker that does not want to trade, as before a market opens,
    can leave a quote dollars wide.  Its mid is not a price anything trades
    near, and a line through it is a spike the height of the plot.  A quote
    more than :data:`STUB_QUOTE_SPREADS` times as wide as the median spread
    of the frame's readable quotes is left out, so a reader of the frame
    holds the last mid before it.  A frame with no ``best_bid_price`` and
    ``best_ask_price``, or with no spread above zero, is returned as it is.
    """
    if spread.empty or not {"best_bid_price", "best_ask_price"} <= set(spread.columns):
        return spread
    width = (spread["best_ask_price"] - spread["best_bid_price"]).where(
        np.isfinite(_readable_mid(spread))
    )
    usual = width[width > 0].median()
    if not usual > 0:
        return spread
    stub = width > STUB_QUOTE_SPREADS * usual
    return spread[~stub] if stub.any() else spread


def mpl_marker_area_to_plotly_size(area: np.ndarray) -> np.ndarray:
    """Convert matplotlib scatter areas (pt²) to plotly marker diameters (px)."""
    return np.sqrt(np.maximum(area, 0.0)) * 0.8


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


def _price_step(*series: pd.Series | np.ndarray | None) -> float:
    """The smallest gap between two different prices in *series*, or ``0.0``."""
    parts = [np.asarray(s, dtype=float) for s in series if s is not None]
    prices = np.unique(np.concatenate(parts)) if parts else np.empty(0)
    gaps = np.diff(prices[np.isfinite(prices)])
    return float(gaps.min()) if gaps.size else 0.0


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


def _volume_axis(low: float, high: float) -> tuple[list[float], list[str]]:
    """Round ticks from *low* (at or below zero) to *high*, labelled without a sign."""
    step = _nice_step(high - low, 8)
    ticks = [
        k * step for k in range(math.ceil(low / step), math.floor(high / step) + 1)
    ]
    return ticks, [f"{abs(t):,.10g}" for t in ticks]


def _span_text(span: pd.Timedelta) -> str:
    """*span* in words, rounded: ``"40 s"``, ``"25 min"``, ``"6.5 h"``."""
    seconds = span.total_seconds()
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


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
