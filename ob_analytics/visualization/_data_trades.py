"""Plot data for the trade faces.

The trade tape, trade sizes, the volume profile, cumulative signed volume, the
mid response after a trade, hidden executions and bars.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ob_analytics._utils import (
    _UNSET,
    size_scale,
)
from ob_analytics.depth import _readable_mid
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import Level
from ob_analytics.trade_sign import mid_before, resolve_direction
from ob_analytics.visualization._data_common import (
    MIN_TRADES,
    _clock_between,
    _default_start_end,
    _duration_text,
    _nice_step,
    _plain_number,
    _price_axis_breaks,
    _trade_count,
    blank_off_axis,
    padded_range,
    price_y_range,
    resolve_level,
    seconds_label,
    wide_tick_note,
    without_stub_quotes,
)
from ob_analytics.visualization._labels import (
    clock_reading,
    format_number,
    size_label,
    time_zone,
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


MAKER_SPAN_LABEL = "time the filled order rested"
FALLBACK_MID_LABEL = "rolling median of trade prices"
CROWDED_TAPE = 600
SMALLEST_SHRINK = 1 / 16


@dataclass(frozen=True)
class MarkerScale:
    """How the volume of a trade becomes the area of its marker.

    A trade of volume 0 gets the area *lo* and one of *ref* gets *hi*, with
    the diameter growing as the cube root of the volume between them.  A
    larger trade keeps growing, by the log of its volume, up to *top* for
    the trade of volume *largest*: the largest trade is the largest marker.
    """

    ref: float
    largest: float
    lo: float
    hi: float
    top: float

    def areas(self, volume: pd.Series | np.ndarray | Sequence[float]) -> np.ndarray:
        """The marker area of each of *volume*."""
        arr = np.clip(np.asarray(volume, dtype=float), 0.0, None)
        if not self.ref > 0:
            return np.full(arr.shape, self.lo, dtype=float)
        body = np.clip(np.cbrt(arr / self.ref), 0.0, 1.0)
        out = self.lo + body * (self.hi - self.lo)
        if self.largest > self.ref:
            with np.errstate(divide="ignore", invalid="ignore"):
                tail = np.log(arr / self.ref) / math.log(self.largest / self.ref)
            tail = np.clip(np.nan_to_num(tail, nan=0.0, neginf=0.0), 0.0, 1.0)
            out = out + tail * (self.top - self.hi)
        return out


def trade_marker_scale(
    volume: pd.Series | np.ndarray,
    *,
    drawn: int | None = None,
    lo: float = 14.0,
    hi: float = 90.0,
    top: float = 200.0,
    ref_quantile: float = 0.95,
) -> MarkerScale:
    """The marker scale for a trade tape of *volume*.

    *hi* is the area of a trade at the *ref_quantile* of *volume*, so one
    very large trade does not make every other marker a dot.  The largest
    trade gets up to *top*: the whole of it when it is 10 times the
    reference or more, and less when it is closer to the reference.

    *drawn* is the number of markers on the plot.  Above
    :data:`CROWDED_TAPE` every area is made smaller in proportion, down to
    :data:`SMALLEST_SHRINK` of its size, so that a busy tape is not one
    solid band and both sides still show.
    """
    arr = np.asarray(volume, dtype=float)
    arr = arr[np.isfinite(arr)]
    shrink = 1.0
    if drawn is not None and drawn > CROWDED_TAPE:
        shrink = max(CROWDED_TAPE / drawn, SMALLEST_SHRINK)
    lo, hi, top = lo * shrink, hi * shrink, top * shrink
    if arr.size == 0:
        return MarkerScale(0.0, 0.0, lo, hi, hi)
    ref = float(np.quantile(arr, ref_quantile))
    largest = float(arr.max())
    if not ref > 0:
        return MarkerScale(0.0, 0.0, lo, hi, hi)
    reach = min(1.0, math.log10(largest / ref)) if largest > ref else 0.0
    return MarkerScale(ref, largest, lo, hi, hi + reach * (top - hi))


def lollipop_marker_areas(
    volume: pd.Series | np.ndarray,
    *,
    lo: float = 14.0,
    hi: float = 90.0,
    ref_quantile: float = 0.95,
) -> np.ndarray:
    """Marker areas for the trades of a tape, from their own volumes.

    The areas of :func:`trade_marker_scale` for *volume* itself: the
    diameter grows as the cube root of the volume up to the *ref_quantile*,
    and more slowly above it, so that the largest trade is the largest
    marker and the small trades can still be told apart.
    """
    arr = np.asarray(volume, dtype=float)
    if arr.size == 0:
        return np.empty(0, dtype=float)
    scale = trade_marker_scale(arr, lo=lo, hi=hi, ref_quantile=ref_quantile)
    return scale.areas(arr)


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


def _trade_size_key(
    volume: pd.Series, scale: MarkerScale | None = None
) -> list[tuple[str, float]]:
    """Legend entries for the marker sizes of a trade tape.

    Up to four ``(label, marker area)`` pairs, smallest first: the largest
    trade, the trade at the scale's reference, and the trades at the median
    and the 10th percentile of *volume*.  An entry whose marker is close in
    size to a larger one is left out.  *scale* is the tape's
    :class:`MarkerScale`; by default it is the scale of *volume* itself.
    """
    arr = np.asarray(volume, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return []
    if scale is None:
        scale = trade_marker_scale(arr)
    if not scale.ref > 0:
        return []
    candidates = [scale.largest, scale.ref, *np.quantile(arr, [0.5, 0.1])]
    apart = 8.0 * scale.hi / 90.0
    key: list[tuple[float, float]] = []
    for value in candidates:
        value = float(f"{value:.2g}")
        if not value > 0:
            continue
        area = float(scale.areas([min(value, scale.largest)])[0])
        if not key or key[0][1] - area >= apart:
            key.insert(0, (value, area))
    return [
        ("size " + f"{value:,.10f}".rstrip("0").rstrip("."), area)
        for value, area in key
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
    arrived into.  A stub quote is not read (:func:`without_stub_quotes`).
    Without *spread*, or when no quote of it can be read, the line is a
    rolling median of the trade prices, which is not the mid.  The payload's
    ``mid_label`` says which of the two ``mid_line`` is, and ``size_key``
    lists ``(label, marker area)`` pairs for the legend.

    A long tape is thinned to *time_bins* time steps: of the trades of one
    side that fall on the same spot of the screen, the largest is kept
    (:func:`thin_points`), and the mid line keeps its lowest and highest
    value in each step (:func:`thin_positions`).  ``None`` keeps every trade.
    The payload's ``thinned`` says how many trades were kept.

    Parameters
    ----------
    trades : pandas.DataFrame
        The trades: ``timestamp``, ``price``, ``volume`` and ``direction``.
    spread : pandas.DataFrame, optional
        Quotes, for the mid line (see above).  ``None`` (the default) draws a
        rolling median of the trade prices.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *trades*.
    time_bins : int or None, optional
        The most time steps a long series keeps, 1000 by default.
        ``None`` keeps every trade.
    """
    start_time, end_time = _default_start_end(trades, start_time, end_time)
    filtered = trades[
        (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
    ]
    _, y_breaks = _price_axis_breaks(
        filtered["price"].min() if not filtered.empty else 0.0,
        filtered["price"].max() if not filtered.empty else 1.0,
    )

    if spread is not None:
        spread = without_stub_quotes(spread)
    mid_at_trade = _trade_tape_mid(filtered, spread)
    tape = filtered[["timestamp", "price", "volume", "direction"]].copy()
    tape["mid"] = mid_at_trade["mid"].to_numpy()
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
    scale = trade_marker_scale(filtered["volume"], drawn=len(tape))
    tape = tape.assign(marker_area=scale.areas(tape["volume"]))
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
        "mid_line": blank_off_axis(mid_line, "mid", y_range),
        "mid_label": "mid" if from_book else FALLBACK_MID_LABEL,
        "size_key": _trade_size_key(filtered["volume"], scale),
        "y_range": y_range,
        "thinned": thinned,
    }


def _wide_tick_note_of(depth_summary: pd.DataFrame) -> str:
    """:func:`wide_tick_note` for the tick and the median mid of *depth_summary*."""
    quotes = ["best_bid_price", "best_ask_price"]
    if not set(quotes) <= set(depth_summary.columns):
        return ""
    whole = all(pd.api.types.is_integer_dtype(depth_summary[c].dtype) for c in quotes)
    tick = 1.0 if whole else depth_summary.attrs.get("tick_size")
    mid = _readable_mid(depth_summary)
    if not np.isfinite(mid).any():
        return ""
    return wide_tick_note(tick, float(np.nanmedian(mid)))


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

    Parameters
    ----------
    trades : pandas.DataFrame
        The trades.
    depth_summary : pandas.DataFrame
        The depth summary, for the mid before and after each trade.
    level : Level or str, optional
        This plot is drawn at L2 only: leave it out, or pass ``"L2"``.  ``None``
        or ``"L3"`` raises ``ConfigError``.
    horizons : str, pandas.Timedelta or sequence of them, optional
        The waits after a trade at which the mid is read.  ``None`` (the
        default) takes the waits
        :func:`~ob_analytics.analytics.mid_response` uses when given none.
    min_trades : int, optional
        The fewest trades the face needs.  ``None`` (the default) is
        :data:`MIN_TRADES`.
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
        notice=" ".join(
            filter(
                None,
                [
                    f"Mean mid move {last} after the trade: {'; '.join(words)}.",
                    _wide_tick_note_of(depth_summary),
                ],
            )
        ),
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

    Parameters
    ----------
    trades : pandas.DataFrame
        The trades.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *trades*.
    level : Level or str, optional
        This plot is drawn at L2 only: leave it out, or pass ``"L2"``.  ``None``
        or ``"L3"`` raises ``ConfigError``.
    size_bins : int, optional
        The number of size bins, 30 by default.
    min_trades : int, optional
        The fewest trades the face needs.  ``None`` (the default) is
        :data:`MIN_TRADES`.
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
    by: str = "size",
) -> dict[str, Any]:
    """Volume profile: the size traded at each price, buys and sells stacked.

    With ``by="value"`` a bar is the value traded, size times price, in
    place of the size.  On a market whose price runs from near 0 to near 1
    a contract at 0.001 costs a thousandth of one at 1, so the sizes at the
    low prices are large and say little about the money that traded there.
    The payload's ``x_label`` names what the bars measure.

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

    Parameters
    ----------
    trades : pandas.DataFrame
        The trades.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *trades*.
    level : Level or str, optional
        This plot is drawn at L2 only: leave it out, or pass ``"L2"``.  ``None``
        or ``"L3"`` raises ``ConfigError``.
    price_bins : int, optional
        The most price bins, 50 by default.
    min_trades : int, optional
        The fewest trades the face needs, 1 by default.
    by : str, optional
        What a bar measures: ``"size"`` (the default) or ``"value"``.  Another
        value raises ``ConfigError``.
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
            "x_label": "",
            "too_few": (_too_few_trades(len(win), min_trades, "the profile")),
        }
    profile = volume_profile(win, price_bins=price_bins)
    step = _price_step(win, win["price"].to_numpy(dtype=np.float64)) / price_scale(
        win, "volume_profile"
    )
    height = float(profile["price_high"].iloc[0] - profile["price_low"].iloc[0])
    profile["price_last"] = profile["price_high"] - step
    profile["price_mid"] = (profile["price_low"] + profile["price_last"]) / 2
    if by not in ("size", "value"):
        raise ConfigError(f"volume_profile: by must be 'size' or 'value', not {by!r}.")
    if by == "value":
        for column in ("volume", "buy_volume", "sell_volume"):
            profile[column] = profile[column] * profile["price_mid"]
    lo = float(profile["price_low"].iloc[0]) - step / 2
    hi = float(profile["price_high"].iloc[-1]) - step / 2
    spare = max(0.0, 10 * height - (hi - lo)) / 2
    low, high = (lo - spare) - 0.02 * (hi - lo), (hi + spare) + 0.02 * (hi - lo)
    return {
        "profile": profile,
        "bin_height": height,
        "y_range": (max(low, min(lo, 0.0)), high),
        "x_label": "Value traded (size times price)"
        if by == "value"
        else size_label("Volume traded"),
        "too_few": "",
    }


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

    Parameters
    ----------
    events : pandas.DataFrame
        The per-order events, for the life of each maker order.
    trades : pandas.DataFrame
        The trades.
    spread : pandas.DataFrame, optional
        Quotes, for the mid line.  ``None`` (the default) draws a rolling
        median of the trade prices; a stub quote is not read.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *trades*.
    price_from, price_to : float, optional
        Keep only the trades priced from *price_from* to *price_to*.  ``None``
        (the default) sets no bound.
    time_bins : int or None, optional
        The most time steps a long series keeps, 1000 by default.
        ``None`` keeps every trade.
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

    if spread is not None:
        spread = without_stub_quotes(spread)
    mid_line = _trade_tape_mid(tr, spread)
    tr["mid"] = mid_line["mid"].to_numpy()
    volumes = tr["volume"]

    y_range = padded_range(
        price_y_range(tr["price"], mid_line["mid"]) if not tr.empty else None
    )

    tr, tape_thinned = _thin_trade_tape_l3(tr, time_bins)
    scale = trade_marker_scale(volumes, drawn=len(tr))
    tr = tr.assign(marker_area=scale.areas(tr["volume"]))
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
        "size_key": _trade_size_key(volumes, scale),
        "mid_label": "mid" if _has_book_mid(spread) else FALLBACK_MID_LABEL,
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
    zero at the start of the window: at *start_time* when the caller gives
    one, and at the first trade otherwise.  With an *end_time* the line runs
    on to it at its last value, so a run whose trades all fall in a few
    minutes still shows its whole length.  A long series is thinned to
    *time_bins* time steps by :func:`thin_positions`, which keeps the lowest
    and highest value of each step; ``None`` keeps every trade.

    The payload holds ``timestamp`` and ``cumulative_signed_volume`` (in the
    instrument's own units), ``thinned``, ``y_range`` and ``too_few``.  With
    fewer than *min_trades* trades (by default, none), ``too_few`` says so and
    the face draws that message in place of the line.

    Parameters
    ----------
    trades : pandas.DataFrame
        The trades.
    start_time, end_time : pandas.Timestamp, optional
        The window to sum over (see above).  ``None`` (the default) is the
        first and the last trade.
    level : Level or str, optional
        This plot is drawn at L2 only: leave it out, or pass ``"L2"``.  ``None``
        or ``"L3"`` raises ``ConfigError``.
    min_trades : int, optional
        The fewest trades the face needs, 1 by default.
    time_bins : int or None, optional
        The most time steps a long series keeps, 1000 by default.
        ``None`` keeps every trade.
    """
    from ob_analytics.flow_toxicity import cumulative_signed_volume

    resolve_level("cumulative_signed_volume", level)
    from_start, to_end = start_time is not None, end_time is not None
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
    stamps = flow["timestamp"]
    first = pd.Series([start_time], dtype=stamps.dtype) if from_start else stamps[:1]
    last = pd.Series([end_time], dtype=stamps.dtype) if to_end else stamps.iloc[:0]
    timestamp = pd.concat([first, stamps, last], ignore_index=True)
    total = flow["cumulative_signed_volume"].to_numpy()
    cumulative = np.r_[0.0, total, total[-1:] if to_end else []]
    payload = thin_payload(
        {"timestamp": timestamp, "cumulative_signed_volume": cumulative, "too_few": ""},
        time_bins,
    )
    lo, hi = float(min(cumulative.min(), 0.0)), float(max(cumulative.max(), 0.0))
    payload["y_range"] = padded_range((lo, hi), 0.06)
    return payload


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

    Parameters
    ----------
    events : pandas.DataFrame
        The per-order events.  Read only without *hidden_trades*, for the
        executions the feed marks as hidden.
    trades : pandas.DataFrame
        The trades, for the price line.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *trades*.
    hidden_trades : pandas.DataFrame, optional
        The trades that printed inside the spread (see above).  ``None`` (the
        default) reads the feed's own marks from *events*.
    level : Level or str, optional
        This plot is drawn at L3 only: leave it out, or pass ``"L3"``.  ``None``
        or ``"L2"`` raises ``ConfigError``.
    time_bins : int or None, optional
        The most time steps a long series keeps, 1000 by default.
        ``None`` keeps every row.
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
    return positions, [clock_reading(closes.iloc[i], fmt) for i in positions]


BARS_STRIP_SHARE = 0.25
"""The share of the bars face, from the bottom, that the volume strip fills."""


def bar_axis_label() -> str:
    """The x label of bars that are not cut by time.

    The bars are evenly spaced whatever time each took, so the axis is not a
    time axis.  Its tick labels are close times on the clock of the plot
    being drawn, and the label names that zone.
    """
    return f"Bar number, in order (each label is a bar's close time, {time_zone()})"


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
    ``ticks`` carries the ``(positions, labels)`` an ordinal axis needs and
    ``x_label`` its label.  The labels are close times on the clock of the
    plot being drawn, and ``x_label`` names that zone.
    ``volume_top`` is the top of the volume axis: four times the tallest
    volume bar, so the volume strip stays a footer under the candles.

    Parameters
    ----------
    bars : pandas.DataFrame
        A table from :func:`ob_analytics.bars.bars`.
    label : str, optional
        The rule and threshold the bars were cut with.  Empty (the default)
        reads them off the frame.
    level : None, optional
        This plot is level-less: leave it out, or pass ``None``.  ``"L2"`` or
        ``"L3"`` raises ``ConfigError``.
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
        "x_label": bar_axis_label(),
    }
