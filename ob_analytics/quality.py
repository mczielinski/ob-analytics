"""Data-quality checks on a run's frames.

Venue sequence gaps (:func:`detect_sequence_gaps`), orders left resting after
the venue dropped them (:func:`detect_stale_orders`), and the one-page summary
that gathers every check (:func:`data_quality_summary`).  The checks only
report: none of them changes the frames they read.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ob_analytics._quality_checks import QualityCheck, Severity
from ob_analytics._utils import epoch_ns, require_per_order_events, ticks_to_price
from ob_analytics.depth import (
    BookLevels,
    _price_level_volume,
    book_levels,
    price_level_volume,
)
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import (
    Clocks,
    FeedType,
    SequenceKind,
    TradeAttribution,
    TradeOrder,
)
from ob_analytics.schemas import (
    INGEST_SEQ_COLUMN,
    MAYBE_BAD_BOOK_ATTR,
    ORIGIN_COLUMN,
    SEQUENCE_COLUMN,
    SET_ASIDE_ORDERS_ATTR,
    SNAPSHOT_ORIGIN,
    SUB_DOLLAR_SETTING,
    time_order_keys,
    unsized_order_ids,
    validate_columns,
)

__all__ = [
    "CROSSED_TOLERANCE_PCT",
    "STALE_GRACE",
    "BookDifference",
    "DataQualitySummary",
    "QualityCheck",
    "Severity",
    "book_crossing",
    "data_quality_summary",
    "detect_sequence_gaps",
    "detect_stale_orders",
]


_SEQUENCE_GROUP_COLUMNS: tuple[str, ...] = ("venue", "symbol")


def detect_sequence_gaps(
    frame: pd.DataFrame,
    *,
    sequence_column: str = SEQUENCE_COLUMN,
    order_column: str = INGEST_SEQ_COLUMN,
    group_columns: Sequence[str] = _SEQUENCE_GROUP_COLUMNS,
    sequence_kind: SequenceKind = SequenceKind.CONTIGUOUS,
) -> pd.DataFrame:
    """Find missing or out-of-order venue sequence numbers in *frame*.

    A feed numbers each message on a channel with a sequence that should rise
    by exactly one; a skip is a dropped message and a step that does not rise
    is a reordered (or repeated) one.  Rows are read in ingest order and
    grouped per channel, so interleaved channels are scored independently.

    Parameters
    ----------
    frame : pandas.DataFrame
        Events or depth rows.  A missing *sequence_column* (a source with no
        venue sequence) gives an empty result: the column is optional.
    sequence_column : str
        Column holding the venue's per-event sequence (nullable integer).
    order_column : str
        Column defining ingest order; when absent, the frame's current row
        order is used instead.
    group_columns : sequence of str
        Columns that identify one channel (instrument / venue).  Only those
        present in *frame* are used; with none present the whole frame is one
        channel.  Sequences from different channels are not comparable, so each
        group is scored on its own.
    sequence_kind : SequenceKind
        What the sequence promises.  With
        :attr:`~ob_analytics.protocols.SequenceKind.MONOTONIC` a skipped number
        is normal, so nothing is counted as missing and only steps that do not
        rise are reported.

    Returns
    -------
    pandas.DataFrame
        One row per break, in ingest order within each channel, so an empty
        frame means a clean sequence.  The columns are the *group_columns*
        present in *frame*, then:

        - ``previous_sequence`` — the last sequence value before the break.
        - ``sequence`` — the value that broke it.
        - ``missing`` — how many numbers were skipped (``0`` for a step that
          did not rise).
        - ``out_of_order`` — whether the step did not rise.
        - ``timestamp`` — when the break happened: the ``timestamp`` of the
          first row with the new ``sequence`` value.  ``NaT`` when *frame* has no
          ``timestamp`` column.

        ``attrs`` holds the summary:

        - ``n_sequenced`` — rows carrying a non-null venue sequence.  ``0``
          means the frame has nothing to check.
        - ``n_updates`` — distinct consecutive sequence values seen, one per
          venue message (a book update that emits several rows shares one
          sequence, counted once).
        - ``n_missing`` — total count of skipped sequence numbers: the
          dropped-message count.
        - ``n_out_of_order`` — steps where the sequence did not rise.
        - ``max_gap`` — the largest single run of missing numbers.
        - ``first_break_sequence`` — the last in-order value before the first
          break, a hint for where to resync; ``None`` when there is no break.

    Notes
    -----
    Consecutive equal sequence values are collapsed before comparison, so a
    single venue update that emits several rows (e.g. every changed level of one
    book diff) counts once.  A non-consecutive repeat still shows as
    out-of-order.
    """
    groups = [c for c in group_columns if c in frame.columns]
    empty_times = (
        frame["timestamp"].iloc[:0]
        if "timestamp" in frame.columns
        else pd.Series(dtype="datetime64[ns, UTC]")
    )
    breaks: list[pd.DataFrame] = []
    n_sequenced = n_updates = n_missing = n_out_of_order = max_gap = 0
    first_break: int | None = None

    if sequence_column in frame.columns and not frame.empty:
        work = frame
        if order_column in frame.columns:
            work = frame.sort_values(order_column, kind="stable")
        parts: Iterable[tuple[Any, pd.DataFrame]] = (
            work.groupby(groups, sort=False, dropna=False) if groups else [((), work)]
        )
        for key, part in parts:
            seq = part[sequence_column]
            present = seq.notna().to_numpy()
            if not present.any():
                continue
            vals = seq[present].to_numpy(dtype="int64")
            n_sequenced += int(vals.size)

            # Collapse consecutive repeats: one venue message can emit several
            # rows (every changed level of a book diff shares that update's
            # sequence).
            keep = np.ones(vals.size, dtype=bool)
            keep[1:] = vals[1:] != vals[:-1]
            uniq = vals[keep]
            first_rows = np.flatnonzero(present)[keep]
            n_updates += int(uniq.size)
            if uniq.size < 2:
                continue

            diffs = np.diff(uniq)
            backward = diffs <= 0
            n_out_of_order += int(np.count_nonzero(backward))
            # A skip is a dropped message only when every message adds one.
            skipped = np.zeros(diffs.size, dtype=np.int64)
            if sequence_kind is SequenceKind.CONTIGUOUS:
                skipped = np.where(diffs > 1, diffs - 1, 0)
            n_missing += int(skipped.sum())
            max_gap = max(max_gap, int(skipped.max()))
            broken = backward | (skipped > 0)
            where = np.flatnonzero(broken)
            if where.size == 0:
                continue
            if first_break is None:
                first_break = int(uniq[where[0]])
            channel = dict(zip(groups, key if isinstance(key, tuple) else (key,)))
            breaks.append(
                pd.DataFrame(
                    {
                        **{c: [v] * where.size for c, v in channel.items()},
                        "previous_sequence": uniq[where],
                        "sequence": uniq[where + 1],
                        "missing": skipped[where],
                        "out_of_order": backward[where],
                        "timestamp": _row_times(part, first_rows[where + 1]),
                    }
                )
            )

    if breaks:
        out = pd.concat(breaks, ignore_index=True)
        # Each channel's key was written as plain values; give the columns
        # back the frame's own dtypes, as the empty result has.
        out = out.astype(
            {**{c: frame[c].dtype for c in groups}, "timestamp": empty_times.dtype}
        )
    else:
        out = pd.DataFrame(
            {
                **{c: frame[c].iloc[:0] for c in groups},
                "previous_sequence": pd.Series(dtype="int64"),
                "sequence": pd.Series(dtype="int64"),
                "missing": pd.Series(dtype="int64"),
                "out_of_order": pd.Series(dtype=bool),
                "timestamp": empty_times,
            }
        ).reset_index(drop=True)
    out.attrs.update(
        n_sequenced=n_sequenced,
        n_updates=n_updates,
        n_missing=n_missing,
        n_out_of_order=n_out_of_order,
        max_gap=max_gap,
        first_break_sequence=first_break,
    )
    return out


def _faithful_best_series(depth: pd.DataFrame) -> pd.DataFrame:
    """Faithful best bid / best ask over time from a price-level-volume frame.

    Unlike ``depth_summary`` — which the depth engine already *uncrosses* —
    this reads the raw resting-book depth from
    :func:`~ob_analytics.depth.price_level_volume` and reports the touch
    without uncrossing it, so a diff feed's crossed intervals (``best_bid >
    best_ask``) survive to be measured.  One chronological pass; each side
    keeps a lazy-deletion heap, so the running best is amortised ``O(log L)``.

    Parameters
    ----------
    depth : pandas.DataFrame
        Columns ``timestamp``, ``price``, ``volume``, ``direction`` — the
        cumulative resting volume per price level (``0`` = level empty), as
        emitted by :func:`~ob_analytics.depth.price_level_volume`.

    Returns
    -------
    pandas.DataFrame
        Columns ``timestamp``, ``best_bid``, ``best_ask`` (``NaN`` where the
        side is empty), one row per input row in timestamp order.
    """
    validate_columns(
        depth, {"timestamp", "price", "volume", "direction"}, "_faithful_best_series"
    )
    ordered = depth.sort_values("timestamp", kind="stable")
    ts = ordered["timestamp"].array
    # Read the columns as Python lists: the loop takes one element at a time,
    # which is faster from a list than from a numpy array.
    prices = ordered["price"].to_numpy(dtype=np.float64).tolist()
    vols = ordered["volume"].to_numpy(dtype=np.float64).tolist()
    is_bid = (ordered["direction"].to_numpy() == "bid").tolist()

    n = len(ordered)
    best_bid = np.full(n, np.nan)
    best_ask = np.full(n, np.nan)

    bid_vol: dict[float, float] = {}
    ask_vol: dict[float, float] = {}
    bid_heap: list[float] = []
    ask_heap: list[float] = []

    for i, (p, v, bid) in enumerate(zip(prices, vols, is_bid, strict=True)):
        if bid:
            bid_vol[p] = v
            if v > 0:
                heapq.heappush(bid_heap, -p)
            while bid_heap and bid_vol.get(-bid_heap[0], 0.0) <= 0:
                heapq.heappop(bid_heap)
        else:
            ask_vol[p] = v
            if v > 0:
                heapq.heappush(ask_heap, p)
            while ask_heap and ask_vol.get(ask_heap[0], 0.0) <= 0:
                heapq.heappop(ask_heap)
        if bid_heap:
            best_bid[i] = -bid_heap[0]
        if ask_heap:
            best_ask[i] = ask_heap[0]

    return pd.DataFrame({"timestamp": ts, "best_bid": best_bid, "best_ask": best_ask})


def _row_times(
    part: pd.DataFrame, rows: np.ndarray
) -> pd.api.extensions.ExtensionArray:
    """The ``timestamp`` of the rows at positions *rows*, or ``NaT`` for each."""
    if "timestamp" not in part.columns:
        return pd.array([pd.NaT] * rows.size, dtype="datetime64[ns, UTC]")
    return part["timestamp"].iloc[rows].array


def _crossed_time_fraction(best: pd.DataFrame) -> tuple[float, int]:
    """Time-weighted crossed fraction (0–1) and crossed-episode count.

    A state is *crossed* when both sides exist and ``best_bid > best_ask``.
    The book holds each row's state over the interval to the next row, so the
    fraction is duration-weighted (matching the "book was crossed for ~90 s"
    reading) rather than row-weighted.  Episodes count contiguous crossed
    intervals (rising edges).
    """
    # Raw UTC nanoseconds, where ``to_numpy()`` on the tz-aware clock would
    # give an object array of Timestamps (issue #154).
    ts = epoch_ns(best["timestamp"])
    bid = best["best_bid"].to_numpy()
    ask = best["best_ask"].to_numpy()
    crossed = (~np.isnan(bid)) & (~np.isnan(ask)) & (bid > ask)
    if crossed.size == 0:
        return 0.0, 0

    episodes = int(crossed[0]) + int(np.sum(crossed[1:] & ~crossed[:-1]))
    if crossed.size < 2:
        return (1.0 if crossed[0] else 0.0), episodes

    dt = np.diff(ts).astype(np.float64)
    total = float(dt.sum())
    if total <= 0:  # all events share a timestamp -> fall back to row share
        return float(crossed.mean()), episodes
    crossed_time = float(dt[crossed[:-1]].sum())
    return crossed_time / total, episodes


def _crossed_intervals(best: pd.DataFrame | None) -> pd.DataFrame:
    """The ``start`` and ``end`` of each interval in which *best* is crossed.

    Each row of *best* holds until the next row, as in
    :func:`_crossed_time_fraction`, so there is one interval per episode it
    counts.  An interval that runs to the last row ends there.
    """
    if best is None or best.empty:
        return _empty_crossed_intervals()
    bid = best["best_bid"].to_numpy()
    ask = best["best_ask"].to_numpy()
    crossed = (~np.isnan(bid)) & (~np.isnan(ask)) & (bid > ask)
    edges = np.diff(np.concatenate(([False], crossed, [False])).astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.minimum(np.flatnonzero(edges == -1), crossed.size - 1)
    times = best["timestamp"]
    return pd.DataFrame(
        {
            "start": times.iloc[starts].array,
            "end": times.iloc[ends].array,
        }
    )


def _empty_crossed_intervals() -> pd.DataFrame:
    """The ``crossed_intervals`` of a book that is never crossed."""
    return pd.DataFrame(
        {
            "start": pd.Series(dtype="datetime64[ns, UTC]"),
            "end": pd.Series(dtype="datetime64[ns, UTC]"),
        }
    )


def _same_levels(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    """Whether two price-level-volume frames give the same faithful best series.

    The rows are compared in order on the columns :func:`_faithful_best_series`
    reads, so frames that differ only in their index or in ``event_id`` count
    as the same.
    """
    columns = ["timestamp", "price", "volume", "direction"]
    if len(left) != len(right) or not all(
        c in left.columns and c in right.columns for c in columns
    ):
        return False
    return (
        left[columns]
        .reset_index(drop=True)
        .equals(right[columns].reset_index(drop=True))
    )


def book_crossing(
    depth: pd.DataFrame,
) -> tuple[pd.DataFrame | None, float, int]:
    """How long the book in a price-level-volume frame is crossed.

    The book is crossed when the best bid is above the best ask.  The data
    quality summary uses this for its crossed-book checks, and a loader can
    use it to check the book it rebuilt.

    Parameters
    ----------
    depth : pandas.DataFrame
        Resting volume per price level over time, as
        :func:`~ob_analytics.depth.price_level_volume` returns it.

    Returns
    -------
    best : pandas.DataFrame or None
        Columns ``timestamp``, ``best_bid`` and ``best_ask``, not uncrossed,
        with ``NaN`` where a side is empty.  ``None`` when *depth* is empty.
    crossed_pct : float
        The percentage of the time, from 0 to 100, that the book is crossed.
    crossed_episodes : int
        The number of separate intervals in which the book is crossed.
    """
    if depth.empty:
        return None, 0.0, 0
    best = _faithful_best_series(depth)
    share, episodes = _crossed_time_fraction(best)
    return best, 100.0 * share, episodes


STALE_GRACE: pd.Timedelta = pd.Timedelta(seconds=1)
"""How long a venue may take to report an order after a trade shows it is gone.

A diff feed lags: a filled or cancelled order keeps resting until its own
report arrives.  On the bundled Bitstamp sample that report comes tens of
milliseconds after the trade at the median and a few hundred at the 95th
percentile, and the two orders it never arrives for outlive the trade by
more than 25 minutes.  One second sits well clear of both, so the threshold
does not need tuning per feed."""


def _empty_stale_orders() -> pd.DataFrame:
    """The :func:`detect_stale_orders` result when no order is stale."""
    return pd.DataFrame(
        {
            "id": pd.Series(dtype=object),
            "direction": pd.Series(dtype=object),
            "price": pd.Series(dtype=np.float64),
            "disproved_at": pd.Series(dtype="datetime64[ns, UTC]"),
            "stale_seconds": pd.Series(dtype=np.float64),
            "touch_seconds": pd.Series(dtype=np.float64),
        }
    )


def _stale_records(stale: pd.DataFrame) -> list[dict[str, Any]]:
    """The stale orders as plain, JSON-serialisable dicts, worst first."""
    records = stale.to_dict("records")
    return [
        {
            # A NumPy scalar becomes the plain Python value.
            "id": rec["id"].item() if isinstance(rec["id"], np.generic) else rec["id"],
            "direction": rec["direction"],
            "price": float(rec["price"]),
            "disproved_at": pd.Timestamp(rec["disproved_at"]).isoformat(),
            "stale_seconds": float(rec["stale_seconds"]),
            "touch_seconds": float(rec["touch_seconds"]),
        }
        for rec in records
    ]


def _capture_end_ns(events: pd.DataFrame, trades: pd.DataFrame) -> int:
    """The last instant either frame covers, in UTC nanoseconds."""
    ends = [
        int(epoch_ns(frame["timestamp"]).max())
        for frame in (events, trades)
        if not frame.empty
    ]
    return max(ends)


def _has_venue_time(frame: pd.DataFrame) -> bool:
    """Whether *frame* carries the venue's time on at least one row."""
    return "exchange_timestamp" in frame.columns and bool(
        frame["exchange_timestamp"].notna().any()
    )


def _on_venue_clock(frame: pd.DataFrame, keep: frozenset[str]) -> pd.DataFrame:
    """The *keep* columns of *frame*, with ``timestamp`` set to the venue's time.

    A row with no venue time (an opening book's row, say) keeps its receive
    time.  Only the columns the stale check reads are copied, so a large
    capture is not held twice.
    """
    out = frame[[c for c in frame.columns if c in keep]].copy()
    venue = out["exchange_timestamp"]
    out["timestamp"] = venue.where(venue.notna(), out["timestamp"])
    return out


def _find_stale_orders(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    grace: pd.Timedelta,
    tick_size: float,
    depth: pd.DataFrame | None,
    best: pd.DataFrame | None,
    venue_clock: bool,
) -> pd.DataFrame:
    """The stale orders, with ``attrs["clock"]`` naming the column that ordered them.

    On the venue clock both frames are re-timed with :func:`_on_venue_clock`,
    and the touch is measured on a book rebuilt from the re-timed events, so
    every time in the result is on one clock.  *depth* and *best* are on the
    receive clock and are not used then.
    """
    if venue_clock:
        events = _on_venue_clock(
            events, _LEVEL_COLUMNS | {SEQUENCE_COLUMN, INGEST_SEQ_COLUMN}
        )
        trades = _on_venue_clock(
            trades, frozenset({"timestamp", "exchange_timestamp", "price"})
        )
        depth = best = None
    stale = _empty_stale_orders()
    end_ns = _capture_end_ns(events, trades)
    spans = _stale_spans(events, trades, grace, end_ns)
    if not spans.empty:
        if best is None:
            if depth is None:
                # Re-timed rows can take a level below zero for an instant;
                # that is the re-timing, not the data, so it is not warned of.
                depth = price_level_volume(events, warn_overdrawn=not venue_clock)
            best = _faithful_best_series(depth)
        stale = _stale_orders(spans, best, end_ns, tick_size)
    stale.attrs["clock"] = "exchange_timestamp" if venue_clock else "timestamp"
    return stale


def _range_extreme(
    values: np.ndarray, lo: np.ndarray, hi: np.ndarray, *, highest: bool
) -> np.ndarray:
    """Max (or min) of ``values[lo[i]:hi[i]]`` for every ``i``; needs ``hi > lo``.

    A sparse table answers every range in constant time, so the cost does not
    grow with how many trades an order rests across.
    """
    reduce = np.maximum if highest else np.minimum
    length = hi - lo
    level = np.floor(np.log2(length)).astype(np.int64)
    table = [values]
    width = 1
    while 2 * width <= int(length.max()):
        prev = table[-1]
        table.append(reduce(prev[:-width], prev[width:]))
        width *= 2
    out = np.empty(lo.size, dtype=values.dtype)
    for k in np.unique(level):
        rows = level == k
        span = 1 << int(k)
        out[rows] = reduce(table[k][lo[rows]], table[k][hi[rows] - span])
    return out


def _stale_spans(
    events: pd.DataFrame, trades: pd.DataFrame, grace: pd.Timedelta, end_ns: int
) -> pd.DataFrame:
    """Each order's earliest resting span that a trade printed through.

    A span runs from a ``created`` or ``changed`` row that leaves size on the
    book to the order's next row, or to *end_ns*.  It is stale when a trade
    prints through its price more than *grace* before the span ends.

    Returns
    -------
    pandas.DataFrame
        Columns ``id``, ``is_ask``, ``price`` (ticks), ``disproved_ns`` and
        ``end_ns``; one row per stale order.
    """
    empty = pd.DataFrame(
        {
            "id": pd.Series(dtype=np.int64),
            "is_ask": pd.Series(dtype=bool),
            "price": pd.Series(dtype=np.float64),
            "disproved_ns": pd.Series(dtype=np.int64),
            "end_ns": pd.Series(dtype=np.int64),
        }
    )
    rows = events
    if "type" in rows.columns:
        # Market orders never rest; the price-level rebuild skips them too.
        rows = rows[rows["type"] != "market"]
    if rows.empty or trades.empty:
        return empty
    rows = rows.sort_values(["id", *time_order_keys(rows)], kind="stable")

    ids = rows["id"].to_numpy()
    ts = epoch_ns(rows["timestamp"])
    ends = np.full(ts.size, end_ns, dtype=np.int64)
    same_order = ids[1:] == ids[:-1]
    ends[:-1] = np.where(same_order, ts[1:], end_ns)

    # A non-positive price is not a tradeable level, so no trade can print
    # through it.
    resting = (
        (rows["action"] != "deleted").to_numpy()
        & (rows["volume"] > 0).to_numpy()
        & (rows["price"] > 0).to_numpy()
    )
    ids, ts, ends = ids[resting], ts[resting], ends[resting]
    prices = rows["price"].to_numpy(dtype=np.float64)[resting]
    is_ask = (rows["direction"] == "ask").to_numpy()[resting]

    ordered = trades.sort_values("timestamp", kind="stable")
    t_ns = epoch_ns(ordered["timestamp"])
    t_px = ordered["price"].to_numpy(dtype=np.float64)

    # Only trades strictly after the row count: a trade stamped in the same
    # instant as the row cannot be put before or after it.  And only trades
    # more than *grace* before the span ends, so an order the venue reports
    # promptly is never flagged.
    lo = np.searchsorted(t_ns, ts, side="right")
    hi = np.searchsorted(t_ns, ends - int(grace.value), side="left")
    has_trades = hi > lo
    if not has_trades.any():
        return empty
    lo, hi = lo[has_trades], hi[has_trades]
    ids, ends = ids[has_trades], ends[has_trades]
    prices, is_ask = prices[has_trades], is_ask[has_trades]

    highest = _range_extreme(t_px, lo, hi, highest=True)
    lowest = _range_extreme(t_px, lo, hi, highest=False)
    through = np.where(is_ask, highest > prices, lowest < prices)
    if not through.any():
        return empty

    disproved = []
    for i in np.nonzero(through)[0]:
        window = t_px[lo[i] : hi[i]]
        hit = window > prices[i] if is_ask[i] else window < prices[i]
        disproved.append(t_ns[lo[i] + int(np.argmax(hit))])

    spans = pd.DataFrame(
        {
            "id": ids[through],
            "is_ask": is_ask[through],
            "price": prices[through],
            "disproved_ns": np.asarray(disproved, dtype=np.int64),
            "end_ns": ends[through],
        }
    )
    first = spans.groupby("id", sort=False)["disproved_ns"].idxmin()
    return spans.loc[first].reset_index(drop=True)


def _stale_orders(
    spans: pd.DataFrame, best: pd.DataFrame, end_ns: int, tick_size: float
) -> pd.DataFrame:
    """Measure how long each stale span held the touch, worst first."""
    bt = epoch_ns(best["timestamp"])
    held_until = np.append(bt[1:], end_ns)
    touch = {True: best["best_ask"].to_numpy(), False: best["best_bid"].to_numpy()}
    held = []
    for is_ask, price, disproved, end in zip(
        spans["is_ask"].to_numpy(),
        spans["price"].to_numpy(),
        spans["disproved_ns"].to_numpy(),
        spans["end_ns"].to_numpy(),
        strict=True,
    ):
        overlap = np.minimum(held_until, end) - np.maximum(bt, disproved)
        at_touch = (touch[bool(is_ask)] == price) & (overlap > 0)
        held.append(float(overlap[at_touch].sum()) / 1e9)
    out = pd.DataFrame(
        {
            "id": spans["id"].astype(object),
            "direction": np.where(spans["is_ask"], "ask", "bid").astype(object),
            "price": ticks_to_price(spans["price"].to_numpy(), tick_size).astype(
                np.float64
            ),
            "disproved_at": pd.to_datetime(spans["disproved_ns"], unit="ns", utc=True),
            "stale_seconds": (spans["end_ns"] - spans["disproved_ns"]) / 1e9,
            "touch_seconds": held,
        }
    )
    out = out.sort_values(
        ["touch_seconds", "stale_seconds"], ascending=False, kind="stable"
    )
    return out.reset_index(drop=True)


def _tick_size_of(events: pd.DataFrame, tick_size: float | None) -> float:
    """*tick_size*, or the tick of *events* when it is ``None``.

    Integer prices are ticks, and the frame's ``attrs["tick_size"]`` says how
    large one is.  Float prices are already in the quote currency, so their
    step is ``1.0``, and so is the step of integer prices with no tick in
    ``attrs``.
    """
    if tick_size is not None:
        return tick_size
    if "price" in events.columns and pd.api.types.is_integer_dtype(events["price"]):
        return float(events.attrs.get("tick_size", 1.0))
    return 1.0


def detect_stale_orders(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    grace: pd.Timedelta = STALE_GRACE,
    depth: pd.DataFrame | None = None,
    tick_size: float | None = None,
    trade_order: TradeOrder = TradeOrder.RECEIVE,
) -> pd.DataFrame:
    """Find resting orders a trade printed through that the venue left in place.

    A trade above a resting ask, or below a resting bid, shows that the order
    had already left the book: a matching engine fills the better price first.
    The venue normally reports the order within milliseconds.  An order it does
    not report again within *grace* stays in the rebuilt book although it is no
    longer at the venue, and distorts the spread, the depth and the queue from
    then on.

    This only reports.  It does not change what
    :func:`~ob_analytics.book.order_book` returns: the test needs to know what
    the feed said *after* the trade, which a live capture cannot know in time.

    The tables can be the pipeline's own (prices in integer ticks, sizes in
    integer lots) or the tables :func:`~ob_analytics.display.display_result`
    converts for display (prices in the quote currency, sizes in the base
    asset).  Both give the same orders, the same times and the same prices.

    The test puts trades and order events in order by ``timestamp``, the
    receive time.  That is right when both come in one stream.  When the
    trades come on another connection and can arrive late, pass
    ``trade_order=TradeOrder.VENUE`` to order them by ``exchange_timestamp``
    instead (see :class:`~ob_analytics.protocols.TradeOrder`).

    Parameters
    ----------
    events : pandas.DataFrame
        Order events with ``id``, ``timestamp``, ``price``, ``volume``,
        ``direction`` and ``action``.  Rows typed ``market`` (see
        :func:`~ob_analytics.analytics.set_order_types`) are skipped when a
        ``type`` column is present.
    trades : pandas.DataFrame
        Trades with ``timestamp`` and ``price``, in the same price units as
        *events*.
    grace : pandas.Timedelta, optional
        How long after the trade the venue may take to report the order.
        Defaults to :data:`STALE_GRACE` (one second).
    depth : pandas.DataFrame, optional
        The faithful price-level-volume frame, used to measure how long each
        stale order held the touch.  Computed from *events* with
        :func:`~ob_analytics.depth.price_level_volume` when ``None`` and an
        order is found.
    tick_size : float, optional
        Quote-currency size of one price tick, so the reported prices read in
        the quote currency.  When ``None``, integer prices are read with
        ``events.attrs["tick_size"]``, as the pipeline's tables carry it, and
        float prices are taken as they are.  Integer prices with no
        ``tick_size`` in ``attrs`` are reported in ticks.
    trade_order : TradeOrder, optional
        Which clock puts trades in order with the order events.
        :attr:`~ob_analytics.protocols.TradeOrder.RECEIVE` (the default)
        uses ``timestamp``.
        :attr:`~ob_analytics.protocols.TradeOrder.VENUE` uses
        ``exchange_timestamp``, and a row without one keeps its
        ``timestamp``.  When either frame has no venue time on any row, the
        check uses ``timestamp`` and ``attrs["clock"]`` says so.  All the times in the result are then on the venue's
        clock, and *depth* is not used: the touch is measured on a book
        rebuilt from *events* on that clock.

    Returns
    -------
    pandas.DataFrame
        One row per stale order, worst first: the longest time at the touch,
        then the longest time stale.  Empty, with its columns, when the venue
        reported every order in time.  The columns are:

        - ``id`` — the order id as the feed writes it: an integer on most
          venues, a UUID string on Independent Reserve.
        - ``direction`` — ``"bid"`` or ``"ask"``.
        - ``price`` — the price the order rests at, ``ticks * tick_size``.
        - ``disproved_at`` — the time of the first trade that printed through
          it.
        - ``stale_seconds`` — seconds from that trade to the order's next event
          row, or to the end of the capture when it has none.
        - ``touch_seconds`` — seconds of that span in which the order's price
          was the best price on its side of the faithful book: how long it held
          the touch after the trade showed it was gone.

        ``attrs`` holds ``grace``, the wait used, and ``clock``, the column
        that ordered the trades and events (``"timestamp"`` or
        ``"exchange_timestamp"``).

    Raises
    ------
    ConfigError
        If a required column is missing, or *events* has no rows: an L2 run
        has no per-order events, and an empty answer would read as "no stale
        orders".  On the venue clock, both frames need
        ``exchange_timestamp``.
    """
    validate_columns(
        events,
        {"id", "timestamp", "price", "volume", "direction", "action"},
        "detect_stale_orders(events)",
    )
    require_per_order_events(events, "detect_stale_orders")
    validate_columns(trades, {"timestamp", "price"}, "detect_stale_orders(trades)")
    venue_clock = TradeOrder(trade_order) is TradeOrder.VENUE
    if venue_clock:
        validate_columns(events, {"exchange_timestamp"}, "detect_stale_orders(events)")
        validate_columns(trades, {"exchange_timestamp"}, "detect_stale_orders(trades)")
        venue_clock = _has_venue_time(events) and _has_venue_time(trades)
    stale = _find_stale_orders(
        events,
        trades,
        grace=grace,
        tick_size=_tick_size_of(events, tick_size),
        depth=depth,
        best=None,
        venue_clock=venue_clock,
    )
    stale.attrs["grace"] = grace
    return stale


CROSSED_TOLERANCE_PCT: float = 0.05
"""The share of session time, in percent, that a book may be crossed and still pass.

A matched book or a price-level book that is crossed for this share of the
time or less is treated as uncrossed: the crossings are ties at the touch, not
a defect.  The crossed-book checks of :func:`data_quality_summary` and the
LOBSTER loader's warning compare the ``crossed_pct`` of
:func:`book_crossing` with it.
"""

# How much a crossed book matters, by feed type.  A matched book and a
# price-level book must not cross; a diff feed can, faithfully.  An undeclared
# feed type is scored between the two.
_CROSSED_SEVERITY: dict[FeedType, Severity] = {
    FeedType.MATCHED_BOOK: Severity.ERROR,
    FeedType.PRICE_LEVELS: Severity.ERROR,
    FeedType.DIFF_FEED: Severity.INFO,
}

# For the feed types that must not cross: their name in the crossing note, and
# the most likely cause of a crossing.
_MUST_NOT_CROSS: dict[FeedType, tuple[str, str]] = {
    FeedType.MATCHED_BOOK: ("a matched book", "check reconstruction/data"),
    FeedType.PRICE_LEVELS: (
        "price levels",
        "most often the capture kept a level the venue removed",
    ),
}

# Above this share, unresolved maker/taker attribution stops being incidental
# (trades against orders that were resting before the capture began) and starts
# suggesting the trades and events do not describe the same session.
UNMATCHED_TRADES_WARN_PCT: float = 5.0

# The events columns the price-level rebuild reads.  ``data_quality_summary``
# counts overdrawn levels only when the events carry all of them.
_LEVEL_COLUMNS = frozenset(
    {"event_id", "id", "timestamp", "exchange_timestamp", "price", "volume"}
    | {"direction", "action", "fill", "type"}
)


@dataclass(frozen=True)
class BookDifference:
    """The first place the book rebuilt from the events differs from the venue's.

    Attributes
    ----------
    message_row : int
        The ``original_number`` of the event after which the two books
        differ: the row of the venue's file that states the venue's book.
    direction : str
        ``"bid"`` or ``"ask"``.
    price_level : int
        The price level, counted from the touch (1 is the best price).
    price, venue_price : float or None
        The price of that level in the rebuilt book and in the venue's, in
        the quote currency (``ticks * tick_size``); ``None`` where that book
        has no level there.
    volume, venue_volume : int
        The size at that level in the rebuilt book and in the venue's, in
        integer lots; ``0`` where that book has no level there.
    """

    message_row: int
    direction: str
    price_level: int
    price: float | None
    volume: int
    venue_price: float | None
    venue_volume: int

    def to_dict(self) -> dict[str, Any]:
        """Return the difference as a plain, JSON-serialisable dict."""
        return {
            "message_row": self.message_row,
            "direction": self.direction,
            "price_level": self.price_level,
            "price": self.price,
            "volume": self.volume,
            "venue_price": self.venue_price,
            "venue_volume": self.venue_volume,
        }

    def describe(self) -> str:
        """The difference in words, for the report."""

        def level(price: float | None, volume: int) -> str:
            if price is None:
                return "empty"
            return f"{volume:,} lot(s) at {_format_price(price)}"

        return (
            f"after message row {self.message_row}: {self.direction} price "
            f"level {self.price_level} is {level(self.price, self.volume)}, the venue's is "
            f"{level(self.venue_price, self.venue_volume)}"
        )


@dataclass(frozen=True)
class DataQualitySummary:
    """Per-run data-quality metrics for a reconstructed session.

    Built by :func:`data_quality_summary`.  All percentages are 0–100 floats.

    The fields are the measurements; :attr:`checks` turns them into pass/fail
    verdicts with a :class:`Severity` each, and :attr:`ok` is the one-line
    answer to "is this feed trustworthy?" that ``ob-analytics audit`` exits on.

    Attributes
    ----------
    feed_type : FeedType
        The source's declared crossing invariant (see
        :class:`~ob_analytics.protocols.FeedType`); sets expectations for
        ``crossed_pct``.
    n_events, n_orders, n_trades : int
        Row / distinct-order / trade counts.
    crossed_pct : float
        Percentage of session *time* the faithful book is crossed
        (``best_bid > best_ask``).  Expected ``~0`` for a matched book or a
        price-level book; a genuine, faithfully-replayed property of a diff
        feed.
    crossed_episodes : int
        Number of distinct crossed intervals.
    per_order_crossed_pct : float
        Percentage of session time the book rebuilt from the per-order
        events is crossed.  It differs from ``crossed_pct`` only when the
        depth table comes from somewhere else: a LOBSTER run reads its depth
        from the orderbook file, and its message file holds only the events
        inside the requested price levels, so an order cancelled outside
        them stays in the per-order book.  The per-order views (order book
        snapshots, queue positions, order lifecycles) read that book.  ``0``
        on a price-level (L2) run, which has no per-order events.
    per_order_crossed_episodes : int
        Number of distinct intervals the per-order book is crossed.
    venue_book_price_levels : int
        How many price levels per side the venue's own book states (the
        ``venue_book`` passed to :func:`data_quality_summary`; for LOBSTER,
        the orderbook file).  ``0`` when there is no venue book, or no book
        rebuilt from per-order events to compare with it: the
        ``venue_book`` check is then skipped.
    venue_book_rows : int
        Book states compared: one per event, each after its own message.
    venue_book_differing_rows : int
        Of those, the states where the book rebuilt from the per-order events
        differs from the venue's in any price or size of the best
        ``venue_book_price_levels`` levels of either side.
    venue_book_first_difference : BookDifference or None
        Where the first of those states differs, or ``None`` when none does.
    unmatched_trades_pct : float
        Percentage of trades with an order the feed can name left unresolved:
        a missing ``maker_event_id`` or ``taker_event_id`` when the feed names
        both, a missing ``maker_event_id`` when it names the maker only, and
        ``0`` when it names neither (see ``trade_attribution``).
    duplicate_event_ids : int
        Count of ``event_id`` values occurring more than once (``event_id``
        should be globally unique — any non-zero value is suspect).
    duplicate_created_ids : int
        Count of order ids with more than one ``created`` event.
    pre_existing_orders : int
        Distinct orders resting before the capture window (classifier label
        ``pre-existing`` — structurally unclassifiable, not failures).
    events_with_sequence : int
        Rows carrying a non-null venue ``sequence`` (see
        :func:`detect_sequence_gaps`).  ``0`` when the source has no sequence or
        ``track_sequence`` was off at load — the sequence metrics below are then
        trivially zero.
    sequence_gaps : int
        Dropped-message count: skipped venue sequence numbers.  Always ``0``
        when ``sequence_kind`` is ``MONOTONIC``, where a skip is normal.
    sequence_out_of_order : int
        Reordered or duplicated messages: sequence steps that did not advance,
        leaving out ``sequence_restarts``.
    sequence_restarts : int
        Steps back where the source started again from a new opening book
        and the venue's count started again with it.  The source reports them
        (``sequence_restarts`` in ``meta.json``); they are not faults of the
        sequence, and the resync is reported by the capture's own checks.
    sequence_kind : SequenceKind
        What the venue sequence promises, and so whether ``sequence_gaps`` was
        checked (see :class:`~ob_analytics.protocols.SequenceKind`).
    orphan_orders : int
        Distinct order ids with a ``changed`` or ``deleted`` event but no
        ``created`` one.  Every order resting before the capture began is an
        orphan, so a capture that starts mid-stream reports a small, stable
        count; this is also the signal a live capture's stream drifting from
        its opening snapshot shows up as.
    orphan_events : int
        Rows belonging to those orphan orders.
    nonpositive_price_rows : int
        Rows priced at or below zero.  Legal in the schema (prices are signed
        integer ticks) but not a tradeable level.
    negative_volume_rows : int
        Rows with a negative ``volume`` (or negative ``fill``): impossible size.
    negative_level_rows : int
        Depth rows where the events would take a price level below zero: they
        took more size off the level than they put on it.  The depth table
        holds such a level at zero, so it reads less than the orders the
        events show resting there.  Counted from the events.  Always ``0`` on
        a price-level (L2) run, whose depth rows ``negative_volume_rows``
        already counts.
    exchange_time_after_receive : int
        Rows whose venue clock (``exchange_timestamp``) is later than the local
        receive clock (``timestamp``) — an event received before it happened.
        Always ``0`` when ``clocks`` is not ``BOTH``.  Rows from a capture's
        opening book (``origin`` ``snapshot``) are not counted: the capture
        may not have measured their clocks.
    exchange_time_reordered : int
        Steps where the venue clock goes backwards while the receive clock
        moves forward: messages that reached the capture out of order.
        Always ``0`` when ``clocks`` is not ``BOTH``; the opening book's rows
        are left out, as for ``exchange_time_after_receive``.
    clocks : Clocks
        Which clocks the data carries (see
        :class:`~ob_analytics.protocols.Clocks`).  The two clock checks run
        only when it is ``BOTH``; with one clock there is nothing to compare,
        and the report says so.
    stale_orders : pandas.DataFrame
        Resting orders a trade printed through that the venue did not report
        again within :data:`STALE_GRACE`, worst first, as
        :func:`detect_stale_orders` returns them.  Each one stays in the rebuilt book after
        it has gone, so a diff feed's crossing is then partly this defect
        rather than the feed's normal lag.  ``attrs["clock"]`` names the
        column that put trades in order with the order events.
    trade_attribution : TradeAttribution
        Which orders of a trade the feed can name (see
        :class:`~ob_analytics.protocols.TradeAttribution`); sets which sides
        ``unmatched_trades_pct`` and ``trades_matched_by_order`` count.
    trades_matched_by_order : int
        Trades whose taker is an order created with size 0.  Bitstamp creates
        an instant order bought by quote amount that way and never reports
        what it executed, so a trade with no row of its size is matched to
        the order by its id (see
        :class:`~ob_analytics.bitstamp.BitstampTradeReader`).  The order and
        its type are right; its rows show less fill than its trades.  Always
        ``0`` when the feed does not name takers.
    maybe_bad_book_records : int or None
        Records the venue flagged as coming after a gap in its feed that it
        could not repair, so the book may be wrong from the first of them on
        (Databento's ``F_MAYBE_BAD_BOOK``).  Read from the events ``attrs``
        (:data:`~ob_analytics.schemas.MAYBE_BAD_BOOK_ATTR`).  ``None`` when
        the events carry no count, as from a source that does not flag such
        records, and the check does not run.
    set_aside_orders : int or None
        Orders the loader left out of the book because they entered it at a
        price off the tick grid (a US equity under $1.00 quoting in steps of
        $0.0001).  ``PipelineConfig(tick_size=0.0001, price_decimals=4)``
        keeps them.  Read from the events ``attrs``
        (:data:`~ob_analytics.schemas.SET_ASIDE_ORDERS_ATTR`).  ``None`` when
        the events carry no count, as from a source that does not set orders
        aside or a run saved by an older version, and the check does not run.
    tick_size_stated : bool or None
        Whether the venue stated the tick size a live capture recorded
        (``True``), or the capture fitted it to the prices it saw
        (``False``).  A fitted tick can be finer than the venue's real tick,
        and then every count in ticks is too large.  Read from the capture's
        ``meta.json`` (``tick_size_stated``); a capture written before
        captures recorded it reads as fitted.  ``None`` when the data records
        no tick size, as input that is not a live capture, and the check
        does not run.
    sequence_breaks : pandas.DataFrame
        Every row where the venue sequence breaks, with the time it broke, as
        :func:`detect_sequence_gaps` returns them.  A row is a gap (it
        skipped numbers: ``missing`` above zero) or a step that did not rise
        (``out_of_order``).  The ``missing`` column adds up to
        ``sequence_gaps``.  The ``out_of_order`` rows are
        ``sequence_out_of_order`` and ``sequence_restarts`` together: the
        frame cannot tell a restart from another step back, since the source
        reports only how many restarts there were.  Not in :meth:`to_dict`.
    crossed_intervals : pandas.DataFrame
        One row per interval in which the faithful book is crossed, the
        intervals ``crossed_pct`` and ``crossed_episodes`` measure: ``start``
        is the first crossed state and ``end`` the next state that is not
        crossed, or the last state when the book ends crossed.  Not in
        :meth:`to_dict`.
    """

    feed_type: FeedType
    n_events: int
    n_orders: int
    n_trades: int
    crossed_pct: float
    crossed_episodes: int
    unmatched_trades_pct: float
    duplicate_event_ids: int
    duplicate_created_ids: int
    pre_existing_orders: int
    events_with_sequence: int = 0
    sequence_gaps: int = 0
    sequence_out_of_order: int = 0
    sequence_restarts: int = 0
    sequence_kind: SequenceKind = SequenceKind.CONTIGUOUS
    orphan_orders: int = 0
    orphan_events: int = 0
    nonpositive_price_rows: int = 0
    negative_volume_rows: int = 0
    negative_level_rows: int = 0
    exchange_time_after_receive: int = 0
    exchange_time_reordered: int = 0
    clocks: Clocks = Clocks.BOTH
    # A frame does not compare or hash, so the dataclass leaves it out of both.
    stale_orders: pd.DataFrame = field(
        default_factory=_empty_stale_orders, compare=False
    )
    trade_attribution: TradeAttribution = TradeAttribution.BOTH
    trades_matched_by_order: int = 0
    per_order_crossed_pct: float = 0.0
    per_order_crossed_episodes: int = 0
    venue_book_price_levels: int = 0
    venue_book_rows: int = 0
    venue_book_differing_rows: int = 0
    venue_book_first_difference: BookDifference | None = None
    maybe_bad_book_records: int | None = None
    set_aside_orders: int | None = None
    tick_size_stated: bool | None = None
    sequence_breaks: pd.DataFrame = field(
        default_factory=lambda: detect_sequence_gaps(pd.DataFrame()), compare=False
    )
    crossed_intervals: pd.DataFrame = field(
        default_factory=_empty_crossed_intervals, compare=False
    )

    def to_dict(self) -> dict[str, Any]:
        """Return the summary as a plain, JSON-serialisable dict."""
        return {
            "feed_type": str(self.feed_type.value),
            "n_events": self.n_events,
            "n_orders": self.n_orders,
            "n_trades": self.n_trades,
            "crossed_pct": self.crossed_pct,
            "crossed_episodes": self.crossed_episodes,
            "per_order_crossed_pct": self.per_order_crossed_pct,
            "per_order_crossed_episodes": self.per_order_crossed_episodes,
            "venue_book_price_levels": self.venue_book_price_levels,
            "venue_book_rows": self.venue_book_rows,
            "venue_book_differing_rows": self.venue_book_differing_rows,
            "venue_book_differing_pct": self.venue_book_differing_pct,
            "venue_book_first_difference": (
                self.venue_book_first_difference.to_dict()
                if self.venue_book_first_difference is not None
                else None
            ),
            "unmatched_trades_pct": self.unmatched_trades_pct,
            "duplicate_event_ids": self.duplicate_event_ids,
            "duplicate_created_ids": self.duplicate_created_ids,
            "pre_existing_orders": self.pre_existing_orders,
            "events_with_sequence": self.events_with_sequence,
            "sequence_gaps": self.sequence_gaps,
            "sequence_out_of_order": self.sequence_out_of_order,
            "sequence_restarts": self.sequence_restarts,
            "sequence_kind": str(self.sequence_kind.value),
            "orphan_orders": self.orphan_orders,
            "orphan_events": self.orphan_events,
            "nonpositive_price_rows": self.nonpositive_price_rows,
            "negative_volume_rows": self.negative_volume_rows,
            "negative_level_rows": self.negative_level_rows,
            "exchange_time_after_receive": self.exchange_time_after_receive,
            "exchange_time_reordered": self.exchange_time_reordered,
            "clocks": str(self.clocks.value),
            "stale_orders": _stale_records(self.stale_orders),
            "stale_orders_clock": self._stale_clock(),
            "trade_attribution": str(self.trade_attribution.value),
            "trades_matched_by_order": self.trades_matched_by_order,
            "maybe_bad_book_records": self.maybe_bad_book_records,
            "set_aside_orders": self.set_aside_orders,
            "tick_size_stated": self.tick_size_stated,
            "ok": self.ok,
            "checks": [c.to_dict() for c in self.checks],
        }

    def _crossed_note(self) -> str:
        """One-line reading of ``crossed_pct`` given the feed type."""
        if self.feed_type in _MUST_NOT_CROSS:
            name, cause = _MUST_NOT_CROSS[self.feed_type]
            if self.crossed_pct <= CROSSED_TOLERANCE_PCT:
                return f"as expected for {name}"
            return f"UNEXPECTED for {name} — {cause}"
        if self.feed_type == FeedType.DIFF_FEED:
            if not self.stale_orders.empty:
                return (
                    f"diff feed, but {len(self.stale_orders)} stale resting "
                    "order(s) stay in the book — see stale resting orders"
                )
            return "expected for a diff feed — faithful replay, not a bug"
        return "feed type undeclared"

    def _per_order_crosses_more(self) -> bool:
        """Whether the per-order book is crossed for longer than the depth table."""
        extra = self.per_order_crossed_pct - self.crossed_pct
        return extra > CROSSED_TOLERANCE_PCT

    def _per_order_crossed_note(self) -> str:
        """One-line reading of ``per_order_crossed_pct``."""
        if self.n_events == 0:
            return "no per-order events"
        if self.per_order_crossed_pct <= CROSSED_TOLERANCE_PCT:
            return "not crossed"
        if not self._per_order_crosses_more():
            return "no more than the depth table — see the crossed resting book"
        return (
            "orders the events never close stay in it, so the per-order views "
            "are wrong; for LOBSTER, the message file has too few price "
            "levels: request more levels"
        )

    @property
    def venue_book_differing_pct(self) -> float:
        """Percentage of the compared book states that differ from the venue's."""
        if not self.venue_book_rows:
            return 0.0
        return 100.0 * self.venue_book_differing_rows / self.venue_book_rows

    def _venue_book(self) -> str:
        """The ``venue_book`` comparison in words, or why it did not run."""
        if not self.venue_book_price_levels and not self.n_events:
            return "not checked: no per-order events to rebuild a book from"
        if not self.venue_book_price_levels:
            return (
                "not checked: no venue book to compare with; only a LOBSTER "
                "run from its files has one"
            )
        levels = f"[best {self.venue_book_price_levels} price level(s) per side]"
        first = self.venue_book_first_difference
        if first is None:
            return (
                "rebuilt book matches the venue's book in all "
                f"{self.venue_book_rows:,} row(s) {levels}"
            )
        return (
            "rebuilt book differs from the venue's book in "
            f"{self.venue_book_differing_rows:,} of {self.venue_book_rows:,} "
            f"row(s) ({self.venue_book_differing_pct:.2f}%) {levels}; first "
            f"{first.describe()}"
        )

    def _venue_book_check(self) -> QualityCheck:
        """The ``venue_book`` check, or a skipped one when there is no venue book."""
        if not self.venue_book_price_levels:
            return QualityCheck.skip("venue_book", self._venue_book())
        detail = self._venue_book()
        if self.venue_book_first_difference is not None:
            detail += (
                ". The per-order views read the rebuilt book. For LOBSTER, the "
                "usual cause is orders the message file does not cover: those "
                "resting before it starts, and those outside its price levels"
            )
        return QualityCheck(
            "venue_book",
            self.venue_book_first_difference is None,
            Severity.WARNING,
            detail,
        )

    def _unmatched_sides(self) -> str:
        """The order(s) a trade must resolve, in words, for the check's text."""
        if self.trade_attribution == TradeAttribution.BOTH:
            return "maker or taker"
        return "maker"

    def _unmatched_note(self) -> str:
        """Which orders of a trade ``unmatched_trades_pct`` looked for."""
        if self.trade_attribution == TradeAttribution.MAKER_ONLY:
            return "maker only: this feed does not show takers"
        if self.trade_attribution == TradeAttribution.NONE:
            return "not checked: this feed names no orders"
        return "maker and taker"

    def _matched_by_order(self) -> str:
        """The ``trades_matched_by_order`` count in words, or why it is not."""
        if self.trade_attribution == TradeAttribution.MAKER_ONLY:
            return "not checked: this feed does not show takers"
        if self.trade_attribution == TradeAttribution.NONE:
            return "not checked: this feed names no orders"
        return f"{self.trades_matched_by_order} trade(s) [taker created with size 0]"

    def _matched_by_order_detail(self) -> str:
        """The ``trades_matched_by_order`` check's text."""
        if not self.trades_matched_by_order:
            return self._matched_by_order()
        return (
            f"{self._matched_by_order()}: these orders do not report what "
            "they executed, so a trade with no row of its size is matched to "
            "the order by its id"
        )

    def _maybe_bad_book(self) -> str:
        """The ``maybe_bad_book_records`` count in words, or why it is not."""
        if self.maybe_bad_book_records is None:
            return (
                "not checked: the events carry no count of records flagged "
                "after a gap (only Databento flags them)"
            )
        return f"{self.maybe_bad_book_records} record(s) flagged after a gap"

    def _maybe_bad_book_check(self) -> QualityCheck:
        """The flagged-records check, or a skipped one when nothing was counted."""
        if self.maybe_bad_book_records is None:
            return QualityCheck.skip("maybe_bad_book", self._maybe_bad_book())
        return QualityCheck(
            "maybe_bad_book",
            self.maybe_bad_book_records == 0,
            Severity.WARNING,
            f"{self.maybe_bad_book_records} record(s) carry the venue's flag "
            "for a gap in its feed that it could not repair, so the book may "
            "be wrong from the first of them on",
        )

    def _set_aside(self) -> str:
        """The ``set_aside_orders`` count in words, or why it is not."""
        if self.set_aside_orders is None:
            return (
                "not checked: the events carry no count of orders set aside "
                "(only Databento sets them aside; a run saved by an older "
                "version has no count)"
            )
        return f"{self.set_aside_orders} order(s) off the tick grid"

    def _tick_size(self) -> str:
        """Where the recorded tick size came from, in words."""
        if self.tick_size_stated is None:
            return (
                "not checked: no capture record was given (ob-analytics audit "
                "reads it from a live capture's meta.json)"
            )
        if self.tick_size_stated:
            return "stated by the venue"
        return (
            "fitted to the prices the capture saw, not stated by the venue; "
            "it can be finer than the venue's tick, and then counts in ticks "
            "are too large"
        )

    def _tick_size_check(self) -> QualityCheck:
        """The tick-size note, or a skipped one when no tick size is recorded."""
        if self.tick_size_stated is None:
            return QualityCheck.skip("tick_size_stated", self._tick_size())
        return QualityCheck(
            "tick_size_stated", True, Severity.INFO, f"tick size {self._tick_size()}"
        )

    def _set_aside_check(self) -> QualityCheck:
        """The set-aside-orders check, or a skipped one when nothing was counted."""
        if self.set_aside_orders is None:
            return QualityCheck.skip("set_aside_orders", self._set_aside())
        return QualityCheck(
            "set_aside_orders",
            self.set_aside_orders == 0,
            Severity.WARNING,
            f"{self.set_aside_orders} order(s) are not in the book: they "
            "entered it under $1.00 at a price off the tick grid; "
            f"{SUB_DOLLAR_SETTING} keeps them",
        )

    def _clocks_note(self) -> str:
        """Why the clock checks did not run, or ``""`` when they did."""
        if self.clocks is Clocks.RECEIVE_ONLY:
            return (
                "not checked: the data has no venue time, so exchange_timestamp "
                "copies the receive time"
            )
        if self.clocks is Clocks.VENUE_ONLY:
            return (
                "not checked: the data has no receive time, so timestamp copies "
                "the venue time"
            )
        return ""

    def _stale_clock(self) -> str:
        """The column that put trades in order with the order events."""
        return str(self.stale_orders.attrs.get("clock", "timestamp"))

    def _stale_clock_note(self) -> str:
        """Says when the stale check ordered trades by the venue's time."""
        if self._stale_clock() == "exchange_timestamp":
            return " (trades ordered by the venue's time)"
        return ""

    def _worst_stale(self) -> str:
        """The worst stale order: its id, side, price and time at the touch."""
        worst = self.stale_orders.iloc[0]
        return (
            f"{worst.direction} {worst.id} at {_format_price(worst.price)} held "
            f"the {worst.direction} touch for "
            f"{_format_duration(worst.touch_seconds)} after a trade printed "
            "through it"
        )

    @property
    def checks(self) -> tuple[QualityCheck, ...]:
        """Every check this run was scored against, errors first.

        The crossing check reads its severity off :attr:`feed_type`: a crossed
        resting book is a defect in a matched book or a price-level book and a
        faithful property of a diff feed, so the same number means opposite
        things and only the declared feed type can tell them apart.
        """
        crossed = self.crossed_pct > CROSSED_TOLERANCE_PCT
        crossed_severity = _CROSSED_SEVERITY.get(self.feed_type, Severity.WARNING)

        checks = [
            QualityCheck(
                "duplicate_event_ids",
                self.duplicate_event_ids == 0,
                Severity.ERROR,
                f"{self.duplicate_event_ids} event_id value(s) occur more than "
                "once; event_id is the unique key of an event",
            ),
            QualityCheck(
                "duplicate_created_ids",
                self.duplicate_created_ids == 0,
                Severity.ERROR,
                f"{self.duplicate_created_ids} order id(s) have more than one "
                "created event; an order is created once",
            ),
            QualityCheck(
                "sequence_gaps",
                self.sequence_gaps == 0,
                Severity.ERROR,
                f"{self.sequence_gaps} venue sequence number(s) missing: "
                "dropped messages, so the book is rebuilt from an incomplete feed",
            ),
            QualityCheck(
                "sequence_out_of_order",
                self.sequence_out_of_order == 0,
                Severity.ERROR,
                f"{self.sequence_out_of_order} venue sequence step(s) did not "
                "advance: repeated or reordered messages",
            ),
            QualityCheck(
                "negative_volume",
                self.negative_volume_rows == 0,
                Severity.ERROR,
                f"{self.negative_volume_rows} row(s) carry a negative volume "
                "or fill: an impossible size",
            ),
            QualityCheck(
                "crossed_book",
                not crossed,
                crossed_severity,
                f"the resting book is crossed for {self.crossed_pct:.2f}% of "
                f"session time ({self.crossed_episodes} episode(s)) "
                f"[{self._crossed_note()}]",
            ),
            QualityCheck(
                "per_order_book_crossed",
                not self._per_order_crosses_more(),
                Severity.WARNING,
                f"the book rebuilt from the per-order events is crossed for "
                f"{self.per_order_crossed_pct:.2f}% of session time "
                f"({self.per_order_crossed_episodes} episode(s)) "
                f"[{self._per_order_crossed_note()}]",
            ),
            self._venue_book_check(),
            QualityCheck(
                "unmatched_trades",
                self.unmatched_trades_pct <= UNMATCHED_TRADES_WARN_PCT,
                Severity.WARNING,
                f"{self.unmatched_trades_pct:.2f}% of trades have no resolvable "
                f"{self._unmatched_sides()} order "
                f"[{self._unmatched_note()}]; above "
                f"{UNMATCHED_TRADES_WARN_PCT:.0f}% the trades and events may not "
                "describe the same session",
            ),
            QualityCheck(
                "orphan_orders",
                self.orphan_orders == 0,
                Severity.WARNING,
                f"{self.orphan_orders} order(s) are changed or deleted with no "
                f"created event ({self.orphan_events} row(s)); expected for the "
                "book already resting when the capture began, but a rise "
                "mid-session means the stream lost messages",
            ),
            QualityCheck(
                "stale_orders",
                self.stale_orders.empty,
                Severity.WARNING,
                f"{len(self.stale_orders)} resting order(s) a trade printed "
                "through and the venue did not report again within "
                f"{STALE_GRACE.total_seconds():g} s; each stays in the rebuilt "
                "book after it has gone"
                + self._stale_clock_note()
                + (
                    f". Worst: {self._worst_stale()}"
                    if not self.stale_orders.empty
                    else ""
                ),
            ),
            QualityCheck(
                "negative_level",
                self.negative_level_rows == 0,
                Severity.WARNING,
                f"{self.negative_level_rows} depth row(s) would take a price "
                "level below zero: the events take more size off the level than "
                "they put on it, so the level, held at zero, reads short",
            ),
            QualityCheck(
                "nonpositive_price",
                self.nonpositive_price_rows == 0,
                Severity.WARNING,
                f"{self.nonpositive_price_rows} row(s) are priced at or below "
                "zero: not a tradeable level",
            ),
            QualityCheck(
                "pre_existing_orders",
                True,
                Severity.INFO,
                f"{self.pre_existing_orders} order(s) were resting before the "
                "capture window: structurally unclassifiable, not failures",
            ),
            QualityCheck(
                "trades_matched_by_order",
                True,
                Severity.INFO,
                self._matched_by_order_detail(),
            ),
            QualityCheck(
                "venue_sequence",
                True,
                Severity.INFO,
                f"{self.events_with_sequence} row(s) carry a venue sequence"
                if self.events_with_sequence
                else "no venue sequence in this feed, so gaps cannot be detected",
            ),
            *self._clock_checks(),
            self._maybe_bad_book_check(),
            self._set_aside_check(),
            self._tick_size_check(),
        ]
        order = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}
        return tuple(sorted(checks, key=lambda c: order[c.severity]))

    def _clock_checks(self) -> list[QualityCheck]:
        """The two clock checks, or one note saying why they did not run."""
        skipped = self._clocks_note()
        if skipped:
            return [QualityCheck.skip("clocks", skipped)]
        return [
            QualityCheck(
                "exchange_time_after_receive",
                self.exchange_time_after_receive == 0,
                Severity.ERROR,
                f"{self.exchange_time_after_receive} row(s) have a venue "
                "timestamp later than the receive timestamp: an event received "
                "before it happened (clock skew, or the two clocks swapped)",
            ),
            QualityCheck(
                "exchange_time_reordered",
                self.exchange_time_reordered == 0,
                Severity.WARNING,
                f"{self.exchange_time_reordered} message(s) arrived out of venue "
                "order (the venue clock goes back while the receive clock moves "
                "forward)",
            ),
        ]

    @property
    def errors(self) -> tuple[QualityCheck, ...]:
        """Failed checks whose severity is :attr:`Severity.ERROR`."""
        return tuple(
            c for c in self.checks if not c.passed and c.severity == Severity.ERROR
        )

    @property
    def warnings(self) -> tuple[QualityCheck, ...]:
        """Failed checks whose severity is :attr:`Severity.WARNING`."""
        return tuple(
            c for c in self.checks if not c.passed and c.severity == Severity.WARNING
        )

    @property
    def ok(self) -> bool:
        """True when no error-severity check failed (warnings may still stand)."""
        return not self.errors

    def render(self) -> str:
        """Return a fixed-width, human-readable report block."""
        missing = (
            f"{self.sequence_gaps} missing"
            if self.sequence_kind is SequenceKind.CONTIGUOUS
            else "gaps not checked (sequence only rises)"
        )
        clock_order = self._clocks_note() or (
            f"{self.exchange_time_after_receive} venue-after-receive / "
            f"{self.exchange_time_reordered} reordered"
        )
        lines = [
            "Data quality summary",
            f"  feed type             : {self.feed_type.value}",
            f"  events / orders       : {self.n_events:,} / {self.n_orders:,}",
            f"  trades                : {self.n_trades:,}",
            (
                f"  crossed resting book  : {self.crossed_pct:.2f}% of session "
                f"({self.crossed_episodes} episode(s)) [{self._crossed_note()}]"
            ),
            (
                f"  per-order book crossed: {self.per_order_crossed_pct:.2f}% of "
                f"session ({self.per_order_crossed_episodes} episode(s)) "
                f"[{self._per_order_crossed_note()}]"
            ),
            f"  venue book            : {self._venue_book()}",
            (
                f"  stale resting orders  : {len(self.stale_orders)}"
                + (
                    f" (worst: {self._worst_stale()})"
                    if not self.stale_orders.empty
                    else ""
                )
            ),
            (
                f"  unmatched trades      : {self.unmatched_trades_pct:.2f}% "
                f"[{self._unmatched_note()}]"
            ),
            f"  matched by order      : {self._matched_by_order()}",
            f"  duplicate event ids   : {self.duplicate_event_ids}",
            f"  duplicate created ids : {self.duplicate_created_ids}",
            f"  pre-existing orders   : {self.pre_existing_orders}",
            (
                f"  orphan orders         : {self.orphan_orders} "
                f"({self.orphan_events} event(s), no created row)"
            ),
            (
                f"  impossible values     : {self.nonpositive_price_rows} "
                f"non-positive price(s) / {self.negative_volume_rows} "
                f"negative volume(s) / {self.negative_level_rows} level row(s) "
                "below zero"
            ),
            f"  clock order           : {clock_order}",
            f"  records after a gap   : {self._maybe_bad_book()}",
            f"  orders set aside      : {self._set_aside()}",
            f"  tick size             : {self._tick_size()}",
            (
                f"  venue sequence        : {missing} / "
                f"{self.sequence_out_of_order} out-of-order "
                + (
                    f"/ {self.sequence_restarts} restart(s) at a resync "
                    if self.sequence_restarts
                    else ""
                )
                + f"({self.events_with_sequence} row(s) numbered)"
            ),
        ]

        # INFO checks never fail a run and their numbers are already in the
        # block above, so the verdict lists only what a reader must act on.
        failed = self.errors + self.warnings
        if failed:
            lines.append(
                f"Checks: {len(self.errors)} error(s), {len(self.warnings)} warning(s)"
            )
            lines += [
                f"  {c.severity.value.upper():<7} {c.name}: {c.detail}" for c in failed
            ]
        else:
            lines.append("Checks: all passed")
        return "\n".join(lines)


def _format_price(price: float) -> str:
    """A price with thousands separators and only the decimals it needs."""
    decimals = next((d for d in range(9) if round(price, d) == price), 8)
    return f"{price:,.{decimals}f}"


def _format_duration(seconds: float) -> str:
    """A duration in the largest unit that keeps it readable."""
    if seconds >= 60:
        return f"{seconds / 60:.1f} min"
    return f"{seconds:.1f} s"


def _clock_order_counts(frame: pd.DataFrame) -> tuple[int, int]:
    """Count the two clock-order defects in *frame*: ``(after_receive, reordered)``.

    The schema carries two clocks: ``exchange_timestamp``, stamped by the
    venue, and ``timestamp``, stamped on receipt.  Two things follow from that,
    and neither depends on how the frame happens to be sorted:

    * an event cannot be received before the venue stamped it, so
      ``exchange_timestamp > timestamp`` is impossible;
    * read in canonical time order (:func:`~ob_analytics.schemas.time_order_keys`),
      the venue clock should not go backwards while the receive clock moves
      forward — where it does, those messages reached the capture out of order.

    Rows from a capture's opening book (``origin`` ``snapshot``) are left
    out of both counts: the capture may not have measured their clocks (an
    opening book sent without a venue time copies the receive time).  Rows
    sharing a receive instant are skipped for the second count: their relative
    order is set by the tie-break key, not by arrival, so a venue-clock step
    across them says nothing.  A frame without both columns scores zero on
    both counts.
    """
    if "exchange_timestamp" not in frame.columns or "timestamp" not in frame.columns:
        return 0, 0
    if frame.empty:
        return 0, 0

    both = frame[["timestamp", "exchange_timestamp"]].notna().all(axis=1)
    if ORIGIN_COLUMN in frame.columns:
        # Only rows marked as the opening book; a blank origin is checked.
        opening = frame[ORIGIN_COLUMN].eq(SNAPSHOT_ORIGIN).fillna(False)
        both &= ~opening.astype(bool)
    after_receive = int(
        (frame.loc[both, "exchange_timestamp"] > frame.loc[both, "timestamp"]).sum()
    )

    ordered = frame.loc[both].sort_values(time_order_keys(frame), kind="stable")
    if len(ordered) < 2:
        return after_receive, 0
    receive = np.diff(epoch_ns(ordered["timestamp"]))
    venue = np.diff(epoch_ns(ordered["exchange_timestamp"]))
    reordered = int(np.count_nonzero((venue < 0) & (receive > 0)))
    return after_receive, reordered


def _trades_matched_by_order(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    trade_attribution: TradeAttribution,
) -> int:
    """Count the trades whose taker is an order created with size 0.

    Such an order (Bitstamp's instant order bought by quote amount) never
    reports what it executed, so its trades are matched by its order id.
    Only a feed that names takers is read: a maker always reports its fills.
    """
    if trade_attribution != TradeAttribution.BOTH:
        return 0
    instant = unsized_order_ids(events)
    if instant.empty:
        return 0
    rows = events.loc[events["id"].isin(instant), "event_id"]
    taker = pd.to_numeric(trades["taker_event_id"], errors="coerce")
    return int(taker.isin(rows).sum())


def _compare_venue_book(
    events: pd.DataFrame,
    rebuilt: pd.DataFrame,
    venue_book: BookLevels,
    tick_size: float,
) -> tuple[int, BookDifference | None]:
    """Compare the book rebuilt from *events* with the venue's, row by row.

    *rebuilt* is the depth table of the per-order events.  Each event is
    matched with the venue's row of its own message, named by
    ``original_number``, not with the row at its position: a venue file can
    state the book after messages the events leave out.  Both books are
    compared on every price and size of the best price levels the venue
    states; the rebuilt book keeps every price level its orders rest at,
    crossed or not.

    Returns the number of events after which the books differ, and the
    first difference.
    """
    validate_columns(
        events, {"original_number"}, "data_quality_summary(venue_book=...)"
    )
    if not pd.api.types.is_integer_dtype(rebuilt["price"]):
        raise ConfigError(
            "data_quality_summary: a venue book is compared in integer ticks; "
            "pass the pipeline's own tables, not the ones display_result "
            "converts."
        )
    ordered = events.sort_values("original_number", kind="stable")
    rows = ordered["original_number"].to_numpy(dtype=np.int64) - 1
    n_venue, num_levels = venue_book.ask_prices.shape
    outside = (rows < 0) | (rows >= n_venue)
    if outside.any():
        raise ConfigError(
            f"data_quality_summary: the venue book has {n_venue} rows, but an "
            f"event names message row {int(rows[outside][0]) + 1}.  Pass the "
            "venue book of the same message file."
        )
    mine = book_levels(ordered, rebuilt, num_levels=num_levels, quoted=False)
    venue = BookLevels(*(side[rows] for side in venue_book))

    sides = {
        "ask": (mine.ask_prices != venue.ask_prices)
        | (mine.ask_volumes != venue.ask_volumes),
        "bid": (mine.bid_prices != venue.bid_prices)
        | (mine.bid_volumes != venue.bid_volumes),
    }
    differs = sides["ask"].any(axis=1) | sides["bid"].any(axis=1)
    n_differing = int(differs.sum())
    if not n_differing:
        return 0, None

    # The first differing row, at its level nearest the touch (asks first
    # on a tie).
    r = int(np.argmax(differs))
    level, direction = min(
        (int(np.argmax(diff[r])), name) for name, diff in sides.items() if diff[r].any()
    )

    def side_level(book: BookLevels) -> tuple[float | None, int]:
        price = getattr(book, f"{direction}_prices")[r, level]
        volume = int(getattr(book, f"{direction}_volumes")[r, level])
        if not volume:
            return None, 0
        return float(ticks_to_price(price, tick_size)), volume

    price, volume = side_level(mine)
    venue_price, venue_volume = side_level(venue)
    first = BookDifference(
        message_row=int(rows[r]) + 1,
        direction=direction,
        price_level=level + 1,
        price=price,
        volume=volume,
        venue_price=venue_price,
        venue_volume=venue_volume,
    )
    return n_differing, first


def data_quality_summary(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    feed_type: FeedType = FeedType.UNKNOWN,
    depth: pd.DataFrame | None = None,
    tick_size: float | None = None,
    sequence_kind: SequenceKind = SequenceKind.CONTIGUOUS,
    sequence_restarts: int = 0,
    trade_attribution: TradeAttribution = TradeAttribution.BOTH,
    clocks: Clocks = Clocks.BOTH,
    trade_order: TradeOrder = TradeOrder.RECEIVE,
    venue_book: BookLevels | None = None,
    tick_size_stated: bool | None = None,
) -> DataQualitySummary:
    """Summarise the data quality of one reconstructed session.

    Surfaces the health signals that matter before trusting a feed — most
    importantly how crossed the resting book is, which distinguishes a matched
    book from a diff feed (see :class:`~ob_analytics.protocols.FeedType`).

    A source whose feed flags records that come after a gap it could not
    repair (Databento) puts their count on ``events.attrs`` under
    :data:`~ob_analytics.schemas.MAYBE_BAD_BOOK_ATTR`; the summary reports
    it as ``maybe_bad_book_records``.  A source that sets aside orders off
    the tick grid (Databento, under $1.00) puts their count under
    :data:`~ob_analytics.schemas.SET_ASIDE_ORDERS_ATTR`; the summary reports
    it as ``set_aside_orders``.

    For a pipeline run, call
    :meth:`~ob_analytics.pipeline.PipelineResult.audit` instead: it passes
    the run's tables, tick size and declarations
    (:class:`~ob_analytics.protocols.FeedDeclarations`) for you.  Pass the
    declarations here yourself only for tables that are not a run's.

    Like :func:`detect_stale_orders`, this takes either the pipeline's own
    tables or the tables :func:`~ob_analytics.display.display_result`
    converts for display, and measures the same crossing and the same stale
    orders on both.

    Parameters
    ----------
    events : pandas.DataFrame
        Classified events (must carry the canonical columns **and** the
        ``type`` column from :func:`~ob_analytics.analytics.set_order_types`).
        For a price-level (L2) run this is the empty, schema-valid frame from
        :func:`~ob_analytics._utils.empty_events`: the per-order metrics then
        report zero and crossing is read from *depth* (pass
        ``PipelineResult.depth``).
    trades : pandas.DataFrame
        The trades frame, with ``maker_event_id`` / ``taker_event_id``.
    feed_type : FeedType, optional
        The source's declared feed type, recorded on the summary and used to
        interpret ``crossed_pct``.
    depth : pandas.DataFrame, optional
        A faithful price-level-volume frame (e.g. ``PipelineResult.depth``).
        When ``None`` it is computed from *events* via
        :func:`~ob_analytics.depth.price_level_volume`.  **Do not** pass
        ``depth_summary`` — that is already uncrossed and would report ~0%.
    tick_size : float, optional
        Quote-currency size of one price tick (``PipelineResult.config.tick_size``),
        so the prices in ``stale_orders`` read in the quote currency.  When
        ``None``, it is read as :func:`detect_stale_orders` reads it: from
        ``events.attrs["tick_size"]`` for integer prices.
    sequence_kind : SequenceKind, optional
        What the venue ``sequence`` promises, passed to
        :func:`detect_sequence_gaps`.  A capture records it in ``meta.json``
        (read it with :func:`~ob_analytics.capture_record.read_record`).
    sequence_restarts : int, optional
        How many of the sequence's steps back the source counted as the count
        starting again at a new opening book.  That many are left out of
        ``sequence_out_of_order``.  A capture records it in ``meta.json``
        (read it with :func:`~ob_analytics.capture_record.read_record`).
    trade_attribution : TradeAttribution, optional
        Which orders of a trade the feed can name, so the unmatched-trades
        check looks only for those.  Read it off the source with
        :func:`~ob_analytics.protocols.trade_attribution_of`; a capture records
        it in ``meta.json``.
    clocks : Clocks, optional
        Which clocks the data carries, so the clock checks run only when there
        are two to compare.  With two, the checks still leave out rows from a
        capture's opening book (``origin`` ``snapshot``).  Read it off the source with
        :func:`~ob_analytics.protocols.clocks_of`; a live capture records it in
        ``meta.json`` (read it with
        :func:`~ob_analytics.capture_record.read_record`).  Data with no venue
        time at all (a price-level file without ``exchange_timestamp``) is
        read as :attr:`~ob_analytics.protocols.Clocks.RECEIVE_ONLY` whatever
        is declared; an empty frame keeps the declaration.
    trade_order : TradeOrder, optional
        Which clock puts trades in order with the order events for the
        stale-order check (see :func:`detect_stale_orders`).  Read it off the
        source with :func:`~ob_analytics.protocols.trade_order_of`; a live
        capture records it in ``meta.json``.  The venue clock is used only
        when *clocks* is :attr:`~ob_analytics.protocols.Clocks.BOTH` and both
        frames carry ``exchange_timestamp``; otherwise the check uses
        ``timestamp``.
    venue_book : BookLevels, optional
        The venue's own book after every message, when the source supplies
        one: for LOBSTER, the orderbook file read by
        :func:`~ob_analytics.lobster.lobster_venue_book`.  Row ``i`` is the
        book after the message whose ``original_number`` is ``i + 1``, so
        *events* must carry ``original_number`` and be the pipeline's own
        tables (integer ticks and lots).  The book rebuilt from *events* is
        then compared with it on every price and size of the levels it
        states.  Without it, the ``venue_book`` check is skipped.
    tick_size_stated : bool or None, optional
        Whether the venue stated the tick size, as a live capture records it
        (read it with :func:`~ob_analytics.capture_record.read_record`).
        ``None``, the default, when the data records no tick size; the
        ``tick_size_stated`` check is then skipped.

    Returns
    -------
    DataQualitySummary

    Raises
    ------
    ConfigError
        If a *venue_book* is passed with events that lack
        ``original_number``, are display tables, or name a message row the
        venue book does not have.
    """
    validate_columns(
        events,
        {"event_id", "id", "action", "direction", "price", "type"},
        "data_quality_summary(events)",
    )
    validate_columns(
        trades,
        {"maker_event_id", "taker_event_id"},
        "data_quality_summary(trades)",
    )
    tick_size = _tick_size_of(events, tick_size)

    # A price-level (L2) run has no per-order events: ``events`` is empty (but
    # schema-valid, see :func:`~ob_analytics._utils.empty_events`).  The
    # per-order metrics then report zero and the crossed book is read from the
    # supplied depth frame (the price-level book) rather than reconstructed
    # from events.
    l2 = events.empty
    # The depth rows where the events overdraw a price level.  The depth table
    # holds such a level at zero, so they are counted from the events.  An L2
    # run's depth rows are counted by ``negative_volume_rows`` below.
    negative_level_rows = 0
    # The book rebuilt from the per-order events, when the depth table is not
    # that book: a LOBSTER run reads its depth from the orderbook file.
    # ``rebuilt_depth`` is the per-order book whichever table holds it.
    per_order_depth = None
    rebuilt_depth = None
    if depth is None and l2:
        depth = events
    elif depth is None:
        depth, overdrawn = _price_level_volume(events)
        negative_level_rows = len(overdrawn)
        rebuilt_depth = depth
    elif not l2 and _LEVEL_COLUMNS <= set(events.columns):
        per_order_depth, overdrawn = _price_level_volume(events)
        negative_level_rows = len(overdrawn)
        rebuilt_depth = per_order_depth

    # The venue's own book against the book rebuilt from the per-order
    # events.  An L2 run has no such book to compare.
    venue_book_price_levels = venue_book_rows = venue_book_differing_rows = 0
    venue_book_first_difference = None
    if venue_book is not None and not l2:
        if rebuilt_depth is None:
            missing = sorted(_LEVEL_COLUMNS - set(events.columns))
            raise ConfigError(
                "data_quality_summary: a venue book is compared with the book "
                f"rebuilt from the events, which needs their columns {missing}."
            )
        venue_book_differing_rows, venue_book_first_difference = _compare_venue_book(
            events, rebuilt_depth, venue_book, tick_size
        )
        venue_book_price_levels = int(venue_book.ask_prices.shape[1])
        venue_book_rows = len(events)

    best, crossed_pct, crossed_episodes = book_crossing(depth)
    if l2:
        per_order_crossed_pct, per_order_crossed_episodes = 0.0, 0
    elif per_order_depth is None or _same_levels(per_order_depth, depth):
        per_order_crossed_pct, per_order_crossed_episodes = (
            crossed_pct,
            crossed_episodes,
        )
    else:
        _, per_order_crossed_pct, per_order_crossed_episodes = book_crossing(
            per_order_depth
        )

    # Stale resting orders need per-order events and priced, timed trades.  An
    # L2 run has neither, and a trades frame without prices has nothing to
    # print through a resting order.
    # A feed whose trades come on another connection is ordered by the venue's
    # time, when the run has two clocks and both frames carry it.
    stale_orders = _empty_stale_orders()
    trade_order = TradeOrder(trade_order)
    if (
        best is not None
        and not l2
        and not trades.empty
        and {"timestamp", "price"} <= set(trades.columns)
    ):
        venue_clock = (
            trade_order is TradeOrder.VENUE
            and Clocks(clocks) is Clocks.BOTH
            and _has_venue_time(events)
            and _has_venue_time(trades)
        )
        stale_orders = _find_stale_orders(
            events,
            trades,
            grace=STALE_GRACE,
            tick_size=tick_size,
            depth=depth,
            best=best,
            venue_clock=venue_clock,
        )

    # Look only for the orders the feed can name: a feed that shows resting
    # orders only never shows a taker, so a missing taker there is the feed,
    # not a match failure.  L2 trades carry no attribution at all.
    n_trades = len(trades)
    if n_trades and not l2 and trade_attribution != TradeAttribution.NONE:
        unmatched = trades["maker_event_id"].isna()
        if trade_attribution == TradeAttribution.BOTH:
            unmatched = unmatched | trades["taker_event_id"].isna()
        unmatched_pct = 100.0 * float(unmatched.sum()) / n_trades
        matched_by_order = _trades_matched_by_order(events, trades, trade_attribution)
    else:
        unmatched_pct = 0.0
        matched_by_order = 0

    event_id_counts = events["event_id"].value_counts()
    duplicate_event_ids = int((event_id_counts > 1).sum())

    created_ids = events.loc[events["action"] == "created", "id"]
    created_counts = created_ids.value_counts()
    duplicate_created_ids = int((created_counts > 1).sum())

    pre_existing_orders = int(
        events.loc[events["type"] == "pre-existing", "id"].nunique()
    )

    # Venue sequence gaps: read from events on the L3 path, or from the
    # price-level depth on the L2 path (where sequence, when present, rides on
    # depth rather than the empty events frame).  Absent columns score zero.
    gaps = detect_sequence_gaps(depth if l2 else events, sequence_kind=sequence_kind)
    # Steps back the source accounts for: never more than the data shows.
    restarts = min(max(sequence_restarts, 0), gaps.attrs["n_out_of_order"])

    # Orders changed or deleted with no created row.  On the L2 path there are
    # no per-order events, so there is nothing to orphan.
    if l2:
        orphan_orders = orphan_events = 0
    else:
        created_ids = set(events.loc[events["action"] == "created", "id"])
        after = events.loc[events["action"] != "created", "id"]
        orphaned = after[~after.isin(created_ids)]
        orphan_events = int(orphaned.size)
        orphan_orders = int(orphaned.nunique())

    # Impossible values, read from whichever frame carries the price levels.
    levels = depth if l2 else events
    nonpositive_price_rows = int((levels["price"] <= 0).sum())
    negative_volume_rows = int((levels["volume"] < 0).sum())
    if not l2 and "fill" in events.columns:
        negative_volume_rows += int((events["fill"] < 0).sum())
    # Rows with no venue time have one clock, whatever the source declares.
    # An empty frame has no rows to say so, and keeps the declaration.
    clocks = Clocks(clocks)
    no_venue_time = "exchange_timestamp" not in levels.columns or bool(
        levels["exchange_timestamp"].isna().all()
    )
    if clocks is Clocks.BOTH and not levels.empty and no_venue_time:
        clocks = Clocks.RECEIVE_ONLY
    if clocks is Clocks.BOTH:
        after_receive, reordered = _clock_order_counts(levels)
    else:
        after_receive, reordered = 0, 0
    # The source puts the count on the events when its feed can flag records
    # after a gap; without the key, nothing was checked.
    maybe_bad_book = events.attrs.get(MAYBE_BAD_BOOK_ATTR)
    set_aside = events.attrs.get(SET_ASIDE_ORDERS_ATTR)

    return DataQualitySummary(
        feed_type=feed_type,
        n_events=len(events),
        n_orders=int(events["id"].nunique()),
        n_trades=n_trades,
        crossed_pct=crossed_pct,
        crossed_episodes=crossed_episodes,
        per_order_crossed_pct=per_order_crossed_pct,
        per_order_crossed_episodes=per_order_crossed_episodes,
        unmatched_trades_pct=unmatched_pct,
        duplicate_event_ids=duplicate_event_ids,
        duplicate_created_ids=duplicate_created_ids,
        pre_existing_orders=pre_existing_orders,
        events_with_sequence=gaps.attrs["n_sequenced"],
        sequence_gaps=gaps.attrs["n_missing"],
        sequence_out_of_order=gaps.attrs["n_out_of_order"] - restarts,
        sequence_restarts=restarts,
        sequence_kind=sequence_kind,
        orphan_orders=orphan_orders,
        orphan_events=orphan_events,
        nonpositive_price_rows=nonpositive_price_rows,
        negative_volume_rows=negative_volume_rows,
        negative_level_rows=negative_level_rows,
        exchange_time_after_receive=after_receive,
        exchange_time_reordered=reordered,
        clocks=clocks,
        stale_orders=stale_orders,
        trade_attribution=trade_attribution,
        trades_matched_by_order=matched_by_order,
        venue_book_price_levels=venue_book_price_levels,
        venue_book_rows=venue_book_rows,
        venue_book_differing_rows=venue_book_differing_rows,
        venue_book_first_difference=venue_book_first_difference,
        maybe_bad_book_records=(
            None if maybe_bad_book is None else int(maybe_bad_book)
        ),
        set_aside_orders=None if set_aside is None else int(set_aside),
        tick_size_stated=tick_size_stated,
        sequence_breaks=gaps,
        crossed_intervals=_crossed_intervals(best),
    )
