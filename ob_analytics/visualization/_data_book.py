"""Plot data for the book faces.

The book at one time or averaged over a window: the book snapshot, the depth
chart, the book replay and the book shape.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from ob_analytics._utils import _UNSET
from ob_analytics.book import BookSnapshot
from ob_analytics.depth import (
    _readable_mid,
    _tick_bands,
    price_level_snapshots,
)
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import Level
from ob_analytics.schemas import validate_columns
from ob_analytics.visualization._data_common import (
    _default_start_end,
    _nice_step,
    _plain_number,
    _span_text,
    resolve_level,
)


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


BOOK_BARS_PER_AXIS = 160
"""The most bars of the ladder that fit its price axis one above another: a
bar is never thinner than the price range over this."""


def book_bar_thickness(*sides: pd.DataFrame) -> float:
    """The thickness of the ladder's bars, in price units.

    The ``book_snapshot`` payload's ``bar_thickness``, which every backend
    draws the ladder's bars from.  It is the smallest positive gap between
    distinct prices across *sides*, so the bars of neighbouring ticks touch
    and do not overlap.  Where the prices are far apart next to that gap, a
    bar that thin cannot be seen, so the thickness is no less than the price
    range over :data:`BOOK_BARS_PER_AXIS`.
    """
    arrays = [s["price"].to_numpy() for s in sides if not s.empty]
    if not arrays:
        return 1.0
    uniq = np.unique(np.concatenate(arrays))
    diffs = np.diff(uniq)
    diffs = diffs[diffs > 0]
    if not diffs.size:
        return 1.0
    span = float(uniq[-1] - uniq[0])
    return max(float(np.min(diffs)), span / BOOK_BARS_PER_AXIS)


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

    Parameters
    ----------
    order_book : BookSnapshot
        The book to draw: its ``bids``, ``asks`` and ``timestamp``.
    show_quantiles : bool, optional
        Mark up to three heavy price levels per side.  Off by default.
    top_n : int or None, optional
        The price levels kept on each side, counted from the touch, 40 by
        default.  ``None`` keeps the whole book.
    level : Level or str
        ``"L2"`` or ``"L3"``.  This plot is drawn at both, so the level must be
        given: left out, or ``None``, it raises ``ConfigError``.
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

    Parameters
    ----------
    order_book : BookSnapshot
        The book to draw: its ``bids``, ``asks`` and ``timestamp``.
    level : Level or str
        ``"L2"`` or ``"L3"``.  This plot is drawn at both, so the level must be
        given: left out, or ``None``, it raises ``ConfigError``.
    **options
        ``show_quantiles`` and ``top_n``, as
        :func:`prepare_book_snapshot_data` takes them.
    """
    resolve_level("depth_chart", level)
    return prepare_book_snapshot_data(order_book, level=level, **options)


REPLAY_SIZE_TIMES_USUAL = 3.0
"""The size axis of a book replay ends at most this many times the longest
bar of its median frame.  One very large order, or the book of a market as
it settles, would make the bars of every other frame too short to see.  A
longer bar runs off the end of the axis."""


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
        the frames' :func:`book_bar_thickness`), ``size_max`` (where the
        size axis every frame shares ends: the longest bar of any frame, or
        three times the longest bar of the median frame when that is less,
        :data:`REPLAY_SIZE_TIMES_USUAL`) and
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
    longest = [
        max(float(side["seg_hi"].max()) for side in sides)
        for s in snapshots
        if (sides := [side for side in (s["bids"], s["asks"]) if not side.empty])
    ]
    size_max = (
        min(max(longest), REPLAY_SIZE_TIMES_USUAL * float(np.median(longest)))
        if longest
        else 1.0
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

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        The depth summary: ``timestamp``, the best prices and the depth-bin
        volume columns.
    start_time, end_time : pandas.Timestamp, optional
        The window to average over.  ``None`` (the default) is the first and
        the last time of *depth_summary*; a time outside the summary is moved
        to its nearest end.
    level : Level or str, optional
        This plot is drawn at L2 only: leave it out, or pass ``"L2"``.  ``None``
        or ``"L3"`` raises ``ConfigError``.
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
        "x_label": "Distance from the touch (bps): bids left, asks right",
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
    window = _held_window(depth_summary, start_time, end_time)
    by_tick = _book_shape_in_ticks(window, end_time - start_time)
    if by_tick is not None:
        payload.update(by_tick)
        return payload
    shape = book_shape(window)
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


def _book_shape_in_ticks(
    window: pd.DataFrame, span: pd.Timedelta
) -> dict[str, Any] | None:
    """The book-shape payload with one bar per tick, or ``None``.

    When the depth bins are narrower than a tick, as on a prediction market
    priced between 0 and 1, most bins are empty and which bin holds a tick
    changes with the best price.  The bins are then read back into
    distances in whole ticks (:func:`~ob_analytics.depth._tick_bands`) and
    each bar is one tick: the best price, one tick away, and so on.  A
    distance the bins did not reach at some time is averaged over the time
    they did.  ``None`` when the bins are a tick wide or more, or the tick
    size is not known.
    """
    bands = _tick_bands(window)
    if bands is None or len(bands) == 0:
        return None
    stamps = pd.DatetimeIndex(bands["timestamp"]).asi8
    held = np.diff(stamps, append=stamps[-1:]).astype(np.float64)
    if not held.sum() > 0:
        held = np.ones(len(bands))
    sides = {}
    for side in ("bid", "ask"):
        columns = [c for c in bands.columns if c.startswith(f"{side}_vol")]
        volume = bands[columns].to_numpy(dtype=np.float64)
        weight = held[:, None] * np.isfinite(volume)
        total = weight.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = (held[:, None] * np.nan_to_num(volume)).sum(axis=0) / total
        sides[side] = np.nan_to_num(mean)
    count = min(len(sides["bid"]), len(sides["ask"]))
    bid_volume, ask_volume = sides["bid"][:count], sides["ask"][:count]
    peak = float(max(bid_volume.max(initial=0.0), ask_volume.max(initial=0.0)))
    if not peak > 0:
        return None
    reach = np.arange(1, count + 1, dtype=np.int64)
    centres = np.r_[-(reach[::-1] - 0.5), reach - 0.5]
    every = max(1, math.ceil(count / 6))
    ticks = [c for c in centres if (abs(c) - 0.5) % every == 0]
    tick = window.attrs.get("tick_size")
    unit = f"ticks; 1 tick = {_plain_number(tick)}" if tick else "ticks"

    def where(index: int) -> str:
        return "at the best price" if index == 0 else f"{_ticks_text(index)} away"

    bid_peak, ask_peak = int(np.argmax(bid_volume)), int(np.argmax(ask_volume))
    if bid_peak == ask_peak:
        most = f"most volume on each side rests {where(bid_peak)}"
    else:
        most = f"most bids rest {where(bid_peak)}, most asks {where(ask_peak)}"
    return {
        "bps": reach,
        "width": np.ones(count),
        "bid_volume": bid_volume,
        "ask_volume": ask_volume,
        "x_range": (-float(count), float(count)),
        "x_ticks": ticks,
        "x_tick_labels": [_plain_number(abs(c) - 0.5) for c in ticks],
        "y_range": (0.0, peak * 1.08),
        "notice": (
            f"Average over {_span_text(span)}, weighted by time; {most}. The "
            "depth bins are narrower than a tick, so each bar is one tick."
        ),
        "x_label": f"Distance from the best price ({unit}): bids left, asks right",
    }


def _ticks_text(count: int) -> str:
    """*count* ticks in words: ``1 tick``, ``3 ticks``."""
    return f"{count} tick" if count == 1 else f"{count} ticks"
