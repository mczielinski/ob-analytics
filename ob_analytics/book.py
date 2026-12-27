"""The frame faces of the order-book engine: the book at an instant and the
per-order lifecycles.

The reconstructions themselves live in :mod:`ob_analytics.engine`, which holds
no pandas.  :func:`order_book` and :func:`order_lifecycles` are its frame
adapters: they validate the column contract, hand the engine arrays, and dress
the result back up as DataFrames.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from ob_analytics import _engine_frames, engine
from ob_analytics._utils import require_per_order_events
from ob_analytics.exceptions import ConfigError
from ob_analytics.schemas import validate_columns

__all__ = [
    "BookSnapshot",
    "fill_rate_by_distance",
    "order_book",
    "order_lifecycles",
    "outcomes_by_lifetime",
]


def order_lifecycles(events: pd.DataFrame) -> pd.DataFrame:
    """Collapse events into one row per order: placement → outcome.

    The canonical lifecycle table (one derivation, shared by the L3 faces
    and the order-book reconstruction).  A thin frame wrapper over
    :func:`ob_analytics.engine.order_lifecycles`, which relies on the
    schemas.py volume contract: ``volume`` is the outstanding size after each
    event and ``fill`` the executed delta, so an order is *terminated* when a
    ``deleted`` row arrives **or its outstanding size reaches zero** — the
    latter is how fully-executed LOBSTER orders end, which never emit a
    ``deleted`` event.

    A capture that stops writes a ``deleted`` row for every order still
    open.  The venue removed none of those orders, so such a row does not end
    an order: the order stays ``resting``, with no ``end_ts``.  These rows
    have the ``origin`` ``shutdown``.  In a table with no ``origin`` column
    they are the rows at the last timestamp, when those rows are two or more
    removals with no fill that leave no placed order open.

    Parameters
    ----------
    events : pandas.DataFrame
        Events satisfying the schemas.py contract.  Orders without a
        ``created`` row (pre-existing book, hidden executions) are
        excluded — their placement is unknown.

    Returns
    -------
    pandas.DataFrame
        One row per order id:

        * ``id``, ``direction``, ``price`` — placement identity.
        * ``type`` — classifier label (when the column is present).
        * ``placed_ts``, ``placed_vol`` — from the ``created`` row.
        * ``filled_vol`` — total executed quantity (Σ ``fill``).
        * ``end_ts`` — termination time (``NaT`` while still resting;
          callers clip to their window end for display).
        * ``outcome`` — ``filled`` / ``partial`` / ``cancelled`` /
          ``resting``.  ``resting`` is an order the venue had not removed
          when the data ended.  When ``type`` comes from the classifier,
          every ``cancelled-limit`` order has the outcome ``cancelled``,
          except one that only the end of the capture closed, which is
          ``resting``.
        * ``aggressiveness_bps`` — placement distance (when present).
    """
    validate_columns(
        events,
        {"id", "timestamp", "price", "volume", "direction", "action", "fill"},
        "order_lifecycles",
    )
    require_per_order_events(events, "order_lifecycles")

    lifecycles = engine.order_lifecycles(
        _engine_frames.to_order_events(events, fill=True, closing=True)
    )
    return _engine_frames.lifecycles_frame(events, lifecycles)


#: The outcomes of an order whose life ended, as :func:`fill_rate_by_distance`
#: counts them.  A ``resting`` order has not ended, so it is left out.
_ENDED_OUTCOMES = ("filled", "partial", "cancelled")


def fill_rate_by_distance(
    lifecycles: pd.DataFrame,
    *,
    distance_bins: int | Sequence[float] = 10,
) -> pd.DataFrame:
    """Measure how often orders filled, by how far from the touch they were placed.

    Orders are grouped by their placement distance (``aggressiveness_bps``:
    the distance from the best price on their own side, in basis points,
    positive when the order improved the touch).  Each group counts how its
    orders ended.  Orders still resting are left out, because their outcome
    is not known yet; so are orders with no placement distance.

    Parameters
    ----------
    lifecycles : pandas.DataFrame
        One row per order, as :func:`order_lifecycles` returns it, with
        ``outcome`` and ``aggressiveness_bps``.
    distance_bins : int or sequence of float, optional
        An int is the number of bins.  Their edges are cut where each bin
        would hold the same number of orders, and then rounded to two
        significant figures.  Bins whose edges round to the same value
        merge, so there can be fewer, and when many orders share one
        distance the bins hold unequal numbers.  A sequence gives the edges
        between bins, in basis points.  Either way the first bin holds every
        distance below the first edge, and the last bin every distance at
        or above the last edge.  Default ``10``.

    Returns
    -------
    pandas.DataFrame
        One row per bin, from the most negative distance (deepest in the
        book) to the most positive:

        * ``distance_low`` / ``distance_high`` — the bin's edges, in basis
          points.  A bin holds distances from ``distance_low`` up to, but
          not including, ``distance_high``.  The first bin's
          ``distance_low`` is ``-inf`` and the last bin's ``distance_high``
          is ``inf``.
        * ``n_orders`` — orders in the bin whose life ended.
        * ``n_filled`` / ``n_partial`` / ``n_cancelled`` — of those, the
          orders that filled in full, filled in part and were then removed,
          and were removed with no fill.
        * ``fill_rate`` / ``partial_rate`` — ``n_filled`` and ``n_partial``
          as a share of ``n_orders``, from 0 to 1.  ``NaN`` for a bin with no
          orders.

        An empty frame with these columns when no order has both an ended
        outcome and a placement distance.

    Raises
    ------
    ConfigError
        If required columns are missing, *distance_bins* is an int below
        one, or one of its edges is not a finite number.
    """
    validate_columns(
        lifecycles, {"outcome", "aggressiveness_bps"}, "fill_rate_by_distance"
    )
    distance = lifecycles["aggressiveness_bps"].to_numpy(dtype=np.float64)
    outcome = lifecycles["outcome"].to_numpy()
    keep = np.isin(outcome, _ENDED_OUTCOMES) & np.isfinite(distance)
    distance, outcome = distance[keep], outcome[keep]

    if isinstance(distance_bins, (int, np.integer)):
        if distance_bins < 1:
            raise ConfigError(
                "fill_rate_by_distance: distance_bins must be at least 1, "
                f"not {distance_bins}."
            )
        inner = _equal_count_edges(distance, int(distance_bins))
    else:
        inner = np.unique(np.asarray(distance_bins, dtype=np.float64))
        if not np.isfinite(inner).all():
            raise ConfigError(
                "fill_rate_by_distance: every edge in distance_bins must be a "
                "finite number of basis points."
            )
    edges = np.concatenate(([-np.inf], inner, [np.inf]))
    count = len(edges) - 1
    if distance.size == 0:
        count = 0
    index = np.searchsorted(inner, distance, side="right")

    def tally(mask: np.ndarray | None = None) -> np.ndarray:
        rows = index if mask is None else index[mask]
        return np.bincount(rows, minlength=count)[:count]

    n_orders = tally()
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame(
            {
                "distance_low": edges[:count],
                "distance_high": edges[1 : count + 1],
                "n_orders": n_orders,
                "n_filled": tally(outcome == "filled"),
                "n_partial": tally(outcome == "partial"),
                "n_cancelled": tally(outcome == "cancelled"),
            }
        )
        total = n_orders.astype(np.float64)
        total[total == 0] = np.nan
        out["fill_rate"] = out["n_filled"] / total
        out["partial_rate"] = out["n_partial"] / total
    return out


def outcomes_by_lifetime(
    lifecycles: pd.DataFrame, *, lifetime_bins: int = 30
) -> pd.DataFrame:
    """Count how orders ended, by how long they lived.

    An order's lifetime runs from its placement to the end of its life,
    when it filled or was cancelled.  Orders still resting are left out,
    because their lifetime is not known yet.

    Lifetimes span many powers of ten (a cancel a millisecond after the
    placement, an order that rests for an hour), so the bins are evenly
    spaced on a log scale, from the shortest lifetime above zero to the
    longest.  A lifetime of zero (the order ended at the instant it was
    placed) has no place on a log scale, so it counts in the first bin,
    whose ``lifetime_low`` is ``0``.

    Parameters
    ----------
    lifecycles : pandas.DataFrame
        One row per order, as :func:`order_lifecycles` returns it, with
        ``placed_ts``, ``end_ts`` and ``outcome``.
    lifetime_bins : int, optional
        The number of bins.  Default ``30``.

    Returns
    -------
    pandas.DataFrame
        One row per bin, shortest lifetime first:

        * ``lifetime_low`` / ``lifetime_high`` -- the bin's edges, in
          seconds.  A bin holds lifetimes above ``lifetime_low`` up to and
          including ``lifetime_high``; the first bin also holds
          ``lifetime_low`` itself.
        * ``n_orders`` -- orders in the bin whose life ended.
        * ``n_filled`` / ``n_partial`` / ``n_cancelled`` -- of those, the
          orders that filled in full, filled in part and were then removed,
          and were removed with no fill.

        An empty frame with these columns when no order has ended.

    Raises
    ------
    ConfigError
        If required columns are missing or *lifetime_bins* is below one.
    """
    validate_columns(
        lifecycles, {"placed_ts", "end_ts", "outcome"}, "outcomes_by_lifetime"
    )
    if int(lifetime_bins) < 1:
        raise ConfigError(
            "outcomes_by_lifetime: lifetime_bins must be at least 1, "
            f"not {lifetime_bins}."
        )
    outcome = lifecycles["outcome"].astype(str).to_numpy()
    ended = np.isin(outcome, _ENDED_OUTCOMES) & lifecycles["end_ts"].notna().to_numpy()
    lifetime = (
        (lifecycles["end_ts"] - lifecycles["placed_ts"])
        .dt.total_seconds()
        .to_numpy(dtype=np.float64)[ended]
    )
    outcome = outcome[ended]
    edges = _log_edges(lifetime, int(lifetime_bins))
    count = len(edges) - 1
    index = np.clip(np.searchsorted(edges, lifetime, side="left") - 1, 0, count - 1)

    def tally(mask: np.ndarray | None = None) -> np.ndarray:
        rows = index if mask is None else index[mask]
        return np.bincount(rows, minlength=count)[:count]

    return pd.DataFrame(
        {
            "lifetime_low": edges[:count],
            "lifetime_high": edges[1 : count + 1],
            "n_orders": tally(),
            "n_filled": tally(outcome == "filled"),
            "n_partial": tally(outcome == "partial"),
            "n_cancelled": tally(outcome == "cancelled"),
        }
    )


def _log_edges(lifetime: np.ndarray, bins: int) -> np.ndarray:
    """The edges of *bins* bins evenly spaced on a log scale over *lifetime*.

    From the shortest lifetime above zero to the longest, with the first
    edge set to zero when a lifetime is zero.  A single edge (no bins) when
    there is no lifetime, and a span of one power of ten around the value
    when every positive lifetime is the same.
    """
    if lifetime.size == 0:
        return np.zeros(1)
    positive = lifetime[lifetime > 0]
    if positive.size == 0:
        return np.array([0.0, 1e-3])
    low, high = float(positive.min()), float(positive.max())
    if not high > low:
        low, high = low / 10**0.5, high * 10**0.5
    edges = np.geomspace(low, high, bins + 1)
    if (lifetime <= 0).any():
        edges[0] = 0.0
    return edges


def _equal_count_edges(values: np.ndarray, bins: int) -> np.ndarray:
    """The edges between *bins* bins that each hold about as many of *values*.

    Rounded to two significant figures, so a reader sees round numbers.
    Without repeats, and only above the smallest value and up to the largest,
    so a value many orders share does not make empty bins.
    """
    if values.size == 0 or bins == 1:
        return np.empty(0)
    cuts = np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1])
    rounded = np.unique([float(f"{cut:.2g}") for cut in cuts])
    return rounded[(rounded > values.min()) & (rounded <= values.max())]


@dataclass(frozen=True)
class BookSnapshot:
    """The order book at one instant, as :func:`order_book` returns it.

    Attributes
    ----------
    timestamp : datetime.datetime or pandas.Timestamp
        The instant the book was evaluated at.
    bids : pandas.DataFrame
        Active bid orders, best first.
    asks : pandas.DataFrame
        Active ask orders, best last.
    """

    timestamp: datetime | pd.Timestamp
    bids: pd.DataFrame
    asks: pd.DataFrame


_BOOK_COLUMNS = frozenset(
    {
        "action",
        "timestamp",
        "id",
        "direction",
        "type",
        "price",
        "volume",
        "fill",
        "exchange_timestamp",
    }
)


def order_book(
    events: pd.DataFrame,
    *,
    at: datetime | None = None,
    max_levels: int | None = None,
    bps_range: int = 0,
    uncross: bool = False,
) -> BookSnapshot:
    """Reconstruct the order book at a specific point in time.

    The reconstruction itself is :func:`ob_analytics.engine.order_book`; this
    function is its frame adapter, and owns the display window (*max_levels*,
    *bps_range*) the engine has no opinion about.

    Parameters
    ----------
    events : pandas.DataFrame
        DataFrame containing order events.
    at : datetime.datetime or pandas.Timestamp, optional
        The point in time at which to evaluate the order book.
        If None, uses the latest event timestamp in the data.
    max_levels : int, optional
        The most rows to keep on each side, nearest the touch first.  A row
        is one resting order, so several rows can share a price: this caps
        orders, not price levels.
    bps_range : int, optional
        Keep only the orders within this many basis points of the best price
        on their own side.  The default, 0, keeps every order.
    uncross : bool, optional
        When ``True``, evict crossed resting orders so the snapshot satisfies
        ``best_bid < best_ask`` — a *display* convenience, by the rule the
        depth summary uncrosses its touch with. At the crossed touch, the order
        whose latest event is older goes first, and orders at one price are
        walked in that order. This is the library's only way to uncross a
        per-order book: to draw an uncrossed ``book_snapshot`` or
        ``depth_chart``, pass the book it returns. The default is ``False``:
        the reconstruction stays **faithful** to the feed, so a diff feed's
        genuinely crossed resting orders (see
        :class:`~ob_analytics.protocols.FeedType`) are replayed as-is rather
        than silently uncrossed. Has no effect on a matched-book feed, which is
        never crossed.

    Returns
    -------
    BookSnapshot
        The book at *at*: ``timestamp`` (the evaluation instant), ``bids``
        (active bid orders, best first) and ``asks`` (active ask orders, best
        last).

        Each order's ``price`` is the price it rests at: the price of its
        latest ``created`` row, or of a later ``changed`` row with no fill.  A row that
        reports a fill does not move the order, so ``price`` can differ from
        the price on the order's latest row.  The depth table and the queue
        tables place orders at the same price.
    """
    validate_columns(
        events,
        _BOOK_COLUMNS,
        "order_book",
    )
    require_per_order_events(events, "order_book")

    if at is None:
        at = events["timestamp"].max()

    pct_range = bps_range * 0.0001

    book = engine.order_book(
        _engine_frames.to_order_events(events, market=True),
        at=_engine_frames.instant_ns(at, like=events["timestamp"]),
        uncross=uncross,
    )

    asks = _engine_frames.book_side_frame(events, book.asks)
    asks = asks.iloc[::-1].reset_index(drop=True)
    bids = _engine_frames.book_side_frame(events, book.bids)

    if pct_range > 0:
        if not asks.empty:
            max_ask_price = asks.iloc[-1]["price"] * (1 + pct_range)
            asks = asks[asks["price"] <= max_ask_price]
        if not bids.empty:
            min_bid_price = bids.iloc[0]["price"] * (1 - pct_range)
            bids = bids[bids["price"] >= min_bid_price]

    if max_levels is not None:
        asks = asks.tail(max_levels).reset_index(drop=True)
        bids = bids.head(max_levels).reset_index(drop=True)

    return BookSnapshot(timestamp=at, bids=bids, asks=asks)


def _order_books(
    events: pd.DataFrame, times: pd.DatetimeIndex, *, uncross: bool = False
) -> list[BookSnapshot]:
    """The book at each of *times*, as :func:`order_book` gives it.

    Equal to ``[order_book(events, at=t, uncross=uncross) for t in times]``,
    but the events are read once for all the times, not once for each.
    """
    validate_columns(
        events,
        _BOOK_COLUMNS,
        "order_book",
    )
    require_per_order_events(events, "order_book")
    like = events["timestamp"]
    books = engine.order_books(
        _engine_frames.to_order_events(events, market=True),
        at=np.array([_engine_frames.instant_ns(t, like=like) for t in times]),
        uncross=uncross,
    )
    sides = [side for book in books for side in (book.bids, book.asks)]
    if not sides:
        return []
    rows = events[list(_engine_frames.BOOK_SIDE_ORDER_COLUMNS)].iloc[
        np.concatenate([side.row for side in sides])
    ]
    rows = rows.assign(
        price=pd.array(np.concatenate([side.price for side in sides])).astype(
            events["price"].dtype
        ),
        liquidity=np.concatenate(
            [side.liquidity for side in sides if len(side)] or [sides[0].liquidity]
        ),
        bps=np.concatenate([side.bps for side in sides]),
    )
    bounds = np.cumsum([0, *(len(side) for side in sides)])
    frames = [
        _with_liquidity_dtype(rows.iloc[start:stop], side)
        for start, stop, side in zip(bounds[:-1], bounds[1:], sides, strict=True)
    ]
    return [
        BookSnapshot(
            timestamp=at,
            bids=frames[2 * k],
            asks=frames[2 * k + 1].iloc[::-1].reset_index(drop=True),
        )
        for k, at in enumerate(times)
    ]


def _with_liquidity_dtype(frame: pd.DataFrame, side: engine.BookSide) -> pd.DataFrame:
    """*frame* with the ``liquidity`` dtype the engine gave *side*.

    The engine gives an empty side float liquidity, and a full side the
    dtype of the sizes.  Only the full sides are joined, so their liquidity
    stays exact, and an empty side's frame, which has no rows, gets its
    float dtype back, as :func:`order_book` gives it.
    """
    if frame["liquidity"].dtype == side.liquidity.dtype:
        return frame
    return frame.astype({"liquidity": side.liquidity.dtype})
