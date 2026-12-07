"""Frame adapters for the engine's FIFO queue reconstruction.

The reconstruction itself is :mod:`ob_analytics.engine`: a single time-ordered
pass over the event stream rebuilds, per ``(direction, price)`` level, the
price-time-priority queue of resting orders, and reports each order's **rank**
in its level (1 = front), the **volume ahead** of it, the **queue length**, and
its **age** — the inputs to the ``queue_position`` and ``liquidity_at_touch`` L3
faces.

What lives here is the pandas face of that engine: the canonical same-instant
sort, the display-level filter, the sampling window, and the frames the
plotting layer consumes.

Visible-only caveat: hidden orders (LOBSTER type-5 executions, whose ``id`` is
:data:`~ob_analytics.schemas.HIDDEN_ORDER_ID`) never join the visible queue and
are excluded, so reconstructed touch volume matches the *visible* book, not the
full book.  Market orders never rest, so they are left out as well, as
:func:`~ob_analytics.book.order_book` leaves them out.  Each order is queued at
the price ``order_book`` shows it at, which need not be the price on its latest
row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ob_analytics import _engine_frames, engine
from ob_analytics._utils import epoch_ns, require_per_order_events
from ob_analytics.exceptions import ConfigError
from ob_analytics.schemas import QUEUE, time_order_keys, validate_columns

__all__ = [
    "queue_age_grid",
    "queue_positions",
    "queue_waits",
]

QUEUE_COLUMNS: tuple[str, ...] = QUEUE.names

_ENGINE_COLUMNS = [
    "event_id",
    "id",
    "timestamp",
    "price",
    "volume",
    "direction",
    "action",
    "fill",
    "type",
]


def _in_canonical_order(events: pd.DataFrame, context: str) -> pd.DataFrame:
    """The columns the queue engine reads, in the canonical same-instant order.

    A timestamp alone cannot order events that share an instant, so the frame is
    sorted by the total order :func:`~ob_analytics.schemas.time_order_keys`
    defines before the engine replays it — the replay order *is* the queue's
    priority, so this is what makes the reconstruction reproducible run to run
    and engine to engine.
    """
    validate_columns(events, set(_ENGINE_COLUMNS), context)
    require_per_order_events(events, context)
    ev = events[_ENGINE_COLUMNS]
    return ev.sort_values(time_order_keys(ev), kind="stable")


def queue_positions(
    events: pd.DataFrame,
    *,
    levels: str = "touch",
) -> pd.DataFrame:
    """Reconstruct FIFO queue position for each visible limit order over time.

    Parameters
    ----------
    events : pandas.DataFrame
        Classified canonical events (``event_id``, ``id``, ``timestamp``,
        ``price``, ``volume`` = outstanding-after-event, ``direction``,
        ``action``, ``fill``, and the ``type`` column of
        :func:`~ob_analytics.analytics.set_order_types`).
    levels : {"touch", "all"}
        ``"touch"`` (default) keeps only rows where the order rests at the best
        bid/ask at that instant — the input to the touch-queue faces. ``"all"``
        keeps every visible level.

    Returns
    -------
    pandas.DataFrame
        One row per order event (two for a move) with columns
        :data:`QUEUE_COLUMNS`.  ``price``
        is the price level the order is queued at.  ``rank`` is 1-based from
        the front; ``ahead_volume`` sums the remaining size of the orders
        ahead; ``age_s`` is seconds since the order's creation.

    Notes
    -----
    Price-time priority: ``created`` appends to the back of its level; a size
    reduction (partial fill or partial cancel) keeps the order's place; a
    ``deleted`` (or a reduction to zero) removes it.  A ``changed`` row with no
    fill and a new price moves the order to the back of its new level.  It is
    reported twice: as ``deleted`` at the old level, then as ``created`` at the
    new one, where ``age_s`` still counts from the order's placement.  A row
    that reports a fill never moves the
    order, whatever price it carries.  Hidden orders (``id == 0``) and market
    orders are skipped.  While an order stays at one price, ``rank`` is
    monotone non-increasing (FIFO: newcomers join the back), which the tests
    assert.
    """
    if levels not in ("touch", "all"):
        raise ConfigError(f"levels must be 'touch' or 'all', got {levels!r}")

    ev = _in_canonical_order(events, "queue_positions")
    positions = engine.queue_positions(
        _engine_frames.to_order_events(ev, market=True), touch_only=levels == "touch"
    )
    return _engine_frames.queue_frame(ev, positions)


def queue_waits(queue: pd.DataFrame, lifecycles: pd.DataFrame) -> pd.DataFrame:
    """Measure how long each queued order waited, by the rank it joined at.

    An order joins the queue at its first row in *queue*: that row's
    ``rank`` is its starting rank, and its ``timestamp`` is when it joined.
    The wait runs from then to the end of the order's life, when it filled
    or was cancelled (``end_ts`` in *lifecycles*).  Orders that are still
    resting, or that have no lifecycle row, are left out, because their
    wait has not ended.

    Parameters
    ----------
    queue : pandas.DataFrame
        A :func:`queue_positions` frame, such as the touch queue of
        :meth:`~ob_analytics.pipeline.PipelineResult.queue`.  Only
        ``timestamp``, ``id``, ``direction`` and ``rank`` are read.
    lifecycles : pandas.DataFrame
        One row per order, as :func:`~ob_analytics.book.order_lifecycles`
        returns it.  Only ``id``, ``end_ts`` and ``outcome`` are read.

    Returns
    -------
    pandas.DataFrame
        One row per order whose wait ended, in the order the orders joined:

        * ``id`` and ``direction`` -- the order and its side.
        * ``joined`` -- when the order joined the queue.
        * ``start_rank`` -- its rank when it joined (1 = front).
        * ``wait_s`` -- seconds from joining to the end of its life.
        * ``outcome`` -- ``filled``, ``partial`` or ``cancelled``.

    Raises
    ------
    ConfigError
        If a required column is missing.
    """
    validate_columns(queue, {"timestamp", "id", "direction", "rank"}, "queue_waits")
    validate_columns(lifecycles, {"id", "end_ts", "outcome"}, "queue_waits")
    first = (
        queue.sort_values("timestamp", kind="stable")
        .drop_duplicates("id")
        .loc[:, ["id", "direction", "timestamp", "rank"]]
    )
    ended = lifecycles.loc[
        lifecycles["outcome"].isin(("filled", "partial", "cancelled"))
        & lifecycles["end_ts"].notna(),
        ["id", "end_ts", "outcome"],
    ]
    waits = first.merge(ended, on="id", how="inner")
    return pd.DataFrame(
        {
            "id": waits["id"].to_numpy(),
            "direction": waits["direction"].to_numpy(),
            "joined": waits["timestamp"].to_numpy(),
            "start_rank": waits["rank"].to_numpy(dtype=np.int64),
            "wait_s": (waits["end_ts"] - waits["timestamp"])
            .dt.total_seconds()
            .to_numpy(),
            "outcome": waits["outcome"].astype(str).to_numpy(),
        }
    )


def _age_table(ages: np.ndarray, times: pd.DatetimeIndex) -> pd.DataFrame:
    """The :func:`queue_age_grid` table: one row per rank, one column per instant."""
    return pd.DataFrame(
        ages.reshape(len(ages), len(times)),
        index=pd.RangeIndex(1, len(ages) + 1, name="rank"),
        columns=times.rename("timestamp"),
    )


def _empty_age_grid() -> pd.DataFrame:
    """What :func:`queue_age_grid` returns when no order is queued."""
    return _age_table(np.empty((0, 0)), pd.DatetimeIndex([]))


def queue_age_grid(
    events: pd.DataFrame,
    *,
    side: str = "bid",
    n_time: int = 200,
) -> pd.DataFrame:
    """Touch-queue composition over time: the age of the order at each rank.

    Replays one side's events and snapshots its touch (best) level at *n_time*
    evenly spaced instants, recording each resting order's age by FIFO rank.
    The table feeds the ``liquidity_at_touch`` L3 composition strip (a
    ``pcolormesh``/``Heatmap`` of age over time x rank).

    Parameters
    ----------
    events : pandas.DataFrame
        Classified canonical events, with the columns :func:`queue_positions`
        reads.  Orders are queued as :func:`queue_positions` queues them.
    side : {"bid", "ask"}
        Which touch to compose (default ``"bid"`` -- the front HFT queue-position
        research lives in).
    n_time : int
        Number of time columns.

    Returns
    -------
    pandas.DataFrame
        One row per queue rank and one column per sample instant.  The index
        is ``rank``, 1-based from the front of the queue, up to the longest
        queue seen.  The columns are the *n_time* sample timestamps.  Each
        cell is the age in **seconds** of the order at that rank at that
        instant, or ``NaN`` where the queue is shorter.  Visible orders only:
        hidden orders and market orders are absent.  When no order is queued,
        the table has no rows.
    """
    if side not in ("bid", "ask"):
        raise ConfigError(f"side must be 'bid' or 'ask', got {side!r}")

    touch = engine.Direction[side.upper()]
    ev = _in_canonical_order(events, "queue_age_grid")
    arrays = _engine_frames.to_order_events(ev, market=True)
    # The window spans exactly the rows the engine will replay, so ask the
    # engine which those are rather than restating its visibility rule here.
    replayed = arrays.visible(side=touch)
    if replayed.size == 0 or n_time < 1:
        return _empty_age_grid()

    # The sampling window is a display choice, so it is set here and handed to
    # the engine, which only replays to the instants it is given.
    samples = pd.date_range(
        ev["timestamp"].iloc[replayed[0]],
        ev["timestamp"].iloc[replayed[-1]],
        periods=n_time,
    )
    grid = engine.queue_age_grid(arrays, side=touch, at=epoch_ns(samples))
    return _age_table(grid.ages, samples)
