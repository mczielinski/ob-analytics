"""Plot data for the order faces.

Order activity, queue position, order lifetime, order outcome and
cancellations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ob_analytics._utils import (
    _UNSET,
    epoch_ns,
)
from ob_analytics.depth import price_level_changes
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import Level
from ob_analytics.visualization._data_common import (
    _default_start_end,
    _plain_number,
    _price_axis_breaks,
    _price_tick,
    iceberg_chains,
    resolve_level,
    seconds_label,
)
from ob_analytics.visualization._thinning import (
    SERIES_BINS,
    thin_points,
)

QUEUE_WAIT_OFFSETS = {"filled": -0.2, "cancelled": 0.2}
"""Where each outcome's box sits on the queue-position face, left or right of
its rank."""

QUEUE_WAIT_BOX_WIDTH = 0.36
"""The width of one box of the queue-position face, in ranks."""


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

    Where the changed prices are fewer levels than *price_bins*, a row is
    one price level, as tall as the step between levels.  Rows cut finer
    than the levels would leave most rows empty and draw each level as a
    thin line.

    Parameters
    ----------
    depth : pandas.DataFrame
        The depth table, whose changes are counted.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of the changes.
    price_from, price_to : float, optional
        The price range of the map.  ``None`` (the default) is the 1st and the
        99th percentile of the changed prices.
    volume_from, volume_to : float, optional
        Leave out the changes whose size is below *volume_from* or above
        *volume_to*.  ``None`` (the default) sets no bound.
    time_bins : int, optional
        The columns the window is cut into, 240 by default.
    price_bins : int, optional
        The most rows the price range is cut into, 80 by default.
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
    price_edges = _one_row_per_level(
        events["price"].to_numpy(dtype=np.float64), price_bins
    )
    if price_edges is None:
        price_edges = np.linspace(p_lo, p_hi, price_bins + 1)
    else:
        p_lo, p_hi = float(price_edges[0]), float(price_edges[-1])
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


def _one_row_per_level(prices: np.ndarray, most: int) -> np.ndarray | None:
    """Row edges that give each price level of *prices* one row, or ``None``.

    The rows are as tall as the most common step between neighbouring
    levels, and each level is in the middle of its row.  ``None`` when there
    is one level, or the levels would need more than *most* rows.
    """
    levels = np.unique(prices)
    if levels.size < 2:
        return None
    gaps, counts = np.unique(np.round(np.diff(levels), 12), return_counts=True)
    step = float(gaps[np.argmax(counts)])
    rows = round(float(levels[-1] - levels[0]) / step) + 1
    if rows > most:
        return None
    return levels[0] - step / 2 + step * np.arange(rows + 1)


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

    Parameters
    ----------
    events : pandas.DataFrame
        The per-order events.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *events*.
    price_from, price_to : float, optional
        The price range to draw.  ``None`` (the default) is the 1st and the
        99th percentile of the prices of the spans.
    marker_threshold : int, optional
        The most spans for which the end markers are drawn, 300 by default.
    iceberg_lines, iceberg_refills, hidden_trades : pandas.DataFrame, optional
        The hidden-liquidity overlay (see above).  ``None`` (the default) draws
        none.
    time_bins : int or None, optional
        The time steps a dense book is thinned to, 1000 by default.
        ``None`` keeps every span.
    lifecycles : pandas.DataFrame, optional
        ``order_lifecycles(events)``, when the caller already has it.  ``None``
        (the default) builds it here.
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
    instant it joined) has no place on that axis, and where such orders are
    many they pull every box down to the floor.  So they are left out of
    the boxes, the dots and the counts; ``notice`` says how many.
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

    Parameters
    ----------
    events : pandas.DataFrame
        The per-order events, classified (see above).
    start_time, end_time : pandas.Timestamp, optional
        Keep the orders that joined the queue from *start_time* to *end_time*.
        ``None`` (the default) is the first and the last time an order joined.
    ranks : int, optional
        The rank from which every rank shares one group, 10 by default.  Below
        2 it raises ``ConfigError``.
    min_box_orders : int, optional
        The fewest orders a group needs for a box, 5 by default.
    wait_floor_s : float, optional
        The shortest wait drawn, in seconds (see above).  ``None`` (the
        default) is the step of the data's clock.
    level : Level or str, optional
        This plot is drawn at L3 only: leave it out, or pass ``"L3"``.  ``None``
        or ``"L2"`` raises ``ConfigError``.
    queue : pandas.DataFrame, optional
        ``queue_positions(events, levels="touch")``, when the caller already
        has it.  ``None`` (the default) builds it here.
    lifecycles : pandas.DataFrame, optional
        ``order_lifecycles(events)``, when the caller already has it.  ``None``
        (the default) builds it here.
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
    instant = waits["wait_s"].to_numpy(dtype=float) < wait_floor_s
    floored = int(instant.sum())
    boxes = []
    dots = []
    for (_, fate), group in frame[~instant].groupby(["rank_group", "fate"], sort=True):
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
    if not boxes and not dots:
        payload["too_few"] = (
            "No queue waits to draw.\nEvery order that joined the touch queue "
            "ended at the instant it joined."
        )
        return payload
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
            f"Left out: {floored:,} of {len(waits):,} orders, which ended within "
            f"{floor_text} of joining. A box and its count are the orders that waited."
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

    The payload holds ``edges`` (the bin edges in seconds, as drawn),
    ``x_ticks`` and ``x_tick_labels`` (the ticks of the lifetime axis),
    ``filled_share`` and
    ``cancelled_share`` (each bin's share of that outcome's orders, in
    percent), ``n_filled`` and ``n_cancelled`` (the orders of each
    outcome), ``n_resting`` (the orders left out because they were still
    resting), ``y_range`` and ``notice``.  A log axis has no zero, so the
    orders that ended at the instant they were placed have a bar of their
    own at the left, apart from the others by an empty bin, with the tick
    ``instant``; the first bin of the scale then holds only lifetimes above
    zero and is drawn one bin width below its upper edge.  With no order whose life ended,
    ``too_few`` says so and the face draws that message in place of the
    chart.

    *lifecycles* is ``order_lifecycles(events)`` when the caller already has
    it; ``None`` (the default) builds it here.

    Parameters
    ----------
    events : pandas.DataFrame
        The per-order events.
    lifetime_bins : int, optional
        The number of lifetime bins, 30 by default.
    level : Level or str, optional
        This plot is drawn at L3 only: leave it out, or pass ``"L3"``.  ``None``
        or ``"L2"`` raises ``ConfigError``.
    lifecycles : pandas.DataFrame, optional
        ``order_lifecycles(events)``, when the caller already has it.  ``None``
        (the default) builds it here.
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
        "x_ticks": None,
        "x_tick_labels": None,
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
    filled = (bins["n_filled"] + bins["n_partial"]).to_numpy(dtype=np.float64)
    cancelled = bins["n_cancelled"].to_numpy(dtype=np.float64)
    x_ticks = _decades(float(edges[1 if edges[0] == 0.0 else 0]), float(edges[-1]), 8)
    x_tick_labels = [seconds_label(tick) for tick in x_ticks]
    if edges[0] == 0.0:
        ratio = edges[2] / edges[1] if len(edges) > 2 and edges[1] > 0 else 10.0
        instant = _instant_orders(life)
        first = edges[1]
        apart = [first / ratio**4, first / ratio**2.5, first / ratio]
        edges = np.r_[apart, edges[1:]]
        filled[0] -= instant["filled"]
        cancelled[0] -= instant["cancelled"]
        filled = np.r_[instant["filled"], 0.0, filled]
        cancelled = np.r_[instant["cancelled"], 0.0, cancelled]
        x_ticks = [math.sqrt(apart[0] * apart[1]), *x_ticks]
        x_tick_labels = ["instant", *x_tick_labels]
        notice = (
            "The bar on its own at the left holds the orders that ended at "
            "the instant they were placed (lifetime 0)."
        )
    if n_resting:
        notice = f"{notice} Left out: {n_resting:,} orders still resting.".strip()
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
        x_ticks=x_ticks,
        x_tick_labels=x_tick_labels,
        notice=notice,
    )
    return payload


def _instant_orders(life: pd.DataFrame) -> dict[str, float]:
    """How many filled and cancelled orders of *life* ended when they were placed."""
    outcome = life["outcome"].astype(str)
    instant = (life["end_ts"] == life["placed_ts"]).to_numpy()
    return {
        "filled": float((instant & outcome.isin(["filled", "partial"])).sum()),
        "cancelled": float((instant & (outcome == "cancelled")).sum()),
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
    high rate from a few orders is not over-read.  A bin with no order is
    kept, with no bar and the label ``0``, so the distance axis has no
    range missing from it.  With fewer than
    *min_bin_orders* orders in all, ``too_few`` says so and the face draws
    that message in place of the bars.

    *lifecycles* is ``order_lifecycles(events)`` when the caller already has
    it; ``None`` (the default) builds it here.

    Parameters
    ----------
    events : pandas.DataFrame
        The per-order events.
    start_time, end_time : pandas.Timestamp, optional
        Keep the orders placed from *start_time* to *end_time*.  ``None`` (the
        default) is the first and the last time of *events*.
    level : Level or str, optional
        This plot is drawn at L3 only: leave it out, or pass ``"L3"``.  ``None``
        or ``"L2"`` raises ``ConfigError``.
    distance_bins : int or sequence of float, optional
        The most bins to draw, 10 by default, or the bin edges (see above).
    min_bin_orders : int, optional
        The fewest orders a bin holds without being drawn faded, and the fewest
        the face needs in all, 30 by default.
    lifecycles : pandas.DataFrame, optional
        ``order_lifecycles(events)``, when the caller already has it.  ``None``
        (the default) builds it here.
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
    bins = bins.reset_index(drop=True)
    bins["label"] = [
        _distance_label(lo, hi)
        for lo, hi in zip(bins["distance_low"], bins["distance_high"], strict=True)
    ]
    bins["filled_pct"] = (100 * bins["fill_rate"]).fillna(0.0)
    bins["partial_pct"] = (100 * bins["partial_rate"]).fillna(0.0)
    bins["thin"] = bins["n_orders"] < min_bin_orders
    at_touch = np.flatnonzero(bins["distance_low"].to_numpy() == 0)
    if at_touch.size and not own_touch_bin:
        payload["touch_at"] = float(at_touch[0]) - 0.5
    notes = []
    if own_touch_bin:
        notes.append(
            "The bars are not equally wide: each holds about the same number "
            "of orders, and its label gives its range."
        )
    if bins["thin"].any():
        notes.append(
            f"Faded bars hold fewer than {min_bin_orders} orders, too few to "
            "read a rate from."
        )
    payload["notice"] = " ".join(notes) or None
    payload["bins"] = bins
    return payload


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

    Parameters
    ----------
    events : pandas.DataFrame
        The per-order events.
    start_time, end_time : pandas.Timestamp, optional
        Keep the orders cancelled from *start_time* to *end_time*.  ``None``
        (the default) is the first and the last time of *events*.
    age_floor_s : float, optional
        The step of the data's clock, in seconds (see above).  ``None`` (the
        default) reads it from the timestamps.
    tick_size : float, optional
        The price tick (see above).  ``None`` (the default) reads it from the
        data.
    distance_cap_bps : float, optional
        Leave out the orders placed further than this from the touch, 1,000
        basis points by default.
    bins : int, optional
        About how many cells lie along each axis, 30 by default.
    lifecycles : pandas.DataFrame, optional
        ``order_lifecycles(events)``, when the caller already has it.  ``None``
        (the default) builds it here.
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
