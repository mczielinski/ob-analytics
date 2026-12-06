"""Hidden liquidity: iceberg orders and trades against hidden orders.

Some of the size a venue will trade is not in the visible book.  Two kinds
leave a footprint in an L3 stream, and each has a function here:

* :func:`detect_icebergs` finds **iceberg orders**.  An iceberg shows a small
  displayed peak and keeps the rest in reserve.  When the peak is filled, the
  venue shows the next slice as a new order, at the same price and on the same
  side, a moment later.  The detector looks for that refill: a resting order
  filled to zero, followed within ``max_delay`` by a new order at its price
  level.  Slices linked this way are chained into one suspected iceberg.
  :func:`iceberg_slices` lists the visible orders in each one.
* :func:`hidden_trades` finds **trades against hidden orders**: a trade that
  printed strictly inside the visible spread standing before its maker's fill.
  No visible order rested at that price, so the maker was an order the book
  did not show.

Both are inferences from the public stream.  A trader who re-quotes by hand
within ``max_delay`` looks like an iceberg, and a hidden order resting at the
touch is not inside the spread, so it is not flagged.

On LOBSTER data the two can be checked against the venue's own labels: event
type 5 is an execution against a hidden order.  On one day of AAPL (2012-06-21)
85% of the type-5 executions are inside the visible spread, and 12% follow a
visible peak filled at the same price and instant, which is an iceberg's
reserve.  The how-to guide on hidden liquidity gives the measured recall and
precision.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ob_analytics._utils import require_per_order_events
from ob_analytics.depth import readable_quotes
from ob_analytics.exceptions import ConfigError
from ob_analytics.schemas import HIDDEN_ORDER_ID, time_order_keys, validate_columns
from ob_analytics.trade_sign import quote_before

__all__ = [
    "ICEBERG_MAX_DELAY",
    "HiddenTradesResult",
    "IcebergResult",
    "detect_icebergs",
    "hidden_trades",
    "iceberg_slices",
]

#: Default longest wait between a peak being filled and the next slice
#: appearing.  On Nasdaq (LOBSTER AAPL, 2012-06-21) refills cluster between
#: 0.2 and 0.3 ms, and a new order at the same price follows only about 1% of
#: cancellations within 0.4 ms, so one millisecond keeps nearly every refill
#: while letting few unrelated orders in.  A venue with a slower refill, or
#: timestamps taken on receipt far from the venue, needs a longer wait.
ICEBERG_MAX_DELAY = pd.Timedelta("1ms")

_ICEBERG_COLUMNS = [
    "iceberg",
    "direction",
    "price",
    "timestamp_start",
    "timestamp_end",
    "slices",
    "refills",
    "same_size_refills",
    "peak",
    "executed",
    "median_delay_s",
    "confidence",
]

# An order id as the feed writes it: an integer on most venues, a UUID string
# on Independent Reserve.  Ids are identity keys and are never converted.
_OrderId = int | str

_SLICE_COLUMNS = ["iceberg", "slice", "id", "timestamp", "volume", "fill", "delay_s"]

_CONFIDENCE = pd.CategoricalDtype(["low", "medium", "high"], ordered=True)


@dataclass(frozen=True)
class IcebergResult:
    """Result of :func:`detect_icebergs`: the icebergs and how many could be.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per suspected iceberg.  :func:`detect_icebergs` lists the
        columns.  ``table.attrs["max_delay"]`` is the wait used.
    n_filled_out : int
        How many visible orders were filled out, so how many could have been
        refilled.

    The table has no contract in :data:`~ob_analytics.schemas.TABLES`, so
    :func:`~ob_analytics.display.display_result` does not convert it.  Its
    prices and sizes are in the units of the input tables: pass the tables of
    :meth:`~ob_analytics.pipeline.PipelineResult.display` to have them in the
    quote currency and the instrument's units.
    """

    table: pd.DataFrame
    n_filled_out: int


@dataclass(frozen=True)
class HiddenTradesResult:
    """Result of :func:`hidden_trades`: the trades inside the spread, and of how many.

    Attributes
    ----------
    table : pandas.DataFrame
        The trades that printed inside the spread.  :func:`hidden_trades`
        lists the columns.
    n_trades : int
        How many trades were read.
    n_readable : int
        How many of them had a readable spread to compare with, so
        ``len(table) / n_readable`` is the share that printed inside it.

    The table has no contract in :data:`~ob_analytics.schemas.TABLES`, so
    :func:`~ob_analytics.display.display_result` does not convert it.  Its
    prices and sizes are in the units of the input tables: pass the tables of
    :meth:`~ob_analytics.pipeline.PipelineResult.display` to have them in the
    quote currency and the instrument's units.
    """

    table: pd.DataFrame
    n_trades: int
    n_readable: int


def detect_icebergs(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    max_delay: str | pd.Timedelta = ICEBERG_MAX_DELAY,
) -> IcebergResult:
    """Find suspected iceberg orders from the refills they leave behind.

    A slice is *filled out* when its last fill as a maker leaves it with
    nothing outstanding.  A refill is the first new order placed at the same
    side and price at or after that fill, within *max_delay*, and, at the
    same instant, after it in event order.  When several slices at one price
    level are filled out together, a new order is matched to the one whose
    displayed size it equals, and otherwise to the one filled out first.  Each
    order joins at most one refill as the new slice and at most one as the old.
    :func:`iceberg_slices` lists the visible orders each iceberg is made of.

    Parameters
    ----------
    events : pandas.DataFrame
        L3 events with ``event_id``, ``id``, ``timestamp``, ``price``,
        ``volume``, ``action``, ``direction`` and ``fill``.
    trades : pandas.DataFrame
        Trades with ``maker_event_id``.  Only a maker's fill can empty a
        displayed peak, so an aggressor filled to zero is never a slice.
    max_delay : str or pandas.Timedelta
        Longest wait from a peak being filled to its refill.  See
        :data:`ICEBERG_MAX_DELAY` for the default and why.

    Returns
    -------
    IcebergResult
        Its ``table`` has one row per suspected iceberg, in order of
        ``timestamp_start``, empty with its columns when none is found:

        - ``iceberg`` — number of the iceberg, from 1.
        - ``direction``, ``price`` — the side and price level it rested at.
        - ``timestamp_start`` — when the first slice was placed (or first
          seen).
        - ``timestamp_end`` — the last event of the last slice.
        - ``slices`` — visible orders in the chain, the first one included.
        - ``refills`` — ``slices - 1``.
        - ``same_size_refills`` — refills whose displayed size equals the
          displayed size of the slice they replaced.
        - ``peak`` — displayed size of the first slice, in lots (or in the
          events' own units when their sizes are floats, as after
          :func:`~ob_analytics.display.display_result`); ``<NA>`` when
          the first slice was already resting when the stream began.
        - ``executed`` — size filled across all slices, in the same units.
        - ``median_delay_s`` — median wait from a peak filled to its refill.
        - ``confidence`` — ``high`` when there are at least two refills and
          every one matches the displayed size, ``medium`` when at least one
          does, ``low`` otherwise.  An ordered categorical.

        The table's ``attrs`` holds ``max_delay``, the wait used.  The
        result's ``n_filled_out`` says how many visible orders were filled
        out, so how many could have been refilled.

    Raises
    ------
    ConfigError
        If a required column is missing, *max_delay* is negative, or *events*
        has no rows: an L2 run has no per-order events, and an empty answer
        would read as "no icebergs".
    """
    icebergs, _, delay, filled_out = _find_icebergs(
        events, trades, max_delay, "detect_icebergs"
    )
    icebergs.attrs["max_delay"] = delay
    return IcebergResult(icebergs, filled_out)


def iceberg_slices(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    max_delay: str | pd.Timedelta = ICEBERG_MAX_DELAY,
) -> pd.DataFrame:
    """List the visible orders each suspected iceberg is made of.

    The icebergs are the ones :func:`detect_icebergs` finds with the same
    arguments; this gives one row per slice instead of one per iceberg.

    Parameters
    ----------
    events, trades, max_delay
        As for :func:`detect_icebergs`.

    Returns
    -------
    pandas.DataFrame
        One row per visible order in a chain, empty with its columns when no
        iceberg is found: ``iceberg``, ``slice`` (from 1), order ``id`` as the
        feed writes it (an integer, or a UUID string on Independent Reserve),
        ``timestamp`` placed (or first seen), displayed ``volume``, total
        ``fill``, ``delay_s`` from the previous slice being filled to this one
        appearing (``NaN`` for the first slice), and the iceberg's
        ``direction``, ``price`` and ``confidence``.  ``attrs`` holds
        ``max_delay``, the wait used.

    Raises
    ------
    ConfigError
        If a required column is missing, *max_delay* is negative, or *events*
        has no rows: an L2 run has no per-order events, and an empty answer
        would read as "no icebergs".
    """
    icebergs, slices, delay, _ = _find_icebergs(
        events, trades, max_delay, "iceberg_slices"
    )
    out = slices.merge(
        icebergs[["iceberg", "direction", "price", "confidence"]],
        on="iceberg",
        how="left",
        # One row per iceberg by construction; a regression that broke that
        # would otherwise fan rows out silently instead of raising.
        validate="many_to_one",
    )
    out.attrs["max_delay"] = delay
    return out


def _find_icebergs(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    max_delay: str | pd.Timedelta,
    context: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timedelta, int]:
    """Return the icebergs, their slices, the wait used and the filled-out count."""
    validate_columns(
        events,
        {
            "event_id",
            "id",
            "timestamp",
            "price",
            "volume",
            "action",
            "direction",
            "fill",
        },
        context,
    )
    require_per_order_events(events, context)
    validate_columns(trades, {"maker_event_id"}, context)
    delay = pd.Timedelta(max_delay)
    if delay < pd.Timedelta(0):
        raise ConfigError(f"{context}: max_delay must not be negative.")

    visible = events[events["id"] != HIDDEN_ORDER_ID]
    visible = visible.sort_values(time_order_keys(visible), kind="stable")
    filled_out = _filled_out(visible, trades)
    created = visible.loc[
        visible["action"] == "created",
        ["event_id", "id", "timestamp", "price", "volume", "direction"],
    ]
    links = _refill_links(filled_out, created, delay)
    icebergs, slices = _build_detection(visible, links) if links else _empty_detection()
    return icebergs, slices, delay, len(filled_out)


def _filled_out(visible: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Each order's last maker fill, where that fill left nothing outstanding."""
    maker_ids = pd.to_numeric(trades["maker_event_id"], errors="coerce").dropna()
    makers = visible[visible["event_id"].isin(maker_ids.astype("int64"))]
    last = makers.drop_duplicates("id", keep="last")
    emptied = (last["action"] == "deleted") | (last["volume"] == 0)
    return last.loc[emptied, ["event_id", "id", "timestamp", "price", "direction"]]


def _refill_links(
    filled_out: pd.DataFrame, created: pd.DataFrame, delay: pd.Timedelta
) -> list[tuple[_OrderId, _OrderId, pd.Timedelta]]:
    """Return ``(old_id, new_id, delay)`` for every refill found.

    A backward as-of join first keeps only the new orders placed within
    *delay* of some filled-out slice at their price level, so the matching
    loop walks a small fraction of the ``created`` rows.
    """
    if filled_out.empty or created.empty:
        return []
    keys = ["direction", "price"]
    near = pd.merge_asof(
        created.sort_values("timestamp", kind="stable"),
        filled_out[[*keys, "timestamp"]]
        .rename(columns={"timestamp": "filled_at"})
        .assign(timestamp=lambda f: f["filled_at"])
        .sort_values("timestamp", kind="stable"),
        on="timestamp",
        by=keys,
        direction="backward",
        tolerance=delay,
    )
    candidates = created[
        created["event_id"].isin(near.loc[near["filled_at"].notna(), "event_id"])
    ]
    if candidates.empty:
        return []

    # One timeline per price level: filled-out slices and new orders, in time
    # order with event_id breaking ties, so a new order is only ever matched
    # to a slice filled before it.
    timeline = pd.concat(
        [
            filled_out.assign(kind=0, size=-1),
            candidates.drop(columns="volume").assign(kind=1, size=candidates["volume"]),
        ]
    )
    peaks = created.drop_duplicates("id").set_index("id")["volume"]

    links: list[tuple[_OrderId, _OrderId, pd.Timedelta]] = []
    for _, level in timeline.sort_values(
        ["timestamp", "event_id"], kind="stable"
    ).groupby(keys, observed=True, sort=False):
        pending: deque[tuple[pd.Timestamp, _OrderId, float]] = deque()
        for ts, oid, kind, size in zip(
            level["timestamp"], level["id"], level["kind"], level["size"]
        ):
            if kind == 0:
                pending.append((ts, oid, float(peaks.get(oid, np.nan))))
                continue
            while pending and ts - pending[0][0] > delay:
                pending.popleft()
            if not pending:
                continue
            match = next((p for p in pending if p[2] == size), pending[0])
            pending.remove(match)
            links.append((match[1], oid, ts - match[0]))
    return links


def _build_detection(
    visible: pd.DataFrame, links: list[tuple[_OrderId, _OrderId, pd.Timedelta]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chain refill links into icebergs and summarise each one."""
    successor = {old: (new, wait) for old, new, wait in links}
    has_parent = {new for _, new, _ in links}
    heads = [old for old, _, _ in links if old not in has_parent]

    per_order = visible.groupby("id", sort=False).agg(
        first_ts=("timestamp", "first"),
        last_ts=("timestamp", "last"),
        fill=("fill", "sum"),
        direction=("direction", "first"),
        price=("price", "first"),
    )
    created = visible[visible["action"] == "created"].drop_duplicates("id")
    displayed = created.set_index("id")["volume"]

    rows = []
    for head in heads:
        chain, waits = [head], [np.nan]
        while chain[-1] in successor:
            new, wait = successor[chain[-1]]
            chain.append(new)
            waits.append(wait.total_seconds())
        rows.append((chain, waits))
    first_seen = per_order["first_ts"].to_dict()
    rows.sort(key=lambda r: first_seen[r[0][0]])

    slice_rows = []
    for number, (chain, waits) in enumerate(rows, start=1):
        for position, (oid, wait) in enumerate(zip(chain, waits), start=1):
            slice_rows.append(
                {
                    "iceberg": number,
                    "slice": position,
                    "id": oid,
                    "timestamp": per_order.at[oid, "first_ts"],
                    "volume": displayed.get(oid, pd.NA),
                    "fill": per_order.at[oid, "fill"],
                    "delay_s": wait,
                }
            )
    slices = pd.DataFrame(slice_rows, columns=_SLICE_COLUMNS)
    # Nullable, for a first slice with no known size.  Integer lots stay
    # integers; float sizes (a result already in display units) stay floats.
    size_dtype = (
        "Int64" if pd.api.types.is_integer_dtype(visible["volume"]) else "Float64"
    )
    slices["volume"] = slices["volume"].astype(size_dtype)
    slices["timestamp"] = slices["timestamp"].astype(visible["timestamp"].dtype)

    by_iceberg = slices.groupby("iceberg", sort=True)
    same_size = by_iceberg["volume"].apply(
        lambda v: int((v.iloc[1:].to_numpy() == v.iloc[:-1].to_numpy()).sum())
    )
    heads_ordered = [chain[0] for chain, _ in rows]
    tails = [chain[-1] for chain, _ in rows]
    icebergs = pd.DataFrame(
        {
            "iceberg": np.arange(1, len(rows) + 1),
            "direction": per_order.loc[heads_ordered, "direction"].to_numpy(),
            "price": per_order.loc[heads_ordered, "price"].to_numpy(),
            "timestamp_start": by_iceberg["timestamp"].first().to_numpy(),
            "timestamp_end": per_order.loc[tails, "last_ts"].to_numpy(),
            "slices": by_iceberg.size().to_numpy(),
            "refills": by_iceberg.size().to_numpy() - 1,
            "same_size_refills": same_size.to_numpy(),
            # The first slice's own size, not ``first()``: a first slice with
            # no ``created`` row has no known peak, and ``first()`` skips NA.
            "peak": slices.loc[slices["slice"] == 1, "volume"].to_numpy(),
            "executed": by_iceberg["fill"].sum().to_numpy(),
            "median_delay_s": by_iceberg["delay_s"].median().to_numpy(),
        }
    )
    icebergs["direction"] = icebergs["direction"].astype(visible["direction"].dtype)
    for column in ("timestamp_start", "timestamp_end"):
        icebergs[column] = icebergs[column].astype(visible["timestamp"].dtype)
    icebergs["peak"] = icebergs["peak"].astype(size_dtype)
    icebergs["confidence"] = pd.Categorical(
        np.select(
            [
                (icebergs["refills"] >= 2)
                & (icebergs["same_size_refills"] == icebergs["refills"]),
                icebergs["same_size_refills"] >= 1,
            ],
            ["high", "medium"],
            default="low",
        ),
        dtype=_CONFIDENCE,
    )
    return icebergs[_ICEBERG_COLUMNS], slices


def _empty_detection() -> tuple[pd.DataFrame, pd.DataFrame]:
    icebergs = pd.DataFrame(columns=_ICEBERG_COLUMNS)
    icebergs["confidence"] = icebergs["confidence"].astype(_CONFIDENCE)
    return icebergs, pd.DataFrame(columns=_SLICE_COLUMNS)


def hidden_trades(
    events: pd.DataFrame, trades: pd.DataFrame, quotes: pd.DataFrame
) -> HiddenTradesResult:
    """Find the trades that printed strictly inside the visible spread.

    Each trade is compared with the spread its maker's fill arrived into: the
    last quote strictly before the maker event, in the canonical event order
    (:func:`~ob_analytics.trade_sign.quote_before`).  The maker event is used
    rather than the trade's own timestamp because some feeds report the fill
    on the order stream before the trade print arrives, and by the print the
    maker has already left the book.  The quote written by the fill itself, or
    by a later event at the same instant, does not count, so a sweep that
    empties a price level does not make its own later prints look inside the
    spread.  A trade with no maker event is read against the last quote
    strictly before its own timestamp.

    A trade is kept when that spread can be read
    (:func:`~ob_analytics.depth.readable_quotes`: both sides present and not
    crossed) and ``best_bid_price < price < best_ask_price``.  An older spread
    is not used in place of an unreadable one, because it no longer stood.
    The depth summary holds visible orders only, so such a trade executed
    against an order the book did not show.  A hidden order resting at or
    behind the touch is missed: its trades print at a visible price.

    Parameters
    ----------
    events : pandas.DataFrame
        L3 events with ``event_id`` and ``timestamp``.
    trades : pandas.DataFrame
        Trades with ``timestamp``, ``price`` and ``maker_event_id``.
    quotes : pandas.DataFrame
        The best bid and ask over time, such as the run's depth summary, with
        ``timestamp``, ``best_bid_price`` and ``best_ask_price``.  An
        ``event_id`` column orders rows that share a timestamp.

    Returns
    -------
    HiddenTradesResult
        Its ``table`` holds the matching rows of *trades*, index kept, with
        the standing ``best_bid_price`` and ``best_ask_price`` added, in the
        dtype of *quotes* (integer ticks on the canonical schema).  Its
        ``n_trades`` says how many trades were read and ``n_readable`` how
        many of them had a readable spread to compare with, so
        ``len(result.table) / result.n_readable`` is the share that printed
        inside the spread.

    Raises
    ------
    ConfigError
        If a required column is missing, or *events* has no rows: an L2 run
        has no per-order events, and an empty answer would read as "no
        hidden liquidity".
    """
    validate_columns(events, {"event_id", "timestamp"}, "hidden_trades")
    require_per_order_events(events, "hidden_trades")
    validate_columns(trades, {"timestamp", "price", "maker_event_id"}, "hidden_trades")
    validate_columns(
        quotes,
        {"timestamp", "best_bid_price", "best_ask_price"},
        "hidden_trades",
    )
    unique_events = events.drop_duplicates("event_id")
    maker = pd.to_numeric(trades["maker_event_id"], errors="coerce").astype("float64")
    pos = pd.Index(unique_events["event_id"]).get_indexer(pd.Index(maker))
    known = pos >= 0
    at = trades["timestamp"].copy()
    at.iloc[np.flatnonzero(known)] = unique_events["timestamp"].to_numpy()[pos[known]]
    # A trade read at its maker event carries that event's id, which places it
    # among the quotes of its instant; one with no known maker carries none.
    arrivals = pd.DataFrame(
        # ``.array`` keeps the tz-aware dtype; ``to_numpy()`` would give an
        # object array.
        {"timestamp": at.array, "event_id": np.where(known, maker, np.nan)}
    )

    keys = time_order_keys(quotes)
    touch = quotes[[*keys, "best_bid_price", "best_ask_price"]].reset_index(drop=True)
    standing = quote_before(arrivals, touch)
    # A trade with no quote before it, or an unreadable one, has no spread:
    # NaN compares False.
    readable = np.zeros(len(touch), dtype=bool)
    readable[readable_quotes(touch).index.to_numpy()] = True
    found = standing >= 0
    found[found] = readable[standing[found]]
    bid = np.full(len(trades), np.nan)
    ask = np.full(len(trades), np.nan)
    bid[found] = touch["best_bid_price"].to_numpy(dtype="float64")[standing[found]]
    ask[found] = touch["best_ask_price"].to_numpy(dtype="float64")[standing[found]]
    price = trades["price"].to_numpy(dtype="float64")
    inside = (bid < price) & (price < ask)
    out = trades.iloc[np.flatnonzero(inside)].copy()
    # Cast back to the quotes' own dtype rather than hardcoding int64: the
    # canonical schema carries integer ticks, but a caller already holding
    # display-unit floats (or any other future price representation) gets its
    # own dtype back, not a silently truncated one.
    out["best_bid_price"] = bid[inside]
    out["best_ask_price"] = ask[inside]
    out = out.astype(quotes[["best_bid_price", "best_ask_price"]].dtypes.to_dict())
    return HiddenTradesResult(out, len(trades), int(found.sum()))
