"""Format-agnostic analytics on a run's frames.

Order aggressiveness, trade impacts, maker resting times, cancelled orders,
event rates, time-of-day profiles and order type classification.  They work
on the outputs of any pipeline run, whatever the source format.  The book and
lifecycle frames are in :mod:`ob_analytics.book`; the data-quality checks are
in :mod:`ob_analytics.quality`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from ob_analytics._utils import (
    fixed_window,
    has_takers,
    price_scale,
    require_per_order_events,
    size_scale,
    taker_codes,
    to_utc_ns,
    validate_non_empty,
    window_start,
)
from ob_analytics._warnings import warn_at_caller
from ob_analytics.book import order_lifecycles
from ob_analytics.exceptions import ConfigError
from ob_analytics.schemas import (
    ORDER_TYPE_DTYPE,
    validate_columns,
)
from ob_analytics.trade_sign import (
    mid_before,
    prevailing_mid,
    quote_before,
    resolve_direction,
)

__all__ = [
    "cancelled_orders",
    "event_rate",
    "maker_resting_times",
    "mid_response",
    "order_aggressiveness",
    "set_order_types",
    "time_of_day_profile",
    "trade_impacts",
]


def _event_diff_bps(
    orders: pd.DataFrame,
    standing: np.ndarray,
    quotes: pd.DataFrame,
    direction: int,
) -> pd.DataFrame:
    """Per-order aggressiveness in BPS vs the best price standing before it.

    *standing* is :func:`~ob_analytics.trade_sign.quote_before` for *orders*.
    *direction* is ``1`` for bids, ``-1`` for asks. Helper for
    :func:`order_aggressiveness`.
    """
    side = "bid" if direction == 1 else "ask"
    best_price_col = f"best_{side}_price"
    has_quote = (orders["direction"] == side).to_numpy() & (standing >= 0)
    merged = orders[has_quote]
    best = quotes[best_price_col].iloc[standing[has_quote]].set_axis(merged.index)

    diff_price = direction * (merged["price"] - best)
    # A distance from the touch has no meaning when the touch is not a
    # tradeable price, and dividing by it yields a signed infinity that then
    # travels through every downstream mean.  The bundled Bitstamp snapshot
    # carries orders priced at zero (``audit`` reports them as
    # ``nonpositive_price``), and the depth summary can report one of them as
    # the best when it is the more recently updated of two crossed levels, so
    # this is reachable on real data.
    best = best.where(best > 0)
    diff_bps = 10000 * diff_price / best
    return pd.DataFrame({"event_id": merged["event_id"], "diff_bps": diff_bps})


def order_aggressiveness(events: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """Calculate order aggressiveness with respect to the best bid or ask in BPS.

    Each new limit order is measured against the best price on its own side of
    the book as it stood just before the order arrived: the last
    row of *quotes* strictly earlier in the canonical event order
    (:func:`~ob_analytics.schemas.time_order_keys` -- ``timestamp``, then
    ``event_id`` between rows at the same instant), found by
    :func:`~ob_analytics.trade_sign.quote_before`.  A positive value means the
    order improved on that price, a negative one sat behind it.

    Parameters
    ----------
    events : pandas.DataFrame
        The events DataFrame (must contain ``direction``, ``action``, ``type``,
        ``timestamp``, ``event_id``, ``price`` columns).
    quotes : pandas.DataFrame
        The best bid and ask over time, such as the run's depth summary.  It
        must have ``timestamp``, ``best_bid_price`` and ``best_ask_price``; an
        ``event_id`` column orders rows that share a timestamp.

    Returns
    -------
    pandas.DataFrame
        The events DataFrame with an added ``aggressiveness_bps`` column.
    """
    validate_columns(
        events,
        {"direction", "action", "type", "timestamp", "event_id", "price"},
        "order_aggressiveness(events)",
    )
    validate_columns(
        quotes,
        {"timestamp"},
        "order_aggressiveness(quotes)",
    )
    require_per_order_events(events, "order_aggressiveness")

    orders = events[
        (events["action"] != "changed")
        & events["type"].isin(["cancelled-limit", "resting-limit"])
    ]
    missing = ~orders["timestamp"].isin(quotes["timestamp"])
    if missing.any():
        logger.debug(
            "order_aggressiveness: {}/{} order timestamps not in "
            "the quotes (each is read against the last earlier row)",
            missing.sum(),
            len(orders),
        )
    standing = quote_before(orders, quotes)
    bid_diff = _event_diff_bps(orders, standing, quotes, 1)
    ask_diff = _event_diff_bps(orders, standing, quotes, -1)
    # Work on a copy: the caller's frame must not grow columns as a side
    # effect (the merges below already produce new frames).
    events = events.copy()
    events["aggressiveness_bps"] = np.nan

    if not bid_diff.empty:
        events = pd.merge(events, bid_diff, on="event_id", how="left")
        events["aggressiveness_bps"] = events["aggressiveness_bps"].fillna(
            events["diff_bps"]
        )
        events = events.drop(columns=["diff_bps"])

    if not ask_diff.empty:
        events = pd.merge(events, ask_diff, on="event_id", how="left")
        events["aggressiveness_bps"] = events["aggressiveness_bps"].fillna(
            events["diff_bps"]
        )
        events = events.drop(columns=["diff_bps"])

    return events


def trade_impacts(trades: pd.DataFrame) -> pd.DataFrame:
    """Generate a DataFrame containing order book impact summaries.

    Aggregates trade records by taker order ID to summarise how each
    aggressive order swept through the book (price range, number of fills,
    total volume, VWAP, duration).

    Parameters
    ----------
    trades : pandas.DataFrame
        The trades DataFrame (must contain ``taker``, ``price``, ``volume``,
        ``timestamp``, ``direction`` columns).

    Returns
    -------
    pandas.DataFrame
        One row per taker order, with columns ``id`` (the taker's order id),
        ``low`` and ``high`` (its lowest and highest fill price), ``vwap``,
        ``n_trades`` (how many fills), ``volume``, ``timestamp_start`` and
        ``timestamp_end`` (its first and last fill), and ``direction``.  The
        price-valued columns (``low``, ``high``, ``vwap``) are in the quote
        currency and ``volume`` in the instrument's own units, whether the
        trades hold integer ticks and lots (with ``tick_size`` and
        ``lot_size`` on the frame's ``attrs``, as on a pipeline result) or
        display prices and sizes.

    Raises
    ------
    ConfigError
        If a required column is missing, or the prices or sizes are integers
        and the frame carries no ``tick_size`` or ``lot_size``.
        Also if *trades* is empty.
    """
    validate_columns(
        trades,
        {"taker", "price", "volume", "timestamp", "direction"},
        "trade_impacts",
    )
    validate_non_empty(trades, "trade_impacts")

    price = trades["price"].to_numpy(dtype=np.float64) / price_scale(
        trades, "trade_impacts"
    )
    volume = trades["volume"].to_numpy(dtype=np.float64) / size_scale(
        trades, "trade_impacts"
    )
    trades_pv = trades.assign(_price=price, _volume=volume, _pv=price * volume)
    impacts = (
        trades_pv.groupby("taker")
        .agg(
            id=("taker", "last"),
            low=("_price", "min"),
            high=("_price", "max"),
            n_trades=("taker", "size"),
            volume=("_volume", "sum"),
            timestamp_start=("timestamp", "min"),
            timestamp_end=("timestamp", "max"),
            direction=("direction", "last"),
            pv_sum=("_pv", "sum"),
        )
        .reset_index(drop=True)
    )
    impacts["vwap"] = impacts["pv_sum"] / impacts["volume"]
    cols = [
        "id",
        "low",
        "high",
        "vwap",
        "n_trades",
        "volume",
        "timestamp_start",
        "timestamp_end",
        "direction",
    ]
    return impacts[cols]


_MID_RESPONSE_HORIZONS: tuple[str, ...] = ("100ms", "1s", "5s", "30s", "1min")
"""The default waits after a trade at which :func:`mid_response` reads the mid."""


def mid_response(
    trades: pd.DataFrame,
    quotes: pd.DataFrame,
    *,
    horizons: str | pd.Timedelta | Sequence[str | pd.Timedelta] = (
        _MID_RESPONSE_HORIZONS
    ),
) -> pd.DataFrame:
    """Measure how far the mid price moved after buys and after sells, on average.

    For each trade, the move is the mid one horizon after the trade minus
    the mid of the quote the trade arrived into.  The moves are averaged
    over the buys and over the sells apart, at each horizon.  The move is
    not signed by side: on most markets it is up after a buy and down after
    a sell.

    When the trades name their taker orders (a ``taker`` column, as on a
    per-order run), the fills of one taker order count as one, at its first
    fill: they are grouped by :func:`trade_impacts`.  So an order that swept
    several price levels is not counted once per level.  A trade whose taker
    is not known counts as an order of its own.  When no trade names its
    taker, each trade counts on its own.  A trade with no aggressor side has one
    inferred, as :func:`~ob_analytics.cost.transaction_costs` does: by
    Lee-Ready against *quotes*.

    The mids are read as :func:`~ob_analytics.cost.transaction_costs` reads
    them.  The mid before is that of the last readable quote strictly before
    the trade (:func:`~ob_analytics.trade_sign.mid_before`).  The mid after
    is the one standing at the trade's time plus the horizon, that instant
    included (:func:`~ob_analytics.trade_sign.prevailing_mid`).  A trade
    with no quote before it, or whose horizon runs past the last quote, is
    left out at that horizon.

    Parameters
    ----------
    trades : pandas.DataFrame
        Trades with ``timestamp`` and ``price``, and ``direction`` (the
        taker side, ``"buy"`` or ``"sell"``) when the feed gives it.  Trades
        that name their taker orders also need ``volume``, which
        :func:`trade_impacts` reads.
    quotes : pandas.DataFrame
        Quote frame with ``timestamp`` and a mid or a best bid and ask, such
        as a pipeline ``depth_summary``.
    horizons : str, pandas.Timedelta or a sequence of them, optional
        The waits after each trade, each a fixed positive duration.  Default
        100 ms, 1 s, 5 s, 30 s and 1 min.

    Returns
    -------
    pandas.DataFrame
        One row per horizon and side, horizons in increasing order and buys
        before sells: ``horizon`` (a timedelta), ``direction`` (``"buy"`` or
        ``"sell"``), ``n_trades`` (the trades measured), ``n_takers`` (the
        taker orders measured, only when the trades name them),
        ``mid_move`` (the mean move, in the quote currency),
        ``mid_move_bps`` (the mean move in basis points of the mid before)
        and ``mid_move_bps_sem`` (the standard error of that mean).  A side
        with nothing measured at a horizon has counts of 0 and ``NaN``
        means.  The means are over taker orders when there is ``n_takers``,
        and over trades otherwise.

    Raises
    ------
    ConfigError
        If a required column is missing, *trades* is empty, a horizon is not
        a positive fixed duration, or the prices are integers and the frame
        carries no ``tick_size``.

    Examples
    --------
    >>> from ob_analytics import Pipeline, mid_response, sample_csv_path
    >>> result = Pipeline().run(sample_csv_path())
    >>> moves = mid_response(result.trades, result.depth_summary)
    >>> moves.columns.tolist()
    ['horizon', 'direction', 'n_trades', 'n_takers', 'mid_move', 'mid_move_bps', 'mid_move_bps_sem']
    """
    from ob_analytics.cost import _quote_price_scale

    validate_columns(trades, {"timestamp", "price"}, "mid_response")
    validate_non_empty(trades, "mid_response")
    validate_columns(quotes, {"timestamp"}, "mid_response(quotes)")
    if isinstance(horizons, str) or not isinstance(horizons, Sequence):
        horizons = (horizons,)
    steps = sorted({fixed_window(h, "mid_response: horizon") for h in horizons})
    if not steps:
        raise ConfigError("mid_response: horizons must name at least one wait.")
    signed = resolve_direction(
        trades, sign_method=None, quotes=quotes, context="mid_response"
    )
    per_taker = has_takers(signed)
    if per_taker:
        validate_columns(signed, {"volume"}, "mid_response")
        impacts = trade_impacts(signed.assign(taker=taker_codes(signed["taker"])))
        when = impacts["timestamp_start"]
        side = impacts["direction"].astype(str)
        fills = impacts["n_trades"].to_numpy(dtype=np.int64)
    else:
        when = signed["timestamp"]
        side = signed["direction"].astype(str)
        fills = np.ones(len(signed), dtype=np.int64)
    order = np.argsort(when.to_numpy(), kind="stable")
    when = when.iloc[order].reset_index(drop=True)
    side = side.iloc[order].to_numpy()
    fills = fills[order]
    scale = _quote_price_scale(quotes, None, "mid_response(quotes)")
    before = mid_before(
        pd.DataFrame({"timestamp": when}), quotes, context="mid_response"
    )
    before = before / scale
    rows = []
    for step in steps:
        after = prevailing_mid(
            (when + step).to_numpy(),
            quotes,
            context="mid_response",
            require_covered=True,
        )
        move = after / scale - before
        with np.errstate(invalid="ignore", divide="ignore"):
            bps = np.where(before > 0, 10_000.0 * move / before, np.nan)
        for direction in ("buy", "sell"):
            keep = (side == direction) & np.isfinite(bps)
            n = int(keep.sum())
            sem = float(np.std(bps[keep], ddof=1) / np.sqrt(n)) if n > 1 else np.nan
            counts = {"n_trades": int(fills[keep].sum())}
            if per_taker:
                counts["n_takers"] = n
            rows.append(
                {
                    "horizon": step,
                    "direction": direction,
                    **counts,
                    "mid_move": float(move[keep].mean()) if n else np.nan,
                    "mid_move_bps": float(bps[keep].mean()) if n else np.nan,
                    "mid_move_bps_sem": sem,
                }
            )
    out = pd.DataFrame(rows)
    out["horizon"] = pd.to_timedelta(out["horizon"])
    return out


def maker_resting_times(events: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Return how long the maker order behind each trade had rested in the book.

    Each trade is matched to its maker order through ``maker_event_id``, and
    the maker's placement time is the earliest ``created`` row of that order.

    Parameters
    ----------
    events : pandas.DataFrame
        Events with ``event_id``, ``id``, ``action`` and ``timestamp``.
    trades : pandas.DataFrame
        Trades with ``timestamp``, ``price``, ``volume``, ``direction`` and
        ``maker_event_id``.

    Returns
    -------
    pandas.DataFrame
        One row per trade, in the order of *trades*, with columns
        ``timestamp``, ``price`` (in the quote currency), ``volume`` (in the
        instrument's units), ``direction`` (the aggressor's side),
        ``maker_event_id``, ``id`` (the maker's order id), ``created_ts`` (when
        the maker order was placed) and ``resting_s`` (seconds from placement
        to the trade).  A trade whose maker order has no ``created`` row, such
        as an order from the book that was there before the data starts, is
        left out.

    Raises
    ------
    ConfigError
        If a required column is missing, *events* has no rows (an L2 run has
        no per-order events), or the prices or sizes are integers and *trades*
        carries no ``tick_size`` or ``lot_size``.
    """
    validate_columns(
        events, {"event_id", "id", "action", "timestamp"}, "maker_resting_times"
    )
    validate_columns(
        trades,
        {"timestamp", "price", "volume", "direction", "maker_event_id"},
        "maker_resting_times",
    )
    require_per_order_events(events, "maker_resting_times")
    tr = trades[["timestamp", "price", "volume", "direction", "maker_event_id"]]
    tr = tr.assign(
        price=tr["price"].to_numpy(dtype=np.float64)
        / price_scale(trades, "maker_resting_times"),
        volume=tr["volume"].to_numpy(dtype=np.float64)
        / size_scale(trades, "maker_resting_times"),
    )
    created_ts = (
        events[events["action"] == "created"]
        .groupby("id")["timestamp"]
        .min()
        .rename("created_ts")
    )
    makers = events[["event_id", "id"]].rename(columns={"event_id": "maker_event_id"})
    rested = tr.merge(makers, on="maker_event_id", how="inner").merge(
        created_ts, on="id", how="inner"
    )
    rested["resting_s"] = (
        rested["timestamp"] - rested["created_ts"]
    ).dt.total_seconds()
    return rested


def cancelled_orders(
    events: pd.DataFrame, *, lifecycles: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Return each cancelled order's age and distance from the touch.

    A cancelled order here is a *cancelled-limit* order (see
    :func:`set_order_types`): placed, then deleted with the size it came with,
    with no fill or change in between.  Its placement and its end are read
    from :func:`~ob_analytics.book.order_lifecycles`.

    Parameters
    ----------
    events : pandas.DataFrame
        Events with the columns :func:`~ob_analytics.book.order_lifecycles`
        needs, the ``type`` column of :func:`set_order_types` and the
        ``aggressiveness_bps`` column of :func:`order_aggressiveness`.
    lifecycles : pandas.DataFrame, optional
        ``order_lifecycles(events)``, when you already have it (for example
        from :meth:`~ob_analytics.pipeline.PipelineResult.lifecycles`).
        ``None`` (the default) builds it from *events*.

    Returns
    -------
    pandas.DataFrame
        One row per cancelled order, in placement order, with columns ``id``,
        ``direction``, ``price`` (in the quote currency), ``volume`` (the size
        cancelled, in the instrument's units), ``placed_ts``, ``timestamp``
        (when it was cancelled), ``age_s`` (seconds from placement to
        cancellation) and ``distance_bps`` (how far the order was placed from
        the best price on its own side, in basis points, with the sign of
        :func:`order_aggressiveness`: positive when the order improved on that
        price, negative when it sat behind it, and ``NaN`` when there was no
        best price to measure from).

    Raises
    ------
    ConfigError
        If a required column is missing, or the prices or sizes are integers
        and *events* carries no ``tick_size`` or ``lot_size``.
    """
    validate_columns(events, {"type", "aggressiveness_bps"}, "cancelled_orders")
    if lifecycles is None:
        lifecycles = order_lifecycles(events)
    cancelled = lifecycles[
        (lifecycles["type"] == "cancelled-limit")
        & (lifecycles["outcome"] == "cancelled")
    ]
    return pd.DataFrame(
        {
            "id": cancelled["id"],
            "direction": cancelled["direction"],
            "price": cancelled["price"].to_numpy(dtype=np.float64)
            / price_scale(events, "cancelled_orders"),
            "volume": cancelled["placed_vol"].to_numpy(dtype=np.float64)
            / size_scale(events, "cancelled_orders"),
            "placed_ts": cancelled["placed_ts"],
            "timestamp": cancelled["end_ts"],
            "age_s": (cancelled["end_ts"] - cancelled["placed_ts"]).dt.total_seconds(),
            "distance_bps": cancelled["aggressiveness_bps"],
        }
    ).reset_index(drop=True)


_EVENT_ACTIONS = ("created", "changed", "deleted")
"""The actions :func:`event_rate` counts, each in a column of its own."""


def event_rate(
    events: pd.DataFrame, *, window: str | pd.Timedelta = "1s"
) -> pd.DataFrame:
    """Count the events in each time window: how fast the book changed.

    Each window counts its events by ``action``.  Every window from the one
    that holds the first event to the one that holds the last is returned,
    so a quiet spell shows as windows with no events.

    The events can be per-order events (an L3 run's ``events``) or the
    changes to each price level of an L2 depth table
    (:func:`~ob_analytics.depth.price_level_changes`), where ``created`` is
    size added to a level and ``deleted`` size removed from it.

    Parameters
    ----------
    events : pandas.DataFrame
        Events with ``timestamp`` and ``action`` (``"created"``,
        ``"changed"`` or ``"deleted"``).
    window : str or pandas.Timedelta, optional
        Length of a window, a fixed duration such as ``"1s"`` or ``"1min"``.
        Windows count from the Unix epoch.  Default ``"1s"``.

    Returns
    -------
    pandas.DataFrame
        One row per window, in time order: ``timestamp`` (the window's
        start), ``created``, ``changed`` and ``deleted`` (the events of each
        action), ``n_events`` (all of them) and ``events_per_second``
        (``n_events`` divided by the window's length in seconds).  An empty
        frame with these columns when *events* is empty.

    Raises
    ------
    ConfigError
        If a required column is missing, or *window* is not a fixed duration.
    """
    validate_columns(events, {"timestamp", "action"}, "event_rate")
    step = fixed_window(window, "event_rate: window")
    columns = ["timestamp", *_EVENT_ACTIONS, "n_events", "events_per_second"]
    if events.empty:
        return pd.DataFrame(
            {
                "timestamp": events["timestamp"].iloc[:0],
                **{name: pd.Series(dtype="int64") for name in columns[1:-1]},
                "events_per_second": pd.Series(dtype="float64"),
            }
        )
    starts = pd.DatetimeIndex(
        window_start(events["timestamp"], step, "event_rate: window")
    )
    first = starts.min()
    slot = np.asarray((starts - first) // step, dtype=np.int64)
    count = int(slot.max()) + 1
    action = events["action"].astype(str).to_numpy()
    out = pd.DataFrame({"timestamp": pd.date_range(first, periods=count, freq=step)})
    for name in _EVENT_ACTIONS:
        out[name] = np.bincount(slot[action == name], minlength=count)
    out["n_events"] = np.bincount(slot, minlength=count)
    out["events_per_second"] = out["n_events"] / step.total_seconds()
    return out


_PROFILE_MEASURES = ("spread", "volume", "event_rate")
"""The measures :func:`time_of_day_profile` returns, in the order it returns them."""

_PROFILE_COLUMNS = (
    "measure",
    "time_of_day",
    "n_days",
    "median",
    "q25",
    "q75",
    "min",
    "max",
)


def _profile_zone(tz: str) -> str:
    """*tz*, checked to be a time zone pandas can convert to."""
    try:
        pd.Timestamp(0, tz="UTC").tz_convert(tz)
    except (KeyError, ValueError, TypeError) as exc:
        raise ConfigError(
            f"time_of_day_profile: tz {tz!r} is not a time zone; pass an IANA "
            f"name such as 'UTC' or 'America/New_York'."
        ) from exc
    return tz


def _local_days(frame: pd.DataFrame, tz: str) -> Any:
    """*frame* grouped by the calendar day of its ``timestamp`` on the *tz* clock.

    A timestamp without a zone counts as UTC, as everywhere in the package.
    """
    day = (
        to_utc_ns(frame["timestamp"])
        .dt.tz_convert(tz)
        .dt.tz_localize(None)
        .dt.normalize()
    )
    return frame.groupby(day.to_numpy(), sort=True)


def _volume_by_window(trades: pd.DataFrame, step: pd.Timedelta) -> pd.DataFrame:
    """Size traded in each window from the first trade's to the last's, zeros kept."""
    starts = window_start(trades["timestamp"], step, "time_of_day_profile: window")
    summed = trades["volume"].groupby(pd.DatetimeIndex(starts)).sum()
    grid = pd.date_range(summed.index.min(), summed.index.max(), freq=step)
    return pd.DataFrame(
        {"timestamp": grid, "value": summed.reindex(grid, fill_value=0).to_numpy()}
    )


def time_of_day_profile(
    quotes: pd.DataFrame | None = None,
    trades: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    *,
    window: str | pd.Timedelta = "30min",
    tz: str = "UTC",
) -> pd.DataFrame:
    """Profile the spread, the volume and the event rate by time of day.

    Each day of a run is cut into windows of the same length, and each
    window is measured.  The windows that start at the same time of day are
    then compared across the days: the result gives their median, their
    quartiles and their range.  So a run of many days shows when in the day
    the spread is wide, the volume heavy or the book busy, and how much that
    changes from one day to the next.

    The time of day is read on the clock of *tz*, and is **UTC unless tz is
    given**.  The tables hold UTC timestamps.  For an equity run, pass the
    exchange's zone, for example ``"America/New_York"`` for a LOBSTER or
    Nasdaq run.  On the UTC clock the session is shifted by the zone's
    offset, and it moves by an hour at each daylight-saving change, so the
    days do not line up.  A day is a calendar day on the same clock.

    Each table is measured day by day, from its first row of the day to its
    last.  So the night between two sessions of an equity run is not counted
    as a stretch with no trades, while a quiet window within the day counts
    as zero volume and zero events.  A day's first and last windows hold
    only the part of the window the table covers, so a session that opens
    part-way into a window shows a low volume and event rate there.

    Windows are cut on the UTC clock, from the Unix epoch, as everywhere in
    the package, and each is placed by the local time of day it starts at.
    So the window must divide the zone's offset from UTC: ``"1h"`` suits
    New York, while India (UTC+5:30) needs a window that divides 5 h 30 min,
    such as ``"30min"`` or ``"15min"``.  Two
    windows that land on the same time of day of the same day (the repeated
    hour when the clocks go back) are merged: their spreads and event rates
    are averaged and their volumes added.

    Parameters
    ----------
    quotes : pandas.DataFrame, optional
        A depth summary, or any frame with ``timestamp``,
        ``best_bid_price`` and ``best_ask_price``, for the ``spread``
        measure.  Prices may be integer ticks with ``tick_size`` on the
        frame's ``attrs``, or display prices.
    trades : pandas.DataFrame, optional
        Trades with ``timestamp`` and ``volume``, for the ``volume``
        measure.  Sizes may be integer lots with ``lot_size`` on the
        frame's ``attrs``, or display sizes.
    events : pandas.DataFrame, optional
        Events with ``timestamp`` and ``action``, for the ``event_rate``
        measure: an L3 run's ``events``, or the changes to each price level
        of a depth table (:func:`~ob_analytics.depth.price_level_changes`).
    window : str or pandas.Timedelta, optional
        Length of a window, a fixed duration that divides a day into whole
        windows, such as ``"5min"``, ``"30min"`` or ``"1h"``.
        Default ``"30min"``.
    tz : str, optional
        The clock the time of day and the days are read on, an IANA zone
        name.  Default ``"UTC"``.

    Returns
    -------
    pandas.DataFrame
        One row per measure and time of day, measures in the order
        ``spread``, ``volume``, ``event_rate``, each in time-of-day order.
        A table left out or empty gives no rows.  Columns:

        - ``measure``: ``"spread"`` (best ask minus best bid in the quote
          currency, the window's mean weighted by time, from
          :func:`~ob_analytics.depth.quoted_spread`), ``"volume"`` (size
          traded in the window) or ``"event_rate"`` (events per second in
          the window, from :func:`event_rate`).
        - ``time_of_day``: the window's start, as a
          :class:`pandas.Timedelta` from midnight on the *tz* clock.
        - ``n_days``: the days that have a value for this window.
        - ``median``, ``q25``, ``q75``, ``min``, ``max``: the median, the
          25th and 75th percentiles, the smallest and the largest of those
          values.

    Raises
    ------
    ConfigError
        If a required column is missing, *window* is not a fixed duration
        that divides a day and the offset of *tz* from UTC on the run's
        days, *tz* is not a time zone, or a table holds
        integer prices or sizes and carries no ``tick_size`` or
        ``lot_size``.
    """
    from ob_analytics.depth import quoted_spread

    step = fixed_window(window, "time_of_day_profile: window")
    if pd.Timedelta(days=1) % step:
        raise ConfigError(
            f"time_of_day_profile: window {window!r} does not divide a day into "
            f"whole windows; use a length such as '5min', '30min' or '1h'."
        )
    tz = _profile_zone(tz)
    measured: list[tuple[str, pd.DataFrame, Any, str]] = []
    if quotes is not None and not quotes.empty:
        validate_columns(
            quotes,
            {"timestamp", "best_bid_price", "best_ask_price"},
            "time_of_day_profile",
        )
        measured.append(
            (
                "spread",
                quotes,
                lambda day: quoted_spread(day, window=step).rename(
                    columns={"spread": "value"}
                ),
                "mean",
            )
        )
    if trades is not None and not trades.empty:
        validate_columns(trades, {"timestamp", "volume"}, "time_of_day_profile")
        scale = size_scale(trades, "time_of_day_profile")
        sized = trades[["timestamp"]].assign(
            volume=trades["volume"].to_numpy(dtype=np.float64) / scale
        )
        measured.append(
            ("volume", sized, lambda day: _volume_by_window(day, step), "sum")
        )
    if events is not None and not events.empty:
        validate_columns(events, {"timestamp", "action"}, "time_of_day_profile")
        measured.append(
            (
                "event_rate",
                events[["timestamp", "action"]],
                lambda day: event_rate(day, window=step).rename(
                    columns={"events_per_second": "value"}
                ),
                "mean",
            )
        )
    rows = []
    for measure, table, by_window, merge in measured:
        for day, rows_of_day in _local_days(table, tz):
            values = by_window(rows_of_day)
            if values.empty:
                continue
            utc = to_utc_ns(values["timestamp"])
            local = utc.dt.tz_convert(tz).dt.tz_localize(None)
            offset = local - utc.dt.tz_localize(None)
            misfit = offset[offset % step != pd.Timedelta(0)]
            if not misfit.empty:
                minutes = round(misfit.iloc[0] / pd.Timedelta(minutes=1))
                sign = "-" if minutes < 0 else "+"
                hours, rest = divmod(abs(minutes), 60)
                raise ConfigError(
                    f"time_of_day_profile: window {window!r} does not divide the "
                    f"offset of {tz} from UTC ({sign}{hours:02d}:{rest:02d}), so "
                    f"its windows would straddle local midnight; use a window "
                    f"that divides the offset."
                )
            time_of_day = local - local.dt.normalize()
            rows.append(
                pd.DataFrame(
                    {
                        "measure": measure,
                        "day": day,
                        "time_of_day": time_of_day.to_numpy(),
                        "value": values["value"].to_numpy(dtype=np.float64),
                    }
                )
                .groupby(["measure", "day", "time_of_day"], as_index=False)
                .agg(value=("value", merge))
            )
    if not rows:
        return pd.DataFrame(
            {
                "measure": pd.Series(dtype=object),
                "time_of_day": pd.Series(dtype="timedelta64[ns]"),
                "n_days": pd.Series(dtype="int64"),
                **{name: pd.Series(dtype="float64") for name in _PROFILE_COLUMNS[3:]},
            }
        )
    by_time = pd.concat(rows, ignore_index=True).groupby(
        ["measure", "time_of_day"], sort=False
    )["value"]
    out = by_time.agg(
        n_days="count",
        median="median",
        q25=lambda v: v.quantile(0.25),
        q75=lambda v: v.quantile(0.75),
        min="min",
        max="max",
    ).reset_index()
    order = out["measure"].map({name: i for i, name in enumerate(_PROFILE_MEASURES)})
    out = out.assign(_order=order).sort_values(["_order", "time_of_day"])
    return out.drop(columns="_order").reset_index(drop=True)[list(_PROFILE_COLUMNS)]


def set_order_types(events: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Determine limit order types.

    Classifies each order as one of: *market*, *resting-limit*,
    *cancelled-limit*, or *market-limit*, based on how the order interacts
    with the book over its lifetime.

    *market* and *market-limit* mark takers, so they need the trades' taker
    ids.  A feed that shows resting orders only (see
    :class:`~ob_analytics.protocols.TradeAttribution`) has none, and no order
    is labelled either; that is the feed, not a session without market orders.
    LOBSTER fills its taker ids with a guess, so its labels are only as good
    as the guess.

    Parameters
    ----------
    events : pandas.DataFrame
        The limit order events DataFrame.
    trades : pandas.DataFrame
        The executions DataFrame.

    Returns
    -------
    pandas.DataFrame
        The events DataFrame with an updated 'type' column indicating order types.
    """
    validate_columns(
        events,
        {"id", "price", "action", "event_id", "direction"},
        "set_order_types(events)",
    )
    validate_columns(
        trades,
        {"maker_event_id", "taker_event_id"},
        "set_order_types(trades)",
    )
    require_per_order_events(events, "set_order_types")

    facts = _OrderFacts.of(events, _named_event_ids(trades))
    return _with_order_types(events, _order_types(facts, trades))


def _named_event_ids(trades: pd.DataFrame) -> np.ndarray:
    """Return every ``event_id`` a trade names, as maker or as taker."""
    named = pd.concat([trades["maker_event_id"], trades["taker_event_id"]])
    return named.dropna().unique()


@dataclass(frozen=True)
class _OrderFacts:
    """What the order-type rule reads of the events: a few values per order.

    :func:`set_order_types` reads them off a whole run at once.  A windowed run
    reads them one window at a time and writes them to files
    (:class:`~ob_analytics._windows.OrderTypeFiles`), so it holds neither the
    whole run's events nor its facts.  The rule itself is :func:`_order_types`.

    Attributes
    ----------
    ids : pandas.Index
        Every order id seen, once each.
    created, deleted : pandas.DataFrame
        The ``id`` and ``volume`` of each ``created`` and each ``deleted`` row.
    changed : pandas.Index
        The ids with a ``changed`` row, once each.
    named : pandas.DataFrame
        The ``event_id`` and ``id`` of each event a trade names.
    """

    ids: pd.Index
    created: pd.DataFrame
    deleted: pd.DataFrame
    changed: pd.Index
    named: pd.DataFrame

    @classmethod
    def of(cls, events: pd.DataFrame, named_event_ids: Any) -> _OrderFacts:
        """Read the facts off *events*.

        *named_event_ids* are the ``event_id`` values the run's trades name,
        as maker or taker; an event not among them is never read as one.
        """
        action = events["action"]
        return cls(
            ids=pd.Index(events["id"]).unique(),
            created=events.loc[action == "created", ["id", "volume"]],
            deleted=events.loc[action == "deleted", ["id", "volume"]],
            changed=pd.Index(events.loc[action == "changed", "id"]).unique(),
            named=events.loc[
                events["event_id"].isin(named_event_ids), ["event_id", "id"]
            ],
        )


def _order_types(
    facts: _OrderFacts, trades: pd.DataFrame, *, warn: bool = True
) -> pd.Series:
    """Return each order's type, on an index of order ids.

    The rule :func:`set_order_types` applies; see it for what each type means.
    An order whose type the rule cannot tell is ``"unknown"``, and a warning
    gives their number unless *warn* is off.
    """
    created, deleted = facts.created, facts.deleted
    created_ids, deleted_ids = created["id"], deleted["id"]
    changed = facts.changed

    # Created and deleted with no change in between: a cancelled-limit order, when it
    # left with the size it came with.
    created_deleted_ids = created_ids[
        created_ids.isin(deleted_ids) & ~created_ids.isin(changed)
    ]
    cd_created = created[created_ids.isin(created_deleted_ids)]
    cd_deleted = deleted[deleted_ids.isin(created_deleted_ids)]
    cd_merged = cd_created.merge(cd_deleted, on="id", suffixes=("_created", "_deleted"))
    cancelled_ids = cd_merged.loc[
        cd_merged["volume_created"] == cd_merged["volume_deleted"], "id"
    ]
    forever_ids = created_ids[
        ~created_ids.isin(changed) & ~created_ids.isin(deleted_ids)
    ]

    named = facts.named
    maker_ids = pd.Index(
        named.loc[named["event_id"].isin(trades["maker_event_id"].dropna()), "id"]
    )
    taker_ids = pd.Index(
        named.loc[named["event_id"].isin(trades["taker_event_id"].dropna()), "id"]
    )

    ids = facts.ids
    is_maker, is_taker = ids.isin(maker_ids), ids.isin(taker_ids)
    # Taker labels win over resting ones, and a resting label over a flash.
    # An order first seen mid-stream (no created row) is from the book that
    # was already there, or a hidden execution: structurally unclassifiable,
    # so it gets a class of its own instead of "unknown".
    kind = np.select(
        [
            is_taker & ~is_maker,
            is_taker & is_maker,
            ids.isin(forever_ids) | (is_maker & ~is_taker),
            ids.isin(cancelled_ids),
            ~ids.isin(created_ids),
        ],
        ["market", "market-limit", "resting-limit", "cancelled-limit", "pre-existing"],
        default="unknown",
    )
    if warn:
        _warn_on_unknown_orders(int((kind == "unknown").sum()))
    return pd.Series(kind, index=ids, name="type")


def _warn_on_unknown_orders(count: int) -> None:
    """Warn that *count* orders have the type ``"unknown"``, when there are any."""
    if count:
        warn_at_caller(
            f"Could not classify {count} orders; their type is 'unknown'",
        )


def _with_order_types(events: pd.DataFrame, types: pd.Series) -> pd.DataFrame:
    """Return a copy of *events* with each row's order type from *types*.

    *types* is what :func:`_order_types` returns.  The copy keeps the caller's
    frame free of the new column.
    """
    events = events.copy()
    events["type"] = pd.Categorical(
        events["id"].map(types).to_numpy(), dtype=ORDER_TYPE_DTYPE
    )
    return events
