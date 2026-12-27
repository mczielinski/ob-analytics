"""Plot data for the quote faces.

The best bid and ask through time: liquidity at the touch, the spread, the L1
ticker and its cards, the book signals and the price view.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ob_analytics._utils import (
    _UNSET,
    require_per_order_events,
)
from ob_analytics.depth import (
    _readable_mid,
    book_imbalance,
    imbalance_levels,
    micro_price,
)
from ob_analytics.protocols import Level
from ob_analytics.visualization._data_common import (
    _SPREAD_WINDOWS,
    _default_start_end,
    _duration_text,
    _price_step,
    _volume_axis,
    padded_range,
    price_y_range,
    resolve_level,
)
from ob_analytics.visualization._labels import format_number, instant_text
from ob_analytics.visualization._thinning import (
    SERIES_BINS,
    Thinned,
    break_at_gaps,
    join_thinned,
    thin_payload,
    thin_points,
)

AXIS_OUTLIER_FACTOR = 3.0
"""How far the largest value may be above the usual ones and still set the axis.

An axis that starts at zero ends at its largest value, unless that is more
than this many times the 99th percentile.
"""

AXIS_ROOM_OVER_USUAL = 1.25
"""Where an axis cut short ends, as a multiple of the 99th percentile."""


def axis_top(values: np.ndarray) -> tuple[float, int]:
    """Where an axis from zero ends, and how many of *values* lie above that.

    One instant with an empty book, or one very large order, can be a hundred
    times the usual value.  On a linear axis that reaches it, every other
    value is a line on the floor.  So when the largest value is more than
    :data:`AXIS_OUTLIER_FACTOR` times the 99th percentile, the axis ends at
    :data:`AXIS_ROOM_OVER_USUAL` times the 99th percentile, and the face says
    how many values are above it (:func:`_above_axis_notice`).  Otherwise
    the axis ends at the largest value and the count is 0.  The values drawn
    are not changed: a line that goes above the axis leaves the frame.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 0
    largest = float(finite.max())
    usual = float(np.quantile(finite, 0.99))
    if usual <= 0 or largest <= AXIS_OUTLIER_FACTOR * usual:
        return largest, 0
    top = AXIS_ROOM_OVER_USUAL * usual
    return top, int((finite > top).sum())


def _above_axis_notice(top: float, above: int, largest: float, what: str) -> str:
    """The sentence a face shows when its axis ends below its largest value."""
    points = "1 point is" if above == 1 else f"{above:,} points are"
    return (
        f"The axis ends at {format_number(top, 3)}: {points} above it, "
        f"and the largest {what} is {format_number(largest, 3)}."
    )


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


TOUCH_RUG_ROOM = 0.2
"""Room under the bid side of the liquidity-at-the-touch axis, as a share of
the axis above zero.  The event rug is drawn there, clear of the bid line."""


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

    The face draws the ask size above zero and the bid size below it, so the
    two lines do not cross.  ``y_range`` is that axis, with room under the
    bid side for the event rug (:data:`TOUCH_RUG_ROOM`); ``y_ticks`` and
    ``y_tick_text`` label it without a sign.  One very large size does not
    set the axis (:func:`axis_top`); ``notice`` then says where the axis
    ends and how many sizes are above it.

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        The depth summary: ``timestamp``, ``best_bid_vol`` and
        ``best_ask_vol``.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *depth_summary*.
    events : pandas.DataFrame, optional
        The per-order events, for the event rug.  ``None`` (the default) draws
        no rug.
    time_bins : int or None, optional
        The most time steps a long series keeps, 1000 by default.
        ``None`` keeps every row.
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
    payload = thin_payload(payload, time_bins)
    sizes = np.concatenate(
        [
            np.asarray(payload["bid_vol"], dtype=float),
            np.asarray(payload["ask_vol"], dtype=float),
        ]
    )
    top, above = axis_top(sizes)
    payload["notice"] = (
        _above_axis_notice(top, above, float(np.nanmax(sizes)), "size") if above else ""
    )
    payload["y_range"], payload["y_ticks"], payload["y_tick_text"] = None, [], []
    if top > 0:
        room = 1.0 if above else 1.05
        payload["y_range"] = (-top * (1.0 + TOUCH_RUG_ROOM), top * room)
        payload["y_ticks"], payload["y_tick_text"] = _volume_axis(-top, top)
    return payload


def prepare_liquidity_at_touch_l3_data(
    events: pd.DataFrame,
    *,
    side: str = "bid",
    n_time: int = 200,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    max_ranks: int | None = 300,
    both_sides: bool = False,
) -> dict[str, Any]:
    """L3 (MBO) queue composition at the touch: order age by FIFO rank over time.

    The per-order counterpart to the L2 best-size step line: the FIFO queue
    engine (:func:`ob_analytics.queue.queue_age_grid`) snapshots the touch
    queue at *n_time* instants, and each cell is the age of the order at that
    rank -- pale columns are recent churn, dark are sticky liquidity, the front
    (rank 1) is the HFT queue-position frontier.  Visible-only: hidden orders
    and market orders are absent.  *events* must be classified (the ``type``
    column of :func:`~ob_analytics.analytics.set_order_types`) and carry
    ``fill``.  The check for per-order events looks at the whole run, not
    the window: a window with no events gives an empty grid, but a run with
    none is an L2 run, which has no queue to compose.

    A deep queue keeps only its first *max_ranks* ranks, the ones nearest
    the front; ``None`` keeps every rank.  The payload's ``thinned`` says
    how many ranks were kept.

    With *both_sides*, the payload also holds ``opposite``: the same payload
    for the other side of the book, which the face draws in a second panel.

    One order that has rested for hours would set the colour scale and leave
    every other cell pale.  So ``age_top`` is where the scale ends
    (:func:`axis_top`, over both sides when there are two), and a cell above
    it takes the darkest colour.

    Returns ``ages`` (a ``max_rank`` x ``n_time`` array, NaN where the queue is
    short), ``times`` (column timestamps), ``max_rank``, ``side``,
    ``age_top``, ``opposite`` (``None`` without *both_sides*) and ``thinned``.

    Parameters
    ----------
    events : pandas.DataFrame
        The per-order events, classified (see above).
    side : str, optional
        The side whose queue is drawn, ``"bid"`` (the default) or ``"ask"``.
    n_time : int, optional
        The number of instants the queue is read at, 200 by default.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *events*.
    max_ranks : int or None, optional
        The ranks kept, counted from the front, 300 by default.  ``None`` keeps
        every rank.
    both_sides : bool, optional
        Also prepare the other side, for a second panel.  Off by default.
    """
    from ob_analytics.queue import _empty_age_grid, queue_age_grid

    require_per_order_events(events, "queue composition")
    start_time, end_time = _default_start_end(events, start_time, end_time)
    win = events[
        (events["timestamp"] >= start_time) & (events["timestamp"] <= end_time)
    ]
    if win.empty:
        grid = _empty_age_grid()
    else:
        grid = queue_age_grid(win, side=side, n_time=n_time)
    thinned = None
    if max_ranks is not None and len(grid) > max_ranks:
        thinned = Thinned(max_ranks, len(grid), n_time, kind="ranks", what="ranks")
        grid = grid.iloc[:max_ranks]
    payload = {
        "ages": grid.to_numpy(dtype=float),
        "times": grid.columns.to_numpy(),
        "max_rank": len(grid),
        "side": side,
        "opposite": None,
        "thinned": thinned,
    }
    ages = [payload["ages"].ravel()]
    if both_sides:
        payload["opposite"] = prepare_liquidity_at_touch_l3_data(
            events,
            side="ask" if side == "bid" else "bid",
            n_time=n_time,
            start_time=start_time,
            end_time=end_time,
            max_ranks=max_ranks,
        )
        ages.append(payload["opposite"]["ages"].ravel())
    payload["age_top"] = axis_top(np.concatenate(ages))[0]
    if payload["opposite"] is not None:
        payload["opposite"]["age_top"] = payload["age_top"]
    return payload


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
    book) has no mid of either kind, so neither line is drawn there.  A
    readable quote with no size at the touch draws its plain mid in place
    of the microprice.
    Optionally overlays executions (buy/sell dots at trade price) when
    *trades* is given.

    A long series is thinned to *time_bins* time steps by
    :func:`thin_positions`, and of the trades of one side that fall on the
    same spot of the screen the largest is kept (:func:`thin_points`), by
    ``volume`` when the trades have it.  ``None`` keeps every row.  The
    payload's ``thinned`` says how many rows and trades were kept.

    ``y_range`` covers the best bid and the best ask of the window, with
    room above and below (:func:`_with_room`), so that on a book one tick
    wide the quotes and the trades at them are off the frame.

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        The depth summary: ``timestamp`` and the best prices and sizes.
    trades : pandas.DataFrame, optional
        Trades to mark.  ``None`` (the default) marks none.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *depth_summary*.
    level : Level or str, optional
        This plot is drawn at L2 only: leave it out, or pass ``"L2"``.  ``None``
        or ``"L3"`` raises ``ConfigError``.
    time_bins : int or None, optional
        The most time steps a long series keeps, 1000 by default.
        ``None`` keeps every row.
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
    micro = micro_price(win).to_numpy(dtype=float)
    micro = np.where(np.isnan(micro), mid, micro)

    out_trades, trades_thinned = None, None
    if trades is not None and not trades.empty:
        size = "volume" if "volume" in trades.columns else "price"
        out_trades, trades_thinned = thin_points(
            trades.loc[
                (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time),
                list(dict.fromkeys(["timestamp", "price", size, "direction"])),
            ],
            y="price",
            by=["direction"],
            size=size,
            bins=time_bins,
            what="trades",
        )

    payload = {
        "timestamp": win["timestamp"].reset_index(drop=True),
        "best_bid_price": bid,
        "best_ask_price": ask,
        "mid": mid,
        "microprice": micro,
        "trades": out_trades,
        "y_range": _with_room(
            price_y_range(win["best_bid_price"], win["best_ask_price"]),
            _price_step(win["best_bid_price"], win["best_ask_price"]),
        ),
    }
    payload = thin_payload(payload, time_bins)
    payload["thinned"] = join_thinned(payload["thinned"], trades_thinned)
    return payload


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

    Where the depth summary has no row for much longer than usual, as while
    a market is closed, the line and the band stop at the last quote before
    the gap and start again after it (:func:`break_at_gaps`).  In the gap
    ``spread`` is missing and the band has no height: a filled band cannot
    hold a missing value in every backend.

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        The depth summary: ``timestamp`` and the best prices.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *depth_summary*.
    level : Level or str, optional
        This plot is drawn at L2 only: leave it out, or pass ``"L2"``.  ``None``
        or ``"L3"`` raises ``ConfigError``.
    time_bins : int or None, optional
        The most points a busy window is drawn with, 1000 by default.  ``None`` draws every quote.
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
                f"Mean per {_duration_text(step)}, weighted by time. "
                "The band is its range."
            ),
        )
    windowed_keys = [] if payload["window"] is None else ["spread_min", "spread_max"]
    lines = break_at_gaps(
        pd.DataFrame(
            {key: payload[key] for key in ("timestamp", "spread", *windowed_keys)}
        ),
        clock=win["timestamp"],
        held=payload["window"] is None,
        window=payload["window"],
    )
    payload["timestamp"] = lines["timestamp"]
    payload["spread"] = lines["spread"].to_numpy(dtype=float)
    payload.update({key: lines[key].fillna(0.0).to_numpy() for key in windowed_keys})
    highest = payload["spread_max"]
    drawn = np.asarray(payload["spread"] if highest is None else highest, dtype=float)
    top, above = axis_top(drawn)
    if above:
        payload["notice"] = " ".join(
            filter(
                None,
                [
                    payload["notice"],
                    _above_axis_notice(top, above, float(np.nanmax(drawn)), "spread"),
                ],
            )
        )
    room = 1.0 if above else 1.08
    payload["y_range"] = (0.0, top * room if top > 0 else 1.0)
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
      trade and the 1st to 99th percentile of the quotes, with room above
      and below so that no line lies on the frame.  A quote outside the axis
      is marked where it leaves.

    A time with no time zone (*at*, *start_time*, *end_time*) is read in the
    data's time zone.  The card's payload is plain numbers, so a card can also
    be drawn without a result: ``plot("l1_ticker", bid=99, ask=101, last=100)``.

    Parameters
    ----------
    l1 : pandas.DataFrame
        The ``l1_ticker`` metric's table.
    at : pandas.Timestamp or str, optional
        The instant of the quote card.  ``None`` (the default) draws the prices
        over time.
    symbol : str, optional
        The instrument's name on the card.  Empty by default.
    start_time, end_time : pandas.Timestamp or str, optional
        The window of the prices over time.  ``None`` (the default) is the
        whole table.  Not read with *at*.
    level : None, optional
        This plot is level-less: leave it out, or pass ``None``.  ``"L2"`` or
        ``"L3"`` raises ``ConfigError``.
    time_bins : int or None, optional
        The most time steps a long series keeps, 1000 by default.  ``None``
        keeps every row.

    Returns
    -------
    dict
        For the card: ``bid`` / ``ask`` / ``last`` (prices),
        ``bid_size`` / ``ask_size`` / ``last_size``, ``at`` and ``symbol``;
        a value the table does not have yet is ``None``.  For the prices over
        time: ``timestamp``, ``best_bid_price``, ``best_ask_price``,
        ``last_price`` and ``y_range``, with only the rows where a price
        changes (a size change alone does not count, and two missing
        prices, as for ``last_price`` before the first trade, count as the
        same), and ``thinned``.  ``y_range`` comes from every row of the
        window, not only the changes.  A long series is thinned to
        *time_bins* time steps by :func:`thin_positions`; ``None`` keeps
        every row.  ``thinned`` says how many rows were kept.
        ``last_held_time`` / ``last_held_price`` are the last trade price as
        level lines with a break at each change (:func:`_held_segments`).
        ``clipped`` lists where a quote leaves the price axis
        (:func:`_clipped_quotes`), and ``notice`` says so when it does.
        Where the table has no row for much longer than usual, as while a
        market is closed, each line stops at the last row before the gap and
        starts again at the first row after it (:func:`break_at_gaps`).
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
    previous = prices.shift()
    changed = ~(prices.eq(previous) | (prices.isna() & previous.isna())).all(axis=1)
    changed.iloc[-1:] = True
    lines = win[changed]
    payload = {
        "timestamp": lines["timestamp"].reset_index(drop=True),
        "best_bid_price": lines["best_bid_price"].to_numpy(dtype=float),
        "best_ask_price": lines["best_ask_price"].to_numpy(dtype=float),
        "last_price": lines["last_price"].to_numpy(dtype=float),
        "y_range": _l1_y_range(win),
    }
    payload = thin_payload(payload, time_bins)
    series = ["best_bid_price", "best_ask_price", "last_price"]
    lines = break_at_gaps(
        pd.DataFrame({key: payload[key] for key in ("timestamp", *series)}),
        clock=win["timestamp"],
        held=True,
    )
    payload["timestamp"] = lines["timestamp"]
    payload.update({key: lines[key].to_numpy(dtype=float) for key in series})
    payload["last_held_time"], payload["last_held_price"] = _held_segments(
        payload["timestamp"], payload["last_price"]
    )
    payload["clipped"] = _clipped_quotes(payload)
    payload["notice"] = ""
    if len(payload["clipped"]):
        payload["notice"] = (
            "The axis covers the 1st to 99th percentile of the quotes; a "
            f"triangle marks where a quote leaves it ({len(payload['clipped'])} "
            "times)."
        )
    return payload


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

    *data* is the card payload of :func:`prepare_l1_ticker_data`.  Its time
    ``at`` is written with the zone of the plot being drawn; a time given as
    text is written as it is, with no zone added.  Sizes are
    in points for a card about 4.6 inches wide; a long price gets a smaller
    font so the three columns do not run into each other.  The font size
    takes a bold digit as about 0.7 em wide and a column as about 95 pt.
    """
    symbol = data.get("symbol") or ""
    at = data.get("at")
    heading = symbol or "Level 1 quote"
    note = "Level 1 quote" if symbol else ""
    if isinstance(at, str):
        note = f"{note} · {at}" if note else at
    elif at is not None:
        instant = pd.Timestamp(at)
        if instant.tz is not None:
            instant = instant.tz_convert("UTC")
        stamp = instant_text(instant)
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
    every trade price stays in view.  The range has room above and below
    (:func:`_with_room`), so no line lies on the frame.
    """
    quotes = pd.concat([l1["best_bid_price"], l1["best_ask_price"]]).dropna()
    step = _price_step(quotes, l1["last_price"])
    if not quotes.empty:
        quotes = quotes.quantile([0.01, 0.99])
    return _with_room(price_y_range(quotes, l1["last_price"]), step)


PRICE_AXIS_ROOM = 0.08
"""The share of its span a price axis is widened by on each side."""


def _with_room(
    span: tuple[float, float] | None, step: float = 0.0
) -> tuple[float, float] | None:
    """Widen the price range *span* so that a line at its edge is off the frame.

    Each side gains :data:`PRICE_AXIS_ROOM` of the span, and at least half of
    *step*, the smallest price gap in the data: on a market one tick wide the
    bid and the ask then sit a quarter of the way in from the frame.  A span
    of no length gains half a percent of the price.  ``None`` stays ``None``.
    """
    if span is None:
        return None
    low, high = span
    room = max((high - low) * PRICE_AXIS_ROOM, 0.5 * step)
    if room <= 0:
        room = abs(high) * 0.005 or 1.0
    return low - room, high + room


def _held_segments(
    timestamp: pd.Series, values: np.ndarray
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """*values* as level lines: each held to the next time, with a break at each change.

    A price drawn as steps has a vertical line at every change.  When it
    moves back and forth between two prices, those lines cover the plot.
    Here a change is a break (a ``NaT`` time and a ``NaN`` value) in place of
    the vertical line, so only the level lines are drawn.
    """
    stamps = pd.DatetimeIndex(timestamp)
    times = stamps.as_unit("ns").asi8
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return stamps, values
    changed = np.flatnonzero(
        (values[1:] != values[:-1]) & ~(np.isnan(values[1:]) & np.isnan(values[:-1]))
    )
    at = np.repeat(changed + 1, 2)
    out_times = np.insert(times, at, np.repeat(times[changed + 1], 2))
    out_values = np.insert(values, at, np.repeat(values[changed], 2))
    breaks = changed + 1 + 2 * np.arange(len(changed)) + 1
    out_times[breaks] = pd.NaT.value
    out_values[breaks] = np.nan
    held = pd.DatetimeIndex(out_times.astype("datetime64[ns]"))
    if stamps.tz is not None:
        held = held.tz_localize("UTC").tz_convert(stamps.tz)
    return held, out_values


def _clipped_quotes(payload: Mapping[str, Any]) -> pd.DataFrame:
    """Where the quote lines of an L1 payload leave its ``y_range``.

    One row for each time a best bid or best ask moves from inside the range
    to outside it (or starts outside): ``timestamp``, ``side`` (``"bid"`` or
    ``"ask"``) and ``edge`` (``"high"`` or ``"low"``, the edge it left by).
    """
    rows = []
    y_range = payload.get("y_range")
    if y_range is not None:
        low, high = y_range
        stamps = pd.Series(payload["timestamp"]).reset_index(drop=True)
        for side in ("bid", "ask"):
            price = np.asarray(payload[f"best_{side}_price"], dtype=float)
            for edge, outside in (("high", price > high), ("low", price < low)):
                starts = outside & ~np.r_[False, outside[:-1]]
                rows.append(
                    pd.DataFrame(
                        {"timestamp": stamps[starts], "side": side, "edge": edge}
                    )
                )
    if not rows:
        return pd.DataFrame({"timestamp": [], "side": [], "edge": []})
    return pd.concat(rows).sort_values("timestamp", kind="stable", ignore_index=True)


def _obi_strip(
    timestamp: pd.Series, obi: np.ndarray, columns: int | None = SERIES_BINS
) -> dict[str, Any]:
    """The touch OBI as two stepped strips split at zero, one value per time.

    ``above`` holds the OBI where it is positive and ``below`` where it is
    negative, so a renderer can fill them in two colours.  At each time one
    of the two is zero.

    A series of more than *columns* rows is reduced to *columns* equal time
    steps.  Each step holds the mean of the OBI over the step, weighted by
    how long each value stood, and ``averaged`` is true.  A step with no
    readable OBI is zero.  A shorter series, or ``columns=None``, comes back
    row for row.  ``label`` is the legend text; it says when the fill is a
    mean.  A renderer that fills one bar per row runs out of memory on a
    long depth summary.
    """
    times = pd.DatetimeIndex(timestamp).as_unit("ns")
    x = times.asi8.astype(np.float64)
    obi = np.asarray(obi, dtype=float)
    averaged = False
    if columns is not None and len(x) > columns and x[-1] > x[0]:
        averaged = True
        held = np.diff(x)
        readable = np.isfinite(obi[:-1])
        area = np.concatenate(
            [[0.0], np.cumsum(np.where(readable, obi[:-1], 0.0) * held)]
        )
        time = np.concatenate([[0.0], np.cumsum(np.where(readable, held, 0.0))])
        edges = np.linspace(x[0], x[-1], columns + 1)
        step_area = np.diff(np.interp(edges, x, area))
        step_time = np.diff(np.interp(edges, x, time))
        mean = np.divide(
            step_area, step_time, out=np.zeros(columns), where=step_time > 0
        )
        obi = np.clip(np.append(mean, mean[-1]), -1.0, 1.0)
        times = pd.DatetimeIndex(edges.astype(np.int64), tz="UTC").tz_convert(times.tz)
    return {
        "timestamp": times,
        "above": np.fmax(obi, 0.0),
        "below": np.fmin(obi, 0.0),
        "averaged": averaged,
        "label": "OBI, best quotes (mean per time step)"
        if averaged
        else "OBI, best quotes",
    }


def _book_signals_y_range(
    bid: np.ndarray, ask: np.ndarray
) -> tuple[float, float] | None:
    """The price axis for the book signals: the bulk of the quotes.

    *bid* and *ask* are the best quotes, ``NaN`` where they cannot be read.
    The range runs from the bids' 0.5th percentile to the asks' 99.5th,
    widened on each side by half its own length, and never past the lowest
    bid or the highest ask.  A few far quotes from a book that is still
    filling are then left outside and do not flatten the price line; a
    series with no such quotes keeps its full range.
    """
    bid = bid[np.isfinite(bid)]
    ask = ask[np.isfinite(ask)]
    if not len(bid) or not len(ask):
        return None
    low, high = float(np.quantile(bid, 0.005)), float(np.quantile(ask, 0.995))
    reach = 0.5 * (high - low)
    return max(float(bid.min()), low - reach), min(float(ask.max()), high + reach)


def _past_axis(
    timestamp: pd.Series,
    bid: np.ndarray,
    ask: np.ndarray,
    y_range: tuple[float, float] | None,
) -> dict[str, pd.DatetimeIndex]:
    """The times at which a best quote lies outside *y_range*.

    ``above`` holds the times with a best ask over the range and ``below``
    those with a best bid under it.  A renderer marks them at the edge of
    the price axis.
    """
    times = pd.DatetimeIndex(timestamp)
    if y_range is None:
        return {"above": times[:0], "below": times[:0]}
    low, high = y_range
    with np.errstate(invalid="ignore"):
        return {"above": times[ask > high], "below": times[bid < low]}


def stepped_band(
    timestamp: pd.Series | pd.DatetimeIndex, low: np.ndarray, high: np.ndarray
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """The outline of the band between two stepped series, as closed shapes.

    *low* and *high* each hold from their row's time to the next row's.
    The result is the ``(times, values)`` of one outline per run of rows
    where both are finite, the runs separated by a ``NaT`` and a ``NaN``.
    Plotly (``fill="toself"``) and Bokeh (``patch``) fill each shape on
    its own, so the fill does not run across a gap in the quotes as their
    fills between two lines do.
    """
    times = pd.DatetimeIndex(timestamp)
    x = times.as_unit("ns").asi8
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    held = np.isfinite(low) & np.isfinite(high)
    until = np.append(x[1:], x[-1:])
    starts = np.flatnonzero(held & ~np.append(False, held[:-1]))
    ends = np.flatnonzero(held & ~np.append(held[1:], False)) + 1
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for a, b in zip(starts, ends, strict=True):
        along = np.column_stack([x[a:b], until[a:b]]).ravel()
        xs += [along, along[::-1], np.array([pd.NaT.value])]
        ys += [
            np.repeat(high[a:b], 2),
            np.repeat(low[a:b], 2)[::-1],
            np.array([np.nan]),
        ]
    if not xs:
        return times[:0], np.empty(0)
    outline = pd.DatetimeIndex(np.concatenate(xs).astype("datetime64[ns]"))
    if times.tz is not None:
        outline = outline.tz_localize("UTC").tz_convert(times.tz)
    return outline, np.concatenate(ys)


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
    no spread, and no part in the price range: an empty side is a price of
    0, which would stretch the axis down to zero.

    ``y_range`` is the price range to show, the bulk of the readable quotes:
    from the bids' 0.5th percentile to the asks' 99.5th, widened on each
    side by half its own length, and never past the lowest bid or the
    highest ask.  ``y_axis`` is that range with a margin, for the axis
    limits.  ``past_axis`` holds the times at which
    a kept quote lies outside ``y_range``, for a mark at the axis edge.

    A long series is thinned to *time_bins* time steps by
    :func:`thin_positions`; ``None`` keeps every row.  The payload's
    ``thinned`` says how many rows were kept.  ``obi_strip`` is the touch
    OBI as two stepped fills, one above zero and one below, with one value
    per time: over *time_bins* rows it is the mean per time step.  It is
    made from every row, before the thinning.

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        The depth summary: ``timestamp``, the best prices and sizes and the
        depth-bin volume columns.
    levels : int, optional
        The depth bins the cumulative imbalance is taken over, 5 by default,
        and no more than the summary holds.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *depth_summary*.
    level : None, optional
        This plot is level-less: leave it out, or pass ``None``.  ``"L2"`` or
        ``"L3"`` raises ``ConfigError``.
    time_bins : int or None, optional
        The most time steps a long series keeps, 1000 by default.
        ``None`` keeps every row.
    """
    resolve_level("book_signals", level)
    start_time, end_time = _default_start_end(depth_summary, start_time, end_time)
    win = depth_summary[
        (depth_summary["timestamp"] >= start_time)
        & (depth_summary["timestamp"] <= end_time)
    ]

    mid = _readable_mid(win)
    readable = ~np.isnan(mid)
    bid = np.where(readable, win["best_bid_price"].to_numpy(dtype=float), np.nan)
    ask = np.where(readable, win["best_ask_price"].to_numpy(dtype=float), np.nan)

    levels = imbalance_levels(win, levels)

    micro = micro_price(win).to_numpy(dtype=float)
    obi = book_imbalance(win, levels=1).to_numpy(dtype=float)
    obi_depth = book_imbalance(win, levels=levels).to_numpy(dtype=float)

    y_range = _book_signals_y_range(bid, ask)
    payload = {
        "timestamp": win["timestamp"].reset_index(drop=True),
        "obi_strip": _obi_strip(win["timestamp"], obi, time_bins),
        "best_bid_price": bid,
        "best_ask_price": ask,
        "mid": mid,
        "microprice": micro,
        "obi": obi,
        "obi_depth": obi_depth,
        "levels": levels,
        "y_range": y_range,
        "y_axis": padded_range(y_range),
    }
    payload = thin_payload(payload, time_bins)
    payload["past_axis"] = _past_axis(
        payload["timestamp"],
        payload["best_bid_price"],
        payload["best_ask_price"],
        y_range,
    )
    return payload
