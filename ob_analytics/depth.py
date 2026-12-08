"""Order book depth and the depth summary.

Contains :class:`DepthSummaryEngine`, which builds the depth summary on
:class:`PriceLevelBook`, the book at L2 kept one depth row at a time (the
engine holds it; this module exports it too), along with
:func:`price_level_volume`, :func:`filter_depth`, :func:`summarize_depth` (a
wrapper around the engine), :func:`get_spread`, :func:`readable_quotes`, and
:func:`price_level_snapshots`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from datetime import datetime
from typing import NamedTuple

import numpy as np
import pandas as pd

from ob_analytics import _engine_frames
from ob_analytics._utils import (
    decimal_places,
    epoch_ns,
    fixed_window,
    lots_to_size,
    price_scale,
    require_per_order_events,
    size_scale,
    size_to_lots,
    validate_non_empty,
    window_start,
)
from ob_analytics._warnings import warn_at_caller
from ob_analytics.book import BookSnapshot
from ob_analytics.config import PipelineConfig
from ob_analytics.engine import PriceLevelBook, _depth_replay
from ob_analytics.exceptions import ConfigError
from ob_analytics.schemas import (
    DEPTH_BIN_SIDES,
    DEPTH_SUMMARY,
    PRICE,
    SIZE,
    depth_bin_name,
    depth_bins,
    time_order_keys,
    validate_columns,
)

__all__ = [
    "BookLevels",
    "DepthSummaryEngine",
    "PriceLevelBook",
    "book_imbalance",
    "book_levels",
    "book_shape",
    "book_signals",
    "depth_bands",
    "filter_depth",
    "get_spread",
    "micro_price",
    "price_level_changes",
    "price_level_snapshots",
    "price_level_volume",
    "quoted_spread",
    "readable_quotes",
    "summarize_depth",
]


class BookLevels(NamedTuple):
    """The best price levels of each side of a book, one row per book state.

    Each array is ``(rows, levels)``: column 0 is the touch, and each side
    runs best first (asks from the lowest price, bids from the highest).
    Prices are integer ticks and volumes integer lots.  A price level the
    side does not have holds price 0 and volume 0, so an empty one has
    volume 0.
    """

    ask_prices: np.ndarray
    ask_volumes: np.ndarray
    bid_prices: np.ndarray
    bid_volumes: np.ndarray


def book_levels(
    events: pd.DataFrame,
    depth: pd.DataFrame,
    *,
    num_levels: int,
    quoted: bool = True,
) -> BookLevels:
    """Return the best *num_levels* levels of each side after each event.

    The depth rows are replayed through a :class:`PriceLevelBook`, each with
    the event it names, the events in the order of *events*.  The depth
    table's own order is kept within one event.

    Parameters
    ----------
    events : pandas.DataFrame
        The run's events, with an ``event_id`` column.  Their order sets the
        order of the result's rows.
    depth : pandas.DataFrame
        The depth table of the same run, as
        :func:`price_level_volume` returns it.  Each row names its event in
        ``event_id``.
    num_levels : int
        How many levels of each side to return.
    quoted : bool, default True
        With ``True``, each side holds its quoted levels, which leave out the
        crossed levels at the touch, as the depth summary does.  With
        ``False``, each side holds every level the depth table leaves
        resting, crossed or not.

    Returns
    -------
    BookLevels
        One row per event: row ``i`` is the book after ``events.iloc[i]``.
        A side with fewer than *num_levels* levels fills the rest with price
        0 and volume 0.

    Raises
    ------
    ConfigError
        If a column is missing, if *num_levels* is below 1, if the depth
        table is in display units (float prices, or sizes that are not whole
        lots), or if it names an event that *events* does not have.
    """
    validate_columns(events, {"event_id"}, "book_levels")
    validate_columns(depth, {"event_id", "price", "volume", "direction"}, "book_levels")
    if num_levels < 1:
        raise ConfigError(
            f"book_levels: num_levels must be 1 or more, not {num_levels}."
        )
    volume = depth["volume"].to_numpy()
    # price_level_volume can return whole lots as floats, so a float size
    # column of whole numbers is read as lots.
    if not pd.api.types.is_integer_dtype(depth["price"]) or not (
        pd.api.types.is_integer_dtype(volume)
        or bool(np.all(volume == np.round(volume)))
    ):
        raise ConfigError(
            "book_levels: the depth table's price must be integer ticks and its "
            "volume whole lots, as the pipeline returns them, not the display "
            "units display_result converts to."
        )
    position = pd.Index(events["event_id"]).get_indexer(pd.Index(depth["event_id"]))
    if (position < 0).any():
        raise ConfigError(
            "the depth table names events that are not in the events table.  "
            "Pass the depth of the same run."
        )
    replay = np.argsort(position, kind="stable")
    position = position[replay]
    prices = depth["price"].to_numpy()[replay].astype(np.int64).tolist()
    volumes = depth["volume"].to_numpy()[replay].tolist()
    sides = (depth["direction"].to_numpy()[replay] != "bid").astype(int).tolist()
    # The depth rows of event i are rows[stops[i - 1]:stops[i]].
    stops = np.searchsorted(position, np.arange(len(events)), side="right")

    n = len(events)
    levels = BookLevels(*(np.zeros((n, num_levels), dtype=np.int64) for _ in range(4)))
    book = PriceLevelBook()
    row = 0
    for i in range(n):
        for j in range(row, int(stops[i])):
            book.update(prices[j], volumes[j], sides[j])
        row = int(stops[i])
        if quoted:
            ask_prices, ask_volumes = book.quoted_asks()
            bid_prices, bid_volumes = book.quoted_bids()
        else:
            ask_prices, ask_volumes = book.ask_prices, book.ask_volumes
            bid_prices, bid_volumes = book.bid_prices, book.bid_volumes
        k = min(num_levels, ask_prices.size)
        levels.ask_prices[i, :k] = ask_prices[:k]
        levels.ask_volumes[i, :k] = ask_volumes[:k]
        k = min(num_levels, bid_prices.size)
        levels.bid_prices[i, :k] = bid_prices[::-1][:k]
        levels.bid_volumes[i, :k] = bid_volumes[::-1][:k]
    return levels


class DepthSummaryEngine:
    """Build the depth summary one depth row at a time.

    :meth:`compute` processes a whole depth frame.  It applies the rows to a
    :class:`PriceLevelBook` and writes one summary row after each into a
    pre-allocated numpy matrix, in one loop that numba compiles to machine
    code.  The matrix becomes a DataFrame once, at the end.
    :meth:`update_side` applies a single row the same way.

    The first call in a new Python process compiles the loop, or loads it
    from numba's cache on disk when an earlier process has compiled it.

    Parameters
    ----------
    config : PipelineConfig, optional
        Pipeline configuration.
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
    ) -> None:
        self._config = config or PipelineConfig()

        self._book = PriceLevelBook()

        self._bps = self._config.depth_bps
        self._bins = self._config.depth_bins
        self._row_len = 2 * (2 + self._bins)
        # Room for the bin boundaries, which the compiled loop recomputes for
        # each row it writes.
        self._breaks = np.empty(self._bins, dtype=np.int64)

    @property
    def _ask_levels(self) -> dict[int, float]:
        """Every ask level, quoted or not, as ``{price: volume}`` (diagnostic view)."""
        book = self._book
        return dict(zip(book.ask_prices.tolist(), book.ask_volumes.tolist()))

    @property
    def _bid_levels(self) -> dict[int, float]:
        """Every bid level, quoted or not, as ``{price: volume}`` (diagnostic view)."""
        book = self._book
        return dict(zip(book.bid_prices.tolist(), book.bid_volumes.tolist()))

    @property
    def _best_ask(self) -> int | None:
        prices, _ = self._book.quoted_asks()
        return int(prices[0]) if prices.size else None

    @property
    def _best_ask_vol(self) -> float:
        _, vols = self._book.quoted_asks()
        return float(vols[0]) if vols.size else 0.0

    @property
    def _best_bid(self) -> int | None:
        prices, _ = self._book.quoted_bids()
        return int(prices[-1]) if prices.size else None

    @property
    def _best_bid_vol(self) -> float:
        _, vols = self._book.quoted_bids()
        return float(vols[-1]) if vols.size else 0.0

    def compute(self, depth: pd.DataFrame) -> pd.DataFrame:
        """Process an entire depth DataFrame and return the depth summary.

        This is the main entry point; :func:`summarize_depth` calls it.

        Parameters
        ----------
        depth : pandas.DataFrame
            Price-level volume data with columns ``timestamp``,
            ``price``, ``volume``, ``direction``.

        Returns
        -------
        pandas.DataFrame
            Depth summary with ``timestamp``, ``best_bid_price``,
            ``best_bid_vol``, ``best_ask_price``, ``best_ask_vol``,
            and volume-in-BPS-bin columns (e.g. ``bid_vol25bps``).
        """
        validate_columns(
            depth,
            {"timestamp", "price", "volume", "direction"},
            "DepthSummaryEngine.compute",
        )
        validate_non_empty(depth, "DepthSummaryEngine.compute")

        # Replay in the canonical event order (``schemas.time_order_keys``:
        # timestamp, then sequence / event_id / ingest_seq where present), the
        # order the per-order reconstructions use.  Each output row is then the
        # book after the event it names, which is what a reader looking for
        # "the book just before this event" relies on.  Sorting on the
        # timestamp alone replayed one instant's rows bids first, then asks,
        # by price.  Which of two crossed levels ``PriceLevelBook`` quotes
        # depends on replay order, so the two orders can end an instant on
        # different books.  A frame with no tie-break column (a hand-built
        # frame, or an L2 frame loaded without ``track_sequence``) keeps its
        # own order within an instant, as before.
        ordered = depth.sort_values(by=time_order_keys(depth), kind="stable")

        price_values = ordered["price"].to_numpy()
        if np.issubdtype(price_values.dtype, np.floating):
            prices_int = np.rint(price_values).astype(np.int64)
        else:
            prices_int = price_values.astype(np.int64)
        volumes = ordered["volume"].to_numpy()
        sides = np.where(ordered["direction"].to_numpy() == "bid", 0, 1)

        n = len(ordered)
        result = np.zeros((n, self._row_len), dtype=np.float64)

        # The first row starts from the book the engine already holds, so a
        # second call carries on from where the first left off.  Each row
        # writes only the side it changes, and a fresh engine's empty book
        # writes zeros, so a single call is unaffected.
        self._book._replay(
            np.ascontiguousarray(prices_int),
            np.ascontiguousarray(volumes, dtype=np.float64),
            sides.astype(np.int64, copy=False),
            self._bps,
            self._bins,
            result,
        )

        col_names = self._column_names()

        # Which columns are exact counts rather than measurements: the two best
        # prices are always tick counts, and every volume column is a lot count
        # when the input carried lot counts.  A frame still holding float sizes
        # in the base asset -- one built by hand, or read from a file written
        # before sizes were integers -- is left alone, because rounding it onto
        # a lot grid would truncate a sub-lot size such as 0.5 to zero and lose
        # the level rather than report it.
        exact = set(DEPTH_SUMMARY.columns_of(col_names, PRICE))
        if np.issubdtype(np.asarray(volumes).dtype, np.integer):
            exact |= set(DEPTH_SUMMARY.columns_of(col_names, SIZE))

        # Each column is converted as it is lifted out of the row buffer, which
        # is one float64 matrix because it also holds the scale-free bps
        # columns.  Slicing the assembled frame and casting that instead would
        # hold a float copy and an int copy of every volume column at the same
        # time -- about 100 MiB on a 300k-event session, and the reason the
        # scale benchmark guards this.
        columns: dict[str, np.ndarray] = {
            name: (
                result[:, index].astype(np.int64)
                if name in exact
                else result[:, index].copy()
            )
            for index, name in enumerate(col_names)
        }
        del result
        metrics = pd.DataFrame(columns, copy=False)

        if "event_id" in ordered.columns:
            timestamps = ordered.reset_index(drop=True)[["timestamp", "event_id"]]
        else:
            timestamps = ordered.reset_index(drop=True)["timestamp"]
        return pd.concat([timestamps, metrics], axis=1)

    def update_side(
        self, price: int, volume: float, side: int, out: np.ndarray
    ) -> None:
        """Process one depth event and write a metrics row into *out*.

        Parameters
        ----------
        price : int
            Price as an integer tick count.
        volume : float
            Volume at this price level (0 means deletion).
        side : int
            0 = bid, 1 = ask.
        out : np.ndarray
            Pre-allocated 1-D array of length ``row_len`` to fill.
        """
        if self._book.update(price, volume, side):
            # The row changed which opposing levels are quoted; emit that
            # side's metrics too, otherwise a caller that carries the row
            # over keeps the stale opposing columns.
            self._write_side_metrics(1 - side, out)
        self._write_side_metrics(side, out)

    def _write_side_metrics(self, side: int, out: np.ndarray) -> None:
        self._book._write_side(side, self._bps, self._bins, self._breaks, out)

    def _column_names(self) -> list[str]:
        distances = range(self._bps, self._bps * self._bins + 1, self._bps)
        return [
            name
            for side in DEPTH_BIN_SIDES
            for name in (
                f"best_{side}_price",
                f"best_{side}_vol",
                *(depth_bin_name(side, bps) for bps in distances),
            )
        ]


def price_level_volume(
    events: pd.DataFrame, *, warn_overdrawn: bool = True
) -> pd.DataFrame:
    """Calculate the cumulative volume for each price level over time.

    Parameters
    ----------
    events : pandas.DataFrame
        A pandas DataFrame containing limit order events.  Sizes are the
        pipeline's integer lots, or floats such as the base-asset sizes of a
        table converted for display.  Float sizes on a decimal grid are summed
        exactly on that grid, so a level that empties reads exactly ``0`` in
        either case.  Float sizes on no such grid are summed as floats, with
        a warning.
    warn_overdrawn : bool, default True
        Whether to warn when the events take a level's size below zero (see
        *Warns*).  A caller that reports overdrawn levels in its own way, or
        that expects them, passes ``False``.  The level is held at zero either
        way.

    Returns
    -------
    pandas.DataFrame
        A pandas DataFrame with the cumulative volume for each price level:
        one row per change to a level, holding the level's volume after the
        event named by ``event_id``.  Rows are in the canonical event order
        (:func:`~ob_analytics.schemas.time_order_keys`), and the ``sequence``
        and ``ingest_seq`` columns are carried over from *events* when it has
        them, so the depth rows sort the same way the events do.  The volume
        is in the units and dtype family of ``events["volume"]``.

    Warns
    -----
    UserWarning
        When the events would take a level's size below zero.  That means
        they take more size off the level than they put on it, which a loader
        that follows the schema's ``volume`` and ``fill`` rule never does.
        The warning names the level and the first event that overdrew it.
        The level's running total is held at zero, so it never reads a
        negative size, and the next order on it starts from zero.  ``audit``
        counts these rows as ``negative_level``.  Pass
        ``warn_overdrawn=False`` to leave this warning out.
    """
    depth, overdrawn = _price_level_volume(events)
    if warn_overdrawn:
        _warn_on_overdrawn_levels(overdrawn)
    return depth


def _price_level_volume(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the depth table, and its rows where the events overdraw a level.

    The work of :func:`price_level_volume`, which warns about the second.
    """
    validate_columns(
        events,
        {
            "event_id",
            "id",
            "timestamp",
            "exchange_timestamp",
            "price",
            "volume",
            "direction",
            "action",
            "fill",
            "type",
        },
        "price_level_volume",
    )
    require_per_order_events(events, "price_level_volume")

    decimals = None
    # Float sizes on no grid, whose level totals carry rounding.
    float_sums = False
    if not all(pd.api.types.is_integer_dtype(events[c]) for c in ("volume", "fill")):
        volume = events["volume"].to_numpy(dtype=np.float64)
        fill = events["fill"].to_numpy(dtype=np.float64)
        decimals = decimal_places(np.concatenate([volume, fill]))
        if decimals is None:
            warn_at_caller(
                "price_level_volume: the sizes are floats with no common "
                "decimal grid, so they are summed as floats and a level that "
                "empties can keep a remainder near zero.  Pass integer sizes, "
                "such as the pipeline's own tables.",
            )
            float_sums = True
        else:
            grid = 10.0**-decimals
            events = events.assign(
                volume=size_to_lots(volume, grid), fill=size_to_lots(fill, grid)
            )

    # The tie-break columns of the event order other than ``event_id``.  They
    # travel with each row so the depth rows can be put in the same order as
    # the events.
    order_keys = [
        k for k in time_order_keys(events) if k not in ("timestamp", "event_id")
    ]

    def directional_price_level_volume(dir_events: pd.DataFrame) -> pd.DataFrame:
        cols = [
            "event_id",
            "id",
            "timestamp",
            "exchange_timestamp",
            "price",
            "volume",
            "direction",
            "action",
            *order_keys,
        ]

        added_volume = dir_events[
            (dir_events["action"] == "created") & (dir_events["type"] != "market")
        ][cols]

        # The level each order's volume actually sits on: its resting price,
        # set by its `created` row and moved only by a `changed` row that reports
        # no execution (`_engine_frames.resting_price` holds the rule).  Every
        # other row is subtracted at the level the order sits on rather than
        # at whatever price the row itself carries, so an order's `+v` and
        # `-v` always cancel on one level and a level can only empty to
        # exactly zero.
        #
        # The two can differ.  Bitstamp reports a `deleted` whose price is not
        # the price the order rested at for 1.3% of orders, and reports an
        # execution at the price it traded at, which need not be the order's
        # own.  Subtracting at the reported price strands the volume on the
        # resting level for the rest of the session, where it is read back as a
        # resting level that no order is on.  A `changed` row with no execution
        # and a new price is different: the order really has moved (Databento's
        # modify), so its volume leaves the old level and joins the new one.
        # The per-order rebuild (`engine.order_book`) and the queue rebuilds
        # read the same resting price, so all of them put an order on the same
        # level.
        order_key = dir_events["id"]
        resting_price = _engine_frames.resting_price(dir_events)
        previous_price = resting_price.groupby(order_key).shift()
        previous_volume = dir_events.groupby(order_key)["volume"].shift()
        # A move or a growth can only happen to an order that is still on the
        # book: one that was submitted here and whose previous row did not
        # delete it.  A stray row after the delete must not bring it back.
        amendable = (
            (dir_events["action"] == "changed")
            & (dir_events["fill"] == 0)
            & previous_price.notna()
            & (dir_events.groupby(order_key)["action"].shift() != "deleted")
            & (dir_events["type"] != "market")
            & dir_events["id"].isin(added_volume["id"])
        )
        moved = amendable & (resting_price != previous_price)

        cancelled_volume = dir_events[
            (dir_events["action"] == "deleted")
            & (dir_events["volume"] > 0)
            & (dir_events["type"] != "market")
        ][cols].copy()
        cancelled_volume["price"] = resting_price[cancelled_volume.index]
        cancelled_volume["volume"] = -cancelled_volume["volume"]
        cancelled_volume = cancelled_volume[
            cancelled_volume["id"].isin(added_volume["id"])
        ]

        filled_volume = dir_events[
            (dir_events["fill"] > 0) & (dir_events["type"] != "market")
        ][
            [
                "event_id",
                "id",
                "timestamp",
                "exchange_timestamp",
                "price",
                "fill",
                "direction",
                "action",
                *order_keys,
            ]
        ]
        filled_volume = filled_volume.copy()
        filled_volume["price"] = resting_price[filled_volume.index]
        filled_volume["fill"] = -filled_volume["fill"]
        filled_volume = filled_volume[filled_volume["id"].isin(added_volume["id"])]
        filled_volume.columns = pd.Index(cols)

        # Cancel-reductions: changed rows that shrink the order's outstanding
        # size without an execution (LOBSTER partial cancels).  Bitstamp has
        # none by construction — `fill` covers every Bitstamp volume drop —
        # so this frame is empty there.  The drop is read off the canonical
        # outstanding-size column (schemas.py).  A move is left out: its size
        # change is part of the move below.
        outstanding_drop = previous_volume - dir_events["volume"]
        resized = (
            (dir_events["action"] == "changed")
            & (dir_events["fill"] == 0)
            & ~moved
            & (dir_events["type"] != "market")
        )
        # ``groupby().shift()`` gives a float, so each size taken from the
        # drop is cast back to the events' own size dtype.
        volume_dtype = dir_events["volume"].dtype
        reduced_volume = dir_events[resized & (outstanding_drop > 0)][cols].copy()
        if not reduced_volume.empty:
            reduced_volume["price"] = resting_price[reduced_volume.index]
            reduced_volume["volume"] = (-outstanding_drop[reduced_volume.index]).astype(
                volume_dtype
            )
            reduced_volume = reduced_volume[
                reduced_volume["id"].isin(added_volume["id"])
            ]

        # Growth and moves are reported only by a venue that amends orders in
        # place.  Neither LOBSTER nor Bitstamp does, so these frames are
        # empty there and are left out of the concatenation altogether, which
        # keeps the output for those feeds exactly as it was.
        grown_volume = dir_events[amendable & ~moved & (outstanding_drop < 0)][
            cols
        ].copy()
        grown_volume["price"] = resting_price[grown_volume.index]
        grown_volume["volume"] = (-outstanding_drop[grown_volume.index]).astype(
            volume_dtype
        )

        # A move takes the order's previous outstanding size off the level it
        # left and puts its new size on the level it joined.
        left_volume = dir_events[moved & (previous_volume > 0)][cols].copy()
        left_volume["price"] = previous_price[left_volume.index].astype(
            resting_price.dtype
        )
        left_volume["volume"] = (-previous_volume[left_volume.index]).astype(
            volume_dtype
        )
        joined_volume = dir_events[moved & (dir_events["volume"] > 0)][cols]

        amended = [
            frame
            for frame in (grown_volume, left_volume, joined_volume)
            if not frame.empty
        ]
        volume_deltas = pd.concat(
            [added_volume, cancelled_volume, filled_volume, reduced_volume, *amended]
        )
        # Each level's running total is taken in event order, so every row
        # holds the level's volume after its own event.  Sorting on timestamp
        # alone would leave the changes one instant makes to a level in the
        # order the frames were joined above, and a replay in event order
        # would then end the instant on the wrong volume.
        volume_deltas = volume_deltas.sort_values(
            by=["price", *time_order_keys(volume_deltas)], kind="stable"
        )

        # The running total is held at zero: a level the events overdraw
        # reads 0, not a negative size, and the next order on it starts from
        # 0 rather than from the shortfall.  ``c - min(0, cummin(c))`` is that
        # clamped running sum.  A row whose total falls below zero and below
        # every earlier low overdraws the level; float sums on no grid get a
        # rounding allowance first.
        level = volume_deltas["price"]
        total = volume_deltas.groupby("price")["volume"].cumsum()
        offset = total.groupby(level).cummin().clip(upper=0)
        noise = 0.0
        if float_sums and not total.empty:
            noise = 1024 * np.finfo(np.float64).eps * float(np.nanmax(np.abs(total)))
        volume_deltas["volume"] = total - offset
        volume_deltas["_overdrawn"] = (
            offset < offset.groupby(level).shift(fill_value=0) - noise
        )

        return volume_deltas[
            [
                "event_id",
                "timestamp",
                "price",
                "volume",
                "direction",
                *order_keys,
                "_overdrawn",
            ]
        ]

    bids = events[events["direction"] == "bid"]
    depth_bid = directional_price_level_volume(bids)
    asks = events[events["direction"] == "ask"]
    depth_ask = directional_price_level_volume(asks)
    depth_data = pd.concat([depth_bid, depth_ask])
    is_overdrawn = depth_data["_overdrawn"].to_numpy(dtype=bool)
    depth_data = depth_data.drop(columns="_overdrawn")
    overdrawn = depth_data[is_overdrawn]
    if decimals is not None:
        depth_data["volume"] = lots_to_size(
            depth_data["volume"].to_numpy(), 10.0**-decimals, decimals=decimals
        )
    depth_data = depth_data.sort_values(by=time_order_keys(depth_data), kind="stable")
    return depth_data, overdrawn


def _warn_on_overdrawn_levels(overdrawn: pd.DataFrame) -> None:
    """Warn about the depth rows where the events overdraw a price level.

    That happens only when the events take more size off a level than they
    put on it.  Events that follow the schema's rule for ``volume`` and
    ``fill`` never do.  The level is held at zero, so the caller is told which
    level it is and which event first overdrew it.
    """
    if overdrawn.empty:
        return
    first = overdrawn.sort_values(by=time_order_keys(overdrawn), kind="stable").iloc[0]
    levels = overdrawn[["direction", "price"]].drop_duplicates()
    warn_at_caller(
        f"price_level_volume: {len(overdrawn)} depth row(s) on {len(levels)} "
        "price level(s) would go below zero, because the events take more "
        "size off those levels than they put on.  The first is "
        f"the {first['direction']} level at price {first['price']} (in the "
        "events' own price units: ticks on a pipeline table) at event "
        f"{first['event_id']}.  Each such level is held at zero, so it reads "
        "less than the orders the events show resting there.  On a deleted "
        "row, volume must be the size removed without trading and fill the "
        "size executed (see ob_analytics.schemas).",
    )


def filter_depth(
    depth: pd.DataFrame, *, start_time: pd.Timestamp, end_time: pd.Timestamp
) -> pd.DataFrame:
    """Filter depth data within a specified time range.

    Parameters
    ----------
    depth : pandas.DataFrame
        DataFrame containing depth data.
    start_time : pandas.Timestamp
        Start of the time range.
    end_time : pandas.Timestamp
        End of the time range.

    Returns
    -------
    pandas.DataFrame
        Filtered depth data within the specified time range.
    """
    validate_columns(depth, {"timestamp", "price", "volume"}, "filter_depth")

    pre = depth[depth["timestamp"] <= start_time]
    pre = pre.sort_values(by=["price", "timestamp"], kind="stable")

    pre = pre.drop_duplicates(subset="price", keep="last")
    pre = pre[pre["volume"] > 0].copy()

    if not pre.empty:
        pre.loc[:, "timestamp"] = pre["timestamp"].where(
            pre["timestamp"] >= start_time, start_time
        )

    mid = depth[(depth["timestamp"] > start_time) & (depth["timestamp"] < end_time)]
    range_combined = pd.concat([pre, mid])

    open_ends = range_combined.drop_duplicates(subset="price", keep="last")
    open_ends = open_ends[open_ends["volume"] > 0].copy()
    open_ends["timestamp"] = end_time
    open_ends["volume"] = 0

    range_combined = pd.concat([range_combined, open_ends])
    range_combined = range_combined.sort_values(
        by=["price", "timestamp"], kind="stable"
    )

    return range_combined


def price_level_changes(depth: pd.DataFrame) -> pd.DataFrame:
    """The size added to and removed from each price level, one row per change.

    *depth* holds one row per price-level update with the level's new
    resting size.  Each row here is the change from the level's previous
    size: ``action`` is ``"created"`` when size was added and ``"deleted"``
    when it was removed, and ``volume`` is the size of the change.  The
    opening book (the rows at the table's first timestamp) is the starting
    point, not a change, and updates that do not change the size are left
    out.

    A price level has no order identity, so a removal can be a cancel or a
    fill.

    Parameters
    ----------
    depth : pandas.DataFrame
        A depth table (``PipelineResult.depth``)
        with ``timestamp``, ``price``, ``volume`` and ``direction``.

    Returns
    -------
    pandas.DataFrame
        ``timestamp``, ``price``, ``volume``, ``direction`` and ``action``,
        in time order.  ``price`` and ``volume`` keep the units of *depth*:
        integer ticks and lots for a raw result, the quote currency and the
        instrument's units for a display result.
    """
    validate_columns(
        depth, {"timestamp", "price", "volume", "direction"}, "price_level_changes"
    )
    columns = ["timestamp", "price", "volume", "direction", "action"]
    if depth.empty:
        return depth[columns[:4]].assign(action=pd.Series(dtype=object))
    ordered = depth.sort_values("timestamp", kind="stable")
    keys = [ordered["direction"].astype(str), ordered["price"]]
    previous = ordered.groupby(keys, sort=False)["volume"].shift(fill_value=0)
    change = ordered["volume"] - previous
    keep = (ordered["timestamp"] > ordered["timestamp"].iloc[0]) & (change != 0)
    changes = ordered.loc[keep, columns[:4]].copy()
    changes["volume"] = change[keep].abs()
    changes["action"] = np.where(change[keep] > 0, "created", "deleted")
    return changes.reset_index(drop=True)


def summarize_depth(
    depth: pd.DataFrame, *, depth_bps: int = 25, depth_bins: int = 20
) -> pd.DataFrame:
    """Build the depth summary from a depth table.

    This is a convenience wrapper around :class:`DepthSummaryEngine`.

    Parameters
    ----------
    depth : pandas.DataFrame
        DataFrame containing depth data.
    depth_bps : int, optional
        Width of each depth bin, in basis points. Default is 25.
    depth_bins : int, optional
        Number of depth bins. Default is 20.

    Returns
    -------
    pandas.DataFrame
        The depth summary: one row per depth event.
    """
    config = PipelineConfig(depth_bps=depth_bps, depth_bins=depth_bins)
    return DepthSummaryEngine(config).compute(depth)


def price_level_snapshots(
    depth: pd.DataFrame,
    *,
    times: Iterable[datetime | pd.Timestamp],
    max_levels: int | None = None,
) -> list[BookSnapshot]:
    """Return the book at L2 at each of *times*, replayed from the depth table.

    One pass over *depth* drives a :class:`PriceLevelBook`, the book
    :class:`DepthSummaryEngine` builds the depth summary on, and copies it out
    at each instant.  So the touch of each snapshot equals the depth summary's
    last row at or before that instant: each snapshot holds the quoted
    levels, which leave out a level crossed by a more recently updated quote
    on the other side, as the depth summary does.  This is the L2
    counterpart of :func:`ob_analytics.book.order_book`, which rebuilds
    the per-order book at one instant from the events.

    Parameters
    ----------
    depth : pandas.DataFrame
        The depth table: ``timestamp``, ``price``, ``volume`` and
        ``direction``.  Prices are integer ticks, or floats in the quote
        currency when the table was converted for display; both are kept as
        given.
    times : iterable of datetime.datetime or pandas.Timestamp
        The instants to take a snapshot at, in any order.  A row counts at an
        instant when its timestamp is at or before it.
    max_levels : int, optional
        Keep only this many price levels per side, nearest the touch first.
        ``None`` keeps every level.

    Returns
    -------
    list of BookSnapshot
        One per entry of *times*, in the same order.  Each has the shape
        :func:`~ob_analytics.book.order_book` returns, with one row per
        price level: ``bids`` best first and ``asks`` best last, each with
        ``price``, ``volume`` and ``liquidity`` (cumulative volume from the
        touch).

    Raises
    ------
    TypeError
        If an instant and the depth timestamps disagree about being
        time-zone aware.
    """
    validate_columns(
        depth, {"timestamp", "price", "volume", "direction"}, "price_level_snapshots"
    )
    instants = [_engine_frames.instant_ns(t, like=depth["timestamp"]) for t in times]
    volume_dtype = depth["volume"].to_numpy().dtype

    def side_frame(side_prices: np.ndarray, side_volumes: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "price": side_prices,
                "volume": side_volumes.astype(volume_dtype),
                "liquidity": np.cumsum(side_volumes).astype(volume_dtype),
            }
        )

    snapshots: list[BookSnapshot | None] = [None] * len(instants)
    for k, (bid_prices, bid_volumes), (ask_prices, ask_volumes) in _quoted_books(
        depth, instants
    ):
        # Both sides best first; a slice of None keeps every level.
        bids = side_frame(bid_prices[::-1][:max_levels], bid_volumes[::-1][:max_levels])
        asks = side_frame(ask_prices[:max_levels], ask_volumes[:max_levels])
        snapshots[k] = BookSnapshot(
            timestamp=_engine_frames.timestamps(
                np.array([instants[k]]), like=depth["timestamp"]
            )[0],
            bids=bids,
            # order_book's convention: asks best last.
            asks=asks.iloc[::-1].reset_index(drop=True),
        )
    return [s for s in snapshots if s is not None]


def _quoted_books(
    depth: pd.DataFrame, instants: list[int]
) -> Iterator[tuple[int, tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]]:
    """Replay *depth* and give its quoted levels at each of *instants*.

    The replay of :func:`price_level_snapshots`, without the frames: it
    yields ``(k, bids, asks)`` for each instant, in time order, where ``k``
    is the instant's position in *instants* and each side is a pair of
    price and volume arrays, ascending by price.  The arrays are views of
    the book, which the next step changes, so read them before asking for
    the next instant.
    """
    # The same playback order as DepthSummaryEngine.compute: the canonical
    # event order, so the book at the end of an instant is the one the depth
    # summary ends that instant on.
    ordered = depth.sort_values(by=time_order_keys(depth), kind="stable")
    stamps = epoch_ns(ordered["timestamp"])
    price_values = ordered["price"].to_numpy()
    is_float = np.issubdtype(price_values.dtype, np.floating)
    book = PriceLevelBook(price_dtype=np.float64 if is_float else np.int64)
    prices = price_values.tolist()
    volumes = ordered["volume"].to_numpy().tolist()
    sides = (ordered["direction"].to_numpy() != "bid").astype(int).tolist()
    row = 0
    for k in np.argsort(instants, kind="stable"):
        stop = int(np.searchsorted(stamps, instants[k], side="right"))
        for i in range(row, stop):
            book.update(prices[i], volumes[i], sides[i])
        row = max(row, stop)
        yield int(k), book.quoted_bids(), book.quoted_asks()


def get_spread(quotes: pd.DataFrame) -> pd.DataFrame:
    """Extract the bid/ask spread from the quotes.

    This function returns the best bid and ask quotes, one row each time
    they change; :func:`quoted_spread` returns the width of the spread.

    Parameters
    ----------
    quotes : pandas.DataFrame
        The best bid and ask over time, such as the run's depth summary, with
        ``timestamp``, ``best_bid_price``, ``best_bid_vol``,
        ``best_ask_price`` and ``best_ask_vol``.

    Returns
    -------
    pandas.DataFrame
        A pandas DataFrame with the bid/ask spread data.
    """
    validate_columns(
        quotes,
        {
            "timestamp",
            "best_bid_price",
            "best_bid_vol",
            "best_ask_price",
            "best_ask_vol",
        },
        "get_spread",
    )

    spread = quotes[
        [
            "timestamp",
            "best_bid_price",
            "best_bid_vol",
            "best_ask_price",
            "best_ask_vol",
        ]
    ]
    changes = (
        spread[
            ["best_bid_price", "best_bid_vol", "best_ask_price", "best_ask_vol"]
        ].diff()
        != 0
    ).any(axis=1)
    return spread[changes]


def quoted_spread(
    quotes: pd.DataFrame, *, window: str | pd.Timedelta | None = None
) -> pd.DataFrame:
    """Measure the quoted spread, best ask minus best bid, through time.

    :func:`get_spread` returns the best bid and ask quotes as they change;
    this function returns the width of the spread itself, in the quote
    currency and in basis points of the mid-price.

    Only quotes that can be read as a price count
    (:func:`readable_quotes`): a side with nothing resting on it or a
    crossed book has no spread, so the last readable spread holds until the
    next one.

    Parameters
    ----------
    quotes : pandas.DataFrame
        A depth summary, or any frame with ``timestamp``,
        ``best_bid_price`` and ``best_ask_price``.  Prices may be integer
        ticks, with ``tick_size`` on the frame's ``attrs`` (as on a
        pipeline result), or display prices.
    window : str or pandas.Timedelta, optional
        A fixed duration such as ``"1min"``.  ``None`` (the default) returns
        one row per readable quote.  With a window, the result has one row
        per window from the first quote to the last, and each spread is
        weighted by how long it held.  A window with no quote of its own
        holds the spread that stood when it began.  Windows count from the
        Unix epoch.

    Returns
    -------
    pandas.DataFrame
        Rows are in time order.  Without *window*: ``timestamp``, ``spread``
        (in the quote currency, whether the frame holds integer ticks or
        display prices) and ``spread_bps`` (the spread in basis points of
        the mid-price).

        With *window*: ``timestamp`` (the start of the window), ``spread``
        and ``spread_bps`` (each the mean over the window, weighted by
        time), and ``spread_min`` and ``spread_max`` (the smallest and
        largest spread in the window, in the quote currency).

    Raises
    ------
    ConfigError
        If required columns are missing, *window* is not a fixed duration,
        or the prices are integer ticks and the frame carries no
        ``tick_size``.
    """
    validate_columns(
        quotes, {"timestamp", "best_bid_price", "best_ask_price"}, "quoted_spread"
    )
    step = None if window is None else fixed_window(window, "quoted_spread: window")
    scale = price_scale(quotes, "quoted_spread", "best_bid_price")
    quotes = readable_quotes(quotes).sort_values("timestamp", kind="stable")
    bid, ask = _bid_ask(quotes)
    width = ask - bid
    out = pd.DataFrame(
        {
            "timestamp": quotes["timestamp"].to_numpy(),
            "spread": width / scale,
            "spread_bps": 1e4 * width / _mid_price(bid, ask),
        }
    )
    if step is None:
        return out
    if out.empty:
        return pd.DataFrame(
            {
                "timestamp": out["timestamp"],
                "spread": pd.Series(dtype=float),
                "spread_bps": pd.Series(dtype=float),
                "spread_min": pd.Series(dtype=float),
                "spread_max": pd.Series(dtype=float),
            }
        )
    return _windowed_spread(out, step)


def _windowed_spread(spread: pd.DataFrame, step: pd.Timedelta) -> pd.DataFrame:
    """The :func:`quoted_spread` rows, as time-weighted means per window.

    The spread is a step function: each value holds until the next.  Adding
    a point at every window start, carrying the value that held there,
    splits the steps at the window edges, so each window weighs exactly the
    time inside it.
    """
    held = spread.sort_values("timestamp", kind="stable").groupby("timestamp").last()
    first = window_start(pd.Series(held.index[:1]), step).iloc[0]
    edges = pd.date_range(first + step, held.index[-1], freq=step)
    held = held.reindex(held.index.union(edges)).ffill()
    stamps = pd.DatetimeIndex(held.index).asi8
    # The last point closes the data, so it holds for no time.
    held["weight"] = np.diff(stamps, append=stamps[-1]).astype(float)
    held["window"] = window_start(pd.Series(held.index), step).to_numpy()
    for column in ("spread", "spread_bps"):
        held[f"{column}_x_weight"] = held[column] * held["weight"]
    by_window = held.groupby("window", sort=True)
    weight = by_window["weight"].sum()
    out = pd.DataFrame({"timestamp": weight.index})
    for column in ("spread", "spread_bps"):
        weighted = by_window[f"{column}_x_weight"].sum() / weight.replace(0, np.nan)
        # A window that holds only the closing point has no time to weigh.
        out[column] = weighted.fillna(by_window[column].mean()).to_numpy()
    out["spread_min"] = by_window["spread"].min().to_numpy()
    out["spread_max"] = by_window["spread"].max().to_numpy()
    return out


#: The accepted spellings of a quote frame's best bid and best ask, most
#: specific first.
_BID_ASK_COLUMNS: tuple[tuple[str, str], ...] = (
    ("best_bid_price", "best_ask_price"),
    ("best_bid", "best_ask"),
    ("bid", "ask"),
)


def _bid_ask_pair(quotes: pd.DataFrame) -> tuple[str, str] | None:
    """The first bid/ask column pair *quotes* carries, or ``None``.

    :func:`readable_quotes` tests this pair, and
    :mod:`ob_analytics.trade_sign` averages it into a midpoint.
    """
    for bid_column, ask_column in _BID_ASK_COLUMNS:
        if bid_column in quotes.columns and ask_column in quotes.columns:
            return bid_column, ask_column
    return None


def readable_quotes(quotes: pd.DataFrame) -> pd.DataFrame:
    """Return the rows of *quotes* whose book can be read as a price.

    This is the package's one test of a usable quote.  The measurements
    that read a quote apply it: the mid a trade arrived into
    (:func:`~ob_analytics.trade_sign.mid_before`, and so Lee-Ready and the
    effective spread), the mid at an instant
    (:func:`~ob_analytics.trade_sign.prevailing_mid`), the spread a hidden
    trade printed inside (:func:`~ob_analytics.hidden_liquidity.hidden_trades`),
    the book columns of the feature table
    (:func:`~ob_analytics.features.features`), the micro-price
    (:func:`micro_price`) and the mids of :func:`book_signals`, the mids the
    trade tape, the price view, the book signals and the depth heatmap draw,
    the mid line of the book ladder and the price range of the book replay,
    and the empty sides of the Level 1 quote table
    (:class:`~ob_analytics.metrics.L1TickerMetric`).

    Two states get through a depth summary that are not books anything could
    have traded against, and both would otherwise reach a reader as ordinary
    numbers:

    **A side with nothing resting on it.**  The depth engine writes a price
    and a volume of ``0`` for an empty side, which is a marker and not a
    price.  Taken at face value it makes a spread the width of the whole
    instrument, a mid at half the other side, and a micro-price of zero:
    three finite numbers, none of them true, and none of them marked.

    **A crossed book**, where the best bid is above the best ask.  A diff feed
    can hold genuinely crossed resting orders, so this is an expected state on
    such a feed rather than a fault, but its midpoint is not a price and its
    spread is negative.  A *locked* book, bid equal to ask, is a real state at
    a spread of zero and is kept.

    A reader that drops these rows reaches back to the last quote that could be
    read, the way it reaches back over any other instant with no quote of its
    own.  The test reads the first bid/ask pair the frame carries:
    ``best_bid_price`` / ``best_ask_price``, ``best_bid`` / ``best_ask``, or
    ``bid`` / ``ask``.  A frame with none of them cannot be tested and is
    returned unchanged.

    Parameters
    ----------
    quotes : pandas.DataFrame
        Book snapshots: a pipeline ``depth_summary``, or any frame shaped
        like one.

    Returns
    -------
    pandas.DataFrame
        The readable rows, in their original order.
    """
    if _bid_ask_pair(quotes) is None:
        return quotes
    return quotes[_readable_rows(quotes)]


def _quoted(prices: pd.Series | np.ndarray) -> np.ndarray:
    """Where a best price is a quote, and not the ``0`` of an empty side."""
    return np.asarray(prices, dtype=float) > 0


def _bid_ask(quotes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The bid and ask prices of *quotes*, from the pair :func:`_bid_ask_pair` finds."""
    pair = _bid_ask_pair(quotes)
    if pair is None:
        raise ConfigError(
            "quotes need a bid/ask column pair: "
            + ", ".join(f"{bid} / {ask}" for bid, ask in _BID_ASK_COLUMNS)
        )
    return quotes[pair[0]].to_numpy(dtype=float), quotes[pair[1]].to_numpy(dtype=float)


def _readable_rows(quotes: pd.DataFrame) -> np.ndarray:
    """Which rows of *quotes* :func:`readable_quotes` keeps, by position."""
    bid, ask = _bid_ask(quotes)
    return _quoted(bid) & _quoted(ask) & (bid <= ask)


def _mid_price(bid: pd.Series | np.ndarray, ask: pd.Series | np.ndarray) -> np.ndarray:
    """The plain mid-price: the average of the best bid and the best ask.

    This is the package's one mid-price formula.  It does not test the
    quote; callers that need only readable rows apply
    :func:`readable_quotes` or :func:`_readable_mid`.
    """
    return (np.asarray(bid, dtype=float) + np.asarray(ask, dtype=float)) / 2.0


def _readable_mid(quotes: pd.DataFrame) -> np.ndarray:
    """The midpoint of each row of *quotes*, ``NaN`` where it is not readable."""
    bid, ask = _bid_ask(quotes)
    return np.where(_readable_rows(quotes), _mid_price(bid, ask), np.nan)


# Two standard microstructure signals derived from the depth summary the
# engine already produces: the size-weighted mid (micro-price) and the
# order-book imbalance (OBI).  Both read the best bid/ask price and volume,
# and OBI can also cumulate the per-bps depth-bin volume columns.


def depth_bands(
    depth_summary: pd.DataFrame, *, interval: str | None = None
) -> pd.DataFrame:
    """Return the resting volume in each distance band over time.

    The bands are the depth summary's basis-point bins: ``bid_vol<N>bps`` is
    the bid volume in one ring of prices, out to *N* bps from the best bid,
    and ``ask_vol<N>bps`` the same for the asks.  Each ring holds only its own
    volume, so add the bands of a side to get its depth out to the farthest
    one.

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        Depth summary produced by :func:`summarize_depth`, with ``timestamp``
        and the ``bid_vol<N>bps`` / ``ask_vol<N>bps`` columns.
    interval : str, optional
        A length of time such as ``"1s"`` or ``"1min"``.  When given, each
        band is averaged over each interval, and the row is stamped at the end
        of its interval.  When ``None`` (the default), there is one row per
        timestamp of the summary: the last one when several rows share a
        timestamp, which is the book after all of them.

    Returns
    -------
    pandas.DataFrame
        ``timestamp``, then the bid bands and the ask bands, each from the
        touch outward.  The volumes are in the instrument's units, whether
        the summary holds integer lots (with ``lot_size`` on the frame's
        ``attrs``, as on a pipeline result) or display sizes.

    Raises
    ------
    ConfigError
        If *depth_summary* has no ``bid_vol<N>bps`` column, the bid and ask
        bands differ, or the volumes are integers and the frame carries no
        ``lot_size``.
    """
    bid_bins = depth_bins(depth_summary.columns, "bid")
    ask_bins = depth_bins(depth_summary.columns, "ask")
    bids = [b.column for b in bid_bins]
    asks = [b.column for b in ask_bins]
    if not bids:
        raise ConfigError(
            "depth_bands: no 'bid_vol<N>bps' columns in depth_summary. "
            f"Columns: {list(depth_summary.columns)}"
        )
    if [b.bps for b in bid_bins] != [b.bps for b in ask_bins]:
        raise ConfigError(
            f"depth_bands: the bid bands {bids} and the ask bands {asks} differ."
        )
    bands = bids + asks
    scale = size_scale(depth_summary, "depth_bands", bids[0])
    frame = depth_summary[["timestamp", *bands]].drop_duplicates(
        subset="timestamp", keep="last"
    )
    frame = frame.assign(
        **{c: frame[c].to_numpy(dtype=np.float64) / scale for c in bands}
    )
    if interval is None:
        return frame.reset_index(drop=True)
    step = pd.Timedelta(interval)
    frame = frame.set_index("timestamp")
    averaged = frame.groupby(pd.DatetimeIndex(frame.index).floor(step)).mean()
    averaged.index = pd.DatetimeIndex(averaged.index) + step
    return averaged.rename_axis("timestamp").reset_index()


def _bin_window_ticks(best: np.ndarray, side: str, bps: int, bins: int) -> np.ndarray:
    """How many ticks the depth bins of *side* reach over, from each *best* price.

    *best* is in integer ticks.  The count is the window
    :class:`DepthSummaryEngine` shares out among the bins, by the same
    arithmetic.  The last tick of the window is in no bin, so the bins of a
    row hold the ticks at distances ``0`` to ``count - 2`` from its best
    price, and the best price itself when the count is ``1``.
    """
    width = bps * bins * 0.0001
    if side == "ask":
        return np.rint((1 + width) * best).astype(np.int64) + 1 - best + 1
    return best - np.rint((1 - width) * best).astype(np.int64) + 1


def _tick_bands(depth_summary: pd.DataFrame) -> pd.DataFrame | None:
    """Return the resting volume at each whole-tick distance from the best price.

    When the depth bins are narrower than one tick, each tick of the window
    they cover is alone in one bin, and which bin it is depends on the best
    price of the row.  This reads every row's bins back into distances in
    ticks, so the size resting one tick from the best price stays in one
    column however the best price moves.  The result is exact: it holds the
    same volumes as the bins, in other columns.

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        As for :func:`depth_bands`, with ``best_bid_price`` and
        ``best_ask_price`` too.  Float prices need ``tick_size`` on the
        frame's ``attrs``.

    Returns
    -------
    pandas.DataFrame or None
        ``timestamp``, then ``bid_vol<K>ticks`` and ``ask_vol<K>ticks`` for
        each distance ``K`` from ``0`` (the best price) outward, one row per
        timestamp as :func:`depth_bands` gives them.  A distance the bins of
        a row do not reach holds ``0`` there.  ``None`` when a row's bins
        hold more than one tick each, when the frame has no rows or no best
        prices, or when its prices are floats and it carries no
        ``tick_size``.
    """
    quotes = ("best_bid_price", "best_ask_price")
    if depth_summary.empty or not set(quotes) <= set(depth_summary.columns):
        return None
    integer_ticks = all(
        pd.api.types.is_integer_dtype(depth_summary[c].dtype) for c in quotes
    )
    tick_size = 1.0 if integer_ticks else depth_summary.attrs.get("tick_size")
    if not tick_size:
        return None
    last = depth_summary.drop_duplicates(subset="timestamp", keep="last")
    bands = depth_bands(last)
    found = depth_bins(bands.columns)
    bps = found[0].bps
    count = len(found) // 2
    if [b.bps for b in found[:count]] != list(range(bps, bps * count + 1, bps)):
        return None
    sides: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    reach = 1
    for side in DEPTH_BIN_SIDES:
        price = last[f"best_{side}_price"].to_numpy(dtype=np.float64)
        best = np.rint(np.where(_quoted(price), price, 0.0) / tick_size).astype(
            np.int64
        )
        ticks = np.maximum(_bin_window_ticks(best, side, bps, count) - 1, 1)
        if best.max() > 0:
            if ticks[best > 0].max() > count:
                return None
            reach = max(reach, int(ticks[best > 0].max()))
        volumes = bands[[b.column for b in found if b.side == side]].to_numpy()
        sides[side] = (best, ticks, volumes)
    out: dict[str, np.ndarray] = {}
    breaks = np.empty(count, dtype=np.int64)
    for side, (best, ticks, volumes) in sides.items():
        by_distance = np.zeros((len(best), reach), dtype=np.float64)
        for price in np.unique(best[best > 0]):
            rows = np.flatnonzero(best == price)
            held = int(ticks[rows[0]])
            _depth_replay.fill_breaks(held + 1, count, breaks)
            first_bin = np.searchsorted(breaks, np.arange(held), side="left")
            by_distance[np.ix_(rows, np.arange(held))] = volumes[
                np.ix_(rows, first_bin)
            ]
        for distance in range(reach):
            out[f"{side}_vol{distance}ticks"] = by_distance[:, distance]
    frame = pd.DataFrame(out)
    frame.insert(0, "timestamp", bands["timestamp"])
    return frame


def book_shape(depth_summary: pd.DataFrame) -> pd.DataFrame:
    """Return the average resting volume in each depth bin: the shape of the book.

    The bins are the depth summary's basis-point bins, as
    :func:`depth_bands` reads them.  Each side's bins are measured from the
    best price on that side, and the first bin holds the best price.  The
    average is weighted by time: each row of the summary counts for as long
    as the book stayed that way, up to the next timestamp.  The last
    timestamp closes the run and counts for no time.  When every row shares
    one timestamp, each bin holds the volume of the last row there.

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        Depth summary produced by :func:`summarize_depth`, with ``timestamp``
        and the ``bid_vol<N>bps`` / ``ask_vol<N>bps`` columns.  Slice it
        first to average over part of the run.

    Returns
    -------
    pandas.DataFrame
        One row per side and bin: ``side`` (``"bid"`` or ``"ask"``), ``bps``
        (how far the bin reaches from the best price on its side) and
        ``volume`` (the average resting volume in the bin, in the
        instrument's units).  The bids come first, then the asks, each from
        the touch outward.  ``volume`` is ``NaN`` when *depth_summary* has no
        rows.

    Raises
    ------
    ConfigError
        As :func:`depth_bands` does: no ``bid_vol<N>bps`` column, bid and ask
        bins that differ, or integer volumes with no ``lot_size``.
    """
    bands = depth_bands(depth_summary)
    bins = depth_bins(bands.columns)
    volumes = bands[[b.column for b in bins]].to_numpy(dtype=np.float64)
    stamps = pd.DatetimeIndex(bands["timestamp"]).asi8
    held = np.diff(stamps, append=stamps[-1:]).astype(np.float64)
    if len(volumes) == 0:
        mean = np.full(len(bins), np.nan)
    elif held.sum() > 0:
        mean = held @ volumes / held.sum()
    else:
        mean = volumes[-1]
    return pd.DataFrame(
        {
            "side": [b.side for b in bins],
            "bps": np.array([b.bps for b in bins], dtype=np.int64),
            "volume": mean,
        }
    )


def micro_price(
    quotes: pd.DataFrame,
    *,
    stoikov_adjustment: pd.Series | np.ndarray | float | None = None,
) -> pd.Series:
    """Size-weighted mid price (the micro-price) at the touch.

    The micro-price weights each best quote by the size resting on the
    *opposite* side::

        micro = (best_bid_price * best_ask_vol + best_ask_price * best_bid_vol)
                / (best_bid_vol + best_ask_vol)

    so it leans toward the side carrying the heavier opposite book -- the
    direction price is more likely to move.  It is equivalent to the plain mid
    plus a spread-scaled touch imbalance::

        micro = mid + (spread / 2) * (best_bid_vol - best_ask_vol)
                                     / (best_bid_vol + best_ask_vol)

    Stoikov (2018), "The micro-price: A high frequency estimator of future
    prices", refines this by replacing the linear imbalance term with a
    correction ``g(imbalance, spread)`` fitted from data.  Fitting that
    correction is outside this function: pass a fitted per-row correction as
    *stoikov_adjustment* to add it to the weighted mid and obtain the refined
    estimator.  The default (``None``) returns the plain weighted mid, which is
    the zeroth-order Stoikov estimator.

    Parameters
    ----------
    quotes : pandas.DataFrame
        The best bid and ask over time, such as the run's depth summary, with
        ``best_bid_price``, ``best_bid_vol``, ``best_ask_price`` and
        ``best_ask_vol`` columns.
    stoikov_adjustment : pandas.Series, numpy.ndarray, float or None, optional
        Optional additive Stoikov correction (see above), in the quote
        currency, whether the prices are integer ticks (with
        ``quotes.attrs["tick_size"]``, as on a pipeline result) or
        display floats.  Default ``None``.

    Returns
    -------
    pandas.Series
        The micro-price per row, indexed like *quotes*, in the units of
        its prices.  A row whose
        quote cannot be read as a price (:func:`readable_quotes`: an empty
        side or a crossed book) is ``NaN``, and so is a row with no size at
        the touch.

    Raises
    ------
    ConfigError
        If a required column is missing, or *stoikov_adjustment* is given for
        integer prices with no ``tick_size`` on the frame's ``attrs``.
    """
    validate_columns(
        quotes,
        {"best_bid_price", "best_bid_vol", "best_ask_price", "best_ask_vol"},
        "micro_price",
    )

    bid_price = quotes["best_bid_price"].to_numpy(dtype=float)
    ask_price = quotes["best_ask_price"].to_numpy(dtype=float)
    bid_vol = quotes["best_bid_vol"].to_numpy(dtype=float)
    ask_vol = quotes["best_ask_vol"].to_numpy(dtype=float)

    denominator = bid_vol + ask_vol
    with np.errstate(invalid="ignore", divide="ignore"):
        weighted = np.where(
            (denominator > 0) & _readable_rows(quotes),
            (bid_price * ask_vol + ask_price * bid_vol) / denominator,
            np.nan,
        )

    if stoikov_adjustment is not None:
        scale = price_scale(quotes, "micro_price", "best_bid_price")
        weighted = weighted + np.asarray(stoikov_adjustment, dtype=float) * scale

    return pd.Series(weighted, index=quotes.index, name="micro_price")


def book_imbalance(depth_summary: pd.DataFrame, *, levels: int = 1) -> pd.Series:
    """Order-book imbalance (OBI) from resting volume.

    OBI is the signed share of resting volume on the bid side::

        obi = (bid_vol - ask_vol) / (bid_vol + ask_vol)

    ranging from ``-1`` (all volume on the ask) to ``+1`` (all on the bid);
    ``0`` is a balanced book.

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        Depth summary produced by :func:`summarize_depth`.
    levels : int, optional
        Depth over which to measure the imbalance.  ``1`` (default) uses the
        touch only -- ``best_bid_vol`` and ``best_ask_vol``.  ``levels > 1``
        cumulates resting volume over the first ``levels - 1`` bps depth bins
        (the ``{side}_vol{N}bps`` columns, which already include the touch), so
        the measured window grows monotonically with *levels*.

    Returns
    -------
    pandas.Series
        OBI per row, indexed like *depth_summary*.  Rows whose total volume is
        zero are ``NaN`` rather than a divide-by-zero error.

    Raises
    ------
    ConfigError
        If *levels* is below ``1`` or exceeds the available depth bins.
    """
    if levels < 1:
        raise ConfigError(f"levels must be >= 1, got {levels}")

    if levels == 1:
        validate_columns(
            depth_summary, {"best_bid_vol", "best_ask_vol"}, "book_imbalance"
        )
        bid_vol = depth_summary["best_bid_vol"].to_numpy(dtype=float)
        ask_vol = depth_summary["best_ask_vol"].to_numpy(dtype=float)
    else:
        bid_cols = [b.column for b in depth_bins(depth_summary.columns, "bid")]
        ask_cols = [b.column for b in depth_bins(depth_summary.columns, "ask")]
        take = levels - 1
        available = min(len(bid_cols), len(ask_cols))
        if take > available:
            raise ConfigError(
                f"levels={levels} needs {take} depth bins, but the summary has "
                f"{available}"
            )
        bid_vol = depth_summary[bid_cols[:take]].to_numpy(dtype=float).sum(axis=1)
        ask_vol = depth_summary[ask_cols[:take]].to_numpy(dtype=float).sum(axis=1)

    denominator = bid_vol + ask_vol
    with np.errstate(invalid="ignore", divide="ignore"):
        imbalance = np.where(denominator > 0, (bid_vol - ask_vol) / denominator, np.nan)

    return pd.Series(imbalance, index=depth_summary.index, name="book_imbalance")


def imbalance_levels(depth_summary: pd.DataFrame, levels: int) -> int:
    """Return *levels* clamped to the depth *depth_summary* carries.

    The result is a level count :func:`book_imbalance` accepts: at least ``1``
    (the touch) and at most one more than the depth bins both sides carry.  A
    summary with fewer bins than asked for then gives a shallower reading
    rather than the error :func:`book_imbalance` raises.
    """
    available = min(
        len(depth_bins(depth_summary.columns, "bid")),
        len(depth_bins(depth_summary.columns, "ask")),
    )
    return max(1, min(levels, available + 1))


def book_signals(
    depth_summary: pd.DataFrame,
    *,
    levels: int = 5,
    stoikov_adjustment: pd.Series | np.ndarray | float | None = None,
) -> pd.DataFrame:
    """Append fair-value and pressure signal columns to a depth summary.

    Returns a *copy* of *depth_summary* with four columns added; existing
    columns are left untouched, so current consumers keep working.

    ``mid_price``
        Plain mid ``(best_bid_price + best_ask_price) / 2``.
    ``micro_price``
        Size-weighted mid from :func:`micro_price`.
    ``obi``
        Touch order-book imbalance -- :func:`book_imbalance` with ``levels=1``.
    ``obi_depth``
        Cumulative-depth order-book imbalance over *levels* --
        :func:`book_imbalance` with ``levels=levels``.

    A row whose quote cannot be read as a price (:func:`readable_quotes`: an
    empty side or a crossed book) has no mid of either kind: both are
    ``NaN``.  Its imbalance columns are kept, since all the volume resting on
    one side is a true imbalance.

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        Depth summary produced by :func:`summarize_depth`.
    levels : int, optional
        Depth for the cumulative ``obi_depth`` column.  Default ``5`` (the
        touch plus the first four bps depth bins).  Clamped to the number of
        depth bins actually present, so a summary with fewer bins does not
        raise.
    stoikov_adjustment : pandas.Series, numpy.ndarray, float or None, optional
        Forwarded to :func:`micro_price`.

    Returns
    -------
    pandas.DataFrame
        A copy of *depth_summary* with the signal columns appended.
    """
    validate_columns(
        depth_summary,
        {"best_bid_price", "best_bid_vol", "best_ask_price", "best_ask_vol"},
        "book_signals",
    )

    effective_levels = imbalance_levels(depth_summary, levels)

    result = depth_summary.copy()
    result["mid_price"] = _readable_mid(depth_summary)
    result["micro_price"] = micro_price(
        depth_summary, stoikov_adjustment=stoikov_adjustment
    )
    result["obi"] = book_imbalance(depth_summary, levels=1)
    result["obi_depth"] = book_imbalance(depth_summary, levels=effective_levels)
    return result
