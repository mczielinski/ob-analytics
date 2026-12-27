"""LOBSTER data format support.

Provides loader, trade reader, writer, and source descriptor
for the LOBSTER limit-order-book data set
(https://lobsterdata.com).

LOBSTER message files contain six headerless columns::

    Time, EventType, OrderID, Size, Price, Direction

Event types:
    1 = Submission of a new limit order
    2 = Cancellation (partial deletion)
    3 = Deletion (total cancellation)
    4 = Execution of a visible limit order
    5 = Execution of a hidden limit order
    6 = Cross trade (non-book)
    7 = Trading halt indicator

Prices are integers scaled by 10 000 (e.g. 2459800 = $245.98).
Timestamps are seconds after midnight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from loguru import logger

from ob_analytics._utils import (
    attach_ingest_seq,
    checked_labels,
    datetime_to_seconds_after_midnight,
    empty_trades,
    finite_floats,
    lots_to_size,
    read_csv_file,
    require_per_order_events,
    seconds_after_midnight_to_datetime,
    to_grid,
)
from ob_analytics._warnings import warn_at_caller
from ob_analytics.config import InstrumentGrid, PipelineConfig, SourceSettings
from ob_analytics.depth import (
    BookLevels,
    DepthSummaryEngine,
    book_levels,
    price_level_volume,
)
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import (
    Clocks,
    DataWriter,
    EventLoader,
    FeedType,
    Level,
    RunContext,
    TradeAttribution,
    TradeReader,
    WriteTarget,
)
from ob_analytics.quality import CROSSED_TOLERANCE_PCT, book_crossing
from ob_analytics.schemas import (
    BOOK_SIDE_DTYPE,
    TRADE_DTYPES,
    TRADE_SIDE_DTYPE,
    attach_instrument_identity,
    cast_columns,
    cast_events,
    time_order_keys,
    validate_columns,
)

__all__ = [
    "LOBSTER_PRICE_DIVISOR",
    "LobsterLoader",
    "LobsterSource",
    "LobsterTradeReader",
    "LobsterWriter",
    "lobster_depth_from_orderbook",
    "lobster_venue_book",
]


_LOBSTER_COLS = ["time", "event_type", "id", "volume", "price", "direction"]

LOBSTER_DEFAULT_TZ = "America/New_York"
"""Default venue time zone for a LOBSTER session.

LOBSTER distributes US equity data (NASDAQ), whose trading day is on New York
time.  Its timestamps are seconds after *local* midnight with no zone, so
converting them to the shared UTC clock needs this.  Override per run via
``RunContext(session_tz=...)`` for a capture from another zone."""

_EVENT_TYPE_TO_ACTION: dict[int, str] = {
    1: "created",
    2: "changed",
    3: "deleted",
    4: "changed",
    5: "changed",
}

_ACTION_TO_EVENT_TYPE: dict[str, int] = {
    "created": 1,
    "deleted": 3,
}

_DIRECTION_MAP: dict[int, str] = {1: "bid", -1: "ask"}
_DIRECTION_REVERSE: dict[str, int] = {"bid": 1, "ask": -1}

_DUMMY_BID_PRICE = -9999999999
_DUMMY_ASK_PRICE = 9999999999

LOBSTER_PRICE_DIVISOR = 10_000
"""LOBSTER's price encoding: a price in its files is a whole number of
ten-thousandths of a dollar, so it divides by this to reach dollars."""

#: The grid of LOBSTER's own data: a cent tick and whole shares.  One lot is
#: one share, so the canonical integer size is the venue's own count.
LOBSTER_GRID = InstrumentGrid(tick_size=0.01, lot_size=1.0)


class LobsterLoader:
    """Load raw limit-order events from LOBSTER message files.

    Satisfies the :class:`~ob_analytics.protocols.EventLoader` protocol.

    Parameters
    ----------
    config : PipelineConfig, optional
        Pipeline configuration: the instrument's ``tick_size`` and
        ``lot_size``.  A grid field it does not set comes from LOBSTER's own
        grid (:data:`LOBSTER_GRID`), as in a pipeline run.  The file's price
        encoding
        (:data:`LOBSTER_PRICE_DIVISOR`) is part of the format, not a setting.
        An order's price that is not a whole number of ticks raises
        ``ConfigError``; a size between two lots is rounded with a warning.
        An execution's price can lie between two ticks (a hidden order filled
        at the midpoint), and a halt's price is a code, so neither is checked:
        both are rounded to the nearest tick.
    trading_date : str or pd.Timestamp
        The calendar date of the trading session (LOBSTER timestamps are
        seconds after midnight and need a date anchor).
    session_tz : str, optional
        The venue's local time zone, used to place the session's seconds after
        midnight on the shared UTC clock.  Defaults to
        :data:`LOBSTER_DEFAULT_TZ` (``"America/New_York"``), correct for LOBSTER's
        US equity data.  Kept as the :attr:`session_tz` attribute, which a
        pipeline run records as
        :attr:`~ob_analytics.pipeline.PipelineResult.session_tz`.
    venue, symbol : str, optional
        Optional instrument identity.  When either is supplied, the loaded
        frame gains per-row ``venue`` / ``symbol`` columns; ``venue`` falls
        back to ``"lobster"`` when only ``symbol`` is given.  Both ``None``
        (the default) leaves the frame untagged.  The instrument ticker lives
        in the LOBSTER filename, so pass it as ``symbol`` when you want it on
        the rows.
    """

    #: The source venue used to fill the ``venue`` column when identity tagging
    #: is on but no explicit venue was supplied.
    _VENUE = "lobster"

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        trading_date: str | pd.Timestamp,
        session_tz: str = LOBSTER_DEFAULT_TZ,
        venue: str | None = None,
        symbol: str | None = None,
    ) -> None:
        self._config = LOBSTER_GRID.config(config)
        self._trading_date = pd.Timestamp(trading_date).normalize()
        self._session_tz = session_tz
        self._venue = venue
        self._symbol = symbol
        #: Trading-halt (event_type 7) and cross-trade (event_type 6) rows,
        #: split out during :meth:`load` (LOBSTER-only; ``None`` if absent).
        #: Neither type reaches the events frame. Public so callers can read
        #: them after a run, for example to append a halts panel to the
        #: gallery model's ``analytics``.
        self.trading_halts: pd.DataFrame | None = None
        self.cross_trades: pd.DataFrame | None = None
        #: Path to the companion LOBSTER orderbook file, discovered during
        #: :meth:`load`. Public so :class:`LobsterSource` can read it for depth
        #: computation without reaching into a private attribute.
        self.orderbook_path: Path | None = None
        #: Number of rows in the message file read by :meth:`load`, every
        #: event type included: the number of rows its orderbook file must
        #: have.
        self.message_rows: int | None = None

    @property
    def session_tz(self) -> str | None:
        """The venue's time zone the session's seconds are placed in."""
        return self._session_tz

    def load(self, path: Any) -> pd.DataFrame:
        """Load LOBSTER message data and return a cleaned events DataFrame.

        Parameters
        ----------
        path : str, Path, or directory
            Path to a LOBSTER message CSV, or a directory containing
            message/orderbook file pairs.  When a directory is given the
            loader auto-discovers files by the LOBSTER naming convention.

        Returns
        -------
        pandas.DataFrame
        """
        path = Path(path)
        msg_path = self._resolve_message_file(path)

        logger.info("LobsterLoader: reading {}", msg_path)
        where = f"LobsterLoader.load({msg_path})"
        raw = read_csv_file(msg_path, where, header=None)
        # Given names, read_csv would take a seventh column as the index and
        # fill a missing one with NaN, so the count is checked first.
        if raw.shape[1] != len(_LOBSTER_COLS):
            raise ConfigError(
                f"LobsterLoader: {msg_path} has {raw.shape[1]} column(s); a "
                f"LOBSTER message file has {len(_LOBSTER_COLS)} "
                f"({', '.join(_LOBSTER_COLS)})."
            )
        raw.columns = _LOBSTER_COLS
        self.message_rows = len(raw)
        # Every column of a message file is a number.  A row cut short, or a
        # cell that is empty or a word, is refused here rather than dropped
        # by the event-type filter below or read as a time it is not.
        for column, what in (("time", "time"), ("id", "order id")):
            raw[column] = finite_floats(raw[column], what, where)
        for column, allowed in (
            ("event_type", range(1, 8)),
            ("direction", _DIRECTION_MAP),
        ):
            raw[column] = finite_floats(raw[column], column, where)
            checked_labels(raw[column], column, where, allowed=allowed)
        raw[["event_type", "id", "direction"]] = raw[
            ["event_type", "id", "direction"]
        ].astype("int64")

        cfg = self._config

        # Canonical price is integer ticks (issue #155).  LOBSTER stores a raw
        # integer in ten-thousandths of a dollar, so divide by the feed's
        # encoding scale to reach the quote currency, then quantise to ticks.
        # The price is checked before the division, which a word would break.
        # A price off the tick grid is refused (issue #500) on the order rows
        # (types 1-3), whose price is a book level.  An execution (types 4-6)
        # can print between two ticks (a hidden order filled at the midpoint),
        # and a halt (type 7) holds a code (-1, 0 or 1); those are rounded.
        raw_price = finite_floats(raw["price"], "price", where)
        raw["price"] = to_grid(
            raw_price / LOBSTER_PRICE_DIVISOR,
            cfg.tick_size,
            kind="price",
            column="price",
            where=where,
            checked=raw["event_type"].isin([1, 2, 3]).to_numpy(),
        )
        # Canonical size is integer lots (issue #226).  LOBSTER's Size column is
        # already a whole share count and its ``lot_size`` default is 1, so this
        # keeps the venue's own integer rather than routing it through a float.
        raw["volume"] = to_grid(
            raw["volume"], cfg.lot_size, kind="size", column="size", where=where
        )

        raw["timestamp"] = seconds_after_midnight_to_datetime(
            raw["time"], self._trading_date, self._session_tz
        )
        raw["exchange_timestamp"] = raw["timestamp"]

        raw["raw_event_type"] = raw["event_type"]
        raw["direction"] = raw["direction"].map(_DIRECTION_MAP)

        is_halt = (raw["event_type"] == 7).to_numpy()
        halts = raw[is_halt].copy()
        halts["halt_code"] = np.asarray(raw_price)[is_halt].round().astype("int64")
        cross = raw[raw["event_type"] == 6].copy()
        self.trading_halts = halts if not halts.empty else None
        self.cross_trades = cross if not cross.empty else None

        events = raw[raw["event_type"].isin(_EVENT_TYPE_TO_ACTION)].copy()
        events["action"] = events["event_type"].map(_EVENT_TYPE_TO_ACTION)

        # Canonical volume semantics (see schemas.py): ``volume`` is the
        # order's outstanding size after the event (created/changed) or the
        # size removed (deleted); ``fill`` is the *executed* delta (visible
        # and hidden executions only).  LOBSTER's raw Size column is a
        # per-event delta for cancels/executions, so outstanding size is
        # derived per order; the raw delta is preserved in ``raw_size``.
        events["raw_size"] = events["volume"]
        sizes = events["volume"].to_numpy()
        etypes = events["event_type"].to_numpy()

        rem_after = (
            pd.Series(np.where(etypes == 1, sizes, -sizes))
            .groupby(events["id"].to_numpy())
            .cumsum()
            .to_numpy()
        )
        # Deleted rows report the size removed (= outstanding immediately
        # before the delete), matching the Bitstamp convention.
        derived = np.where(etypes == 3, rem_after + sizes, rem_after)

        # Orders first seen mid-stream — the pre-existing opening book and
        # hidden executions (which all share LOBSTER's native id=0) — have no
        # submission to anchor the cumsum; their rows keep the raw delta.
        derivable = (
            events.groupby("id")["event_type"].transform("first").to_numpy() == 1
        )
        events["volume"] = np.where(derivable, derived, sizes)

        # Integer lots, like ``volume`` and ``raw_size`` it is taken from: a
        # ``0.0`` here would widen the whole column to float and hand every
        # consumer base-asset-looking floats that are really lot counts.
        events["fill"] = np.where(
            events["event_type"].isin([4, 5]),
            events["raw_size"],
            0,
        )

        # ``original_number`` captures the 1-based row in the message
        # file (gaps appear where halt/cross/other event types were filtered
        # out above). ``event_id`` is a contiguous 1..N surrogate. These match
        # the Bitstamp loader's convention so trade provenance (maker_og /
        # taker_og) is comparable across formats.
        events = events.reset_index().rename(columns={"index": "original_number"})
        events["original_number"] = events["original_number"] + 1
        events["event_id"] = np.arange(1, len(events) + 1)

        events = events[
            [
                "id",
                "timestamp",
                "exchange_timestamp",
                "price",
                "volume",
                "action",
                "direction",
                "fill",
                "event_id",
                "original_number",
                "raw_event_type",
                "raw_size",
            ]
        ]

        logger.info(
            "LobsterLoader: {} events ({} executions, {} halts, {} cross trades)",
            len(events),
            (events["raw_event_type"].isin([4, 5])).sum(),
            len(halts),
            len(cross),
        )

        # Local monotonic ingest counter (opt-in, so the default frame is
        # unchanged).  LOBSTER message files carry no venue sequence, so only
        # ``ingest_seq`` is attached; ``sequence`` stays absent.
        if self._config.track_sequence:
            events = attach_ingest_seq(events)

        self.orderbook_path = self._resolve_orderbook_file(path)

        # Optional per-row instrument identity (issue #147); a no-op unless a
        # venue/symbol was supplied for the run.
        events = attach_instrument_identity(
            events,
            venue=self._venue,
            symbol=self._symbol,
            default_venue=self._VENUE,
        )

        return cast_events(events)

    @staticmethod
    def _glob_lobster_file(directory: Path, kind: str) -> Path | None:
        """Return the first ``*{kind}*.csv`` in *directory* (or None).

        Prefers the underscored ``*_{kind}*.csv`` form (LOBSTER's own naming)
        and falls back to the looser ``*{kind}*.csv``.
        """
        candidates = sorted(directory.glob(f"*_{kind}*.csv"))
        if not candidates:
            candidates = sorted(directory.glob(f"*{kind}*.csv"))
        return candidates[0] if candidates else None

    @staticmethod
    def _resolve_message_file(path: Path) -> Path:
        """Find the message CSV from *path* (file or directory)."""
        if path.is_file():
            return path
        if path.is_dir():
            found = LobsterLoader._glob_lobster_file(path, "message")
            if found is not None:
                return found
            raise FileNotFoundError(f"No LOBSTER message file found in {path}")
        raise FileNotFoundError(f"Path does not exist: {path}")

    @staticmethod
    def _resolve_orderbook_file(path: Path) -> Path | None:
        """Find the orderbook CSV from *path* (file or directory)."""
        path = Path(path)
        if path.is_dir():
            return LobsterLoader._glob_lobster_file(path, "orderbook")
        return None


class LobsterTradeReader:
    """Build trades directly from LOBSTER execution events.

    In LOBSTER, each execution event (type 4 or 5) represents the
    resting (maker) side of a trade.  This reader builds trade records
    directly from those rows in the events frame; no matching is needed
    because the data already pairs maker rows with executions.

    Satisfies the :class:`~ob_analytics.protocols.TradeReader` protocol.

    Parameters
    ----------
    config : PipelineConfig, optional
        Pipeline configuration.  A grid field it does not set comes from
        LOBSTER's own grid (:data:`LOBSTER_GRID`), as for
        :class:`LobsterLoader`.
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = LOBSTER_GRID.config(config)

    def load(self, events: pd.DataFrame, path: Any) -> pd.DataFrame:
        """Build a trades DataFrame from LOBSTER execution events.

        Parameters
        ----------
        events : pandas.DataFrame
            Events with ``raw_event_type`` column populated.
        path
            Unused; trade information is embedded in *events*.

        Returns
        -------
        pandas.DataFrame
            Trades with ``timestamp``, ``price``, ``volume``,
            ``direction``, ``maker_event_id``, ``taker_event_id``,
            ``maker``, ``taker``.
        """
        execs = (
            events[events["raw_event_type"].isin([4, 5])].copy().reset_index(drop=True)
        )

        if execs.empty:
            return empty_trades()

        # Direction inversion: execution of a resting ask = buyer-initiated
        trade_direction = np.where(execs["direction"] == "ask", "buy", "sell")

        maker_event_id = execs["event_id"].values
        maker_id = execs["id"].values
        maker_og = execs["original_number"].values

        taker_event_id = self._find_takers(events, execs)
        # Each taker's row in *events*, by one index probe: dicts over every
        # event, read once per execution, grew with the events (#203).
        rows = pd.Index(events["event_id"]).get_indexer(pd.Index(taker_event_id))
        missing = rows < 0

        def of_taker(column: str) -> pd.api.extensions.ExtensionArray:
            values = events[column].to_numpy(dtype=object)[rows]
            values[missing] = pd.NA
            return pd.arrays.NumpyExtensionArray(values)

        taker_id = of_taker("id")
        taker_og = of_taker("original_number")

        trades = pd.DataFrame(
            {
                # ``.array`` keeps the tz-aware UTC dtype (``.values`` would
                # drop the zone to a naive numpy datetime64).
                "timestamp": execs["timestamp"].array,
                "price": execs["price"].values,
                # Executed quantity: `fill` carries the raw executed delta
                # (`volume` is the order's outstanding size after the event).
                "volume": execs["fill"].values,
                "direction": pd.Categorical(trade_direction, dtype=TRADE_SIDE_DTYPE),
                "maker_event_id": maker_event_id,
                "taker_event_id": taker_event_id,
                "maker": maker_id,
                "taker": taker_id,
                "maker_og": maker_og,
                "taker_og": taker_og,
            }
        )
        trades = cast_columns(
            trades.sort_values("timestamp", kind="stable").reset_index(drop=True),
            TRADE_DTYPES,
        )

        logger.info(
            "LobsterTradeReader: {} trades ({} with identified taker)",
            len(trades),
            trades["taker_event_id"].notna().sum(),
        )
        return trades

    @staticmethod
    def _find_takers(
        all_events: pd.DataFrame, execs: pd.DataFrame
    ) -> pd.api.extensions.ExtensionArray:
        """Best-effort heuristic to identify taker orders.

        For each execution, look for the most recent type-1 submission
        on the **opposite** side at a marketable price.
        """
        submissions = all_events[all_events["raw_event_type"] == 1]

        if submissions.empty:
            return pd.array([pd.NA] * len(execs), dtype="Int64")

        result = pd.array([pd.NA] * len(execs), dtype="Int64")

        # Position lookup keyed by event_id -- avoids per-row linear scans.
        eid_to_pos = pd.Series(np.arange(len(execs)), index=execs["event_id"])

        for side, opp_side in [("bid", "ask"), ("ask", "bid")]:
            side_execs = execs[execs["direction"] == side]
            if side_execs.empty:
                continue
            opp_subs = submissions[submissions["direction"] == opp_side].sort_values(
                "timestamp", kind="stable"
            )

            if opp_subs.empty:
                continue

            merged = pd.merge_asof(
                side_execs[["event_id", "timestamp", "price"]].sort_values("timestamp"),
                opp_subs[["event_id", "timestamp", "price"]].rename(
                    columns={
                        "event_id": "taker_eid",
                        "price": "sub_price",
                    }
                ),
                on="timestamp",
                direction="backward",
            )

            if side == "bid":
                marketable = merged["sub_price"] <= merged["price"]
            else:
                marketable = merged["sub_price"] >= merged["price"]

            matched = merged.loc[marketable, ["event_id", "taker_eid"]].dropna(
                subset=["taker_eid"]
            )
            if matched.empty:
                continue

            positions = eid_to_pos.loc[matched["event_id"].to_numpy()].to_numpy()
            result[positions] = matched["taker_eid"].astype("int64").to_numpy()

        return result


def _require_raw_units(
    frame: pd.DataFrame, name: str, *, whole_float_volume: bool = False
) -> None:
    """Refuse a table whose prices or sizes are in display units.

    Integer columns are ticks and lots; float columns are display units.  With
    *whole_float_volume*, a float size column of whole numbers is read as
    lots, because :func:`~ob_analytics.depth.price_level_volume` can return
    one for a depth table.
    """
    volume = frame["volume"].to_numpy()
    if not pd.api.types.is_integer_dtype(frame["price"]) or not (
        pd.api.types.is_integer_dtype(volume)
        or (whole_float_volume and bool(np.all(volume == np.round(volume))))
    ):
        raise ConfigError(
            f"LobsterWriter: the {name} table's price must be integer ticks "
            "and its volume whole lots, as the pipeline returns them, not "
            "display units."
        )


class LobsterWriter:
    """Write a run as a LOBSTER message file and orderbook file.

    The message file has one row per event.  The orderbook file has one row
    per message: the book after that event, taken from the run's depth table.
    So the file holds the book the run computed, whatever source the run came
    from.  Reading the files back with :class:`LobsterSource` gives the run's
    book after every event: the depth summary read back equals the run's, as
    far as the written levels reach.

    Satisfies the :class:`~ob_analytics.protocols.DataWriter` protocol.

    Parameters
    ----------
    config : PipelineConfig, optional
        The configuration of the run being written: the ``tick_size`` and
        ``lot_size`` its frames are in.  Defaults to LOBSTER's own grid
        (:data:`LOBSTER_GRID`).  Prices are written in LOBSTER's encoding,
        ten-thousandths of a dollar (:data:`LOBSTER_PRICE_DIVISOR`), so one
        tick must be a whole number of them.
    trading_date : str or pd.Timestamp
        Calendar date of the session.
    session_tz : str, optional
        The venue's local time zone, used to convert the shared UTC clock back
        to LOBSTER's seconds after local midnight.  Defaults to
        :data:`LOBSTER_DEFAULT_TZ`; must match the value used on load.
    """

    target = WriteTarget.FOLDER

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        trading_date: str | pd.Timestamp,
        session_tz: str = LOBSTER_DEFAULT_TZ,
    ) -> None:
        self._config = config if config is not None else LOBSTER_GRID.config()
        self._trading_date = pd.Timestamp(trading_date).normalize()
        self._session_tz = session_tz

    def write(
        self,
        data: dict[str, pd.DataFrame],
        dest: str | Path,
        *,
        ticker: str = "DATA",
        num_levels: int = 10,
        **kwargs: Any,
    ) -> tuple[Path, Path]:
        """Write a run to a LOBSTER message file and orderbook file.

        Parameters
        ----------
        data : dict
            The run's tables.  ``"events"`` is required.  ``"depth"`` is the
            depth table the orderbook file is written from; when it is
            missing, it is computed from the events with
            :func:`~ob_analytics.depth.price_level_volume`, which needs the
            ``type`` column that
            :func:`~ob_analytics.analytics.set_order_types` adds.
        dest : str or Path
            Output directory.
        ticker : str
            Ticker symbol for filename.
        num_levels : int
            Number of price levels per side in the orderbook file.  A book
            with fewer levels is padded with LOBSTER's dummy prices and zero
            sizes; a book with more is cut to the levels nearest the touch.
        **kwargs
            Accepted so the call matches
            :meth:`DataWriter.write <ob_analytics.protocols.DataWriter.write>`;
            not used.

        Returns
        -------
        tuple of Path
            ``(message_path, orderbook_path)``

        Raises
        ------
        ConfigError
            If the run has no events, the events lack a column, two events
            share an ``event_id``, the depth table names an event the events
            do not have, the prices and sizes of either table are not whole
            ticks and lots, *num_levels* is below 1, or one tick is not a
            whole number of LOBSTER's price units (ten-thousandths of a
            dollar).
        """
        if num_levels < 1:
            raise ConfigError(
                f"LobsterWriter: num_levels must be at least 1, got {num_levels}."
            )
        self._price_units()
        # A plain 0..n-1 index: frames joined with ``pd.concat`` can repeat
        # labels, which the depth computation cannot align on.
        events = data["events"].reset_index(drop=True)
        require_per_order_events(events, "LobsterWriter")
        validate_columns(
            events,
            {"event_id", "id", "timestamp", "price", "volume", "direction", "action"},
            "LobsterWriter",
        )
        _require_raw_units(events, "events")
        if not events["event_id"].is_unique:
            raise ConfigError(
                "LobsterWriter: each event must have its own event_id, as in "
                "the events table of one run."
            )
        depth = data.get("depth")
        if depth is None:
            if "type" not in events.columns:
                raise ConfigError(
                    "LobsterWriter: pass the run's depth table, or events with "
                    "the type column that set_order_types adds, so the depth "
                    "can be computed from them."
                )
            depth = price_level_volume(events)
        # A LOBSTER file is in time order, and the depth summary replays the
        # depth in the canonical event order, so both files follow it.
        events = events.sort_values(by=time_order_keys(events), kind="stable")
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)

        date_str = self._trading_date.strftime("%Y-%m-%d")
        base = f"{ticker}_{date_str}_{num_levels}"
        msg_path = dest / f"{base}_message.csv"
        ob_path = dest / f"{base}_orderbook.csv"

        msg_df = self._events_to_message(events)
        msg_df.to_csv(msg_path, index=False, header=False)

        ob_df = self._orderbook_rows(events, depth, num_levels)
        ob_df.to_csv(ob_path, index=False, header=False)

        logger.info(
            "LobsterWriter: wrote {} events to {} and {}",
            len(msg_df),
            msg_path.name,
            ob_path.name,
        )
        return msg_path, ob_path

    def _events_to_message(self, events: pd.DataFrame) -> pd.DataFrame:
        """Convert pipeline events back to LOBSTER message format."""
        if (
            "raw_event_type" in events.columns
            and events["raw_event_type"].notna().any()
        ):
            event_type = events["raw_event_type"].astype(int)
        else:
            event_type = (
                events["action"].map(_ACTION_TO_EVENT_TYPE).fillna(2).astype(int)
            )

        midnight = self._trading_date
        time_seconds = datetime_to_seconds_after_midnight(
            events["timestamp"], midnight, self._session_tz
        )

        price_int = self._raw_prices(events["price"])
        direction_int = events["direction"].astype(str).map(_DIRECTION_REVERSE)

        # LOBSTER's Size column is the per-event delta; loader-produced frames
        # carry it as ``raw_size`` (``volume`` holds outstanding size under
        # the canonical schema).  Frames built without it fall back to
        # ``volume``, which equals the delta for created/deleted rows.
        size = (
            events["raw_size"]
            if "raw_size" in events.columns and events["raw_size"].notna().any()
            else events["volume"]
        )
        # Restore the venue's own share count from integer lots (issue #226).
        # LOBSTER's ``lot_size`` is 1, so this is the identity on a LOBSTER
        # round-trip; it matters for a frame loaded from another venue's grid.
        size = lots_to_size(
            size, self._config.lot_size, decimals=self._config.volume_decimals
        )

        return pd.DataFrame(
            {
                "time": time_seconds,
                "event_type": event_type,
                "id": events["id"],
                "volume": size,
                "price": price_int,
                "direction": direction_int,
            }
        )

    def _price_units(self) -> int:
        """The number of LOBSTER price units in one tick.

        A LOBSTER price is a whole number of ten-thousandths of a dollar
        (:data:`LOBSTER_PRICE_DIVISOR`), so a tick that is not a whole number
        of them is refused.
        """
        units = self._config.tick_size * LOBSTER_PRICE_DIVISOR
        if round(units) < 1 or abs(units - round(units)) > 1e-9 * units:
            raise ConfigError(
                f"LobsterWriter: a tick of {self._config.tick_size} is not a "
                f"whole number of 1/{LOBSTER_PRICE_DIVISOR} units, LOBSTER's "
                "price unit, so prices would be rounded.  A LOBSTER file "
                "cannot hold this instrument's prices."
            )
        return round(units)

    def _raw_prices(self, ticks: object) -> np.ndarray:
        """Encode integer-tick prices as LOBSTER's raw integer prices."""
        # One tick is a whole number of LOBSTER price units, so the
        # encoding is an exact integer multiply, with no rounding through the
        # quote currency.
        return np.asarray(ticks, dtype=np.int64) * self._price_units()

    def _orderbook_rows(
        self, events: pd.DataFrame, depth: pd.DataFrame, num_levels: int
    ) -> pd.DataFrame:
        """The orderbook file: the book after each event, from the depth table.

        The depth rows are replayed through a
        :class:`~ob_analytics.depth.PriceLevelBook`, the book the depth summary
        is built on, and the top *num_levels* price levels of each side are
        copied out after each event.  So each row's touch is the depth
        summary's touch after that event.  Only the LOBSTER encoding is done
        here: raw integer prices, sizes in the instrument's units, and the
        dummy prices LOBSTER writes for an empty level.
        """
        validate_columns(
            depth,
            {"event_id", "timestamp", "price", "volume", "direction"},
            "LobsterWriter",
        )
        _require_raw_units(depth, "depth", whole_float_volume=True)
        # Each depth row is applied with the event it names, events in the
        # order of the files, the depth table's own order kept within one
        # event: the order the depth summary replays.
        try:
            levels = book_levels(events, depth, num_levels=num_levels)
        except ConfigError as exc:
            raise ConfigError(f"LobsterWriter: {exc}") from None

        ask_empty = levels.ask_volumes == 0
        bid_empty = levels.bid_volumes == 0
        cfg = self._config
        lots = {"ask": levels.ask_volumes, "bid": levels.bid_volumes}
        if float(cfg.lot_size).is_integer():
            # A lot of whole units (one share, for LOBSTER's own data): write
            # whole numbers, as LOBSTER writes its share counts.
            sizes = {side: v * int(cfg.lot_size) for side, v in lots.items()}
        else:
            sizes = {
                side: lots_to_size(v, cfg.lot_size, decimals=cfg.volume_decimals)
                for side, v in lots.items()
            }
        raw = {
            "ask": np.where(
                ask_empty, _DUMMY_ASK_PRICE, self._raw_prices(levels.ask_prices)
            ),
            "bid": np.where(
                bid_empty, _DUMMY_BID_PRICE, self._raw_prices(levels.bid_prices)
            ),
        }

        columns: dict[str, np.ndarray] = {}
        for i in range(num_levels):
            for side in ("ask", "bid"):
                columns[f"{side}_price_{i + 1}"] = raw[side][:, i]
                columns[f"{side}_size_{i + 1}"] = sizes[side][:, i]
        return pd.DataFrame(columns)


def _side_levels(
    p: np.ndarray,
    v: np.ndarray,
    dummy: float,
    divisor: int,
    tick_size: float,
    lot_size: float,
    *,
    where: str,
) -> tuple[np.ndarray, np.ndarray]:
    """One book side of the orderbook file in integer ticks and lots.

    *p*/*v* are the side's ``(n_rows, n_levels)`` price/size arrays, as the
    file states them.  Each size is converted to a whole number of lots and
    each price to an integer tick count (``round((price / divisor) /
    tick_size)``) by :func:`~ob_analytics._utils.to_grid`, as the loader
    converts the message file, so a price off the tick grid is refused.
    *where* names the file in the message.  A level is present when its
    price is not the *dummy* sentinel and its size is at least one lot; a
    level that is not holds price 0 and size 0.

    Returns ``(ticks, lots)``, both ``int64`` and shaped like *p*.
    """
    lots = to_grid(v, lot_size, kind="size", column="size", where=where)
    valid = (p != dummy) & (lots > 0)
    ticks = np.zeros(p.shape, dtype=np.int64)
    if valid.any():
        # Each distinct price is converted once.
        uniq, inverse = np.unique(p[valid], return_inverse=True)
        ticks[valid] = to_grid(
            uniq / divisor, tick_size, kind="price", column="price", where=where
        )[inverse]
    return ticks, np.where(valid, lots, 0).astype(np.int64)


def _read_orderbook(orderbook_path: Path) -> np.ndarray:
    """The LOBSTER orderbook file as a ``(rows, levels, 4)`` float array.

    LOBSTER's columns repeat (ask price, ask size, bid price, bid size) for
    each level, so the last axis is in that order.
    """
    try:
        table = pd.read_csv(orderbook_path, header=None, dtype=np.float64)
    except ValueError:
        # A word in the file: read it as it is so the message can name the
        # row.  A file that is not a CSV file at all is refused here.
        table = read_csv_file(
            orderbook_path, f"LOBSTER orderbook {orderbook_path}", header=None
        )
    if table.shape[1] % 4 or table.shape[1] == 0:
        raise ConfigError(
            f"{orderbook_path} has {table.shape[1]} column(s); a LOBSTER "
            "orderbook file has four per level (ask price, ask size, bid "
            "price, bid size)."
        )
    ob_raw = finite_floats(table.to_numpy(), "price or size", str(orderbook_path))
    return ob_raw.reshape(ob_raw.shape[0], ob_raw.shape[1] // 4, 4)


def _side_level_changes(
    p: np.ndarray,
    v: np.ndarray,
    dummy: float,
    divisor: int,
    tick_size: float,
    lot_size: float,
    *,
    where: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Volume changes of one book side across consecutive orderbook rows.

    *p*/*v* are the side's ``(n_rows, n_levels)`` price/size arrays, as the
    file states them, read into ticks and lots by :func:`_side_levels`
    (*where* names the file in its messages).
    Duplicate tick prices within a row are summed in level order.

    Returns ``(row_indices, prices, volumes_after)`` for every (row, price)
    whose volume differs from the previous row (missing level = 0), the
    ``prices`` being integer tick counts (held as float here, cast to ``int64``
    by the caller), ascending within each row, and the volumes ``int64`` lots.
    """
    n = p.shape[0]
    ticks, vv = _side_levels(p, v, dummy, divisor, tick_size, lot_size, where=where)
    valid = vv > 0
    rp = np.where(valid, ticks.astype(np.float64), np.inf)

    order = np.argsort(rp, axis=1, kind="stable")
    rp = np.take_along_axis(rp, order, axis=1)
    vv = np.take_along_axis(vv, order, axis=1)
    counts = valid.sum(axis=1)

    dup_rows = np.unique(
        np.nonzero((rp[:, 1:] == rp[:, :-1]) & np.isfinite(rp[:, 1:]))[0]
    )
    collapsed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for r in dup_rows.tolist():
        pr = rp[r, : counts[r]]
        first = np.ones(pr.size, dtype=bool)
        first[1:] = pr[1:] != pr[:-1]
        starts = np.nonzero(first)[0]
        collapsed[r] = (pr[first], np.add.reduceat(vv[r, : counts[r]], starts))

    out_rows: list[np.ndarray] = []
    out_prices: list[np.ndarray] = []
    out_vols: list[np.ndarray] = []
    prev_p: np.ndarray = np.empty(0)
    prev_v: np.ndarray = np.empty(0, dtype=np.int64)
    for i in range(n):
        if i in collapsed:
            cur_p, cur_v = collapsed[i]
        else:
            k = counts[i]
            cur_p, cur_v = rp[i, :k], vv[i, :k]

        union = np.union1d(prev_p, cur_p)
        va = np.zeros(union.size, dtype=np.int64)
        va[np.searchsorted(union, prev_p)] = prev_v
        vb = np.zeros(union.size, dtype=np.int64)
        vb[np.searchsorted(union, cur_p)] = cur_v
        changed = va != vb
        if changed.any():
            out_rows.append(np.full(int(changed.sum()), i, dtype=np.int64))
            out_prices.append(union[changed])
            out_vols.append(vb[changed])
        prev_p, prev_v = cur_p, cur_v

    if not out_rows:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
        )
    return (
        np.concatenate(out_rows),
        np.concatenate(out_prices),
        np.concatenate(out_vols),
    )


def lobster_depth_from_orderbook(
    events: pd.DataFrame,
    orderbook_path: Path,
    config: PipelineConfig,
    *,
    message_rows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute depth and depth summary from the LOBSTER orderbook file.

    The LOBSTER orderbook file is ground truth: it records the complete
    visible book state after every message event.  This function converts
    it into the ``(depth, depth_summary)`` pair the pipeline expects,
    avoiding the need to reconstruct depth from message events (which
    fails when events reference pre-market orders absent from the
    message file).

    Parameters
    ----------
    events : pandas.DataFrame
        The events the :class:`LobsterLoader` read from the message file.
        Each event takes its book from the orderbook row of its own message,
        named by ``original_number``; the time and ``event_id`` of the depth
        rows come from the event.  The orderbook rows of type 6 (cross trade)
        and type 7 (halt) messages, which have no event, are skipped.
    orderbook_path : Path
        Path to the LOBSTER orderbook CSV.
    config : PipelineConfig
        Pipeline configuration.  The file's prices are read in LOBSTER's
        encoding (:data:`LOBSTER_PRICE_DIVISOR`) onto ``tick_size``, and its
        sizes are converted to whole lots of ``lot_size``, as the message
        sizes are.
    message_rows : int, optional
        The number of rows in the message file, every event type included.
        When given, the orderbook file must have exactly this many rows.
        :class:`LobsterSource` passes the count its loader read.

    Returns
    -------
    tuple of (depth DataFrame, depth_summary DataFrame)
        Sizes in both are ``int64`` lots.

    Raises
    ------
    ConfigError
        If *events* lacks a column this needs, an ``original_number`` is
        missing, not a whole number, below 1 or repeated, or the orderbook file does not have one row per
        message: fewer rows than the events name, or a count other than
        *message_rows*.  Also if a price in the file is not a whole number
        of ticks.
    """
    validate_columns(
        events,
        {"event_id", "timestamp", "raw_event_type", "original_number"},
        "lobster_depth_from_orderbook",
    )
    ob_raw = _read_orderbook(orderbook_path)

    # In message order, so consecutive book states are diffed in the order
    # they happened, whatever order the frame was passed in.
    book_events = (
        events[events["raw_event_type"].isin([1, 2, 3, 4, 5])]
        .sort_values("original_number", kind="stable")
        .reset_index(drop=True)
    )
    # The orderbook file has one row per message row, type 6 (cross trade)
    # and type 7 (halt) messages included, while the events keep only types
    # 1 to 5.  So each event reads the row of its own message, named by
    # ``original_number`` (the 1-based message row), not the row at its
    # position among the events.
    message_row = book_events["original_number"]
    if message_row.isna().any():
        raise ConfigError(
            "lobster_depth: original_number must be the 1-based message row "
            "of each event, as LobsterLoader sets it; some are missing."
        )
    if not pd.api.types.is_integer_dtype(message_row) and not np.all(
        message_row.to_numpy(dtype=np.float64) % 1 == 0
    ):
        raise ConfigError(
            "lobster_depth: original_number must be the 1-based message row "
            "of each event, as LobsterLoader sets it; found a fraction."
        )
    if not message_row.is_unique:
        raise ConfigError(
            "lobster_depth: two events name the same message row "
            "(original_number); pass the events of one message file."
        )
    rows = book_events["original_number"].to_numpy(dtype=np.int64) - 1
    if rows.size and rows.min() < 0:
        raise ConfigError(
            "lobster_depth: original_number must be the 1-based message row "
            "of each event, as LobsterLoader sets it; found a value below 1."
        )
    least = int(rows.max()) + 1 if rows.size else 0
    expected = message_rows if message_rows is not None else least
    if ob_raw.shape[0] < least or (
        message_rows is not None and ob_raw.shape[0] != message_rows
    ):
        raise ConfigError(
            f"lobster_depth: the orderbook file {orderbook_path.name} has "
            f"{ob_raw.shape[0]} rows, but the message file has "
            f"{'' if message_rows is not None else 'at least '}{expected}.  "
            "The two files must have one row per message."
        )
    ob_raw = ob_raw[rows]

    # ``.array`` keeps the tz-aware UTC dtype through the fancy indexing below
    # (``.values`` would drop the zone to a naive numpy datetime64).
    timestamps = book_events["timestamp"].array
    event_ids = book_events["event_id"].values

    # Diff consecutive book states per side.  Each side is an (n, levels)
    # array pair handled by :func:`_side_level_changes`.  Within an event the
    # changes are emitted asks first, then bids, each ascending in price
    # (the previous dict-diff emitted them in unspecified set order).
    grid = (LOBSTER_PRICE_DIVISOR, config.tick_size, config.lot_size)

    where = f"LOBSTER orderbook {orderbook_path}"
    ask_idx, ask_p, ask_v = _side_level_changes(
        ob_raw[:, :, 0], ob_raw[:, :, 1], _DUMMY_ASK_PRICE, *grid, where=where
    )
    bid_idx, bid_p, bid_v = _side_level_changes(
        ob_raw[:, :, 2], ob_raw[:, :, 3], _DUMMY_BID_PRICE, *grid, where=where
    )

    row_idx = np.concatenate([ask_idx, bid_idx])
    prices = np.concatenate([ask_p, bid_p])
    vols = np.concatenate([ask_v, bid_v])
    side_code = np.concatenate(
        [np.zeros(ask_idx.size, dtype=np.int8), np.ones(bid_idx.size, dtype=np.int8)]
    )
    order = np.lexsort((side_code, row_idx))

    if row_idx.size:
        depth = pd.DataFrame(
            {
                "event_id": event_ids[row_idx[order]],
                "timestamp": timestamps[row_idx[order]],
                # Prices are integer tick counts (issue #155); _side_level_changes
                # holds them as float, so restore the int64 tick dtype here.
                "price": prices[order].astype(np.int64),
                "volume": vols[order],
                "direction": np.where(side_code[order] == 0, "ask", "bid"),
            }
        )
    else:
        depth = pd.DataFrame(
            columns=["event_id", "timestamp", "price", "volume", "direction"]
        )

    depth["direction"] = depth["direction"].astype(BOOK_SIDE_DTYPE)
    depth = depth.sort_values("timestamp", kind="stable").reset_index(drop=True)

    logger.info("lobster_depth: {} depth rows from orderbook", len(depth))

    engine = DepthSummaryEngine(config)
    depth_summary = engine.compute(depth)

    return depth, depth_summary


def lobster_venue_book(orderbook_path: Path, config: PipelineConfig) -> BookLevels:
    """Read the LOBSTER orderbook file as the venue's own book.

    The file states the best N price levels of each side after every
    message.  ``ob-analytics audit`` compares the book rebuilt from the
    messages with it (see
    :func:`~ob_analytics.quality.data_quality_summary`).

    Parameters
    ----------
    orderbook_path : Path
        Path to the LOBSTER orderbook CSV.
    config : PipelineConfig
        Pipeline configuration.  Prices are read in LOBSTER's encoding
        (:data:`LOBSTER_PRICE_DIVISOR`) onto ``tick_size`` and sizes in whole
        lots of ``lot_size``, as :func:`lobster_depth_from_orderbook` reads
        them.

    Returns
    -------
    BookLevels
        One row per message row: row ``i`` is the book after the message
        whose ``original_number`` is ``i + 1``.  Prices are integer ticks and
        sizes integer lots; a level the file leaves empty holds 0 and 0.
        Each of the file's levels stays one level, so the book compares
        level by level with the rebuilt one.

    Raises
    ------
    ConfigError
        If a price in the file is not a whole number of ticks.
    """
    ob_raw = _read_orderbook(orderbook_path)
    grid = (LOBSTER_PRICE_DIVISOR, config.tick_size, config.lot_size)
    where = f"LOBSTER orderbook {orderbook_path}"
    ask_prices, ask_volumes = _side_levels(
        ob_raw[:, :, 0], ob_raw[:, :, 1], _DUMMY_ASK_PRICE, *grid, where=where
    )
    bid_prices, bid_volumes = _side_levels(
        ob_raw[:, :, 2], ob_raw[:, :, 3], _DUMMY_BID_PRICE, *grid, where=where
    )
    return BookLevels(ask_prices, ask_volumes, bid_prices, bid_volumes)


def _warn_if_book_crosses(events: pd.DataFrame, *, from_orderbook: bool) -> None:
    """Warn when the book rebuilt from a message file is crossed.

    A LOBSTER message file holds only the events inside the price levels
    requested from LOBSTER.  An order cancelled or filled after it moved
    outside them never gets a closing row, so the book rebuilt from the
    messages keeps it.  When that book is crossed for more than
    :data:`~ob_analytics.quality.CROSSED_TOLERANCE_PCT` of the session
    time, this warns with that share.  *from_orderbook* says whether the
    depth table is read from the orderbook file, which the stale orders do
    not reach, or rebuilt from the same messages.
    """
    if events.empty:
        return
    _, crossed_pct, _ = book_crossing(price_level_volume(events, warn_overdrawn=False))
    if crossed_pct <= CROSSED_TOLERANCE_PCT:
        return
    depth_note = (
        "The depth table, read from the orderbook file, is not affected; "
        "`audit` reports this as per_order_book_crossed."
        if from_orderbook
        else "There is no orderbook file, so the depth table is rebuilt from "
        "the same messages and keeps the same stale orders."
    )
    warn_at_caller(
        f"LOBSTER: the book rebuilt from the message file is crossed for "
        f"{crossed_pct:.1f}% of the session time.  A message file holds only "
        "the events inside the price levels requested from LOBSTER, so an "
        "order cancelled or filled after it moved outside them never gets a "
        f"closing row and stays in that book.  {depth_note}  The per-order "
        "views (the L3 book snapshot and depth chart, queue positions, order "
        "lifecycles and order outcomes) are complete only when the requested "
        "levels cover every price an order reaches: request more levels.",
        UserWarning,
    )


def _require_trading_date(td: object, where: str) -> str | pd.Timestamp:
    """Validate a LOBSTER ``trading_date`` (taken from :class:`RunContext`).

    Single source of truth for the loader, writer, and standalone
    writer-factory paths.  Returns *td* unchanged when valid; raises
    :class:`~ob_analytics.exceptions.ConfigError` when missing and
    :class:`TypeError` on a bad type.
    """
    if td is None:
        raise ConfigError(
            f"LobsterSource.{where}: trading_date is required. "
            f"Pass it via ctx=RunContext(trading_date=...)."
        )
    if not isinstance(td, (str, pd.Timestamp)):
        raise TypeError(
            f"LobsterSource.{where}: trading_date must be str or "
            f"pandas.Timestamp, got {type(td).__name__}"
        )
    return td


@dataclass(init=False)
class LobsterSource:
    """The LOBSTER source: offline replay of message/orderbook files (L3).

    ``trading_date`` is taken from the per-run
    :class:`~ob_analytics.protocols.RunContext`, not the source
    constructor, and the source keeps nothing from a run — so the same
    ``LobsterSource()`` instance can serve many runs, each with its own
    session.  Offline only: LOBSTER ships as data
    files, so it satisfies :class:`~ob_analytics.protocols.OfflineSource` and
    has no live capability.

    Parameters
    ----------
    settings : SourceSettings, optional
        The source's settings.  LOBSTER has none of its own, so the default
        is an empty :class:`~ob_analytics.config.SourceSettings`.
    """

    name: str = field(default="lobster", init=False, repr=False)
    # LOBSTER is a venue matched book (exchange matching engine): bids can
    # never rest above asks.  See _warn_if_book_crosses for when the book
    # rebuilt from the messages is crossed.
    feed_type: FeedType = field(default=FeedType.MATCHED_BOOK, init=False, repr=False)
    # Nasdaq ITCH names only the resting order of an execution.  The taker
    # columns are filled by a guess (LobsterTradeReader._find_takers), which
    # the order types use, but the feed itself shows the maker only.
    trade_attribution: TradeAttribution = field(
        default=TradeAttribution.MAKER_ONLY, init=False, repr=False
    )
    # A LOBSTER message file holds the exchange's time only; the loader copies
    # it into ``timestamp``, so there is no receive time to check it against.
    clocks: Clocks = field(default=Clocks.VENUE_ONLY, init=False, repr=False)
    level: Level = field(default=Level.L3, init=False, repr=False)
    settings: SourceSettings
    grid: InstrumentGrid = field(default=LOBSTER_GRID, init=False, repr=False)
    settings_class: ClassVar[type[SourceSettings]] = SourceSettings

    def __init__(self, *, settings: SourceSettings | None = None) -> None:
        self.settings = SourceSettings.resolve(settings, source=self.name)

    def create_loader(self, config: PipelineConfig, ctx: RunContext) -> EventLoader:
        """Return a :class:`LobsterLoader` for *config* and the day in *ctx*.

        The trading date, the venue and the symbol come from *ctx*, and so
        does the session time zone, which is :data:`LOBSTER_DEFAULT_TZ` when
        *ctx* names none.  Raises
        :class:`~ob_analytics.exceptions.ConfigError` when *ctx* has no
        trading date.
        """
        td = _require_trading_date(ctx.trading_date, "create_loader")
        return LobsterLoader(
            config,
            trading_date=td,
            session_tz=ctx.session_tz or LOBSTER_DEFAULT_TZ,
            venue=ctx.venue,
            symbol=ctx.symbol,
        )

    def create_trade_reader(
        self, config: PipelineConfig, ctx: RunContext, loader: Any
    ) -> TradeReader:
        """Return a :class:`LobsterTradeReader` for *config*.

        *ctx* and *loader* are not used.
        """
        return LobsterTradeReader(config)

    def create_writer(
        self, config: PipelineConfig | None, ctx: RunContext
    ) -> DataWriter:
        """Return a :class:`LobsterWriter` for *config* and the day in *ctx*.

        The trading date and the session time zone come from *ctx*, as in
        :meth:`create_loader`.
        """
        return _make_lobster_writer(config, ctx)

    def compute_depth(
        self,
        events: pd.DataFrame,
        config: Any,
        path: Any,
        ctx: RunContext,
        loader: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """Return the depth and its summary from LOBSTER's orderbook file.

        Parameters
        ----------
        events : pandas.DataFrame
            The run's events.
        config : PipelineConfig
            The run's config.
        path : str or pathlib.Path
            The run's input.  The orderbook file is looked for next to it
            when *loader* did not find one.
        ctx : RunContext
            The run's context.  Not used.
        loader : object
            The run's loader.  A :class:`LobsterLoader` has found the
            orderbook file and counted the message rows already.

        Returns
        -------
        tuple of pandas.DataFrame, or None
            ``(depth, depth_summary)``.  ``None`` when there is no orderbook
            file: a warning says so, and the pipeline rebuilds the depth from
            the events.
        """
        read = loader if isinstance(loader, LobsterLoader) else None
        ob_path = read.orderbook_path if read is not None else None
        if ob_path is None:
            ob_path = LobsterLoader._resolve_orderbook_file(Path(path))
        _warn_if_book_crosses(events, from_orderbook=ob_path is not None)
        if ob_path is None:
            warn_at_caller(
                "LobsterSource: no orderbook file found next to the messages, "
                "so the depth is rebuilt from the events instead of read from "
                "LOBSTER's own book. The message file holds only the events "
                "inside the requested price levels, so that depth can differ "
                "from LOBSTER's.",
            )
            return None
        message_rows = read.message_rows if read is not None else None
        return lobster_depth_from_orderbook(
            events, ob_path, config, message_rows=message_rows
        )

    def venue_book(self, path: Any, config: PipelineConfig) -> BookLevels | None:
        """The venue's own book: the orderbook file next to the messages.

        ``ob-analytics audit`` compares the book rebuilt from the messages
        with it.  The prices and sizes are put on the grid of *config*.
        ``None`` when *path* has no orderbook file.
        """
        ob_path = LobsterLoader._resolve_orderbook_file(Path(path))
        if ob_path is None:
            return None
        return lobster_venue_book(ob_path, config)

    def required_context(self) -> list[str]:
        """Return ``["trading_date"]``, the context a LOBSTER run must be given.

        The message and orderbook file names carry no date.
        """
        return ["trading_date"]


from ob_analytics.sources import register_source


def _make_lobster_writer(config, ctx):
    td = _require_trading_date(ctx.trading_date, "create_writer")
    return LobsterWriter(
        config, trading_date=td, session_tz=ctx.session_tz or LOBSTER_DEFAULT_TZ
    )


register_source("lobster", LobsterSource)
