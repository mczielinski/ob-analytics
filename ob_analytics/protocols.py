"""Protocol interfaces for ob-analytics.

These define the contracts that pluggable components must satisfy.
Implementations are discovered by structural (duck) typing -- there is
no need to inherit from these classes.

Built-in implementations ship with the package (one symmetric set per source):

* Bitstamp: :class:`~ob_analytics.bitstamp.BitstampLoader`,
  :class:`~ob_analytics.bitstamp.BitstampTradeReader`,
  :class:`~ob_analytics.bitstamp.BitstampWriter`
* LOBSTER: :class:`~ob_analytics.lobster.LobsterLoader`,
  :class:`~ob_analytics.lobster.LobsterTradeReader`,
  :class:`~ob_analytics.lobster.LobsterWriter`

Users can substitute their own by passing any object that satisfies the
protocol to :class:`~ob_analytics.pipeline.Pipeline`, or register a whole new
:class:`Source` (see :mod:`ob_analytics.sources`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, Protocol, runtime_checkable

import numpy.typing as npt
import pandas as pd

from ob_analytics.config import InstrumentGrid, SourceSettings
from ob_analytics.exceptions import ConfigError

__all__ = [
    "BarRule",
    "Clocks",
    "DataWriter",
    "DepthLoader",
    "EventLoader",
    "Feature",
    "FeedDeclarations",
    "FeedType",
    "Level",
    "Metric",
    "Needs",
    "OfflineSource",
    "RunContext",
    "SequenceKind",
    "Source",
    "SupportsComputeDepth",
    "SupportsRequiredContext",
    "SupportsWriter",
    "TradeAttribution",
    "TradeOrder",
    "TradeReader",
    "WriteTarget",
    "clocks_of",
    "declarations_of",
    "grid_of",
    "required_context_of",
    "sequence_kind_of",
    "trade_attribution_of",
    "trade_order_of",
]


class Level(str, Enum):
    """Order-book resolution a feed (or a plot) works at — MBP vs MBO.

    The granularity axis, orthogonal to :class:`FeedType`'s crossing
    invariant.  A source declares its :attr:`Source.level` so the
    pipeline knows which stages apply:

    * :attr:`L2` — Market-By-Price (MBP): aggregate volume per price level,
      with **no persistent order identity**.  Price-level feeds (Binance,
      Kalshi, Polymarket, most CCXT sources) are L2.  The per-order stages
      (:func:`~ob_analytics.analytics.set_order_types`,
      :func:`~ob_analytics.analytics.order_aggressiveness`, queue
      reconstruction) have nothing to key on and are skipped; depth / spread
      / trade analytics run directly on the price-level book.
    * :attr:`L3` — Market-By-Order (MBO): one primitive per resting order,
      with stable identity (queue position recoverable).  The reconstruction
      model ob-analytics was built for (Bitstamp, LOBSTER, Databento).

    The ``str`` mixin lets members slot directly into the visualization
    renderer-registry tuple keys and, via the :meth:`__str__` override, render
    as the bare token (``"L2"``) in file stems and f-strings rather than
    ``"Level.L2"``.
    """

    L2 = "L2"
    L3 = "L3"

    def __str__(self) -> str:
        return self.value


class FeedType(str, Enum):
    """How a data feed represents the order book — its crossing invariant.

    A source declares its feed type so downstream code can reason about
    crossed books *by coordinate, not by source name*.  The distinction is
    a property of the source, not of the reconstruction:

    * :attr:`MATCHED_BOOK` — an L3 feed emitted by the venue's own matching
      engine (LOBSTER, exchange MBO such as Databento).  Bids can never rest
      above asks, so an uncrossed book is a guaranteed invariant of the data.
    * :attr:`DIFF_FEED` — an L3 feed reconstructed from a public
      placement/cancellation *diff stream* (the Bitstamp public feed).  It
      can contain genuinely crossed *resting* orders (a bid resting above an
      ask, neither filling); :func:`~ob_analytics.book.order_book`
      replays this faithfully — a crossed book in the output is a property of
      the feed, not a reconstruction bug.
    * :attr:`PRICE_LEVELS` — an L2 feed: the venue's total size at each price,
      as a stream of changes, merged changes, repeated snapshots or polls.  The
      venue does not publish a crossed book, so a crossed one means the
      capture's copy is wrong: most often, the capture kept a level the venue
      removed.
    * :attr:`UNKNOWN` — a source that does not declare its feed type (the
      structural default for third-party sources predating this attribute).

    Mixes in ``str`` so members compare and serialise as their value
    (``FeedType.DIFF_FEED == "diff_feed"``), which keeps CLI/JSON output and
    equality checks ergonomic.
    """

    MATCHED_BOOK = "matched_book"
    DIFF_FEED = "diff_feed"
    PRICE_LEVELS = "price_levels"
    UNKNOWN = "unknown"


class WriteTarget(str, Enum):
    """What a :class:`DataWriter` writes to: a folder or one file.

    Each writer declares it as its :attr:`DataWriter.target`, and
    :func:`~ob_analytics.data.save_data` checks the path it is given against
    it:

    * :attr:`FOLDER` — this package's own formats (Parquet, depth CSV,
      Bitstamp, LOBSTER), which write several files into one folder.
    * :attr:`FILE` — exports for another tool (hftbacktest, Nautilus,
      Databento DBN), which write one file.

    Mixes in ``str`` so members compare as their value
    (``WriteTarget.FOLDER == "folder"``).
    """

    FOLDER = "folder"
    FILE = "file"


class SequenceKind(str, Enum):
    """What a feed's venue ``sequence`` number promises.

    A source declares it so a gap check knows what a skipped number means:

    * :attr:`CONTIGUOUS` — every message adds exactly one.  A skipped number
      is a dropped message.  This is the default.
    * :attr:`MONOTONIC` — the number only rises.  A skip is normal and says
      nothing about loss; only a step that does not rise is a fault.  CCXT's
      book ``nonce`` is this kind: on Binance it is the last update ID of a
      diff that covers a range of IDs, and ``watch_order_book`` can apply
      several diffs before it returns a book.  Databento's ``sequence`` is
      too: it numbers every message on the venue's channel, but a file
      usually holds one instrument of that channel, and the trade and fill
      records it carries become trades rather than book events.  So is
      cryptofeed's: on Bitfinex and Blockchain.com it numbers every message
      on the connection, trades and heartbeats too, and on Independent
      Reserve cryptofeed passes on no message about an order it does not
      hold.

    Mixes in ``str`` so members compare and serialise as their value, as
    :class:`FeedType` does.
    """

    CONTIGUOUS = "contiguous"
    MONOTONIC = "monotonic"


class TradeAttribution(str, Enum):
    """Which orders of a trade a feed's order events can name.

    Every trade has a maker, the order that was resting in the book, and a
    taker, the order that arrived and traded against it.  Whether the order
    events show both depends on the feed, not on the reconstruction:

    * :attr:`BOTH` — the feed reports every order the venue accepts, takers
      included, so both orders of a trade can be found.  Bitstamp's
      ``live_orders`` channel does this.
    * :attr:`MAKER_ONLY` — the feed shows resting orders only.  A taker trades
      on arrival and never rests, so it never appears.  Exchange order-by-order
      feeds (Nasdaq ITCH, from which LOBSTER is built, and Databento MBO) do
      not identify the aggressor, and a feed made of book snapshots cannot
      show it.
    * :attr:`NONE` — the feed has no order identity (L2), so neither order can
      be named.

    A source declares it so the unmatched-trades check in
    :func:`~ob_analytics.quality.data_quality_summary` counts only the orders
    the feed can show.  A source that does not declare it is read as
    :attr:`BOTH`, the check's behaviour before this declaration existed.

    Mixes in ``str`` so members compare and serialise as their value, as
    :class:`FeedType` does.
    """

    BOTH = "both"
    MAKER_ONLY = "maker_only"
    NONE = "none"


class Clocks(str, Enum):
    """Which clocks a feed's book rows carry.

    The schema has two clock columns: ``exchange_timestamp``, the time the
    venue stamped on the message, and ``timestamp``, the time the capture
    received it.  Not every feed has both.  Where one is missing, the other is
    copied into its column, so the two columns are equal and comparing them
    says nothing:

    * :attr:`BOTH` — the venue stamps each message and the capture stamps its
      receipt.  The two clocks can be checked against each other.  This is the
      default.
    * :attr:`RECEIVE_ONLY` — the venue sends no time with its book, so
      ``exchange_timestamp`` copies ``timestamp``.  The cryptofeed Bitfinex,
      Blockchain.com and Kraken books are like this.
    * :attr:`VENUE_ONLY` — the data holds the venue's time only, so
      ``timestamp`` copies ``exchange_timestamp``.  LOBSTER files are like
      this.

    A source declares it so :func:`~ob_analytics.quality.data_quality_summary`
    runs its clock checks only when there are two clocks to compare, and says
    why when it does not.  A live capture finds out from the venue's messages
    and records it in ``meta.json``.

    Mixes in ``str`` so members compare and serialise as their value, as
    :class:`FeedType` does.
    """

    BOTH = "both"
    RECEIVE_ONLY = "receive_only"
    VENUE_ONLY = "venue_only"


class TradeOrder(str, Enum):
    """Which clock puts a feed's trades in order with its order events.

    The stale-order check (:func:`~ob_analytics.quality.detect_stale_orders`)
    asks whether a trade came after an order rested.  It needs a clock that
    puts the two tables in the venue's order:

    * :attr:`RECEIVE` — trades and order events come in one stream, in the
      order the venue sent them, so the receive time ``timestamp`` orders
      them.  This is the default.  Bitstamp sends both on one connection,
      and a LOBSTER or Databento file holds both in the venue's order.
    * :attr:`VENUE` — trades come on a different connection from the order
      events, so one can be late against the other.  A taker order that
      trades and then rests its remainder can then reach the capture before
      its own trade, and look like a resting order the trade printed
      through.  Only the venue's time, ``exchange_timestamp``, orders the
      two.  Kraken's level-3 book and its public trades are like this.

    A source declares it so the check uses the right clock.  A live capture
    records it in ``meta.json``.  The venue clock is used only when the run
    carries two clocks (:attr:`Clocks.BOTH`) and both tables have
    ``exchange_timestamp``; otherwise the check uses ``timestamp``.

    Mixes in ``str`` so members compare and serialise as their value, as
    :class:`FeedType` does.
    """

    RECEIVE = "receive"
    VENUE = "venue"


def trade_attribution_of(source: Any) -> TradeAttribution:
    """Return what *source* declares as its :class:`TradeAttribution`.

    A source that does not declare one is read as :attr:`TradeAttribution.BOTH`.
    """
    return TradeAttribution(getattr(source, "trade_attribution", TradeAttribution.BOTH))


def sequence_kind_of(source: Any) -> SequenceKind:
    """Return what *source* declares as its :class:`SequenceKind`.

    A source that does not declare one is read as
    :attr:`SequenceKind.CONTIGUOUS`.
    """
    return SequenceKind(getattr(source, "sequence_kind", SequenceKind.CONTIGUOUS))


def clocks_of(source: Any) -> Clocks:
    """Return what *source* declares as its :class:`Clocks`.

    A source that does not declare one is read as :attr:`Clocks.BOTH`.
    """
    return Clocks(getattr(source, "clocks", Clocks.BOTH))


def trade_order_of(source: Any) -> TradeOrder:
    """Return what *source* declares as its :class:`TradeOrder`.

    A source that does not declare one is read as :attr:`TradeOrder.RECEIVE`.
    """
    return TradeOrder(getattr(source, "trade_order", TradeOrder.RECEIVE))


@dataclass(frozen=True)
class FeedDeclarations:
    """What a run's data is declared to show, which ``audit`` holds it to.

    A run gets these from its source (:func:`declarations_of`), and a live
    capture's ``meta.json`` replaces any of them it recorded (see
    :func:`~ob_analytics.capture_record.run_declarations`).  A
    :class:`~ob_analytics.pipeline.PipelineResult` carries them, and a saved
    result keeps them, so
    :meth:`~ob_analytics.pipeline.PipelineResult.audit` reads them from the
    result.  The defaults are what an undeclared source is read as.

    Attributes
    ----------
    feed_type : FeedType
        The crossing invariant (:class:`FeedType`).
    trade_attribution : TradeAttribution
        Which orders of a trade the feed names (:class:`TradeAttribution`).
    sequence_kind : SequenceKind
        What the venue ``sequence`` promises (:class:`SequenceKind`).
    clocks : Clocks
        Which clocks the book rows carry (:class:`Clocks`).
    trade_order : TradeOrder
        Which clock orders trades against order events (:class:`TradeOrder`).
    sequence_restarts : int
        How many times a capture's venue sequence started again at a new
        opening book.  This is not a declaration but a count the capture
        records; ``audit`` does not count these steps back as faults.  ``0``
        for data that is not a capture.
    """

    feed_type: FeedType = FeedType.UNKNOWN
    trade_attribution: TradeAttribution = TradeAttribution.BOTH
    sequence_kind: SequenceKind = SequenceKind.CONTIGUOUS
    clocks: Clocks = Clocks.BOTH
    trade_order: TradeOrder = TradeOrder.RECEIVE
    sequence_restarts: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return the declarations as JSON-serialisable values."""
        return {
            "feed_type": self.feed_type.value,
            "trade_attribution": self.trade_attribution.value,
            "sequence_kind": self.sequence_kind.value,
            "clocks": self.clocks.value,
            "trade_order": self.trade_order.value,
            "sequence_restarts": self.sequence_restarts,
        }

    @classmethod
    def from_dict(cls, fields: Mapping[str, Any]) -> FeedDeclarations:
        """Read declarations from *fields*, as :meth:`to_dict` wrote them.

        A field that is missing keeps its default.

        Raises
        ------
        ValueError
            If a field holds a value this version does not know.
        """
        default = cls()
        return cls(
            feed_type=FeedType(fields.get("feed_type", default.feed_type)),
            trade_attribution=TradeAttribution(
                fields.get("trade_attribution", default.trade_attribution)
            ),
            sequence_kind=SequenceKind(
                fields.get("sequence_kind", default.sequence_kind)
            ),
            clocks=Clocks(fields.get("clocks", default.clocks)),
            trade_order=TradeOrder(fields.get("trade_order", default.trade_order)),
            sequence_restarts=int(
                fields.get("sequence_restarts", default.sequence_restarts)
            ),
        )


def declarations_of(source: Any) -> FeedDeclarations:
    """Return the :class:`FeedDeclarations` *source* makes.

    A declaration the source does not make keeps the default, as
    :func:`trade_attribution_of`, :func:`sequence_kind_of`, :func:`clocks_of`
    and :func:`trade_order_of` read it; a source that declares no
    ``feed_type`` is :attr:`FeedType.UNKNOWN`.  ``None`` declares nothing.
    """
    if source is None:
        return FeedDeclarations()
    return FeedDeclarations(
        feed_type=FeedType(getattr(source, "feed_type", FeedType.UNKNOWN)),
        trade_attribution=trade_attribution_of(source),
        sequence_kind=sequence_kind_of(source),
        clocks=clocks_of(source),
        trade_order=trade_order_of(source),
    )


def grid_of(source: Any) -> InstrumentGrid:
    """Return the :class:`~ob_analytics.config.InstrumentGrid` *source* declares.

    A source that does not declare one is read as the default grid: a cent
    tick and a satoshi lot, the :class:`~ob_analytics.config.PipelineConfig`
    defaults.

    Raises
    ------
    TypeError
        If *source* declares a ``grid`` that is not an ``InstrumentGrid``.
    """
    grid = getattr(source, "grid", None)
    if grid is None:
        return InstrumentGrid()
    if not isinstance(grid, InstrumentGrid):
        raise TypeError(
            f"{type(source).__name__}.grid must be an InstrumentGrid, got "
            f"{type(grid).__name__}."
        )
    return grid


@dataclass(frozen=True)
class RunContext:
    """Per-run parameters that don't belong on the Source constructor.

    Give one to ``Pipeline(ctx=...)`` as the default for every run, or to
    ``Pipeline.run(path, ctx=...)`` for that run alone.  The pipeline builds
    each run's loader and trade reader from that run's context
    (``OfflineSource.create_loader`` / ``create_trade_reader``), so one source
    serves many runs, each with its own date, symbol and venue.

    Attributes
    ----------
    trading_date : str or pd.Timestamp, optional
        Calendar date anchor (LOBSTER needs this; venues with continuous
        trading do not).
    session_tz : str, optional
        The venue's local time zone for a session-relative feed (LOBSTER),
        used to place its seconds-after-midnight on the shared UTC clock.
        ``None`` lets the loader use its own default
        (``ob_analytics.lobster.LOBSTER_DEFAULT_TZ``).  The result records
        the zone the loader used as
        :attr:`~ob_analytics.pipeline.PipelineResult.session_tz`.  Ignored by
        venues that already carry an absolute clock (Bitstamp, CCXT).
    symbol : str, optional
        The instrument this run covers (e.g. ``"BTC/USD"``).  When supplied,
        loaders tag each row with an optional ``symbol`` column so cross-venue
        frames can be told apart.  ``None`` leaves it untagged.
    venue : str, optional
        The source venue this run covers (e.g. ``"bitstamp"``).  When supplied,
        it overrides the loader's own source name in the optional ``venue``
        column; ``None`` falls back to that source name.  Supplying either
        *symbol* or *venue* is what turns identity tagging on.
    """

    trading_date: object | None = None
    session_tz: str | None = None
    symbol: str | None = None
    venue: str | None = None


@runtime_checkable
class EventLoader(Protocol):
    """Loads raw order-book events from a data source.

    The returned DataFrame must contain at least the columns required by
    ``ob_analytics.schemas.validate_events_df``.

    Attributes
    ----------
    session_tz : str or None
        The IANA time zone of the venue's trading session, such as
        ``"America/New_York"``, or ``None`` when the loader knows no zone.
        Every loader sets it, ``None`` included.  The pipeline reads it once
        :meth:`load` returns and records it as
        :attr:`~ob_analytics.pipeline.PipelineResult.session_tz`.
    """

    @property
    def session_tz(self) -> str | None:
        """The IANA time zone of the venue's trading session, or ``None``."""
        ...

    def load(self, path: Any) -> pd.DataFrame:
        """Load events from *path* and return a DataFrame.

        Parameters
        ----------
        path
            What the loader reads.  The canonical type is ``str | Path``
            (a file path), but loaders may accept richer descriptors
            such as dicts, dataclasses, or connection strings.

        Returns
        -------
        pandas.DataFrame
            Events with at least the columns required by
            ``ob_analytics.schemas.validate_events_df``.
        """
        ...


@runtime_checkable
class TradeReader(Protocol):
    """Builds the trades DataFrame for a given run.

    Implementations read explicit trade records (a separate
    ``trades.csv``, LOBSTER execution rows embedded in the events
    frame, etc.) and project them into the canonical trades schema.

    Returned DataFrame columns:

    * ``timestamp``        — pandas datetime64[ns, UTC]
    * ``price``            — int64 (integer ticks; × ``tick_size`` for the
      quote currency)
    * ``volume``           — int64 (integer lots; × ``lot_size`` for the base
      asset)
    * ``direction``        — categorical ``buy``/``sell`` (taker side)
    * ``maker_event_id``   — integer event id of the resting order
    * ``taker_event_id``   — integer event id of the aggressing order
    * ``maker``            — order id of the resting order
    * ``taker``            — order id of the aggressing order
    * ``maker_og``         — original_number of the maker event
    * ``taker_og``         — original_number of the taker event
    """

    def load(self, events: pd.DataFrame, path: Any) -> pd.DataFrame:
        """Build the trades DataFrame.

        Parameters
        ----------
        events : pandas.DataFrame
            The processed events frame (post-loader).
        path
            The same ``path`` value passed to :meth:`EventLoader.load`.
            Used by file-based readers to locate companion files.

        Returns
        -------
        pandas.DataFrame
        """
        ...


@runtime_checkable
class DepthLoader(Protocol):
    """Loads a **price-level (L2) depth stream** into the canonical depth frame.

    The L2 counterpart to :class:`EventLoader`.  Where an ``EventLoader``
    returns per-order events that the pipeline later folds into depth via
    :func:`~ob_analytics.depth.price_level_volume`, a ``DepthLoader`` returns
    the depth frame **directly** — a price-level feed *is* a depth stream, so
    there is nothing to reconstruct.

    An :attr:`Level.L2` source's :meth:`OfflineSource.create_loader` returns a
    ``DepthLoader``; the pipeline validates its output with
    :func:`~ob_analytics.schemas.validate_depth_df` and feeds it straight to
    :class:`~ob_analytics.depth.DepthSummaryEngine`.

    Returned DataFrame columns (see
    :data:`~ob_analytics.schemas.DEPTH_COLUMNS`):

    * ``timestamp``  — pandas datetime64[ns, UTC]
    * ``price``      — int64, the price level in integer ticks (× ``tick_size``
      for the quote currency)
    * ``volume``     — int64, the level's **new absolute** resting size in
      integer lots (× ``lot_size`` for the base asset) after the update (``0``
      removes the level); *not* a signed delta
    * ``direction``  — categorical ``bid``/``ask``

    Attributes
    ----------
    session_tz : str or None
        The IANA time zone of the venue's trading session, or ``None``, as for
        :class:`EventLoader`.
    """

    @property
    def session_tz(self) -> str | None:
        """The IANA time zone of the venue's trading session, or ``None``."""
        ...

    def load(self, path: Any) -> pd.DataFrame:
        """Load a price-level depth stream from *path* and return the frame.

        Parameters
        ----------
        path
            What the loader reads — canonically a ``str | Path`` (a snapshot
            + price-level-delta file), but implementations may accept richer
            descriptors.

        Returns
        -------
        pandas.DataFrame
            Depth with at least the columns required by
            :func:`~ob_analytics.schemas.validate_depth_df`.
        """
        ...


# The two types a windowed run reads its input with.  They are kept out of
# __all__ and the API docs: they are internal to Pipeline.run_windows and the
# built-in loaders, and not yet a contract for plug-in sources.


class LoadedWindow(NamedTuple):
    """One window's events, as a :class:`WindowedLoader` yields them."""

    events: pd.DataFrame
    #: The ``event_id`` of each of those events that a trade names, as maker
    #: or taker.  The order types are read from them.
    named_event_ids: Any


@runtime_checkable
class WindowedLoader(Protocol):
    """A loader that can read its input one time window at a time.

    :meth:`~ob_analytics.pipeline.Pipeline.run_windows` uses it when the
    run's source built the loader and the trade reader, so no more than one
    window's events is in memory.
    """

    def load_windows(
        self,
        path: Any,
        windows: list[tuple[pd.Timestamp | None, pd.Timestamp | None]],
        *,
        working: Path | None = None,
    ) -> Iterator[LoadedWindow]:
        """Yield each of *windows*' events in turn.

        The events are the rows the loader's ``load`` gives, cut at the
        windows: a window holds the rows at or after its start and before its
        end.  For a price-level source they are the depth rows, and no event
        is named.  Once the last window is yielded, the run's trade reader,
        given an empty events frame, builds the whole run's trades from what
        the loader kept.

        *working* is an empty folder the loader may keep files in while it
        reads, such as rows it sorts on disk; the caller deletes it.  A loader
        that needs none ignores it, and one given ``None`` makes its own.
        """
        ...


@runtime_checkable
class DataWriter(Protocol):
    """Writes pipeline results to a format-specific output.

    Attributes
    ----------
    target : WriteTarget
        Whether :meth:`write` takes a folder or a file.
        :func:`~ob_analytics.data.save_data` refuses a path of the other kind
        before it calls :meth:`write`.
    """

    # Read-only: a writer declares it, and nothing downstream sets it.  A class
    # attribute satisfies it.
    @property
    def target(self) -> WriteTarget:
        """Whether this writer takes a folder or a file (:class:`WriteTarget`)."""
        ...

    def write(
        self,
        data: dict[str, pd.DataFrame],
        dest: str | Path,
        **kwargs: Any,
    ) -> Path | tuple[Path, ...]:
        """Write pipeline DataFrames to *dest*.

        Parameters
        ----------
        data : dict of str to DataFrame
            Pipeline output keyed by name (e.g. ``"events"``, ``"trades"``,
            ``"depth"``, ``"depth_summary"``).
        dest : str or Path
            The folder or file to write, as :attr:`target` says.
        **kwargs
            Options of the writer's own.  :func:`~ob_analytics.data.save_data`
            passes on the keyword arguments it does not know.
        """
        ...


_TABLE_TEXT: dict[str, str] = {
    "events": "per-order events",
    "trades": "trades",
    "depth": "a depth table",
    "depth_summary": "a depth summary",
}


def _as_tuple_hint(value: Any) -> str:
    """``", such as (...)"`` with *value*'s names as a tuple, or ``""``."""
    if isinstance(value, str):
        return f", such as {(value,)!r}"
    if isinstance(value, (list, set, frozenset)):
        return f", such as {tuple(sorted(value, key=str))!r}"
    return ""


@dataclass(frozen=True)
class Needs:
    """The data a plot face or a metric reads from a run.

    What a face or a metric needs is declared here, not found in its code.
    The gallery, :func:`~ob_analytics.visualization.available_concepts`,
    :func:`~ob_analytics.visualization.plot_result` and
    :meth:`~ob_analytics.pipeline.PipelineResult.metrics` read it to know
    whether a run can draw the face or compute the metric, and the gallery
    card says what is missing when it cannot.

    The level follows from the tables.  Only an L3 run has per-order events,
    so a declaration whose *tables* hold ``"events"`` applies at L3 only, and
    one without applies at both levels.

    Attributes
    ----------
    tables : tuple of str
        The tables that must have rows: ``"events"``, ``"trades"``,
        ``"depth"`` or ``"depth_summary"``.  ``"events"`` means per-order
        events, which only an L3 run has.
    uses : tuple of str
        Tables also read when they have rows, and done without when they do
        not (an event strip, a trade overlay).
    classified : bool
        Whether the events must carry the order ``type`` that
        :func:`~ob_analytics.analytics.set_order_types` adds.
    columns : tuple of str
        Event columns read, e.g. ``"raw_event_type"``, which only LOBSTER
        data fills.  A column that holds no value counts as missing.

    Raises
    ------
    ConfigError
        If a table is not one of the four, *tables*, *uses* or *columns* is
        not a tuple, or *classified* or *columns* is set without
        ``"events"`` in *tables*.
    """

    tables: tuple[str, ...]
    uses: tuple[str, ...] = ()
    classified: bool = False
    columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("tables", "uses", "columns"):
            value = getattr(self, field_name)
            if not isinstance(value, tuple):
                raise ConfigError(
                    f"Needs {field_name} is {value!r}; pass a tuple of names"
                    f"{_as_tuple_hint(value)}."
                )
        unknown = (set(self.tables) | set(self.uses)) - _TABLE_TEXT.keys()
        if unknown:
            raise ConfigError(
                f"Unknown tables {sorted(unknown, key=str)}; use {list(_TABLE_TEXT)}"
            )
        if (self.classified or self.columns) and "events" not in self.tables:
            raise ConfigError("Event columns and order types need the events table.")

    @property
    def per_order(self) -> bool:
        """Whether per-order events are needed, so only an L3 run applies."""
        return "events" in self.tables

    def unmet(self, run: Any) -> str | None:
        """Say what *run* lacks, or return ``None`` when it has it all.

        The text is a clause, e.g. ``"it needs per-order events, and this
        run has none"``, so a caller can put it after the name of what it
        skips.

        *run* is anything with the four tables as attributes, such as a
        :class:`~ob_analytics.pipeline.PipelineResult`.
        """
        empty = [_TABLE_TEXT[t] for t in self.tables if getattr(run, t).empty]
        if empty:
            return f"it needs {' and '.join(empty)}, and this run has none"
        events = run.events
        if self.classified and "type" not in events.columns:
            return (
                "it needs events with order types (set_order_types adds them), "
                "and this run's events have none"
            )
        missing = [
            c
            for c in self.columns
            if c not in events.columns or not events[c].notna().any()
        ]
        if missing:
            names = " and ".join(missing)
            return f"it needs the events' {names}, and this run's events lack it"
        return None


@runtime_checkable
class Metric(Protocol):
    """Structural contract for a measurement taken from a finished run.

    A metric reads a run's tables and returns its result, then says how to
    turn that result into a renderer payload.

    The result has the shape the measuring function returns, so
    ``result.metric(name)`` and the bare function give the same type.  A
    metric whose function returns only a table returns that table.  A metric
    whose function also returns side results (a fitted value, a chosen
    setting, diagnostics) returns the function's result object: ``"vpin"``
    returns a :class:`~ob_analytics.flow_toxicity.VpinResult` and
    ``"kyle_lambda"`` a :class:`~ob_analytics.flow_toxicity.KyleLambdaResult`.
    Do not keep a side result only in the table's ``attrs``: a merge, a concat
    or a groupby drops them.

    There is **no base class to inherit**: any object providing these members
    satisfies the contract (structural typing), and registering it in
    :data:`~ob_analytics.metrics.METRICS` is what makes it run and plot.

    :attr:`name` is both the registry key and the level-less plot concept the
    metric draws under, so a renderer registered at ``(name, None, backend)``
    is the metric's face.

    Both methods may take keyword-only settings after their first argument,
    each with a default: :meth:`compute` the settings of the measurement (a
    window, a bucket size) and :meth:`prepare` the settings of the picture (a
    threshold line, a time window).
    :func:`~ob_analytics.visualization.plot_result` sends each keyword it is
    given to the method that names it, so the two must not share a name.

    A size setting is in the instrument's own units (BTC, shares, contracts)
    and a price setting in the quote currency, and so is the result
    :meth:`compute` returns.  :meth:`compute` is handed the pipeline result as
    stored, its tables holding integer lots and ticks, by
    ``result.metric(...)``, ``result.plot(...)`` and the gallery alike.  Pass
    the tables to functions that read the units off them (such as
    :func:`~ob_analytics.flow_toxicity.vpin`), or convert with the
    scale that ``frame.attrs["lot_size"]`` and ``frame.attrs["tick_size"]``
    give.

    Attributes
    ----------
    name : str
        Short lowercase identifier registered in
        :data:`~ob_analytics.metrics.METRICS`, e.g. ``"amihud"``.
    title : str
        Human-readable title for the metric's gallery card.
    needs : Needs
        The run's tables the metric cannot be computed without, e.g.
        ``Needs(("trades",))``.  The metric is skipped on a run where one of
        them has no rows, such as a run with no trades.  The level follows
        from the tables: a metric that reads per-order events declares
        ``Needs(("events",))`` and is skipped on an L2 run, which has none.
    """

    name: str
    title: str
    needs: Needs

    def compute(self, result: Any) -> Any:
        """Return this metric's result for *result* (a ``PipelineResult``).

        A table, or the measuring function's result object when it has side
        results.
        """
        ...

    def prepare(self, computed: Any, /) -> dict[str, Any]:
        """Turn *computed*, :meth:`compute`'s result, into the payload the renderer takes."""
        ...


@runtime_checkable
class BarRule(Protocol):
    """Structural contract for a rule that cuts a trade stream into bars.

    A bar rule answers one question: where do the bar boundaries fall?  It is
    handed the normalized trade frame :func:`~ob_analytics.bars.bars` builds —
    sorted by ``timestamp``, with ``price``, ``volume`` and a ``sign`` column
    of ``+1`` (buyer-initiated) / ``-1`` (seller-initiated) — and returns the
    bar each trade belongs to.  Everything else (the OHLCV columns, VWAP, the
    signed-volume split) is shared, so a new rule is the boundary decision and
    nothing more.

    There is **no base class to inherit**: any object providing these members
    satisfies the contract, and registering it in
    :data:`~ob_analytics.bars.BAR_RULES` is what makes ``bars(trades,
    rule=name)`` find it.

    Attributes
    ----------
    name : str
        Short lowercase identifier registered in
        :data:`~ob_analytics.bars.BAR_RULES`, e.g. ``"volume"``.
    units : tuple of str, optional
        The trade columns the rule's threshold is measured in, multiplied
        together: ``("volume",)`` for a size, ``("volume", "price")`` for a
        turnover.  A user states such a threshold in the instrument's own
        units and the quote currency, and
        :func:`~ob_analytics.bars.bars` converts it to the frame's units
        before :meth:`assign` sees it (as a float), and converts a default
        threshold back for ``attrs["bar_threshold"]``.  Leave it out (or empty) for a
        threshold with no units, such as a duration or a trade count.
    """

    name: str

    def default_threshold(self, frame: pd.DataFrame, target_bars: int) -> Any:
        """Return the threshold that cuts *frame* into about *target_bars* bars.

        Used when the caller passes no threshold of its own.  The unit is the
        rule's own: a :class:`pandas.Timedelta` for a time rule, a count of
        trades for a tick rule, an amount for a volume rule.
        """
        ...

    def normalize(self, threshold: Any) -> Any:
        """Return *threshold* in this rule's own type, or say why it cannot.

        Called once before :meth:`assign`, so a rule reads and checks its
        threshold in one place and cuts in another — and so the caller can
        report the value the bars were actually cut with, whatever spelling it
        arrived in.  Raises
        :class:`~ob_analytics.exceptions.ConfigError` for a threshold the rule
        cannot use.
        """
        ...

    def assign(self, frame: pd.DataFrame, threshold: Any) -> npt.ArrayLike:
        """Return the 0-based bar index of each row of *frame*.

        *threshold* is the value :meth:`normalize` returned.  One whole
        number per trade, non-decreasing in trade order — an
        ndarray, a Series, or any sequence :func:`numpy.asarray` reads.  Index
        values need not be contiguous: an index no trade carries is an empty
        bar, and empty bars are dropped.
        """
        ...


@runtime_checkable
class Feature(Protocol):
    """Structural contract for one measured column set of a feature table.

    A feature answers one question: given the bars a run has been cut into,
    what does this measurement read on each of them?  It is handed the frame
    :func:`~ob_analytics.features.features` prepares — one row per bar, in
    time order, carrying the bar's own columns and the state of the book as
    of the bar's close — and returns one array per column it declares.

    There is **no base class to inherit**: any object providing these members
    satisfies the contract, and registering it in
    :data:`~ob_analytics.features.FEATURES` is what puts its columns in the
    table.

    A feature reads only the row it is on and the rows before it.  The
    prepared frame holds nothing from after a row's close, so a feature that
    works row by row is past-only already; one that looks along the frame has
    to look backwards — ``shift(1)``, a trailing ``rolling`` window — for the
    table to stay free of look-ahead.

    Attributes
    ----------
    name : str
        Short lowercase identifier registered in
        :data:`~ob_analytics.features.FEATURES`, e.g. ``"micro_price"``.
    columns : tuple of str
        The columns :meth:`compute` returns, in the order they are written.
        Declared rather than discovered, so the table's shape is known before
        anything is measured and a caller can be told what it asked for.
    requires : frozenset of str
        The columns of the prepared frame :meth:`compute` reads.  A feature
        named explicitly whose requirement is missing raises; one selected by
        default is skipped, which is how book features drop out of a run with
        no quotes.

    Both are read, never written, so a plain class attribute satisfies them:
    ``columns = ("spread", "spread_bps")`` needs no annotation, and a
    :func:`~dataclasses.dataclass` field works just as well.
    """

    name: str

    @property
    def columns(self) -> tuple[str, ...]:
        """The columns :meth:`compute` returns, in the order they are written."""
        ...

    @property
    def requires(self) -> frozenset[str]:
        """The columns of the prepared frame :meth:`compute` reads."""
        ...

    def compute(self, frame: pd.DataFrame) -> Mapping[str, npt.ArrayLike]:
        """Return this feature's columns for *frame*, keyed by column name.

        Every name in :attr:`columns` must be present, each holding one value
        per row of *frame*, in row order.  Values are read positionally, so a
        :class:`pandas.Series` need not carry the frame's index.
        """
        ...


@runtime_checkable
class Source(Protocol):
    """Structural contract shared by every data source, file or live.

    One shape covers both a file loader and a live capturer: a source states
    the two coordinates downstream code reasons by — :attr:`level` (L2 vs L3)
    and :attr:`feed_type` (the crossing invariant) — declares the class of its
    settings (:attr:`settings_class`, a
    :class:`~ob_analytics.config.SourceSettings`), and carries an instance of
    it as :attr:`settings`.  There is **no base class to inherit**: any
    object providing these members satisfies the contract (structural typing).

    A source declares *how* it produces the shared schema by also satisfying a
    capability protocol — :class:`OfflineSource` (replay stored files) and/or
    :class:`LiveSource` (capture a live venue).  A venue that supports both
    (e.g. Bitstamp) satisfies both.

    Attributes
    ----------
    name : str
        Short lowercase identifier registered in
        :data:`~ob_analytics.sources.SOURCES`, e.g. ``"bitstamp"``.
    level : Level
        Order-book resolution this source produces: :attr:`Level.L3` (per-order
        events) or :attr:`Level.L2` (price-level depth).
    feed_type : FeedType
        The source's crossing invariant (:class:`FeedType`), so downstream code
        reasons about crossed books by coordinate, not by source name.
    trade_attribution : TradeAttribution
        Which orders of a trade the source's order events can name
        (:class:`TradeAttribution`).  Every source in this package declares
        it.  It is not a required member, so a plug-in written before it
        existed still satisfies the contract; read it with
        :func:`trade_attribution_of`, which treats a missing one as
        :attr:`TradeAttribution.BOTH`.
    sequence_kind : SequenceKind
        What the venue ``sequence`` the source records promises
        (:class:`SequenceKind`), so a gap check knows whether a skipped number
        is a lost message.  Optional: read it with :func:`sequence_kind_of`,
        which treats a missing one as :attr:`SequenceKind.CONTIGUOUS`.
    clocks : Clocks
        Which clocks the source's book rows carry (:class:`Clocks`), so the
        clock checks run only when there are two to compare.  Optional: read
        it with :func:`clocks_of`, which treats a missing one as
        :attr:`Clocks.BOTH`.
    settings_class : type[SourceSettings]
        The class of the source's settings, declared on the class as
        ``settings_class: ClassVar[type[SourceSettings]] = VenueSettings``.
        The empty base for a source that needs none; a subclass (e.g.
        ``CcxtSettings``) for one with venue knobs.  ``ob-analytics capture``
        and ``process`` build their settings flags from it.
    settings : SourceSettings
        The source's settings, an instance of :attr:`settings_class`.  The
        protocol reads it only, so a source declares it with its own class
        (``settings: CcxtSettings``) and needs no check to use its fields.
    grid : InstrumentGrid
        The tick and lot size the source's data is usually on
        (:class:`~ob_analytics.config.InstrumentGrid`), which a pipeline run
        starts its config from.  Optional: read it with :func:`grid_of`, which
        treats a missing one as the default grid.

    A source is built as ``source_cls(settings=...)``, with settings of its
    :attr:`settings_class` or ``None`` for that class's defaults (see
    :meth:`~ob_analytics.config.SourceSettings.resolve`).

    A source holds no state from one run: the pipeline builds each run's
    loader and trade reader from that run's config and context, so one source
    can serve many runs.
    """

    name: str
    settings_class: ClassVar[type[SourceSettings]]

    def __init__(self, *, settings: SourceSettings | None = None) -> None:
        """Build the source from *settings*, or from its defaults when ``None``.

        Raises
        ------
        ConfigError
            If *settings* is not an instance of :attr:`settings_class`.
        """
        ...

    @property
    def settings(self) -> SourceSettings:
        """The source's settings, an instance of :attr:`settings_class`."""
        ...

    # The two coordinates are read-only: a source declares them, and nothing
    # downstream sets them.  A class attribute satisfies them, and so does a
    # property that works one out, as the cryptofeed source does from its venue.
    @property
    def level(self) -> Level:
        """The source's resolution (:class:`Level`)."""
        ...

    @property
    def feed_type(self) -> FeedType:
        """The source's crossing invariant (:class:`FeedType`)."""
        ...


@runtime_checkable
class OfflineSource(Source, Protocol):
    """A :class:`Source` that replays stored files into the shared schema.

    Requires only the two factories every replay needs: how to load events
    (or depth) and how to acquire trades.  Pass instances to
    ``Pipeline(source=...)``.

    A source MAY also implement the optional capabilities
    :class:`SupportsWriter` (write a run back in the source's own format),
    :class:`SupportsComputeDepth` (supply its own depth) and
    :class:`SupportsRequiredContext` (name the :class:`RunContext` fields it
    needs).  Each is a separate protocol, so an offline source never has to
    define a method only to say it does not use it; callers detect them with
    ``isinstance``, as the live runner detects ``SupportsDiagnostics``.
    """

    def create_loader(self, config: Any, ctx: RunContext) -> EventLoader | DepthLoader:
        """Return the loader for this source.

        *config* is the run's :class:`~ob_analytics.config.PipelineConfig`,
        and *ctx* what is known of the run (its date, venue and symbol).  An
        :attr:`Level.L3` source returns an :class:`EventLoader` (per-order
        events); an :attr:`Level.L2` source returns a :class:`DepthLoader`
        (the price-level depth frame directly).
        """
        ...

    def create_trade_reader(
        self, config: Any, ctx: RunContext, loader: Any
    ) -> TradeReader:
        """Return a trade reader for this source.

        *config* and *ctx* are those :meth:`create_loader` was given.
        *loader* is the run's loader, the one that reads the events.  A source
        whose trades come off the same read (Databento) takes them from it;
        most sources ignore it.
        """
        ...


@runtime_checkable
class SupportsWriter(Protocol):
    """Optional offline capability: write a run in the source's own format.

    :func:`~ob_analytics.data.save_data` with ``fmt=<source name>`` uses it,
    so a venue writer lives on its source rather than in a second registry.
    """

    def create_writer(self, config: Any, ctx: RunContext) -> DataWriter:
        """Return the writer for this source.

        *config* is the config of the run being written, or ``None`` for the
        writer's own defaults.  *ctx* is what is known of the run.
        """
        ...


@runtime_checkable
class SupportsComputeDepth(Protocol):
    """Optional offline capability: supply the depth tables for a run.

    The pipeline calls :meth:`compute_depth` in place of its own depth stage
    when the source implements it.  LOBSTER reads the venue's orderbook file
    this way.
    """

    def compute_depth(
        self,
        events: pd.DataFrame,
        config: Any,
        path: Any,
        ctx: RunContext,
        loader: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """Return ``(depth, depth_summary)``, or ``None`` to use the standard stage.

        *config*, *path* and *ctx* are the run's config, its input and its
        context.  *loader* is the run's loader, after it read *events*.  LOBSTER takes
        the orderbook file it found from it, and returns ``None`` when there
        is none.
        """
        ...


@runtime_checkable
class SupportsRequiredContext(Protocol):
    """Optional offline capability: name the :class:`RunContext` fields a run needs.

    LOBSTER needs ``trading_date`` because its file names carry no date.  The
    CLI checks these before a run starts.  Read it with
    :func:`required_context_of`, which gives ``[]`` for a source without it.
    """

    def required_context(self) -> list[str]:
        """Return the :class:`RunContext` field names this source requires."""
        ...


def required_context_of(source: Any) -> list[str]:
    """Return the :class:`RunContext` fields *source* requires.

    ``[]`` for a source that does not implement
    :class:`SupportsRequiredContext`.
    """
    if isinstance(source, SupportsRequiredContext):
        return list(source.required_context())
    return []
