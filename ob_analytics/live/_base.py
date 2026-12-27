"""Protocol, data shapes, and sink contract for live order-book capture.

A :class:`LiveSource` implementation translates a venue's native message
stream into the universal ob-analytics events schema. Each source is
responsible only for *parsing*; persistence, raw-frame archival, and
shutdown sequencing are handled generically by the runner so every venue
benefits.
"""

from __future__ import annotations

import math
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from ob_analytics._utils import off_tick_grid
from ob_analytics.capture_record import (
    LOT_SIZE,
    LOT_SIZE_STATED,
    TICK_SIZE,
    TICK_SIZE_STATED,
)
from ob_analytics.config import InstrumentGrid
from ob_analytics.exceptions import ObAnalyticsError
from ob_analytics.protocols import Clocks, Source


class UnmappedMessageError(ObAnalyticsError, ValueError):
    """A book message a live source could not apply to its book.

    An L3 source raises it for a message it cannot turn into order events.
    An L2 source that keeps its book from the venue's changes raises it for
    a change it cannot apply, or when the venue's sequence shows it missed
    one.  The source raises it from :meth:`LiveSource.snapshot` or
    :meth:`LiveSource.stream` instead of leaving the message out: without
    it the capture's book would no longer match the venue's.  The runner
    records it as :attr:`CaptureResult.capture_error`, and
    :func:`~ob_analytics.live.run_capture` starts the next segment from a
    new opening book.  A message that does not change the book (a trade on
    a feed whose order events carry the fills) can be left out instead, and
    counted under ``dropped`` (see :class:`SupportsDiagnostics`).
    """


@dataclass(frozen=True)
class CaptureConfig:
    """User-facing capture-run parameters.

    Run-level knobs shared by every venue — *what* symbol, *where* to write,
    for *how long*.  Per-venue settings (e.g. the CCXT exchange id) are **not**
    here; they are typed :class:`~ob_analytics.config.SourceSettings` carried by
    the source itself (``CcxtSource(settings=CcxtSettings(...))``), which is
    what replaced the former untyped ``extras`` dict.

    Attributes
    ----------
    pair : str
        The instrument to capture, as the venue names it.
    out_dir : pathlib.Path
        The folder the capture writes its files in.
    minutes : float
        How long the capture runs, in minutes of wall-clock time.  The
        default is 10.
    keep_raw : bool
        Write each raw frame the source hands over to ``raw.jsonl``.  The
        default is ``True``.
    roll_minutes : float or None
        Start a new segment after the current one has been current for this
        many minutes.  ``None``, the default, never starts one on time.  Must
        be above 0.  Used by :func:`~ob_analytics.live.run_capture` only.
    roll_mb : float or None
        Start a new segment once the current one has written this many
        megabytes since its first live event, so the opening snapshot does
        not count.  ``None``, the default, never starts one on size.  Must be
        above 0.  Used by :func:`~ob_analytics.live.run_capture` only.
    """

    pair: str
    out_dir: Path
    minutes: float = 10.0
    keep_raw: bool = True
    roll_minutes: float | None = None
    roll_mb: float | None = None


@dataclass(frozen=True)
class CaptureResult:
    """Summary returned to the caller once the run finishes.

    Attributes
    ----------
    out_dir : pathlib.Path
        The folder the run wrote its files in.
    n_order_events : int
        The order events written to ``orders.csv`` (an L3 run).
    n_trade_events : int
        The trades written to ``trades.csv``.
    n_raw_frames : int
        The raw frames written to ``raw.jsonl``.
    started : pandas.Timestamp
        When the run started.
    ended : pandas.Timestamp
        When the run ended.
    extras : dict
        Further facts about the run, by name: what the source declares
        about its feed, and the source's own counters.  They go into
        ``meta.json``.
    n_depth_events : int
        The depth rows written to ``depth.csv`` (an L2 run).
    n_snapshot_unconfirmed : int or None
        L3 only: orders in the opening book that no later order event or
        trade mentioned.  Most are far from the touch and simply never
        traded; one at the touch is an order the venue's snapshot listed
        after it had gone.  ``None`` on an L2 run, where a price level has no
        id to confirm.
    capture_error : str or None
        ``repr`` of the first exception raised once output existed, or
        ``None`` for a run that ended normally or was stopped by one signal
        (a second one, which stops the run at once, is recorded here too).
        The rows written before the error stay on disk, so a failed run is
        still readable.
    capture_error_phase : str or None
        Where ``capture_error`` was raised: ``"snapshot"``, ``"stream"``,
        ``"shutdown"``, or ``"close"`` for a file that failed to close;
        ``None`` when there was no error.
    stream_started : pandas.Timestamp or None
        When the first live event arrived.  ``None`` when the stream
        delivered nothing.
    stream_ended : pandas.Timestamp or None
        When the stream stopped.  With ``stream_started`` it is the stretch
        of time the run covers.
    """

    out_dir: Path
    n_order_events: int
    n_trade_events: int
    n_raw_frames: int
    started: pd.Timestamp
    ended: pd.Timestamp
    extras: dict[str, Any] = field(default_factory=dict)
    n_depth_events: int = 0
    n_snapshot_unconfirmed: int | None = None
    capture_error: str | None = None
    capture_error_phase: str | None = None
    stream_started: pd.Timestamp | None = None
    stream_ended: pd.Timestamp | None = None


# Capturers yield these one at a time; the runner buffers and writes them.
EventDict = dict[str, Any]
"""One event a live source yields: a dict of column name to value.

The required keys are:

* an order event (L3): ``id``, ``timestamp``, ``exchange_timestamp``,
  ``price``, ``volume``, ``action``, ``direction``.
* a depth event (L2): ``timestamp``, ``exchange_timestamp``, ``direction``
  (``bid`` or ``ask``), ``price``, ``volume``.  ``volume`` is the new size at
  that price; ``0`` removes the level.
* a trade event: ``trade_id``, ``timestamp``, ``exchange_timestamp``,
  ``price``, ``volume``, ``buy_order_id``, ``sell_order_id``, ``direction``
  (the taker's side, ``buy`` or ``sell``).

The times are tz-aware UTC :class:`pandas.Timestamp` values, kept to the
precision the venue sent.  An event may also carry ``venue`` and ``symbol``:
the capture records the first ones it sees in ``meta.json``, and a replay puts
them on every row.
"""


@dataclass
class VenueClockCount:
    """How many of a capture's books carried the venue's own time.

    A venue that sends no time with its book gives a capture one clock, the
    receive time, and ``exchange_timestamp`` copies it.  Some venues send a
    time on every message but none on the opening book (cryptofeed's
    Independent Reserve and Coinbase); those books count as without, and the
    capture still has two clocks.  :attr:`clocks` says which the capture had.
    """

    with_venue_time: int = 0
    without_venue_time: int = 0

    def note(self, venue_time: Any) -> None:
        """Count one book, given the venue time it carried (``None`` for none)."""
        if venue_time is None:
            self.without_venue_time += 1
        else:
            self.with_venue_time += 1

    @property
    def clocks(self) -> Clocks:
        """:attr:`Clocks.RECEIVE_ONLY` when books came and none had a venue time.

        Before any book, and when any book had one, the capture has both
        clocks.
        """
        if self.without_venue_time and not self.with_venue_time:
            return Clocks.RECEIVE_ONLY
        return Clocks.BOTH


class OpenOrders(dict[Any, tuple[float, str, float]]):
    """The orders resting on an L3 book: order id -> ``(price, direction, volume)``.

    An L3 live source records each order it reports as created or changed,
    and removes it when it is deleted.  At shutdown :meth:`close` gives every
    order still resting a ``deleted`` event, so each id in ``orders.csv`` has
    a complete ``created -> ... -> deleted`` lifecycle.
    """

    def close(self, at: pd.Timestamp, **fields: Any) -> list[EventDict]:
        """Return a ``deleted`` event at *at* for each open order, and forget them.

        Each event carries the order's last price, direction and volume, and
        *fields* (the instrument's ``venue`` and ``symbol``, say).
        """
        events: list[EventDict] = [
            {
                "id": order_id,
                "timestamp": at,
                "exchange_timestamp": at,
                "price": price,
                "volume": volume,
                "action": "deleted",
                "direction": direction,
                **fields,
            }
            for order_id, (price, direction, volume) in self.items()
        ]
        self.clear()
        return events


def diff_levels(
    previous: dict[float, float], levels: Iterable[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Update one side of an L2 book in place, and return what changed.

    *previous* maps each price to its size, as last reported.  *levels* is
    the side's whole book now, as ``(price, size)`` pairs with no price
    repeated.  Returns ``(price, size)`` for each level whose size changed or
    that is new, then ``(price, 0.0)`` for each level that is gone, and makes
    *previous* match *levels*.

    *previous* is changed in place rather than rebuilt: a deep book side can
    hold tens of thousands of levels, and this runs on every update of a
    capture that can last for days.
    """
    changes: list[tuple[float, float]] = []
    seen: set[float] = set()
    for price, size in levels:
        seen.add(price)
        if previous.get(price) != size:
            changes.append((price, size))
            previous[price] = size
    gone = [price for price in previous if price not in seen]
    for price in gone:
        changes.append((price, 0.0))
        del previous[price]
    return changes


def epoch_ms_to_ts(ms: int) -> pd.Timestamp:
    """Epoch milliseconds on the canonical clock: tz-aware UTC nanoseconds."""
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").as_unit("ns")


def epoch_us_to_ts(us: int) -> pd.Timestamp:
    """Epoch microseconds on the canonical clock: tz-aware UTC nanoseconds."""
    return pd.Timestamp(int(us), unit="us", tz="UTC").as_unit("ns")


#: The finest step a capture will shrink its recorded tick or lot size to: the
#: default lot grid, finer than any venue quotes a price or a size.
FINEST_STEP = 1e-8


def step_for(value: float, step: float | None) -> float | None:
    """Return *step*, divided by ten until *value* is a whole number of steps.

    A live source records its instrument's tick and lot size in ``meta.json``
    so the replay uses the same grid.  A venue can quote a price or size
    between the steps its metadata gave, so a source makes the recorded step
    finer to fit each value it writes.  ``None`` stays ``None``, and the step
    stops shrinking at :data:`FINEST_STEP`.
    """
    if step is None:
        return None
    current: float = step
    while current > FINEST_STEP and off_tick_grid(value, current):
        current = round(current / 10, 12)
    return current


def _a_step(value: float | None) -> float | None:
    """*value* as a step, or ``None`` when it is not a finite number above zero."""
    if value is None or isinstance(value, bool):
        return None
    step = float(value)
    return step if math.isfinite(step) and step > 0 else None


@dataclass
class RecordedGrid:
    """The tick and lot size a live source records in ``meta.json``.

    A source whose venue gives its instrument's tick or lot size states it
    with :meth:`state`.  A step the venue does not give starts at the grid
    the replay would use without one (:class:`InstrumentGrid`).  :meth:`fit`
    makes a step finer, as :func:`step_for` does, until every price and size
    the capture writes sits on it.  :meth:`fields` gives the ``meta.json``
    fields, so the replay reads every value on the right grid.

    A step is recorded as stated only when the venue gave it and every value
    sat on it.  A step made finer to fit a value is recorded as fitted, even
    when it started from the venue's step, since the venue's step was then
    wrong for this capture.

    Attributes
    ----------
    tick_size, lot_size : float
        The steps so far.
    tick_size_changes, lot_size_changes : int
        How many times each step was made finer.
    tick_size_stated, lot_size_stated : bool
        Whether each step is the one the venue stated.
    """

    tick_size: float = InstrumentGrid.tick_size
    lot_size: float = InstrumentGrid.lot_size
    tick_size_changes: int = 0
    lot_size_changes: int = 0
    tick_size_stated: bool = False
    lot_size_stated: bool = False
    _fitted_any: bool = field(default=False, init=False, repr=False, compare=False)

    def state(
        self, *, tick_size: float | None = None, lot_size: float | None = None
    ) -> None:
        """Set the steps the venue gives for the instrument.

        A step given as ``None``, or that is not a finite number above zero,
        is left as it is, and stays fitted.  A lot size finer than
        :data:`FINEST_STEP` is recorded as that step, and as fitted, since it
        is then not the venue's: the replay counts sizes in whole lots in an
        int64, and a finer lot holds too few units.

        Raises
        ------
        RuntimeError
            If a value was fitted already: the stated step could then miss a
            value written before it.
        """
        if self._fitted_any:
            raise RuntimeError(
                "RecordedGrid.state() must be called before fit(): a value "
                "was written before the venue's step was known."
            )
        tick = _a_step(tick_size)
        if tick is not None:
            self.tick_size = tick
            self.tick_size_stated = True
        lot = _a_step(lot_size)
        if lot is not None:
            self.lot_size = max(lot, FINEST_STEP)
            self.lot_size_stated = lot >= FINEST_STEP

    def fit(self, event: EventDict) -> None:
        """Make the steps fine enough for *event*'s price and size.

        The size is ``volume`` on every row.  A row with neither price nor
        size (a raw frame) changes nothing.  A step made finer is no longer
        the stated one.
        """
        price = event.get("price")
        size = event.get("volume")
        if price is None and size is None:
            return
        self._fitted_any = True
        if price is not None:
            tick = step_for(price, self.tick_size)
            if tick is not None and tick != self.tick_size:
                self.tick_size = tick
                self.tick_size_changes += 1
                self.tick_size_stated = False
        if size is not None:
            lot = step_for(size, self.lot_size)
            if lot is not None and lot != self.lot_size:
                self.lot_size = lot
                self.lot_size_changes += 1
                self.lot_size_stated = False

    def fields(self) -> dict[str, Any]:
        """Return the ``meta.json`` fields: each step, its changes, and whether it was stated."""
        return {
            TICK_SIZE: self.tick_size,
            "tick_size_changes": self.tick_size_changes,
            TICK_SIZE_STATED: self.tick_size_stated,
            LOT_SIZE: self.lot_size,
            "lot_size_changes": self.lot_size_changes,
            LOT_SIZE_STATED: self.lot_size_stated,
        }


@runtime_checkable
class CaptureSink(Protocol):
    """Write target for a capture run.

    The default implementation,
    :class:`~ob_analytics.capture_files.FileCaptureSink`, writes the capture
    folder :mod:`ob_analytics.capture_files` describes: ``orders.csv`` for an
    L3 source or ``depth.csv`` for an L2 one (see
    :attr:`~ob_analytics.protocols.Source.level`), ``trades.csv``,
    ``raw.jsonl`` and ``meta.json``.
    """

    def write_order(self, event: EventDict) -> None:
        """Write one order event *event* of an L3 source."""
        ...

    def write_depth(self, event: EventDict) -> None:
        """Write one depth row *event* of an L2 source."""
        ...

    def write_trade(self, event: EventDict) -> None:
        """Write one trade *event*."""
        ...

    def write_raw(self, frame: Any) -> None:
        """Write one raw *frame* as the source received it."""
        ...

    def finalize(self, result: CaptureResult) -> None:
        """Close the output and record *result*, the summary of the run.

        Called once, after the last event, whether the run ended normally or
        with an error.
        """
        ...


@runtime_checkable
class LiveSource(Source, Protocol):
    """The live-capture capability of a :class:`~ob_analytics.protocols.Source`.

    A live source is an async iterator of order/trade (or depth) events, plus
    two bookend methods for snapshot + shutdown synthesis.  It inherits the
    source coordinates from :class:`~ob_analytics.protocols.Source` — ``name``,
    ``level``, ``feed_type``, and typed ``settings`` — so a venue that both
    replays files and captures live agrees with itself on those.

    :attr:`~ob_analytics.protocols.Source.level` routes the book events the
    runner writes: :attr:`~ob_analytics.protocols.Level.L3` → per-order events
    to ``orders.csv``; :attr:`~ob_analytics.protocols.Level.L2` → price-level
    depth updates to ``depth.csv``.

    A live source SHOULD declare ``replay_source``: the name of the offline
    source that reads its capture back.  Every built-in live-only source
    does; Bitstamp, which also replays files, reads its own captures.  The
    capture writes it to ``meta.json``.  ``ob-analytics process`` and
    ``audit`` read with that source when ``--source`` is not given, and warn
    when ``--source`` names another one.  Without it, the reader is the
    source itself when it also replays files, and otherwise the source that
    reads the capture's files at its level (see
    :func:`~ob_analytics.capture_record.replay_source_of`).

    A live source whose venue gives its instrument's tick and lot size
    states them on a :class:`RecordedGrid` before it writes any row, and
    ``meta.json`` records each as stated.  A step the venue does not give is
    fitted to the values the capture writes, and recorded as fitted.

    Implementors only worry about parsing. Persistence, raw-frame archival,
    and signal handling live in ``ob_analytics.live._runner``.

    A source does not reconnect on its own.  When it loses its connection it
    raises from :meth:`stream`: a book carried across a disconnect misses
    every change made while it was down.  :func:`~ob_analytics.live.run_capture`
    then closes the segment, waits, and starts a new one from a fresh snapshot,
    recording the time between them as a gap in ``manifest.json``.

    A live source MAY additionally implement :class:`SupportsDiagnostics` to
    surface per-run counters in ``meta.json``; that hook is a separate,
    optional protocol so it is never required to conform to this one.
    """

    def snapshot(self, config: CaptureConfig) -> AsyncIterator[EventDict]:
        """Yield the opening book: one event per resting order (L3) or level (L2).

        Called once at startup before :meth:`stream`, with the run's
        *config* (the pair to capture, among others). **L3:** each event MUST
        have ``action="created"``; the runner writes them to ``orders.csv`` so
        later ``changed`` / ``deleted`` events have matching creates. **L2:**
        each event is an absolute-size depth row (``direction`` / ``price`` /
        ``volume``) written to ``depth.csv``.
        """
        ...

    def stream(
        self, config: CaptureConfig
    ) -> AsyncIterator[tuple[str, EventDict, Any]]:
        """Yield ``(kind, event, raw_frame)`` for every live event.

        ``kind`` is ``"order"`` (L3), ``"depth"`` (L2), or ``"trade"``.
        ``raw_frame`` is the original JSON-decoded WebSocket payload (or
        ``None``); the runner writes it to raw.jsonl iff ``config.keep_raw``.

        Implementations should self-terminate after ``config.minutes`` of
        wall-clock time. The runner *also* enforces this externally, so
        cancellation must be cooperative.
        """
        ...

    def shutdown_synthetic_events(self) -> AsyncIterator[EventDict]:
        """Yield synthetic close-out events for everything still on the book.

        Called once at shutdown. **L3:** each event MUST have
        ``action="deleted"``, giving every ``id`` in ``orders.csv`` a complete
        ``created -> ... -> deleted`` lifecycle. **L2:** price levels have no
        lifecycle to close, so an L2 capturer typically yields nothing here.
        """
        ...


@runtime_checkable
class SupportsDiagnostics(Protocol):
    """Optional source capability: per-run counters for ``meta.json``.

    Kept deliberately separate from :class:`LiveSource` so that writing a live
    source never forces a ``diagnostics()`` method onto it. A source that
    wants to expose counters (dropped frames, reconnects, synthetic-event
    tallies, ...) just defines this method; the runner detects it structurally
    (``isinstance(source, SupportsDiagnostics)``) and merges the returned
    mapping into :attr:`CaptureResult.extras` (and thus ``meta.json``).

    Count the messages the source received but could not use, and left out,
    under ``dropped``: the capture manifest totals that key, and
    ``ob-analytics audit`` fails its ``dropped_messages`` check when it is
    above zero.  An error that ends the stream is not counted there; the
    runner records it as :attr:`CaptureResult.capture_error`.
    """

    def diagnostics(self) -> dict[str, Any]:
        """Return a JSON-serialisable mapping of per-run counters."""
        ...


@runtime_checkable
class SupportsPreflight(Protocol):
    """Optional source capability: check the source can run before it starts.

    A source whose venue library is an optional extra imports it lazily, so a
    missing extra would otherwise surface only once the stream starts, after
    the output files exist. The runner calls :meth:`preflight` before it
    creates any output, so such a run stops with the install hint instead.
    """

    def preflight(self) -> None:
        """Raise :class:`ImportError` (with the install hint) if the source cannot run.

        May also raise :class:`~ob_analytics.exceptions.ConfigError` for
        settings that cannot work (no venue chosen), or
        :class:`~ob_analytics.exceptions.UnknownNameError` for an unknown
        venue id.
        """
        ...
