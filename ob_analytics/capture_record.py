"""The capture record: the ``meta.json`` a live capture writes beside its files.

Every capture, and every segment of a long one, has a ``meta.json``.  Most of
its fields are counters for a person to read.  A few say how to read the data
back, and this module owns those:

* what the source that made the capture declares about its feed
  (``source``, ``feed_type``, ``trade_attribution``, ``sequence_kind``,
  ``clocks``, ``trade_order``), which ``audit`` holds the capture to;
* the capture's resolution (``level``) and the source that reads its files
  back (``replay_source``), which ``ob-analytics process`` and ``audit`` use
  when ``--source`` is not given;
* how many times the venue's sequence started again
  (``sequence_restarts``), which ``audit`` does not count as faults;
* the instrument's price and size steps (``tick_size``, ``lot_size``), which
  a replay needs to put prices and sizes on the right grid, and whether the
  venue stated each one or the capture fitted it to the values it saw
  (``tick_size_stated``, ``lot_size_stated``);
* the version of the file format (``capture_format``), which says the unit of
  the times in the CSV files, and the instrument (``venue``, ``symbol``),
  which a replay puts on every row (see :func:`read_format`).

The capture writes the record with :func:`write_record`, and
:func:`read_record` reads it back as a :class:`CaptureRecord`.
:meth:`~ob_analytics.pipeline.Pipeline.run` applies the recorded tick and lot
size, so ``Pipeline(...).run(capture)`` and ``ob-analytics process capture``
read a capture the same way.

This module is outside :mod:`ob_analytics.live`, so code that only replays
files does not import the live-capture package.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

from loguru import logger

from ob_analytics._secrets import redact
from ob_analytics.config import instrument_fields
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import (
    Clocks,
    FeedDeclarations,
    FeedType,
    Level,
    OfflineSource,
    SequenceKind,
    TradeAttribution,
    TradeOrder,
    clocks_of,
    declarations_of,
    sequence_kind_of,
    trade_attribution_of,
    trade_order_of,
)

__all__ = [
    "CaptureFormat",
    "CaptureRecord",
    "read_fields",
    "read_format",
    "read_instrument",
    "read_record",
    "record_path",
    "replay_source_of",
    "run_declarations",
    "source_declarations",
    "write_record",
]

#: The record's file name, in the capture folder or a segment's folder.
RECORD_NAME = "meta.json"

# The names of the fields this module reads.  A capture writes many more.
SOURCE = "source"
FEED_TYPE = "feed_type"
TRADE_ATTRIBUTION = "trade_attribution"
SEQUENCE_KIND = "sequence_kind"
CLOCKS = "clocks"
TRADE_ORDER = "trade_order"
SEQUENCE_RESTARTS = "sequence_restarts"
TICK_SIZE = "tick_size"
LOT_SIZE = "lot_size"
TICK_SIZE_STATED = "tick_size_stated"
LOT_SIZE_STATED = "lot_size_stated"
LEVEL = "level"
REPLAY_SOURCE = "replay_source"
FORMAT = "capture_format"
VENUE = "venue"
SYMBOL = "symbol"

#: The version of the capture file format this version writes.  Version 1
#: (no ``capture_format`` in ``meta.json``) wrote times in milliseconds, and
#: named the side and size ``side`` and ``amount`` in ``trades.csv`` and
#: ``depth.csv``.  Version 2 writes times in nanoseconds, names them
#: ``direction`` and ``volume`` in every file, and records the instrument.
CURRENT_FORMAT = 2

#: The unit of the integer epoch times in the CSV files of each format version.
FORMAT_TIME_UNITS: dict[int, str] = {1: "ms", 2: "ns"}

#: The offline source that reads the files a capture writes at each level:
#: ``orders.csv`` is in the Bitstamp format, ``depth.csv`` in the price-level
#: CSV format.
CAPTURE_READERS: dict[Level, str] = {Level.L3: "bitstamp", Level.L2: "depth_csv"}

_E = TypeVar("_E", bound=Enum)


@dataclass(frozen=True)
class CaptureRecord:
    """What a capture recorded about how to read its data.

    Every field is ``None`` (``0`` for ``sequence_restarts``) when the capture
    did not record it: input that is not a capture, a capture written before
    captures recorded the field, or a venue that does not give the value.

    Attributes
    ----------
    source : str or None
        The name of the source that made the capture.  It can differ from the
        source that reads the files: a cryptofeed L3 capture is read as
        ``bitstamp``.
    feed_type : FeedType or None
        What that source declares about crossing (see
        :class:`~ob_analytics.protocols.FeedType`).
    trade_attribution : TradeAttribution or None
        Which orders of a trade that source's feed names (see
        :class:`~ob_analytics.protocols.TradeAttribution`).
    sequence_kind : SequenceKind or None
        What the venue ``sequence`` promises (see
        :class:`~ob_analytics.protocols.SequenceKind`).  ``None`` when the
        source declares none; then use what the source declares now
        (:func:`~ob_analytics.protocols.sequence_kind_of`).
    clocks : Clocks or None
        Which clocks the capture's rows carry (see
        :class:`~ob_analytics.protocols.Clocks`).  A live source learns this
        from the venue's books, so it is written when the capture closes.
    trade_order : TradeOrder or None
        Which clock orders the capture's trades against its order events (see
        :class:`~ob_analytics.protocols.TradeOrder`).  ``None`` when the
        source declares none; then use what the source declares now.
    sequence_restarts : int
        How many times the venue's sequence started again.  A source that
        finds a lost message itself starts again from a new opening book, and
        on some venues the sequence starts again too.  These steps back are
        not faults (see
        :func:`~ob_analytics.quality.data_quality_summary`).
    tick_size : float or None
        The instrument's price step, in the quote currency.
    lot_size : float or None
        The instrument's size step, in the base asset.
    tick_size_stated, lot_size_stated : bool or None
        ``True`` when the venue stated the step and every value the capture
        wrote sat on it.  ``False`` when the capture fitted the step to the
        values it saw: it started from the default grid, or from the venue's
        step, and made it finer until every value sat on it.  A fitted tick
        can be finer than the venue's real tick.  A capture written before
        captures recorded this reads as ``False``, since nothing says the
        venue stated its step.  ``None`` when the capture records no step.
    level : Level or None
        The capture's resolution (see :class:`~ob_analytics.protocols.Level`).
    replay_source : str or None
        The name of the offline source that reads the capture's files back,
        as the source that made the capture declares it (see
        :func:`replay_source_of`).
    """

    source: str | None = None
    feed_type: FeedType | None = None
    trade_attribution: TradeAttribution | None = None
    sequence_kind: SequenceKind | None = None
    clocks: Clocks | None = None
    trade_order: TradeOrder | None = None
    sequence_restarts: int = 0
    tick_size: float | None = None
    lot_size: float | None = None
    tick_size_stated: bool | None = None
    lot_size_stated: bool | None = None
    level: Level | None = None
    replay_source: str | None = None

    def reading_source(self) -> str | None:
        """Return the name of the offline source that reads the capture.

        The recorded ``replay_source``.  A capture written before captures
        recorded it is read by the source that reads its ``level``
        (``bitstamp`` for L3, ``depth_csv`` for L2).  ``None`` when the
        capture records neither.
        """
        if self.replay_source is not None:
            return self.replay_source
        return None if self.level is None else CAPTURE_READERS[self.level]

    def instrument(self) -> dict[str, Any]:
        """Return the :class:`~ob_analytics.config.PipelineConfig` fields recorded.

        The recorded tick size comes with the ``price_decimals`` that shows
        one tick, and the lot size with its ``volume_decimals``.  A step the
        capture did not record is left out.
        """
        return instrument_fields(tick_size=self.tick_size, lot_size=self.lot_size)


def record_path(path: Any) -> Path:
    """Return where the record of the capture at *path* is.

    *path* is a capture folder, a segment's folder, a file inside one, or the
    output of ``ob-analytics process``, which keeps the capture's record.
    """
    p = Path(path)
    return (p.parent if p.is_file() else p) / RECORD_NAME


def read_fields(path: Any) -> dict[str, Any] | None:
    """Return every field of the record at *path*, as written.

    ``None`` when there is no record, or it is not a JSON object.  Any other
    error reading the file is raised, so a writer never replaces a record it
    could not read.
    """
    try:
        data = json.loads(record_path(path).read_text())
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_record(path: Any) -> CaptureRecord:
    """Read the record of the capture at *path*.

    Parameters
    ----------
    path
        A capture folder, a segment's folder, a file inside one, or the output
        of ``ob-analytics process``.  Anything that is not a path (a frame,
        say) has no record.

    Returns
    -------
    CaptureRecord
        What the capture recorded.  Empty when there is no ``meta.json``, or
        it cannot be read.  A declaration with a value this version does not
        know is left out with a warning.
    """
    if not isinstance(path, str | os.PathLike):
        return CaptureRecord()
    fields = _readable_fields(path)
    where = record_path(path)
    source = fields.get(SOURCE)
    replay_source = fields.get(REPLAY_SOURCE)
    tick_size = _step(fields, TICK_SIZE)
    lot_size = _step(fields, LOT_SIZE)
    return CaptureRecord(
        source=str(source) if source else None,
        feed_type=_enum(fields, FEED_TYPE, FeedType, where),
        trade_attribution=_enum(fields, TRADE_ATTRIBUTION, TradeAttribution, where),
        sequence_kind=_enum(fields, SEQUENCE_KIND, SequenceKind, where),
        clocks=_enum(fields, CLOCKS, Clocks, where),
        trade_order=_enum(fields, TRADE_ORDER, TradeOrder, where),
        sequence_restarts=_count(fields, SEQUENCE_RESTARTS),
        tick_size=tick_size,
        lot_size=lot_size,
        tick_size_stated=_stated(fields, TICK_SIZE_STATED, tick_size),
        lot_size_stated=_stated(fields, LOT_SIZE_STATED, lot_size),
        level=_enum(fields, LEVEL, Level, where),
        replay_source=replay_source
        if isinstance(replay_source, str) and replay_source
        else None,
    )


def run_declarations(path: Any, source: Any) -> FeedDeclarations:
    """Return the declarations a run of *source* on *path* is held to.

    They start as what *source* declares (:func:`declarations_of`).  A live
    capture records what its own source declares, and that describes the data
    exactly, so each declaration the record holds replaces the reading
    source's.  The two sources can differ, because the reading source also
    says how to read the files: a cryptofeed L3 capture is read as
    ``bitstamp``, whose feed shows more.

    A capture written before captures recorded the sequence kind is held to
    what the source that made it declares now, when that source can be built
    here.

    Parameters
    ----------
    path
        What the run reads, as for :func:`read_record`.
    source
        The source that reads it, or ``None`` for a saved result read with no
        source named.

    Returns
    -------
    FeedDeclarations
        With the record's ``sequence_restarts``.
    """
    declared = declarations_of(source)
    record = read_record(path)
    made_by = record.source
    if made_by is None:
        return declared
    reader = getattr(source, "name", None)
    if reader is not None and made_by != reader:
        logger.info(
            "Checking against what the {} source declares (recorded in "
            "meta.json when it made this capture), not {}",
            made_by,
            reader,
        )
    sequence_kind = record.sequence_kind
    if sequence_kind is None and made_by != reader:
        sequence_kind = _declared_sequence_kind(made_by, default=declared.sequence_kind)
    return FeedDeclarations(
        feed_type=record.feed_type or declared.feed_type,
        trade_attribution=record.trade_attribution or declared.trade_attribution,
        sequence_kind=sequence_kind or declared.sequence_kind,
        clocks=record.clocks or declared.clocks,
        trade_order=record.trade_order or declared.trade_order,
        sequence_restarts=record.sequence_restarts,
    )


def _declared_sequence_kind(source_name: str, default: SequenceKind) -> SequenceKind:
    """What the source called *source_name* declares as its sequence kind.

    *default*, with a warning, when the source cannot be built here: not
    installed, or a plug-in that needs settings to start.  The check must
    not stop a run.
    """
    from ob_analytics.sources import get_source

    try:
        return sequence_kind_of(get_source(source_name)())
    except Exception as exc:  # noqa: BLE001 - fall back, never stop the run
        logger.warning(
            "Cannot read what the {} source declares ({!r}); checking the venue "
            "sequence as {} instead",
            source_name,
            exc,
            default.value,
        )
        return default


def read_instrument(path: Any) -> dict[str, Any]:
    """Return the :class:`~ob_analytics.config.PipelineConfig` fields a capture recorded.

    The same as ``read_record(path).instrument()``, without reading the
    source's declarations, so a declaration this version does not know is not
    warned about.  :meth:`~ob_analytics.pipeline.Pipeline.run` reads the
    config this way, and the declarations with :func:`run_declarations`.

    Parameters
    ----------
    path
        As for :func:`read_record`.

    Returns
    -------
    dict of str to Any
        The recorded ``tick_size`` and ``lot_size``, each with its display
        precision; empty when the capture records neither.
    """
    if not isinstance(path, str | os.PathLike):
        return {}
    fields = _readable_fields(path)
    return instrument_fields(
        tick_size=_step(fields, TICK_SIZE), lot_size=_step(fields, LOT_SIZE)
    )


@dataclass(frozen=True)
class CaptureFormat:
    """How the files of a capture are written, and the instrument they hold.

    Attributes
    ----------
    version : int
        The version of the file format: ``1`` for a capture whose
        ``meta.json`` records none (a capture made before versions were
        recorded, or input that is not a capture).
    venue, symbol : str or None
        The instrument the capture recorded; ``None`` when it recorded none.
    """

    version: int = 1
    venue: str | None = None
    symbol: str | None = None

    @property
    def time_unit(self) -> str:
        """The unit of the integer epoch times in the CSV files: ``"ms"`` or ``"ns"``."""
        return FORMAT_TIME_UNITS[self.version]


def read_format(path: Any) -> CaptureFormat:
    """Return how the files of the capture at *path* are written.

    Parameters
    ----------
    path
        As for :func:`read_record`.

    Returns
    -------
    CaptureFormat
        The recorded format version, venue and symbol.  Version 1 when there
        is no ``meta.json``, or it records no version.

    Raises
    ------
    ConfigError
        If the capture was written in a format this version does not know: a
        later ob-analytics made it.
    """
    if not isinstance(path, str | os.PathLike):
        return CaptureFormat()
    fields = _readable_fields(path)
    version = fields.get(FORMAT, 1)
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        warnings.warn(
            f"{record_path(path)}: {FORMAT} {version!r} is not a format version; "
            "the files are read as version 1.",
            UserWarning,
            stacklevel=2,
        )
        version = 1
    if version not in FORMAT_TIME_UNITS:
        raise ConfigError(
            f"{record_path(path)}: the capture is in format version {version}, "
            f"and this version of ob-analytics reads up to {CURRENT_FORMAT}. "
            "Upgrade ob-analytics to read it."
        )
    return CaptureFormat(
        version=version,
        venue=_text(fields, VENUE),
        symbol=_text(fields, SYMBOL),
    )


def _text(fields: dict[str, Any], key: str) -> str | None:
    """A recorded name, or ``None`` when absent or not a non-empty string."""
    value = fields.get(key)
    return value if isinstance(value, str) and value else None


def _enum(fields: dict[str, Any], key: str, kind: type[_E], where: Path) -> _E | None:
    """The declaration *key* as a *kind*, or ``None`` when absent or unknown."""
    value = fields.get(key)
    if not value:
        return None
    try:
        return kind(value)
    except ValueError:
        warnings.warn(
            f"{where}: {key} {value!r} is not a value this version knows "
            f"({', '.join(str(m.value) for m in kind)}); it is ignored.",
            UserWarning,
            stacklevel=3,
        )
        return None


def _readable_fields(path: Any) -> dict[str, Any]:
    """The record's fields for a reader: empty when there is none or it fails."""
    try:
        return read_fields(path) or {}
    except OSError as exc:
        warnings.warn(
            f"{record_path(path)} cannot be read ({exc}); it is ignored.",
            UserWarning,
            stacklevel=4,
        )
        return {}


def _count(fields: dict[str, Any], key: str) -> int:
    """A recorded count, or ``0`` when absent or not a whole number from 0 up."""
    value = fields.get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def _step(fields: dict[str, Any], key: str) -> float | None:
    """A recorded tick or lot size, or ``None`` when absent or not a step.

    A step is a finite number above zero; ``true`` or ``"inf"`` is not one.
    """
    value = fields.get(key)
    if isinstance(value, bool):
        return None
    try:
        step = float(value) if value else None
    except (TypeError, ValueError):
        return None
    return step if step is not None and math.isfinite(step) and step > 0 else None


def _stated(fields: dict[str, Any], key: str, step: float | None) -> bool | None:
    """Whether the venue stated a recorded step: ``None`` when none is recorded.

    Only ``true`` reads as stated.  A record without the field, written
    before captures recorded it, reads as fitted.
    """
    if step is None:
        return None
    return fields.get(key) is True


def write_record(folder: Path, fields: dict[str, Any]) -> None:
    """Write *fields* as the record of the capture in *folder*.

    The file is replaced in one step, so a reader never sees half of it, and
    any API key the capture holds is removed from the text first.  A value
    JSON cannot hold is written as its text.
    """
    path = Path(folder) / RECORD_NAME
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(redact(json.dumps(fields, indent=2, default=str)))
    os.replace(tmp, path)


def replay_source_of(source: Any) -> str:
    """Return the name of the offline source that reads *source*'s captures.

    A live source declares it with a ``replay_source`` attribute.  One that
    declares none is read by itself when it also replays files (Bitstamp),
    and otherwise by the source that reads the files the capture writes at
    its level: ``bitstamp`` for ``orders.csv`` (L3), ``depth_csv`` for
    ``depth.csv`` (L2).
    """
    declared = getattr(source, "replay_source", None)
    if declared:
        return str(declared)
    if isinstance(source, OfflineSource):
        return source.name
    return CAPTURE_READERS[Level(getattr(source, "level", Level.L3))]


def source_declarations(source: Any) -> dict[str, Any]:
    """Return what a live *source* declares about its feed, as record fields.

    ``source`` names the source, ``level`` is its resolution, and
    ``replay_source`` the offline source that reads the capture back
    (:func:`replay_source_of`).  ``feed_type`` and ``trade_attribution`` are
    what it declares (see :class:`~ob_analytics.protocols.FeedType` and
    :class:`~ob_analytics.protocols.TradeAttribution`).  ``sequence_kind``
    and ``trade_order`` (see :class:`~ob_analytics.protocols.TradeOrder`) are
    written only by a source that declares them.  ``clocks`` (see
    :class:`~ob_analytics.protocols.Clocks`) is read when the capture closes,
    since a live source learns it from the venue's books.

    It runs while a capture is closing, so a declaration that cannot be read
    (a plug-in's value outside the enum, say) is logged and never stops the
    files being finished: an unreadable ``feed_type`` is recorded as
    ``unknown``, and an unreadable ``trade_attribution`` is left out, so
    ``audit`` falls back to ``--source`` rather than to a guess.
    """
    declared: dict[str, Any] = {SOURCE: source.name}
    try:
        declared[LEVEL] = Level(getattr(source, "level", Level.L3)).value
        declared[REPLAY_SOURCE] = replay_source_of(source)
    except Exception as exc:  # noqa: BLE001 - never block finalize
        logger.warning("Capturer '{}' level unreadable: {!r}", source.name, exc)
    try:
        declared[FEED_TYPE] = FeedType(
            getattr(source, "feed_type", FeedType.UNKNOWN)
        ).value
    except Exception as exc:  # noqa: BLE001 - never block finalize
        logger.warning("Capturer '{}' feed_type unreadable: {!r}", source.name, exc)
        declared[FEED_TYPE] = FeedType.UNKNOWN.value
    try:
        declared[TRADE_ATTRIBUTION] = trade_attribution_of(source).value
    except Exception as exc:  # noqa: BLE001 - never block finalize
        logger.warning(
            "Capturer '{}' trade_attribution unreadable: {!r}", source.name, exc
        )
    sequence_kind = getattr(source, "sequence_kind", None)
    if sequence_kind is not None:
        declared[SEQUENCE_KIND] = str(getattr(sequence_kind, "value", sequence_kind))
    try:
        declared[CLOCKS] = clocks_of(source).value
    except Exception as exc:  # noqa: BLE001 - never block finalize
        logger.warning("Capturer '{}' clocks unreadable: {!r}", source.name, exc)
    if getattr(source, "trade_order", None) is not None:
        try:
            declared[TRADE_ORDER] = trade_order_of(source).value
        except Exception as exc:  # noqa: BLE001 - never block finalize
            logger.warning(
                "Capturer '{}' trade_order unreadable: {!r}", source.name, exc
            )
    return declared
