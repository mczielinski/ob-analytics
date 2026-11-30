"""Column contracts for the DataFrames flowing through the pipeline.

This module holds one contract for each table the package returns
(:data:`TABLES`): the columns, in order, with the dtype of each and whether it
holds a price, a size or neither.  The pipeline runs on DataFrames, so a
contract is a list of columns plus validators that raise on violation, not a
row model.  ``docs/schema.md`` describes the same tables, and a test holds the
two to each other.

Validators check that the REQUIRED columns are present, and that each column
named in :data:`EVENT_DTYPES` or :data:`TRADE_DTYPES` has its dtype; extra
columns are allowed.

Canonical per-order volume semantics (every loader must satisfy these;
consumers — ``price_level_volume``, ``order_book``, the L3 faces — assume
them):

* ``fill`` — on any row, the size **executed** at this event (0 when nothing
  traded).
* ``volume`` — the order's **outstanding size after the event** for
  ``created``/``changed`` rows.  On a ``deleted`` row it is the size
  **removed without trading**, so ``volume + fill`` is what the order had
  resting just before the delete.  An order filled in full has a
  ``deleted`` row with ``fill`` equal to its last outstanding size and
  ``volume`` 0; an order cancelled with nothing executed has ``fill`` 0 and
  ``volume`` equal to its last outstanding size.  A whole number of lots
  (``int64``); see the size policy below.
* A ``changed`` row is either an execution (``fill > 0``, outstanding drops
  by exactly ``fill``) or a non-executed reduction (``fill == 0``, e.g. a
  LOBSTER partial cancel) — never both in one event.
* The depth rebuild (``price_level_volume``) takes ``volume`` off a level for
  a ``deleted`` row, ``fill`` for any row, and the drop in outstanding size
  for a ``changed`` row with no fill, so each size leaves its level once.  A
  level that would go below zero is a loader error: the rebuild holds the
  level at zero and warns, and ``audit`` counts it.
* Orders first seen mid-stream (a pre-existing opening book, LOBSTER hidden
  executions sharing the native ``id=0``) have no submission to anchor the
  outstanding size; loaders keep the venue's raw per-event quantity for
  those rows, and depth/lifecycle consumers exclude them (no ``created``
  row).  Format loaders may carry the venue's raw per-event quantity in a
  ``raw_size`` column for round-trip writers.  The classifier labels these
  orders ``pre-existing`` — structurally unclassifiable, not failures.

Size policy: every ``volume`` and ``fill`` column is a whole number
of lots (``int64``), not a float in the base asset.  The base-asset size is
``lots * lot_size``, where ``lot_size`` is the instrument's minimum size
increment (:class:`~ob_analytics.config.PipelineConfig.lot_size`, default
``1e-8``).  Loaders convert a raw size to lots on load; the display layer and the
export writers convert back.  This is the size half of the price policy below,
and it exists for the same reason.  A float size is not closed under the
arithmetic the depth engine does to it: a price level is a running sum of adds,
cancels and fills, and a float sum does not return to exactly zero when the last
order leaves.  It lands on residue such as ``5.55e-17``, the level stays live,
and it is reported as the best bid or ask ahead of the real one — which it was,
on 8.2% of the bundled Bitstamp sample's rows for the bid and 9.6% for the ask.
Integer lots cancel exactly, so a level empties or it does not.  ``lot_size`` is
written to each Parquet file's key-value metadata (:data:`LOT_SIZE_KEY`) so an
external reader can recover the float size without this library; like
``tick_size`` it is per-instrument, so a multi-instrument file carries a map
keyed by ``venue|symbol``.

Price policy: every ``price`` column is a whole number of ticks
(``int64``), not a float in the quote currency.  The quote-currency price is
``ticks * tick_size``, where ``tick_size`` is the instrument's minimum price
increment (:class:`~ob_analytics.config.PipelineConfig.tick_size`, default
``0.01``).  Loaders convert a raw price to ticks on load; the display layer and
the round-trip writers convert back.  Storing the exact integer removes the
float rounding that made small-tick and 0-1 instruments show crossed levels that
were not real, and lets the depth engine bin and compare levels on exact
integers.  ``tick_size`` is written to each Parquet file's key-value metadata
(:data:`TICK_SIZE_KEY`) so an external reader can recover the float price without
this library; it is per-instrument, so a multi-instrument file carries a map
keyed by ``venue|symbol``.

Timestamp policy: both clocks are **tz-aware UTC nanoseconds**
(``datetime64[ns, UTC]``, Arrow ``timestamp[ns, tz=UTC]``).  ``timestamp`` is
the local receive time and ``exchange_timestamp`` the venue's matching-engine
time (identical for LOBSTER, where only exchange time exists).  Because every
frame sits on one UTC clock, frames from different venues **are** comparable:
they can be joined or concatenated directly.  A source in a venue-local clock
(LOBSTER, US/Eastern) is converted to UTC on load; a source already in epoch-UTC
(Bitstamp) keeps its wall-clock instants and only gains the zone and the
nanosecond unit.

Same-instant order: a timestamp alone cannot order events that share an
instant, so the deterministic **total order** is ``timestamp``, then — as
tie-breaks when present — the venue ``sequence`` (:data:`SEQUENCE_COLUMN`), then
``event_id`` (the dense per-order key on the L3 path), then the local
``ingest_seq`` (:data:`INGEST_SEQ_COLUMN`).  :func:`time_order_keys` returns that
key list for a frame.  The per-order reconstructions (``queue_positions``,
``order_book``) and the price-level depth engine (``price_level_volume``,
``summarize_depth``) all replay events in this order.  Every loader-built frame is
produced by fixed, stable sorts, so the rebuild is deterministic run-to-run.  On
a price-level (L2) feed there is no ``event_id``; ties there fall to
``sequence`` / ``ingest_seq`` when tracked, otherwise to the loader's stable
arrival order.

Ordering keys (both **optional**, so neither is in :data:`EVENT_COLUMNS`;
consumers read them when present):

* ``sequence`` (:data:`SEQUENCE_COLUMN`) — the venue's own per-event sequence
  number, a nullable ``Int64``.  Carried only by sources that publish one (the
  CCXT ``nonce`` on the price-level path; a ``sequence`` column in a Bitstamp or
  L2 capture when the file recorded one).  It is **absent** for sources that do
  not number their events (LOBSTER, and the public Bitstamp diff feed, which
  publishes a microtimestamp rather than a sequence).  A step that does not rise
  means a reordered message.  Whether a skip means a dropped one depends on the
  source's :class:`~ob_analytics.protocols.SequenceKind`: yes for a contiguous
  counter, no for a number that only rises (the CCXT ``nonce``) — see
  :func:`ob_analytics.quality.detect_sequence_gaps`.
* ``ingest_seq`` (:data:`INGEST_SEQ_COLUMN`) — a local monotonic ingest counter,
  a 0-based ``int64`` index in the order the rows were read from the source
  (arrival order).  It is captured before any reordering, so it stays monotonic
  in arrival order even when the frame is later sorted for other reasons (e.g.
  the id-ordered Bitstamp events); rows dropped as duplicates leave it monotonic
  but not necessarily contiguous.  This is the deterministic ordering / replay
  key that never depends on a venue-supplied number, so it is defined even when
  ``sequence`` is missing (the common case on L2 diff feeds), and it is the
  order :func:`~ob_analytics.quality.detect_sequence_gaps` scans ``sequence``
  along.  The loaders attach it only when ``track_sequence`` is enabled on
  :class:`~ob_analytics.config.PipelineConfig`, so the default pipeline output is
  byte-for-byte unchanged.

On-disk schema version: the canonical Parquet output is versioned.
:data:`SCHEMA_VERSION` is written into every Parquet file's key-value
metadata by :func:`ob_analytics.data.save_data`, and checked on load by
:func:`ob_analytics.data.load_data`.  The full column-by-column spec — Arrow
type, unit, nullability, and meaning for every table — is in ``docs/schema.md``.
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import pandas as pd

from ob_analytics.exceptions import ConfigError

if TYPE_CHECKING:
    from pandas.api.typing import DataFrameGroupBy

__all__ = [
    "EVENT_DTYPES",
    "HIDDEN_ORDER_ID",
    "MAYBE_BAD_BOOK_ATTR",
    "PRICE",
    "SET_ASIDE_ORDERS_ATTR",
    "SIZE",
    "SYMBOL_COLUMN",
    "TABLES",
    "TRADE_DTYPES",
    "TURNOVER",
    "VENUE_COLUMN",
    "Column",
    "DepthBin",
    "Table",
    "cast_events",
    "depth_bin_name",
    "depth_bins",
    "group_by_instrument",
    "validate_depth_df",
    "validate_events_df",
    "validate_trades_df",
]

# ── Schema version ────────────────────────────────────────────────────
#
# The canonical Parquet/Arrow output is versioned so the on-disk format is a
# contract, not an implementation detail.  ``save_data`` writes SCHEMA_VERSION
# into each Parquet file's key-value metadata under SCHEMA_VERSION_KEY;
# ``load_data`` reads it back and calls ``check_schema_version`` before
# returning the frame.  The written spec is in ``docs/schema.md``.
#
# Bump SCHEMA_VERSION when a change would make an older reader misread a newer
# file: a renamed or removed column, a changed unit or dtype, or a new required
# column.  List every version this build can still read in
# ``_SUPPORTED_SCHEMA_VERSIONS``.

SCHEMA_VERSION: str = "4.0"
"""Version of the canonical Parquet/Arrow schema written to file metadata.

``4.0`` stores every ``volume`` and ``fill`` column as ``int64``
lots (the base-asset size is ``lots * lot_size``; see :data:`LOT_SIZE_KEY`);
``3.0`` and earlier stored them as a ``double`` in the base asset.  ``3.0``
stores every ``price`` column as ``int64`` ticks (the
quote-currency price is ``ticks * tick_size``; see :data:`TICK_SIZE_KEY`); ``2.0``
and ``1.0`` stored ``price`` as a ``double`` in the quote currency.  ``2.0``
also makes both timestamp clocks tz-aware UTC nanoseconds
(``timestamp[ns, tz=UTC]``); ``1.0`` wrote them tz-naive.  All four still read
(Parquet is self-describing, so an older file loads as the float-price or
float-size frame it stored — not directly comparable to a ``4.0`` one)."""

SCHEMA_VERSION_KEY: bytes = b"ob_analytics_schema_version"
"""Parquet metadata key under which :data:`SCHEMA_VERSION` is stored.

Bytes, because Arrow file-metadata keys and values are raw bytes."""

TICK_SIZE_KEY: bytes = b"ob_analytics_tick_size"
"""Parquet metadata key under which the per-instrument tick size is stored.

The value is a JSON object mapping an instrument key to its ``tick_size`` (a
float in the quote currency), so an external reader can recover the float price
as ``ticks * tick_size`` without this library.  The single-instrument pipeline
writes one entry under :data:`_DEFAULT_TICK_KEY` (``{"default": 0.01}``); a
multi-instrument file adds entries keyed by ``"venue|symbol"``.
Bytes, because Arrow file-metadata keys and values are raw bytes."""

_DEFAULT_TICK_KEY: str = "default"
"""Key for the tick size that applies to rows with no ``(venue, symbol)`` match
in the :data:`TICK_SIZE_KEY` metadata map."""

LOT_SIZE_KEY: bytes = b"ob_analytics_lot_size"
"""Parquet metadata key under which the per-instrument lot size is stored.

The size counterpart of :data:`TICK_SIZE_KEY`.  The value is a JSON
object mapping an instrument key to its ``lot_size`` (a float in the base
asset), so an external reader can recover the float size as ``lots * lot_size``
without this library.  The single-instrument pipeline writes one entry under
:data:`_DEFAULT_LOT_KEY` (``{"default": 1e-08}``); a multi-instrument file
adds entries keyed by ``"venue|symbol"``.  Bytes, because Arrow file-metadata
keys and values are raw bytes."""

_DEFAULT_LOT_KEY: str = "default"
"""Key for the lot size that applies to rows with no ``(venue, symbol)`` match
in the :data:`LOT_SIZE_KEY` metadata map."""

DECLARATIONS_KEY: bytes = b"ob_analytics_declarations"
"""Parquet metadata key under which a run's declarations are stored.

The value is a JSON object of the run's
:class:`~ob_analytics.protocols.FeedDeclarations` (feed type, trade
attribution, sequence kind, clocks and the capture's sequence restarts), so
:func:`ob_analytics.data.load_result` gives back a result that
:meth:`~ob_analytics.pipeline.PipelineResult.audit` holds to the same
declarations as the run.  Bytes, as for :data:`CONFIG_KEY`."""

LEVEL_KEY: bytes = b"ob_analytics_level"
"""Parquet metadata key under which a run's level is stored.

The value is the :class:`~ob_analytics.protocols.Level` value, ``"L2"`` or
``"L3"``, so :func:`ob_analytics.data.load_result` gives back the level the
run had, even for a per-order run with no events.  A file without the key
(written by an older version) gets its level from its ``events`` table: L2
when the table is empty, L3 otherwise.  Bytes, as for :data:`CONFIG_KEY`."""

CONFIG_KEY: bytes = b"ob_analytics_config"
"""Parquet metadata key under which a run's whole configuration is stored.

The value is a JSON object of the run's
:class:`~ob_analytics.config.PipelineConfig` fields, so
:func:`ob_analytics.data.load_result` can rebuild the run exactly, display
precision included.  A file without it (written by an older version, or by a
windowed run) still records the tick and lot size, and the display precision
is then taken from them.  Bytes, because Arrow file-metadata keys and values
are raw bytes."""

LOADER_COUNTS_KEY: bytes = b"ob_analytics_loader_counts"
"""Parquet metadata key under which the loader's counts are stored.

The value is a JSON object of the counts a loader put on the frame's
``attrs`` (the keys in :data:`LOADER_COUNT_ATTRS`), such as
:data:`MAYBE_BAD_BOOK_ATTR`.  :func:`ob_analytics.data.load_data` puts them
back on the frame's ``attrs``, so an audit of a saved run makes the same
checks as an audit of the run itself.  A file without the key records no
counts.  Bytes, as for :data:`CONFIG_KEY`."""

_SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({"1.0", "2.0", "3.0", "4.0"})
"""Schema versions this build can read.  A file tagged with anything else
raises; an untagged (legacy) file loads with a warning.  ``1.0`` / ``2.0``
(float quote-currency prices) and ``3.0`` (float base-asset sizes) still read: Parquet is self-describing, so pyarrow returns the exact
dtype the file stored — the caller sees float prices or float sizes, not ticks
and lots, and must scale them itself."""


def check_schema_version(
    version: str | None, *, path: str = "<parquet>", stacklevel: int = 2
) -> None:
    """Validate an on-disk schema *version* against what this build reads.

    Parameters
    ----------
    version : str or None
        The value stored under :data:`SCHEMA_VERSION_KEY` in a Parquet file's
        metadata, or ``None`` when the file carries no such key.
    path : str
        The file's path or name, used only in messages.
    stacklevel : int
        Passed to :func:`warnings.warn`, so a caller several frames down can
        point the warning at the user's own call.

    Raises
    ------
    ConfigError
        If *version* is a string this build does not support.

    Warns
    -----
    UserWarning
        If *version* is ``None`` (a legacy, unversioned file).

    Notes
    -----
    ``version is None`` is a **legacy/unversioned** file — data written before
    the schema carried a version.  Such files still load, with a
    :class:`UserWarning`, so existing captures and pre-existing outputs keep
    working.
    """
    if version is None:
        warnings.warn(
            f"{path}: no schema version in Parquet metadata; treating as "
            f"legacy (pre-{SCHEMA_VERSION}) data. Re-save with save_data() to "
            "tag it.",
            stacklevel=stacklevel,
        )
        return
    if version not in _SUPPORTED_SCHEMA_VERSIONS:
        raise ConfigError(
            f"{path}: unsupported schema version {version!r}. This build "
            f"reads {sorted(_SUPPORTED_SCHEMA_VERSIONS)} (current "
            f"{SCHEMA_VERSION!r}). Upgrade ob-analytics or re-export the data."
        )


# ── Tick-size metadata (issue #155) ───────────────────────────────────
#
# ``price`` columns are integer ticks; the tick size that scales them back to
# the quote currency travels in Parquet key-value metadata under
# :data:`TICK_SIZE_KEY`, as a JSON map from an instrument key to its tick size.
# These helpers encode and decode that map and resolve the tick size for a
# given instrument, keyed so the per-``(venue, symbol)`` case (issue #147) is a
# clean extension of the single-instrument default written today.


def encode_tick_sizes(tick_sizes: dict[str, float]) -> bytes:
    """Serialise a ``{instrument_key: tick_size}`` map for Parquet metadata."""
    return json.dumps(tick_sizes).encode()


def decode_tick_sizes(raw: bytes | None) -> dict[str, float] | None:
    """Parse the :data:`TICK_SIZE_KEY` metadata value, or ``None`` when absent.

    ``None`` marks an older file that stored float quote-currency prices and
    carries no tick size.
    """
    if raw is None:
        return None
    return {key: float(value) for key, value in json.loads(raw.decode()).items()}


def resolve_tick_size(
    tick_sizes: dict[str, float] | None,
    *,
    venue: str | None = None,
    symbol: str | None = None,
    default: float | None = None,
) -> float | None:
    """Look up the tick size for one instrument in a decoded metadata map.

    Tries the per-instrument key ``"venue|symbol"`` first, then the shared
    :data:`_DEFAULT_TICK_KEY` entry, then — for a one-entry map whose sole key is
    neither — that lone value.  Returns *default* when *tick_sizes* is empty or
    ``None`` (a legacy file), so a caller can fall back to ``1.0`` (ticks shown
    as-is) or a configured value.
    """
    if not tick_sizes:
        return default
    key = f"{venue}|{symbol}"
    if key in tick_sizes:
        return tick_sizes[key]
    if _DEFAULT_TICK_KEY in tick_sizes:
        return tick_sizes[_DEFAULT_TICK_KEY]
    if len(tick_sizes) == 1:
        return next(iter(tick_sizes.values()))
    return default


# ── Lot-size metadata (issue #226) ────────────────────────────────────
#
# The same three helpers for sizes.  ``volume`` and ``fill`` are integer lots;
# the lot size that scales them back to the base asset travels in Parquet
# key-value metadata under :data:`LOT_SIZE_KEY`, as a JSON map from an
# instrument key to its lot size.


def encode_lot_sizes(lot_sizes: dict[str, float]) -> bytes:
    """Serialise a ``{instrument_key: lot_size}`` map for Parquet metadata."""
    return json.dumps(lot_sizes).encode()


def decode_lot_sizes(raw: bytes | None) -> dict[str, float] | None:
    """Parse the :data:`LOT_SIZE_KEY` metadata value, or ``None`` when absent.

    ``None`` marks an older file that stored float base-asset sizes and
    carries no lot size.
    """
    if raw is None:
        return None
    return {key: float(value) for key, value in json.loads(raw.decode()).items()}


def resolve_lot_size(
    lot_sizes: dict[str, float] | None,
    *,
    venue: str | None = None,
    symbol: str | None = None,
    default: float | None = None,
) -> float | None:
    """Look up the lot size for one instrument in a decoded metadata map.

    Resolves exactly as :func:`resolve_tick_size` does: the per-instrument key
    ``"venue|symbol"`` first, then the shared :data:`_DEFAULT_LOT_KEY` entry,
    then — for a one-entry map whose sole key is neither — that lone value.
    Returns *default* when *lot_sizes* is empty or ``None`` (an older file).
    """
    if not lot_sizes:
        return default
    key = f"{venue}|{symbol}"
    if key in lot_sizes:
        return lot_sizes[key]
    if _DEFAULT_LOT_KEY in lot_sizes:
        return lot_sizes[_DEFAULT_LOT_KEY]
    if len(lot_sizes) == 1:
        return next(iter(lot_sizes.values()))
    return default


def tick_sizes_from_config(config: Any) -> dict[str, float] | None:
    """Build the tick-size metadata map from a run's *config*.

    Returns ``{"default": config.tick_size}`` when *config* carries a
    ``tick_size``, so a saved Parquet file records the tick that scales its
    integer prices back to the quote currency.  ``None`` when no config is
    supplied or it has no tick size; the file is then written without tick
    metadata, and a reader falls back to showing ticks as they are.
    """
    tick_size = getattr(config, "tick_size", None)
    if tick_size is None:
        return None
    return {_DEFAULT_TICK_KEY: float(tick_size)}


def lot_sizes_from_config(config: Any) -> dict[str, float] | None:
    """Build the lot-size metadata map from a run's *config*, or ``None``.

    The size counterpart of :func:`tick_sizes_from_config`:
    ``{"default": config.lot_size}`` when *config* carries a ``lot_size``, so
    a saved Parquet file records the grid its integer sizes sit on.
    """
    lot_size = getattr(config, "lot_size", None)
    if lot_size is None:
        return None
    return {_DEFAULT_LOT_KEY: float(lot_size)}


#: The ``attrs`` keys :func:`put_units` writes on a frame.
UNIT_ATTRS: tuple[str, ...] = ("tick_sizes", "tick_size", "lot_sizes", "lot_size")


MAYBE_BAD_BOOK_ATTR: str = "maybe_bad_book_records"
"""Events ``attrs`` key for the count of records the venue flagged as coming
after a gap it could not repair, so the book may be wrong from there on.

Databento sets the flag ``F_MAYBE_BAD_BOOK`` on such records;
:class:`~ob_analytics.databento.DatabentoLoader` puts the count here, and
:func:`~ob_analytics.quality.data_quality_summary` reads it.  A frame
without the key comes from a source that does not flag such records, so the
count was not checked."""


SET_ASIDE_ORDERS_ATTR: str = "set_aside_orders"
"""Events ``attrs`` key for the count of orders the loader left out of the
book because their price was off the tick grid.

A US equity may quote under $1.00 in steps of $0.0001, finer than a cent
tick.  :class:`~ob_analytics.databento.DatabentoLoader` sets aside an order
that enters the book at such a price, puts the count here, and
:func:`~ob_analytics.quality.data_quality_summary` reads it.  A frame without
the key comes from a source that does not set orders aside, or is a run
saved by a version that did not record the count."""

SUB_DOLLAR_SETTING: str = "PipelineConfig(tick_size=0.0001, price_decimals=4)"
"""The setting that keeps the orders counted under :data:`SET_ASIDE_ORDERS_ATTR`.

The loader's warning and the audit both name it."""


LOADER_COUNT_ATTRS: tuple[str, ...] = (MAYBE_BAD_BOOK_ATTR, SET_ASIDE_ORDERS_ATTR)
"""The ``attrs`` keys that hold a count a loader made while it read the input.

Each one is saved under :data:`LOADER_COUNTS_KEY`.  A count covers the rows
it was made over, so the counts of the parts of one input add up to the
count of the whole input."""


def loader_counts(attrs: Mapping[Any, Any]) -> dict[str, int]:
    """Return the loader's counts held in *attrs* (see :data:`LOADER_COUNT_ATTRS`)."""
    return {key: int(attrs[key]) for key in LOADER_COUNT_ATTRS if key in attrs}


def encode_loader_counts(counts: dict[str, int]) -> bytes:
    """Serialise the loader's counts for Parquet metadata."""
    return json.dumps(counts).encode()


def decode_loader_counts(raw: bytes | None) -> dict[str, int]:
    """Parse the :data:`LOADER_COUNTS_KEY` metadata value.

    An absent value gives no counts.  A count this version does not know is
    left out, so a file from a later version still loads.
    """
    if raw is None:
        return {}
    return loader_counts(json.loads(raw.decode()))


def put_units(
    df: pd.DataFrame,
    *,
    tick_sizes: dict[str, float] | None,
    lot_sizes: dict[str, float] | None,
) -> None:
    """Put the tick and lot size on *df*'s ``attrs``, in place.

    ``attrs["tick_sizes"]`` and ``attrs["lot_sizes"]`` hold the full
    instrument maps, and ``attrs["tick_size"]`` and ``attrs["lot_size"]`` the
    resolved defaults, so ``price * tick_size`` and ``volume * lot_size``
    give the quote currency and the instrument's units.  A map that is
    ``None`` leaves its keys out.  A frame read from a file and a frame from
    a run carry the same keys.
    """
    if tick_sizes is not None:
        # A copy each, so frames given the same map do not share it.
        df.attrs["tick_sizes"] = dict(tick_sizes)
        resolved = resolve_tick_size(tick_sizes)
        if resolved is not None:
            df.attrs["tick_size"] = resolved
    if lot_sizes is not None:
        df.attrs["lot_sizes"] = dict(lot_sizes)
        resolved_lot = resolve_lot_size(lot_sizes)
        if resolved_lot is not None:
            df.attrs["lot_size"] = resolved_lot


def put_config_units(config: Any, *frames: pd.DataFrame) -> None:
    """Put the tick and lot size of a run's *config* on each of *frames*."""
    tick_sizes = tick_sizes_from_config(config)
    lot_sizes = lot_sizes_from_config(config)
    for df in frames:
        put_units(df, tick_sizes=tick_sizes, lot_sizes=lot_sizes)


# Optional ordering-key columns (never in EVENT_COLUMNS — see the module
# docstring). `sequence` is the venue's per-event number (nullable Int64) and
# `ingest_seq` the local monotonic ingest counter (int64).
SEQUENCE_COLUMN: str = "sequence"
"""Name of the optional venue per-event sequence column (nullable ``Int64``)."""

INGEST_SEQ_COLUMN: str = "ingest_seq"
"""Name of the optional local monotonic ingest-counter column (``int64``)."""

TIMESTAMP_COLUMN: str = "timestamp"
"""Name of the primary (receive-clock) timestamp column."""

# Tie-break keys applied after ``timestamp``, in priority order, to totally
# order events that share an instant (issue #154).  The venue ``sequence`` is
# the authoritative order when a source publishes one; ``event_id`` is the dense
# per-order key always present on the L3 path; ``ingest_seq`` is the local
# arrival counter that backs the price-level (L2) path when tracking is on.
_TIME_ORDER_TIEBREAKS: tuple[str, ...] = (
    SEQUENCE_COLUMN,
    "event_id",
    INGEST_SEQ_COLUMN,
)


def unsized_order_ids(events: pd.DataFrame) -> pd.Series:
    """Return the ids of the orders whose ``created`` row has size 0.

    Such an order does not report the size it executed.  Bitstamp sends an
    instant order bought by quote amount this way: ``created`` with size 0,
    then rows of 0 or one lot.  Its trades can only be matched to it by its
    order id, never by size.
    """
    created = events["action"] == "created"
    return events.loc[created & (events["volume"] == 0), "id"]


def time_order_keys(df: pd.DataFrame) -> list[str]:
    """Return the canonical same-instant sort keys present in *df*.

    The deterministic total order is ``timestamp`` followed by whichever of the
    tie-break keys (:data:`SEQUENCE_COLUMN`, ``event_id``,
    :data:`INGEST_SEQ_COLUMN`) *df* carries, in that priority order.  Sorting a
    frame by these keys reproduces the same event order on every run and in
    every engine implementation, so the rebuilt book does not depend on
    incidental input order at a shared instant.

    Parameters
    ----------
    df : pandas.DataFrame
        A frame carrying at least a ``timestamp`` column.

    Returns
    -------
    list of str
        ``["timestamp", ...]`` with the tie-break columns that are present.
    """
    return [TIMESTAMP_COLUMN, *(k for k in _TIME_ORDER_TIEBREAKS if k in df.columns)]


# ── Column dtypes ─────────────────────────────────────────────────────
#
# A category list for a side, an action or an order type is written only
# here.  ``docs/schema.md`` lists the same types as Arrow types, and
# ``tests/test_schema_doc.py`` holds the two to each other.

BOOK_SIDE_DTYPE = pd.CategoricalDtype(["bid", "ask"], ordered=True)
"""Dtype of an events ``direction`` column: the order's side of the book."""

ACTION_DTYPE = pd.CategoricalDtype(["created", "changed", "deleted"], ordered=True)
"""Dtype of the events ``action`` column."""

ORDER_TYPE_DTYPE = pd.CategoricalDtype(
    [
        "unknown",
        "pre-existing",
        "cancelled-limit",
        "resting-limit",
        "market-limit",
        "market",
    ],
    ordered=True,
)
"""Dtype of the events ``type`` column, set by ``set_order_types``."""

TRADE_SIDE_DTYPE = pd.CategoricalDtype(["buy", "sell"], ordered=True)
"""Dtype of a trades ``direction`` column: the taker's side."""

UTC_NS_DTYPE = "datetime64[ns, UTC]"
"""Dtype of every timestamp column (see the timestamp policy above)."""


# ── Table contracts ───────────────────────────────────────────────────
#
# One contract per table the package returns.  Each column has its dtype and
# says whether it holds a price, a size or neither, so code that converts
# units (``ob_analytics.display``) reads the contract instead of keeping a
# column list of its own.  The column tuples and dtype maps further down
# (``EVENT_COLUMNS``, ``EVENT_DTYPES`` and the rest) are taken from these.

Kind = Literal["price", "size", "turnover"]
"""What a column measures, when it is a price, a size or a price times a size."""

PRICE: Kind = "price"
"""The :attr:`Column.kind` of a price column."""

SIZE: Kind = "size"
"""The :attr:`Column.kind` of a size column."""

TURNOVER: Kind = "turnover"
"""The :attr:`Column.kind` of a price times a size, such as the bars'
``turnover``.  On a pipeline result it is ticks times lots."""

Presence = Literal["required", "standard", "optional"]
"""How often a table carries a column."""


@dataclass(frozen=True)
class Column:
    """One column of a table contract.

    Attributes
    ----------
    name : str
        The column name.  In :attr:`Table.bin_columns` it is a pattern, with
        ``{N}`` where the distance goes.
    dtype : str or pandas.CategoricalDtype
        The pandas dtype on a pipeline result.  ``"object"`` means the column
        has no one type: the venue's own ids, for example, are ints on some
        venues and text on others.
    kind : {"price", "size", "turnover"} or None
        ``"price"`` for a price, ``"size"`` for a size, ``"turnover"`` for a
        price times a size, ``None`` for any other column.  A price on a
        pipeline result is a whole number of ticks and a size a whole number
        of lots when the dtype is an integer; a float price or size is already
        in the quote currency or the instrument's units, except where the
        table's documentation says otherwise.
    presence : {"required", "standard", "optional"}
        ``"required"``: the table's validator refuses a frame without it.
        ``"standard"``: every producer writes it, but a frame without it is
        still accepted.  ``"optional"``: only some sources or stages add it.
    """

    name: str
    dtype: str | pd.CategoricalDtype
    kind: Kind | None = None
    presence: Presence = "required"


@dataclass(frozen=True)
class Table:
    """The contract of one table: its columns, in order, with their dtypes.

    Attributes
    ----------
    name : str
        The table's name, as in :data:`TABLES`.
    columns : tuple of Column
        The columns with fixed names, in the order the table has them.
    bin_columns : tuple of Column
        Columns whose names follow a rule, one :class:`Column` per rule.
        Only ``depth_summary`` has them: one column per depth bin on each
        side (see :func:`depth_bins`).
    """

    name: str
    columns: tuple[Column, ...]
    bin_columns: tuple[Column, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        """The names of :attr:`columns`, in order."""
        return tuple(column.name for column in self.columns)

    @property
    def required(self) -> tuple[str, ...]:
        """The names of the columns the table's validator requires, in order."""
        return tuple(c.name for c in self.columns if c.presence == "required")

    @property
    def dtypes(self) -> dict[str, str | pd.CategoricalDtype]:
        """The dtype of each column every producer writes.

        Optional columns are left out, so an empty frame built from this map
        has the columns every frame of the table has.
        """
        return {c.name: c.dtype for c in self.columns if c.presence != "optional"}

    def column(self, name: str) -> Column | None:
        """Return the :class:`Column` for *name*, or ``None`` if it is not one.

        A depth-bin name gives the bin rule's column under that name.
        """
        for column in self.columns:
            if column.name == name:
                return column
        if self.bin_columns:
            for found in depth_bins([name]):
                rule = self.bin_columns[DEPTH_BIN_SIDES.index(found.side)]
                return replace(rule, name=name)
        return None

    def columns_of(self, names: Iterable[str], kind: Kind) -> tuple[str, ...]:
        """Return those of *names* that the contract tags with *kind*, in order.

        Parameters
        ----------
        names : iterable of str
            Column names, usually a frame's ``columns``.  A name the contract
            does not know is left out.
        kind : {"price", "size"}
            Which columns to return.
        """
        return tuple(
            name
            for name in names
            if (column := self.column(name)) is not None and column.kind == kind
        )


# ── Depth-bin columns ─────────────────────────────────────────────────
#
# ``depth_summary`` has one size column per depth bin on each side.  Their
# count follows ``depth_bins`` and their distances follow ``depth_bps``, so
# the names are built and read here, and nowhere else.

DEPTH_BIN_SIDES: tuple[str, str] = ("bid", "ask")
"""The book sides a depth bin can be on, in the order the table has them."""

_DEPTH_BIN_NAME = "{side}_vol{bps}bps"
_DEPTH_BIN_PATTERN = re.compile(
    "^" + _DEPTH_BIN_NAME.format(side="(bid|ask)", bps=r"(\d+)") + "$"
)


class DepthBin(NamedTuple):
    """One depth-bin column of a ``depth_summary`` table.

    Attributes
    ----------
    column : str
        The column name.
    side : str
        ``"bid"`` or ``"ask"``.
    bps : int
        How far the bin reaches from the best price on its side, in basis
        points.  The bin holds the size between the bin before it and here.
    """

    column: str
    side: str
    bps: int


def depth_bin_name(side: str, bps: int | str) -> str:
    """Return the name of the depth-bin column on *side* that reaches *bps*.

    Parameters
    ----------
    side : str
        ``"bid"`` or ``"ask"``.
    bps : int or str
        The bin's distance in basis points.  A string is used as it is, so
        ``"{N}"`` gives the pattern the docs show and ``"025"`` a padded
        label.
    """
    return _DEPTH_BIN_NAME.format(side=side, bps=bps)


def depth_bins(names: Iterable[str], side: str | None = None) -> list[DepthBin]:
    """Return the depth-bin columns among *names*, with their side and distance.

    Parameters
    ----------
    names : iterable of str
        Column names, usually a ``depth_summary`` frame's ``columns``.
    side : str, optional
        ``"bid"`` or ``"ask"`` to return one side only.  ``None`` (the
        default) returns both.

    Returns
    -------
    list of DepthBin
        The bid bins and then the ask bins, each from the touch outward.  The
        order does not depend on the order of *names*, so a summary built with
        any ``depth_bps`` and ``depth_bins`` reads the same way.
    """
    found = []
    for name in names:
        match = _DEPTH_BIN_PATTERN.match(name)
        if match is not None and side in (None, match.group(1)):
            found.append(DepthBin(name, match.group(1), int(match.group(2))))
    return sorted(found, key=lambda b: (DEPTH_BIN_SIDES.index(b.side), b.bps))


# Required by price_level_volume / set_order_types (see depth.py).
# ``volume``/``fill`` semantics: see the module docstring.
EVENTS = Table(
    "events",
    (
        Column("event_id", "int64"),
        # Order ids are int64, except in a Bitstamp-format capture from a
        # venue with text ids (UUIDs), which keeps them as text.
        Column("id", "int64"),
        Column("timestamp", UTC_NS_DTYPE),
        Column("exchange_timestamp", UTC_NS_DTYPE),
        Column("price", "int64", PRICE),
        Column("volume", "int64", SIZE),
        Column("direction", BOOK_SIDE_DTYPE),
        Column("action", ACTION_DTYPE),
        Column("fill", "int64", SIZE),
        Column("type", ORDER_TYPE_DTYPE),
        Column("original_number", "int64", presence="standard"),
        # The venue's own code: an int on LOBSTER, a letter on Databento, null
        # on Bitstamp, so it has no one type.
        Column("raw_event_type", "object", presence="standard"),
        Column("raw_size", "int64", SIZE, presence="optional"),
        Column("aggressiveness_bps", "float64", presence="optional"),
    ),
)
"""The events table: one row per order event."""

TRADES = Table(
    "trades",
    (
        Column("timestamp", UTC_NS_DTYPE),
        # The venue's time of the trade, when the reader has it.  The
        # stale-order check orders trades by it on a feed whose trades come on
        # another connection from its order events.
        Column("exchange_timestamp", UTC_NS_DTYPE, presence="optional"),
        Column("price", "int64", PRICE),
        Column("volume", "int64", SIZE),
        # The taker's side; null on an L2 feed until trade signing fills it.
        Column("direction", TRADE_SIDE_DTYPE),
        # The event ids and source row numbers are this package's own
        # integers, null when the feed does not name the order (every L2 feed,
        # and the taker on LOBSTER and Databento) or the reader cannot match
        # it to an event, so they are nullable ``Int64``: Arrow writes them as
        # ``int64`` with a null mask.
        Column("maker_event_id", "Int64"),
        Column("taker_event_id", "Int64"),
        # The order ids are the venue's own, as in the events ``id`` column:
        # an int on most venues, text on some (UUIDs), or null.
        Column("maker", "object", presence="standard"),
        Column("taker", "object", presence="standard"),
        Column("maker_og", "Int64", presence="standard"),
        Column("taker_og", "Int64", presence="standard"),
    ),
)
"""The trades table: one row per execution."""

DEPTH = Table(
    "depth",
    (
        Column("event_id", "int64", presence="optional"),
        Column("timestamp", UTC_NS_DTYPE),
        Column("price", "int64", PRICE),
        Column("volume", "int64", SIZE),
        # The level's side, as in DepthSummaryEngine.compute.
        Column("direction", BOOK_SIDE_DTYPE),
    ),
)
"""The depth table: one row per change in a price level's size."""

DEPTH_SUMMARY = Table(
    "depth_summary",
    (
        Column("timestamp", UTC_NS_DTYPE),
        Column("event_id", "int64", presence="optional"),
        Column("best_bid_price", "int64", PRICE),
        Column("best_bid_vol", "int64", SIZE),
        Column("best_ask_price", "int64", PRICE),
        Column("best_ask_vol", "int64", SIZE),
    ),
    bin_columns=tuple(
        Column(depth_bin_name(side, "{N}"), "int64", SIZE) for side in DEPTH_BIN_SIDES
    ),
)
"""The depth summary: the book's best prices and depth bins after each event."""

LIFECYCLES = Table(
    "lifecycles",
    (
        Column("id", "int64"),
        Column("placed_ts", UTC_NS_DTYPE),
        Column("placed_vol", "int64", SIZE),
        Column("price", "int64", PRICE),
        Column("direction", BOOK_SIDE_DTYPE),
        Column("type", ORDER_TYPE_DTYPE, presence="optional"),
        Column("aggressiveness_bps", "float64", presence="optional"),
        Column("filled_vol", "int64", SIZE),
        Column("end_ts", UTC_NS_DTYPE),
        Column("outcome", "str"),
    ),
)
"""The order lifecycles: one row per order, from placement to outcome."""

QUEUE = Table(
    "queue",
    (
        Column("timestamp", UTC_NS_DTYPE),
        Column("id", "int64"),
        Column("direction", "str"),
        Column("price", "int64", PRICE),
        Column("action", "str"),
        Column("rank", "int64"),
        Column("queue_len", "int64"),
        Column("ahead_volume", "int64", SIZE),
        Column("remaining", "int64", SIZE),
        Column("age_s", "float64"),
    ),
)
"""The queue positions: one row per order event that keeps a place in a queue."""

BOOK = Table(
    "book",
    (
        Column("id", "int64"),
        Column("timestamp", UTC_NS_DTYPE),
        Column("exchange_timestamp", UTC_NS_DTYPE),
        Column("price", "int64", PRICE),
        Column("volume", "int64", SIZE),
        Column("liquidity", "int64", SIZE),
        Column("bps", "float64"),
    ),
)
"""One side of a book snapshot: one row per resting order, best price first."""

BARS = Table(
    "bars",
    (
        Column("bar", "int64"),
        Column("timestamp_start", UTC_NS_DTYPE),
        Column("timestamp_end", UTC_NS_DTYPE),
        Column("open", "int64", PRICE),
        Column("high", "int64", PRICE),
        Column("low", "int64", PRICE),
        Column("close", "int64", PRICE),
        Column("volume", "int64", SIZE),
        # Price times size, as a float: ticks times lots can be too large for
        # an integer.
        Column("turnover", "float64", TURNOVER),
        Column("n_trades", "int64"),
        # ``turnover / volume``: a price in the units of the trades, as a
        # float, so ticks on a pipeline result.
        Column("vwap", "float64", PRICE),
        Column("buy_volume", "int64", SIZE),
        Column("sell_volume", "int64", SIZE),
        Column("signed_volume", "int64", SIZE),
    ),
)
"""The bars: one row per bar of trades."""

COSTS = Table(
    "costs",
    (
        Column("timestamp", UTC_NS_DTYPE),
        Column("price", "float64", PRICE),
        Column("volume", "float64", SIZE),
        Column("direction", TRADE_SIDE_DTYPE),
        Column("mid_price", "float64", PRICE),
        Column("future_mid_price", "float64", PRICE),
        Column("effective_spread", "float64", PRICE),
        Column("realized_spread", "float64", PRICE),
        Column("price_impact", "float64", PRICE),
        Column("effective_spread_bps", "float64"),
        Column("realized_spread_bps", "float64"),
        Column("price_impact_bps", "float64"),
    ),
)
"""The transaction costs: one row per trade, in the quote currency."""

TABLES: dict[str, Table] = {
    table.name: table
    for table in (
        EVENTS,
        TRADES,
        DEPTH,
        DEPTH_SUMMARY,
        LIFECYCLES,
        QUEUE,
        BOOK,
        BARS,
        COSTS,
    )
}
"""Every table contract, by table name.

The features table is not here: its columns follow the features asked for.
Its index columns are :data:`ob_analytics.features.INDEX_COLUMNS`."""

EVENT_COLUMNS: tuple[str, ...] = EVENTS.required
"""The columns every events frame must have."""

TRADE_COLUMNS: tuple[str, ...] = TRADES.required
"""The columns every trades frame must have: the taker's side and the maker
and taker attribution."""

DEPTH_COLUMNS: tuple[str, ...] = DEPTH.required
"""The columns every depth frame must have."""

# Every trade reader, the empty frames, the toy dataset and the simulator cast
# through these maps, ``load_data`` casts a saved trades table back through
# ``TRADE_DTYPES``, and every event loader casts through ``EVENT_DTYPES``
# (:func:`cast_events`), so every frame of one table has the same dtypes and a
# concat of two runs keeps them.  The validators check the same maps.

EVENT_DTYPES: dict[str, str | pd.CategoricalDtype] = EVENTS.dtypes
"""Dtype of each column of the events table: :data:`EVENT_COLUMNS` plus the
provenance columns every loader carries.  Prices are integer ticks and sizes
integer lots."""

TRADE_DTYPES: dict[str, str | pd.CategoricalDtype] = TRADES.dtypes
"""Dtype of each column of the trades table: :data:`TRADE_COLUMNS` plus the
maker and taker provenance columns.  ``direction`` is null on an L2 feed until
trade signing fills it."""


def cast_columns(
    df: pd.DataFrame, dtypes: dict[str, str | pd.CategoricalDtype]
) -> pd.DataFrame:
    """Return *df* with each column named in *dtypes* cast to its dtype.

    Columns *df* does not have are skipped, and other columns are left as they
    are, so a frame built before a stage adds its column (``type``, say) still
    casts.  A column cast to ``int64`` that has empty values raises
    :class:`ConfigError` naming the column.
    """
    present = {col: dtype for col, dtype in dtypes.items() if col in df}
    for col, dtype in present.items():
        if dtype == "int64" and (empty := int(df[col].isna().sum())):
            raise ConfigError(
                f"Column {col!r} has {empty} empty value(s) and must hold a "
                "whole number on every row."
            )
    return df.astype(present)


def cast_events(df: pd.DataFrame) -> pd.DataFrame:
    """Return the events frame *df* cast through :data:`EVENT_DTYPES`.

    Every event loader builds its output through this.  Text order ids (UUIDs,
    say) stay text, as ``object``; any other ``id`` column is cast to
    ``int64``.
    """
    dtypes = dict(EVENT_DTYPES)
    if "id" in df and _is_text(df["id"]):
        dtypes["id"] = "object"
    return cast_columns(df, dtypes)


def _is_text(col: pd.Series) -> bool:
    # An ``object`` column counts only when what it holds is text, so a column
    # of Python ints is still cast to ``int64``.
    if isinstance(col.dtype, pd.StringDtype):
        return True
    return pd.api.types.is_object_dtype(col) and pd.api.types.infer_dtype(
        col, skipna=True
    ) in ("string", "empty")


def empty_frame(dtypes: dict[str, str | pd.CategoricalDtype]) -> pd.DataFrame:
    """Return a zero-row frame with one column of each dtype in *dtypes*."""
    return pd.DataFrame(
        {col: pd.Series([], dtype=dtype) for col, dtype in dtypes.items()}
    )


# ── Instrument identity (optional, additive) ──────────────────────────
#
# Two optional per-row columns identify the instrument and the source venue,
# so one frame can hold rows from more than one instrument or venue and still
# be told apart (issue #147, additive stage).  They are deliberately NOT part
# of the required column sets above: loaders add them only when a symbol or
# venue is supplied for the run, so an existing single-instrument frame keeps
# its schema and consumers read the columns only when present.
#
# * ``venue``  — the source venue as a short string (e.g. "bitstamp",
#   "lobster", or a CCXT exchange id).  NA when unknown.
# * ``symbol`` — the instrument as a readable string (e.g. "BTC/USD").  NA when
#   unknown.
#
# Both are held as the pandas nullable ``string`` dtype: it carries NA cleanly
# and concatenates across venues without dtype surprises.  A Parquet writer may
# dictionary-encode either column for near-zero storage.

ORIGIN_COLUMN: str = "origin"
"""Name of the optional per-row column saying which part of a capture wrote it.

A live capture writes ``snapshot`` (the opening book), ``stream`` or
``shutdown``.  A row from the opening book may carry a clock the capture did
not measure, so the clock checks leave those rows out.
"""

SNAPSHOT_ORIGIN: str = "snapshot"
"""The :data:`ORIGIN_COLUMN` value of a row from a capture's opening book."""

HIDDEN_ORDER_ID: int = 0
"""The ``id`` of an order with no public identity.

LOBSTER gives every execution against a hidden order this id.  Hidden orders
never join the visible queue, so the queue reconstructions leave them out.
"""

VENUE_COLUMN: str = "venue"
"""Name of the optional per-row source-venue column."""

SYMBOL_COLUMN: str = "symbol"
"""Name of the optional per-row instrument-symbol column."""

INSTRUMENT_ID_COLUMNS: tuple[str, str] = (VENUE_COLUMN, SYMBOL_COLUMN)
"""The optional instrument-identity columns, in ``(venue, symbol)`` order."""


def attach_instrument_identity(
    df: pd.DataFrame,
    *,
    venue: str | None,
    symbol: str | None,
    default_venue: str | None = None,
) -> pd.DataFrame:
    """Add the optional ``venue`` / ``symbol`` identity columns to *df*.

    Identity is opt-in.  When neither *venue* nor *symbol* is supplied the
    frame is returned unchanged, so a default single-instrument run keeps the
    existing schema.  When either is supplied, both columns are added in place:

    * ``venue`` takes *venue* if given, else *default_venue* (the loader's own
      source name), else NA;
    * ``symbol`` takes *symbol* if given, else NA.

    Parameters
    ----------
    df : pandas.DataFrame
        The frame to tag (the loader's freshly built output).
    venue, symbol : str or None
        The run's venue / instrument, or ``None`` when not supplied.
    default_venue : str or None
        The loader's own source name, used as the ``venue`` value when *venue*
        is ``None`` but *symbol* is given.  ``None`` for a generic loader that
        does not know its venue.

    Returns
    -------
    pandas.DataFrame
        *df*, with the two identity columns added when identity was supplied.
    """
    if venue is None and symbol is None:
        return df
    resolved_venue = venue if venue is not None else default_venue
    df[VENUE_COLUMN] = pd.array([resolved_venue] * len(df), dtype="string")
    df[SYMBOL_COLUMN] = pd.array([symbol] * len(df), dtype="string")
    return df


def group_by_instrument(df: pd.DataFrame) -> DataFrameGroupBy:
    """Group *df* by whichever identity columns (``venue``, ``symbol``) it has.

    A convenience for splitting a combined, multi-venue frame back into its
    per-instrument pieces.  ``dropna=False`` keeps rows whose identity is NA as
    their own group.

    Raises
    ------
    ConfigError
        If *df* carries neither identity column — a single-instrument frame
        that was never tagged.  Load it with a symbol/venue (for example
        ``RunContext(symbol=..., venue=...)``) to tag identity first.
    """
    keys = [c for c in INSTRUMENT_ID_COLUMNS if c in df.columns]
    if not keys:
        raise ConfigError(
            "group_by_instrument: frame carries no instrument-identity columns "
            f"{INSTRUMENT_ID_COLUMNS}. Load it with a symbol/venue "
            "(RunContext(symbol=..., venue=...)) to tag identity first."
        )
    return df.groupby(keys, dropna=False, observed=True)


def validate_columns(
    df: pd.DataFrame,
    required: Iterable[str],
    context: str,
) -> None:
    """Raise :class:`ConfigError` if *required* columns are missing."""
    missing = set(required) - set(df.columns)
    if missing:
        raise ConfigError(
            f"{context}: missing required columns {sorted(missing)}. "
            f"Available columns: {sorted(df.columns)}"
        )


def _require_dtypes(
    df: pd.DataFrame,
    dtypes: dict[str, str | pd.CategoricalDtype],
    who: str,
    text_ok: tuple[str, ...] = (),
) -> None:
    # An ``object`` entry has no one type, so any dtype passes; a column in
    # *text_ok* may also hold text (the events ``id``; see :func:`cast_events`).
    wrong = [
        f"{col!r} is {_describe(df[col].dtype)}, expected {_describe(dtype)}"
        for col, dtype in dtypes.items()
        if col in df
        and dtype != "object"
        and df[col].dtype != dtype
        and not (col in text_ok and _is_text(df[col]))
    ]
    if wrong:
        raise ConfigError(f"{who}: wrong column dtypes: {'; '.join(wrong)}.")


def _describe(dtype: object) -> str:
    # Every categorical prints as ``category``, which does not say which one.
    if isinstance(dtype, pd.CategoricalDtype):
        order = "ordered " if dtype.ordered else ""
        return f"{order}category {list(dtype.categories)}"
    return str(dtype)


def validate_events_df(df: pd.DataFrame) -> None:
    """Raise :class:`ConfigError` unless *df* has all :data:`EVENT_COLUMNS`,
    each column named in :data:`EVENT_DTYPES` with its dtype."""
    validate_columns(df, EVENT_COLUMNS, "validate_events_df")
    _require_dtypes(df, EVENT_DTYPES, "validate_events_df", text_ok=("id",))


def validate_trades_df(df: pd.DataFrame) -> None:
    """Raise :class:`ConfigError` unless *df* has all :data:`TRADE_COLUMNS`,
    each column named in :data:`TRADE_DTYPES` with its dtype."""
    validate_columns(df, TRADE_COLUMNS, "validate_trades_df")
    _require_dtypes(df, TRADE_DTYPES, "validate_trades_df")


def validate_depth_df(df: pd.DataFrame) -> None:
    """Raise :class:`ConfigError` unless *df* has all :data:`DEPTH_COLUMNS`."""
    validate_columns(df, DEPTH_COLUMNS, "validate_depth_df")
