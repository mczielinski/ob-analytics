"""Data I/O: Parquet serialization and writer registry.

``checked_version``, ``canonical_frame``, ``saved_config``, ``recorded_level``,
``recorded_declarations`` and ``recorded_session_tz`` are shared with
:mod:`ob_analytics.scan`, which reads the same files in parts. They have names
without ``_`` so that ``scan`` imports nothing private, but they are not in
``__all__`` and are not part of the promised API.
"""

from __future__ import annotations

import json
import os
import shutil
import warnings
from collections.abc import Callable, Iterable
from importlib.metadata import EntryPoint
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ob_analytics._registry import Registry, load_plugins
from ob_analytics._warnings import warn_at_caller
from ob_analytics.config import PipelineConfig, instrument_fields
from ob_analytics.exceptions import ConfigError, UnknownNameError
from ob_analytics.protocols import DataWriter, FeedDeclarations, Level, WriteTarget
from ob_analytics.schemas import (
    CONFIG_KEY,
    DECLARATIONS_KEY,
    EVENT_DTYPES,
    LEVEL_KEY,
    LOADER_COUNT_ATTRS,
    LOADER_COUNTS_KEY,
    LOT_SIZE_KEY,
    ORDER_TYPE_DTYPE,
    SCHEMA_VERSION,
    SCHEMA_VERSION_KEY,
    SESSION_TZ_KEY,
    TICK_SIZE_KEY,
    TRADE_DTYPES,
    UNIT_ATTRS,
    cast_columns,
    check_schema_version,
    checked_session_tz,
    decode_loader_counts,
    decode_lot_sizes,
    decode_tick_sizes,
    encode_loader_counts,
    encode_lot_sizes,
    encode_tick_sizes,
    loader_counts,
    lot_sizes_from_config,
    put_units,
    tick_sizes_from_config,
)

if TYPE_CHECKING:
    from ob_analytics.pipeline import PipelineResult
    from ob_analytics.protocols import RunContext

__all__ = [
    "OutputTables",
    "ParquetWriter",
    "list_writers",
    "load_data",
    "load_result",
    "load_writer_plugins",
    "register_writer",
    "save_data",
]


WriterFactory = Callable[[Any, "RunContext"], DataWriter]

WRITERS: Registry[str, WriterFactory] = Registry("writer")

#: The entry-point group a third-party package advertises a writer under, e.g.
#: ``[project.entry-points."ob_analytics.writers"]`` with ``arrow_ipc =
#: my_pkg.arrow:make_arrow_writer``.
ENTRY_POINT_GROUP = "ob_analytics.writers"


def register_writer(name: str, factory: WriterFactory) -> None:
    """Register a writer *factory* under *name* for use with
    ``save_data(fmt=name, ctx=...)``.

    The factory is called as ``factory(config, ctx)`` and must return a
    :class:`DataWriter`. This is what lets format-specific writers
    (e.g. :class:`~ob_analytics.lobster.LobsterWriter`, which needs
    ``trading_date``) participate in the registry — they pull required
    parameters from the :class:`~ob_analytics.protocols.RunContext`.
    """
    WRITERS.register(name, factory)


def list_writers() -> list[str]:
    """Return every format :func:`save_data` accepts, sorted.

    The formats are the writers registered via :func:`register_writer` and
    the sources that write their own format (those with a ``create_writer``
    method).  This is the list ``save_data`` checks *fmt* against and names
    in its error.
    """
    from ob_analytics.sources import SOURCES

    sources = [name for name in SOURCES.list() if _writes_a_format(name)]
    return sorted({*WRITERS.list(), *sources})


def _register_entry_point(ep: EntryPoint) -> str:
    register_writer(ep.name, ep.load())
    return ep.name


def load_writer_plugins(*, force: bool = False) -> list[str]:
    """Discover and register writers advertised via entry points.

    Scans the :data:`ENTRY_POINT_GROUP` entry-point group; each entry's value
    is loaded to a writer factory ``(config, ctx) -> DataWriter`` and
    registered under the entry-point name, as :func:`register_writer` would.
    This is what lets a writer live in a separate installable package without
    editing ob-analytics.

    The scan runs once per process unless *force* is set.  A plug-in that
    fails to load is skipped with a warning, so one broken package cannot stop
    the rest from loading.

    Returns
    -------
    list of str
        The names newly registered by this call.
    """
    return load_plugins(ENTRY_POINT_GROUP, _register_entry_point, force=force)


#: The most rows in one row group of a written file.  Parquet keeps each row
#: group's smallest and largest value per column, so a reader with a time
#: filter skips the row groups outside it.  At this size a ``depth_summary``
#: row group takes about 50 MB in memory.
ROW_GROUP_ROWS = 131_072


def _write_versioned_parquet(
    df: pd.DataFrame,
    path: Path,
    *,
    tick_sizes: dict[str, float] | None = None,
    lot_sizes: dict[str, float] | None = None,
    config: Any = None,
    declarations: FeedDeclarations | None = None,
    level: Level | None = None,
    session_tz: str | None = None,
) -> None:
    """Write *df* to *path* as Parquet, tagging the version, tick and lot size.

    Goes through pyarrow so the file carries :data:`SCHEMA_VERSION` under
    :data:`SCHEMA_VERSION_KEY` in its key-value metadata, alongside the pandas
    metadata that preserves dtypes on read.  When *tick_sizes* is given (a
    ``{instrument_key: tick_size}`` map) it is written under
    :data:`TICK_SIZE_KEY` so a reader can recover the float price from the
    integer ticks.  *lot_sizes* does the same for the integer sizes under
    :data:`LOT_SIZE_KEY`, *config* records the whole run configuration
    under :data:`CONFIG_KEY`, *declarations* the run's declarations under
    :data:`DECLARATIONS_KEY`, *level* the run's level under
    :data:`LEVEL_KEY`, and *session_tz* the run's session time zone under
    :data:`SESSION_TZ_KEY`.  The loader's counts on *df*'s ``attrs`` go
    under :data:`LOADER_COUNTS_KEY`.  The index is dropped,
    matching the previous ``df.to_parquet(..., index=False)`` behaviour.
    """
    pq.write_table(
        _to_arrow_table(
            df,
            tick_sizes=tick_sizes,
            lot_sizes=lot_sizes,
            config=config,
            declarations=declarations,
            level=level,
            session_tz=session_tz,
            loader_counts=loader_counts(df.attrs),
        ),
        path,
        row_group_size=ROW_GROUP_ROWS,
    )


class OutputTables(dict[str, pd.DataFrame]):
    """A run's output tables, as pandas, that a writer can also ask for in Arrow.

    ``DataWriter.write`` takes a mapping of pandas frames, and this **is** that
    mapping — every existing writer treats it as the dict it is, and the
    protocol's annotation stays honest.  What it adds is :meth:`arrow`, for a
    writer whose target is columnar: Parquet here, and the Nautilus catalogue.

    Without it such a writer would call ``pa.Table.from_pandas`` itself and
    silently drop the schema version and tick size that make the output
    canonical, because the function that attaches them is private.  The frame
    type therefore stays out of the protocol: a writer asks for the shape it
    wants rather than the pipeline guessing which one every writer needs.

    Parameters
    ----------
    tables : mapping of str to pandas.DataFrame
        The run's tables, keyed by name.
    tick_sizes : dict of str to float, optional
        Tick sizes to record in :meth:`arrow`'s metadata.  ``None`` when the
        caller declared no config, which writes no tick metadata rather than a
        default one.
    lot_sizes : dict of str to float, optional
        Lot sizes to record, in the same way.
    config : PipelineConfig, optional
        The run's configuration, recorded whole so
        :func:`load_result` can rebuild the run.
    declarations : FeedDeclarations, optional
        The run's declarations, recorded so the rebuilt run is audited
        against them.  ``None`` when the tables are not a run's.
    level : Level, optional
        The run's level, recorded so :func:`load_result` gives it back.
        ``None`` when the tables are not a run's.
    session_tz : str, optional
        The run's session time zone, recorded in the same way.  ``None`` when
        the run's source knows no zone, or the tables are not a run's.
    """

    def __init__(
        self,
        tables: dict[str, pd.DataFrame],
        *,
        tick_sizes: dict[str, float] | None = None,
        lot_sizes: dict[str, float] | None = None,
        config: PipelineConfig | None = None,
        declarations: FeedDeclarations | None = None,
        level: Level | None = None,
        session_tz: str | None = None,
    ) -> None:
        super().__init__(tables)
        self._tick_sizes = tick_sizes
        self._lot_sizes = lot_sizes
        self._config = config
        self.declarations = declarations
        self.level = level
        self.session_tz = session_tz

    def arrow(self) -> dict[str, pa.Table]:
        """Return the same tables as canonical Arrow, keyed the same way.

        Each table carries the schema version and, when the run declared one,
        the tick size, the lot size, the configuration, the
        :attr:`declarations`, the :attr:`level`, the :attr:`session_tz` and
        the loader's counts — the
        same key-value metadata a canonical Parquet file carries, so a writer
        building one is no worse off than :class:`ParquetWriter`.
        """
        return {
            name: _to_arrow_table(
                df,
                tick_sizes=self._tick_sizes,
                lot_sizes=self._lot_sizes,
                config=self._config,
                declarations=self.declarations,
                level=self.level,
                session_tz=self.session_tz,
                loader_counts=loader_counts(df.attrs),
            )
            for name, df in self.items()
        }


class ParquetWriter:
    """Write a run's frames as one canonical Parquet file per key.

    The library's default output format, and a registered writer like any other
    rather than a branch inside :func:`save_data`, so a user can register their
    own under ``"parquet"`` and replace it.  It writes a folder.

    Satisfies the :class:`~ob_analytics.protocols.DataWriter` protocol.

    Parameters
    ----------
    config : PipelineConfig, optional
        The run's config.  Its tick and lot size are recorded in each file,
        and so is the config itself.  With ``None``, the default, none of the
        three is recorded.
    """

    target = WriteTarget.FOLDER

    def __init__(self, config: Any = None) -> None:
        self._tick_sizes = tick_sizes_from_config(config)
        self._lot_sizes = lot_sizes_from_config(config)
        self._config = config

    def write(
        self,
        data: dict[str, pd.DataFrame],
        dest: str | Path,
        **kwargs: Any,
    ) -> Path:
        """Write each frame in *data* to ``<dest>/<key>.parquet``.

        *dest* is a directory and is created when missing.  Each file carries
        the schema version and, when the writer was given the run's config,
        the tick size, the lot size and the config itself, so
        :func:`load_data` can check the first and restore prices and sizes,
        and :func:`load_result` can rebuild the run.  When *data* is a run's
        :class:`OutputTables`, its declarations, level and session time zone
        are recorded too.
        """
        p = Path(dest)
        p.mkdir(parents=True, exist_ok=True)
        run = data if isinstance(data, OutputTables) else None
        declarations = run.declarations if run is not None else None
        level = run.level if run is not None else None
        session_tz = run.session_tz if run is not None else None
        with TemporaryDirectory(dir=p, prefix=".parquet-") as temporary:
            staging = Path(temporary)
            files = []
            for index, (name, df) in enumerate(data.items()):
                staged = staging / str(index)
                _write_versioned_parquet(
                    df,
                    staged,
                    tick_sizes=self._tick_sizes,
                    lot_sizes=self._lot_sizes,
                    config=self._config,
                    declarations=declarations,
                    level=level,
                    session_tz=session_tz,
                )
                files.append((staged, p / f"{name}.parquet"))
            _install_files(files)
        return p


def _install_files(files: Iterable[tuple[Path, Path]]) -> None:
    """Move each ``(staged, target)`` file into place, all of them or none.

    Each target that exists is kept as a hidden backup beside it until every
    file is in place.  When one move fails or is interrupted, the files
    already moved are put back as they were (a target that did not exist is
    removed again) and the error is raised.  Every step of putting them back
    runs even when one fails; the error then carries a note for each file that
    could not be put back, naming the file and its backup.  A backup that
    cannot be removed once every file is in place gives a warning.  Each staged
    file must be on the same file system as its target.
    """
    installed: list[tuple[Path, Path | None]] = []
    backup = None
    try:
        for staged, target in files:
            backup = None
            if target.exists():
                backup = _keep_backup(target)
            staged.replace(target)
            installed.append((target, backup))
    except BaseException as error:
        if backup is not None:
            # The backup of the file whose move failed: its target is intact.
            try:
                backup.unlink(missing_ok=True)
            except OSError as failure:
                error.add_note(
                    f"Could not remove the backup {backup}; {target} is "
                    f"intact ({failure})."
                )
        for target, kept in reversed(installed):
            try:
                if kept is None:
                    target.unlink()
                else:
                    kept.replace(target)
            except OSError as failure:
                error.add_note(
                    (
                        f"Could not remove {target}, which did not exist "
                        f"before ({failure})."
                    )
                    if kept is None
                    else (
                        f"Could not put back {target}; its earlier content "
                        f"is in {kept} ({failure})."
                    )
                )
        raise
    for target, kept in installed:
        if kept is None:
            continue
        try:
            kept.unlink(missing_ok=True)
        except OSError as failure:
            warnings.warn(
                f"{target} is in place, but its old content could not be "
                f"removed from {kept} ({failure})",
                stacklevel=2,
            )


def _keep_backup(target: Path) -> Path:
    """Keep *target*'s content in a hidden backup beside it, and return its path.

    The backup is ``.<name>.bak``, or ``.<name>.<n>.bak`` when that name is
    taken, so a backup left by an earlier failed install is never overwritten.
    *target* stays in place.  A hard link costs no copy, which matters for the
    large files of a windowed run; a file system without hard links gets a
    copy.
    """
    backup = target.with_name(f".{target.name}.bak")
    n = 0
    while backup.exists():
        n += 1
        backup = target.with_name(f".{target.name}.{n}.bak")
    try:
        os.link(target, backup)
    except OSError:
        try:
            shutil.copy2(target, backup)
        except OSError:
            backup.unlink(missing_ok=True)
            raise
    return backup


def _to_arrow_table(
    df: pd.DataFrame,
    *,
    tick_sizes: dict[str, float] | None = None,
    lot_sizes: dict[str, float] | None = None,
    config: Any = None,
    declarations: FeedDeclarations | None = None,
    level: Level | None = None,
    session_tz: str | None = None,
    loader_counts: dict[str, int] | None = None,
) -> pa.Table:
    """Convert *df* to an Arrow table tagged with the canonical metadata.

    The table carries :data:`SCHEMA_VERSION` under :data:`SCHEMA_VERSION_KEY`
    and, when *tick_sizes* is given, the ``{instrument_key: tick_size}`` map
    under :data:`TICK_SIZE_KEY` — the same key-value metadata a canonical
    Parquet file carries, so a reader handed a table from memory is no worse off
    than one reading a file.  The pandas index is dropped.

    Parameters
    ----------
    df : pandas.DataFrame
        A canonical pipeline frame.
    tick_sizes : dict of str to float, optional
        Tick sizes to record, keyed by instrument.  Omitted
        metadata means a reader sees the integer prices as-is.
    lot_sizes : dict of str to float, optional
        Lot sizes to record, keyed by instrument.  Omitted
        metadata means a reader sees the integer sizes as-is.
    config : PipelineConfig, optional
        The run's configuration, recorded whole under :data:`CONFIG_KEY`.
        Anything else is not recorded.
    declarations : FeedDeclarations, optional
        The run's declarations, recorded under :data:`DECLARATIONS_KEY`.
    level : Level, optional
        The run's level, recorded under :data:`LEVEL_KEY`.
    session_tz : str, optional
        The run's session time zone, recorded under :data:`SESSION_TZ_KEY`.
        ``None`` records no zone.
    loader_counts : dict of str to int, optional
        The loader's counts, recorded under :data:`LOADER_COUNTS_KEY`.  The
        caller passes them, rather than this function reading them from
        *df*'s ``attrs``, because a part of a run carries the counts of that
        part only.

    Returns
    -------
    pyarrow.Table
        *df* as Arrow, with the metadata attached.  The tick and lot size and
        the loader's counts on *df*'s ``attrs`` are not written a second time
        with pandas' own metadata: the key-value metadata above is where they
        are stored.
    """
    if any(key in df.attrs for key in _KEY_VALUE_ATTRS):
        df = df.copy(deep=False)
        df.attrs = {k: v for k, v in df.attrs.items() if k not in _KEY_VALUE_ATTRS}
    table = pa.Table.from_pandas(df, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[SCHEMA_VERSION_KEY] = SCHEMA_VERSION.encode()
    if tick_sizes is not None:
        metadata[TICK_SIZE_KEY] = encode_tick_sizes(tick_sizes)
    if lot_sizes is not None:
        metadata[LOT_SIZE_KEY] = encode_lot_sizes(lot_sizes)
    if isinstance(config, PipelineConfig):
        metadata[CONFIG_KEY] = config.model_dump_json().encode()
    if declarations is not None:
        metadata[DECLARATIONS_KEY] = json.dumps(declarations.to_dict()).encode()
    if level is not None:
        metadata[LEVEL_KEY] = Level(level).value.encode()
    if session_tz is not None:
        metadata[SESSION_TZ_KEY] = session_tz.encode()
    if loader_counts:
        metadata[LOADER_COUNTS_KEY] = encode_loader_counts(loader_counts)
    return table.replace_schema_metadata(metadata)


#: The ``attrs`` keys stored in a file's own key-value metadata, and so kept
#: out of pandas' metadata.
_KEY_VALUE_ATTRS: frozenset[str] = frozenset((*UNIT_ATTRS, *LOADER_COUNT_ATTRS))


#: Tables whose dtypes ``load_data`` restores when the file is in the current
#: schema version.  Parquet keeps most dtypes, but an ``object`` column of ints
#: (the trade ``maker`` and ``taker`` order ids, LOBSTER's event
#: ``raw_event_type``) comes back ``int64``, so a reloaded table would not match
#: one a loader made.  Trades cast through their whole map.  Events cast only
#: their ``object`` columns: the order ``id`` may be text, and the rest already
#: come back as they were saved.
_RESTORED_DTYPES: dict[str, dict[str, str | pd.CategoricalDtype]] = {
    "events": {col: t for col, t in EVENT_DTYPES.items() if t == "object"},
    "trades": TRADE_DTYPES,
}


def _read_versioned_parquet(path: Path) -> pd.DataFrame:
    """Read a canonical Parquet *path*, checking its schema version first.

    Raises :class:`~ob_analytics.exceptions.ConfigError` on a file that is
    not Parquet (or is cut short) and on an unsupported version; a file with
    no version key loads as legacy data with a warning (see
    :func:`ob_analytics.schemas.check_schema_version`).  The tick size
    stored under :data:`TICK_SIZE_KEY` is surfaced on the returned frame's
    ``attrs``: ``df.attrs["tick_sizes"]`` holds the full instrument map and
    ``df.attrs["tick_size"]`` the resolved default, so ``price * tick_size``
    recovers the quote currency.  An older file that stored float
    quote-currency prices has neither.  The loader's counts stored under
    :data:`LOADER_COUNTS_KEY` go back on ``attrs`` under their own keys.
    """
    try:
        table = pq.read_table(path)
    except pa.ArrowException as exc:
        raise ConfigError(
            f"{path} is not a Parquet file this build can read: {exc}"
        ) from exc
    metadata = table.schema.metadata or {}
    version = checked_version(metadata, path)
    return canonical_frame(table, path.stem, metadata, version)


def checked_version(metadata: dict[bytes, bytes], path: Path) -> str | None:
    """Return the schema version in *metadata*, once this build can read it."""
    raw = metadata.get(SCHEMA_VERSION_KEY)
    version = raw.decode() if raw is not None else None
    check_schema_version(version, path=path.name)
    return version


def canonical_frame(
    table: pa.Table,
    name: str,
    metadata: dict[bytes, bytes],
    version: str | None,
    *,
    release: bool = False,
) -> pd.DataFrame:
    """Convert *table*, all or part of the *name* table, to a canonical frame.

    *metadata* is the file's key-value metadata and *version* its schema
    version.  The dtypes are restored and the tick size, lot size and loader's
    counts put on ``attrs``, the same way for a whole file and for a part of
    one.  With *release*, each column's Arrow memory is freed as soon as it is
    converted, so a large table is not held twice; the caller must then hold
    no other reference to *table*.

    The order types of an ``events`` table are made current, with a warning for
    each change (see :func:`_current_order_types`).  The warning points at the
    caller two frames above the caller of this function: the public function
    that reads the file calls a helper, which calls this function.
    """
    df = (
        table.to_pandas(self_destruct=True, split_blocks=True)
        if release
        else table.to_pandas()
    )
    # An older version stored float prices and sizes; casting them to integer
    # ticks and lots would change the numbers, so only a current file is cast.
    if version == SCHEMA_VERSION and name in _RESTORED_DTYPES:
        df = cast_columns(df, _RESTORED_DTYPES[name])
    put_units(
        df,
        tick_sizes=decode_tick_sizes(metadata.get(TICK_SIZE_KEY)),
        lot_sizes=decode_lot_sizes(metadata.get(LOT_SIZE_KEY)),
    )
    df.attrs.update(decode_loader_counts(metadata.get(LOADER_COUNTS_KEY)))
    if name == "events":
        for message in _current_order_types(df):
            warn_at_caller(message)
    return df


_RENAMED_ORDER_TYPES = {"flashed-limit": "cancelled-limit"}
"""Old order-type names a saved run may hold, mapped to their current names."""


def _current_order_types(events: pd.DataFrame) -> list[str]:
    """Give the ``type`` column of *events* the current order types, in place.

    A type an earlier version saved under another name gets its current name.
    The column then has the dtype a current run gives it, unless it holds a
    type this version does not know.  Only a categorical ``type`` column is an
    order-type column; any other is left as it is.  Returns a warning message
    for each of the two cases that occurs.
    """
    column = events.get("type")
    if (
        column is None
        or not isinstance(column.dtype, pd.CategoricalDtype)
        or column.dtype == ORDER_TYPE_DTYPE
    ):
        return []
    saved = set(column.dropna().unique())
    renamed = sorted(saved & _RENAMED_ORDER_TYPES.keys())
    current = {_RENAMED_ORDER_TYPES.get(value, value) for value in saved}
    unknown = sorted(current - set(ORDER_TYPE_DTYPE.categories), key=str)
    messages = []
    if renamed:
        names = ", ".join(
            f"{old!r} is now {_RENAMED_ORDER_TYPES[old]!r}" for old in renamed
        )
        messages.append(
            f"The events table was saved by an earlier version, with order types "
            f"that have since been renamed: {names}. They are converted."
        )
        column = column.astype(object).replace(_RENAMED_ORDER_TYPES)
    if unknown:
        messages.append(
            f"The events table holds order types this version does not know: "
            f"{unknown}. The type column keeps the types it holds, as an unordered category."
        )
        events["type"] = column.astype(object).astype("category")
    else:
        events["type"] = column.astype(ORDER_TYPE_DTYPE)
    return messages


def load_data(path: str | Path) -> dict[str, pd.DataFrame]:
    """Load pre-processed pipeline data from a Parquet folder.

    Parameters
    ----------
    path : str or Path
        A folder written by :func:`save_data` in its default Parquet format.
        Each ``.parquet`` file inside is loaded as a DataFrame keyed by its
        stem (``events.parquet`` → ``"events"``).

    Returns
    -------
    dict of str to pandas.DataFrame

    Raises
    ------
    ConfigError
        If *path* is not a folder, a file in it is not a Parquet file this
        build can read, or a Parquet file declares a schema version this build
        does not support.  A file written with no version key
        (legacy data, or the bundled sample) loads with a warning — see
        :func:`ob_analytics.schemas.check_schema_version`.
    FileNotFoundError
        If the folder holds no Parquet file.
    """
    p = Path(path)
    if not p.is_dir():
        raise ConfigError(
            f"{p} is not a Parquet folder. load_data and load_result read the "
            "folder save_data writes in its default format; to read another "
            "format, run it through its source with Pipeline(source=...)."
        )
    result = {}
    for parquet_path in sorted(p.glob("*.parquet")):
        result[parquet_path.stem] = _read_versioned_parquet(parquet_path)
    if not result:
        raise FileNotFoundError(f"No .parquet files found in {p}")
    return result


def save_data(
    data: PipelineResult | dict[str, pd.DataFrame],
    path: str | Path,
    *,
    fmt: str = "parquet",
    writer: DataWriter | None = None,
    config: Any = None,
    ctx: Any = None,
    extra_tables: Iterable[str] = (),
    **write_kwargs: Any,
) -> None:
    """Save pipeline data to disk.

    Parameters
    ----------
    data : PipelineResult or dict of str to pandas.DataFrame
        A pipeline result, or the DataFrames to save (keys become file
        stems).  A result is saved as its four tables, with its own config
        unless *config* is given, and with its declarations, level and
        session time zone.
        :func:`load_result` reads a Parquet folder back as the same result.
    path : str or Path
        A folder for this package's own formats (``"parquet"``,
        ``"depth_csv"``, ``"bitstamp"``, ``"lobster"``), and a file for an
        export to another tool (``"hftbacktest"``, ``"nautilus"``,
        ``"databento"``).  Each writer declares which it takes as its
        :attr:`~ob_analytics.protocols.DataWriter.target`.  A folder is
        created when missing.
    fmt : str
        The format, one of :func:`list_writers`.  The default, ``"parquet"``,
        writes one file per key and tags each with :data:`SCHEMA_VERSION` in
        its metadata (checked by :func:`load_data`).  A **source name** (e.g.
        ``"bitstamp"``, ``"lobster"``) round-trips through that source's own
        writer (its ``create_writer`` method, so no separate writer
        registration is needed); a source that needs run state — LOBSTER's
        ``trading_date`` — reads it from *ctx*.  A generic, source-independent
        writer registered via :func:`register_writer` is also resolved by name,
        and wins over a source of the same name.
    writer : DataWriter, optional
        A pre-constructed writer instance.  When provided, *fmt* is
        ignored and the writer is used directly.
    config, ctx
        Forwarded to a registered writer factory when ``fmt`` names one.
        The ``"parquet"`` writer records *config* in each file, so the files
        keep the run's tick size, lot size and display precision.
        ``ctx`` defaults to an empty
        :class:`~ob_analytics.protocols.RunContext`.
    extra_tables : str or iterable of str
        Per-order tables of a result to save beside its four tables:
        ``"lifecycles"``
        (:meth:`~ob_analytics.pipeline.PipelineResult.lifecycles`) and
        ``"queue"`` (:meth:`~ob_analytics.pipeline.PipelineResult.queue` at
        the touch).  The default saves neither.  The ``"parquet"`` format
        writes them; other formats leave them out.  :func:`load_result`
        reads them back, so the accessors of the loaded result do not build
        them again.  When a result is saved to a folder, a per-order table left
        there by an earlier save and not saved this time is removed, so it
        cannot be read back with the wrong run.
    **write_kwargs
        Extra keyword arguments forwarded to ``writer.write()``.

    Raises
    ------
    UnknownNameError
        If *fmt* is not one of :func:`list_writers`.
    ConfigError
        If *path* is a file where the writer takes a folder, or a folder
        where it takes a file.  The message says which the writer expected.
        Also if the writer declares no ``target``, if *extra_tables* names a
        table other than ``"lifecycles"`` and ``"queue"``, or if it is given
        with tables that are not a result.
    """
    from ob_analytics.pipeline import _SAVABLE_TABLES, PipelineResult

    p = Path(path)
    declarations = None
    level = None
    session_tz = None
    # One name on its own is one table, not its letters.
    names = [extra_tables] if isinstance(extra_tables, str) else extra_tables
    extra = list(dict.fromkeys(names))
    unknown = [name for name in extra if name not in _SAVABLE_TABLES]
    if unknown:
        raise ConfigError(
            f"save_data cannot save {', '.join(map(repr, unknown))}; "
            f"extra_tables takes {', '.join(map(repr, _SAVABLE_TABLES))}."
        )
    result = None
    if isinstance(data, PipelineResult):
        result = data
        if config is None:
            config = result.config
        declarations = result.declarations
        level = result.level
        session_tz = result.session_tz
        frames = {
            **result.tables(),
            **{name: getattr(result, name)() for name in extra},
        }
    elif extra:
        raise ConfigError(
            "extra_tables needs a PipelineResult: the per-order tables are "
            "built from a result's events."
        )
    else:
        frames = data
    # Every writer is handed the same payload: a mapping of pandas frames that
    # can also produce canonical Arrow (#216).  It is a dict, so a writer that
    # ignores the extra sees exactly what it saw before.
    tables = OutputTables(
        frames,
        tick_sizes=tick_sizes_from_config(config),
        lot_sizes=lot_sizes_from_config(config),
        config=config if isinstance(config, PipelineConfig) else None,
        declarations=declarations,
        level=level,
        session_tz=session_tz,
    )

    if writer is None:
        writer = _named_writer(fmt, config, ctx)
        label = repr(fmt)
    else:
        label = type(writer).__name__
    _check_target(p, writer, label)
    writer.write(tables, p, **write_kwargs)
    if result is not None and WriteTarget(writer.target) is WriteTarget.FOLDER:
        for name in _SAVABLE_TABLES.keys() - set(extra):
            (p / f"{name}.parquet").unlink(missing_ok=True)


#: Suffixes that mark a path as a file, so a folder format refuses it before it
#: makes a folder called ``run.parquet``.  A folder name may hold a dot (a date
#: such as ``btc_2024.05.01``), so only these suffixes count.
_FILE_SUFFIXES = frozenset(
    {".csv", ".dbn", ".gz", ".json", ".npz", ".parquet", ".pickle", ".pkl", ".zst"}
)


def _check_target(path: Path, writer: DataWriter, label: str) -> None:
    """Refuse *path* when it is not the folder or file *writer* takes.

    *label* names the format in the message: the ``fmt`` given, or the
    writer's class when the caller passed a writer.  A writer that declares
    no ``target`` is refused too.
    """
    declared = getattr(writer, "target", None)
    try:
        target = WriteTarget(declared)
    except ValueError:
        raise ConfigError(
            f"{label} declares no target: give the writer class "
            "target = WriteTarget.FOLDER or target = WriteTarget.FILE, so "
            "save_data can check the path it is given."
        ) from None
    if target is WriteTarget.FOLDER:
        if path.exists() and not path.is_dir():
            found = "an existing file"
        elif path.suffix.lower() in _FILE_SUFFIXES:
            found = f"a file name (it ends in {path.suffix})"
        else:
            return
        raise ConfigError(
            f"{label} writes a folder, and {path} is {found}. Pass the path of "
            "a folder to write into; it is created when missing."
        )
    if path.is_dir():
        found = "an existing folder"
    elif not path.suffix:
        found = "a folder name (it has no file extension)"
    else:
        return
    raise ConfigError(
        f"{label} writes one file, and {path} is {found}. Pass the path of the "
        "file to write, with its extension."
    )


_RESULT_TABLES: tuple[str, ...] = ("events", "trades", "depth", "depth_summary")
_CONFIG_ORDER: tuple[str, ...] = ("depth_summary", "events", "trades", "depth")


def load_result(path: str | Path, *, source: Any = None) -> PipelineResult:
    """Load a saved run back into a :class:`~ob_analytics.pipeline.PipelineResult`.

    The inverse of ``save_data(result, path)``: the four tables come back
    as they were saved, and so does the run's
    :class:`~ob_analytics.config.PipelineConfig`, which each Parquet file
    records.  A result rebuilt this way shows the same prices and sizes as
    the run did, for example in
    :func:`~ob_analytics.display.display_result` or a gallery.

    A folder that records only the tick and lot size (written by
    :meth:`~ob_analytics.pipeline.Pipeline.run_windows`, or by an older
    version) gets those two, with the display precision that shows one step
    of each.  A folder with neither (prices and sizes stored as floats) gets
    a tick size of 1, so its prices read as they are.

    The run's :class:`~ob_analytics.protocols.Level` comes back as each
    Parquet file records it.  A folder written by an older version does not
    record it; its level comes from the tables instead:
    :attr:`~ob_analytics.protocols.Level.L2` when the ``events`` table is
    empty, :attr:`~ob_analytics.protocols.Level.L3` otherwise.

    The loader's counts (such as
    :data:`~ob_analytics.schemas.MAYBE_BAD_BOOK_ATTR`) come back on the
    tables' ``attrs``, so :meth:`~ob_analytics.pipeline.PipelineResult.audit`
    makes the same checks as on the run itself.

    The per-order tables saved with ``save_data(..., extra_tables=...)``
    come back too:
    :meth:`~ob_analytics.pipeline.PipelineResult.lifecycles` and
    :meth:`~ob_analytics.pipeline.PipelineResult.queue` (at the touch)
    return them without building them again.

    The run's session time zone
    (:attr:`~ob_analytics.pipeline.PipelineResult.session_tz`) comes back as
    the Parquet files record it.  A folder written by an older version, or by
    a run whose source knows no zone, gives ``None``.

    The run's declarations (:attr:`PipelineResult.declarations`) come back
    too.  A folder written by an older version does not record them; it gets
    those of the capture record ``ob-analytics process`` keeps beside the
    tables, over those of *source*
    (:func:`~ob_analytics.capture_record.run_declarations`).

    Parameters
    ----------
    path : str or Path
        A Parquet folder written by :func:`save_data` or by
        ``ob-analytics process``.
    source : Source, optional
        The source whose declarations to use when the folder records none.
        ``None`` leaves them undeclared.  Recorded declarations always win,
        since they describe the data the run read.

    Returns
    -------
    PipelineResult
        The saved run.

    Raises
    ------
    ConfigError
        If *path* is not a folder (it does not exist, or it is a file), if
        the folder lacks one of the four tables, or if a Parquet file
        declares a schema version this build does not support.
    FileNotFoundError
        If the folder holds no Parquet file at all.
    """
    from ob_analytics.pipeline import _SAVABLE_TABLES, PipelineResult

    p = Path(path)
    data = load_data(p)
    missing = [name for name in _RESULT_TABLES if name not in data]
    if missing:
        raise ConfigError(
            f"{p} is not a saved run: it has no {', '.join(missing)} table. "
            f"A saved run holds {', '.join(_RESULT_TABLES)}."
        )
    result = PipelineResult(
        events=data["events"],
        trades=data["trades"],
        depth=data["depth"],
        depth_summary=data["depth_summary"],
        config=saved_config(p, data),
        level=_saved_level(p, data),
        declarations=_saved_declarations(p, source),
        session_tz=recorded_session_tz(p),
    )
    for name, key in _SAVABLE_TABLES.items():
        if name in data:
            result._keep(key, lambda table=data[name]: table)
    return result


def _recorded(
    path: Path, key: bytes, order: tuple[str, ...] = _RESULT_TABLES
) -> tuple[Path, bytes] | None:
    """The first table file of a saved run that records *key*, with its value.

    The files are tried in *order*.
    """
    for name in order:
        file = path / f"{name}.parquet"
        if not file.is_file():
            continue
        raw = (pq.read_schema(file).metadata or {}).get(key)
        if raw is not None:
            return file, raw
    return None


def recorded_level(path: Path) -> Level | None:
    """The level the saved run in *path* recorded, or ``None``.

    ``None`` when no table file records a level, or the one recorded cannot be
    read; the second case warns.
    """
    found = _recorded(path, LEVEL_KEY)
    if found is None:
        return None
    file, raw = found
    try:
        return Level(raw.decode())
    except (ValueError, UnicodeDecodeError) as exc:
        warn_at_caller(
            f"{file}: the saved level cannot be read by this version ({exc}); "
            "ignoring the saved value.",
            UserWarning,
        )
        return None


def recorded_session_tz(path: Path) -> str | None:
    """The session time zone the saved run in *path* recorded, or ``None``.

    ``None`` when no table file records a zone, or the one recorded is not a
    zone this machine knows; the second case warns.
    """
    found = _recorded(path, SESSION_TZ_KEY)
    if found is None:
        return None
    file, raw = found
    try:
        return checked_session_tz(raw.decode())
    except (ValueError, UnicodeDecodeError) as exc:
        warn_at_caller(
            f"{file}: the saved session time zone cannot be read ({exc}); "
            "ignoring the saved value.",
            UserWarning,
        )
        return None


def recorded_declarations(path: Path) -> FeedDeclarations | None:
    """The declarations the saved run in *path* recorded, or ``None``.

    ``None`` when no table file records them, or the ones recorded cannot be
    read; the second case warns.
    """
    found = _recorded(path, DECLARATIONS_KEY)
    if found is None:
        return None
    file, raw = found
    try:
        return FeedDeclarations.from_dict(json.loads(raw.decode()))
    except (ValueError, TypeError, AttributeError) as exc:
        warn_at_caller(
            f"{file}: the saved declarations cannot be read by this version "
            f"({exc}); ignoring the saved value.",
            UserWarning,
        )
        return None


def _saved_level(path: Path, data: dict[str, pd.DataFrame]) -> Level:
    """The level a saved run recorded, or the one its ``events`` table gives."""
    level = recorded_level(path)
    if level is not None:
        return level
    # A folder written before the level was recorded.
    return Level.L2 if data["events"].empty else Level.L3


def _saved_declarations(path: Path, source: Any) -> FeedDeclarations:
    """The declarations a saved run recorded, or its capture's and *source*'s."""
    from ob_analytics.capture_record import run_declarations

    declarations = recorded_declarations(path)
    if declarations is not None:
        return declarations
    return run_declarations(path, source)


def saved_config(path: Path, data: dict[str, pd.DataFrame]) -> PipelineConfig:
    """The config a saved run recorded, or the one its tick and lot size give."""
    # The depth summary first: summarize_depth_file can write it again with
    # other bins, and then its file holds the config that made it, while the
    # other files still hold the first run's.
    found = _recorded(path, CONFIG_KEY, _CONFIG_ORDER)
    if found is not None:
        file, raw = found
        try:
            recorded = json.loads(raw.decode())
            # Only the fields this version knows, so a file from a later
            # version still loads.
            known = {
                k: v for k, v in recorded.items() if k in PipelineConfig.model_fields
            }
            return PipelineConfig(**known)
        except (ValueError, TypeError, AttributeError) as exc:
            warn_at_caller(
                f"{file}: the saved config cannot be read by this version "
                f"({exc}); using the file's tick size and lot size instead.",
                UserWarning,
            )
    tick_size, lot_size = (
        next((df.attrs[key] for df in data.values() if key in df.attrs), None)
        for key in ("tick_size", "lot_size")
    )
    fields = instrument_fields(tick_size=tick_size, lot_size=lot_size)
    _warn_missing_units(path, data, tick_size=tick_size, lot_size=lot_size)
    if tick_size is None:
        # A file from before integer prices has no tick size and float prices:
        # a tick of 1 shows them as they are.
        fields["tick_size"] = 1.0
    return PipelineConfig(**fields)


def _warn_missing_units(
    path: Path,
    data: dict[str, pd.DataFrame],
    *,
    tick_size: float | None,
    lot_size: float | None,
) -> None:
    """Warn when integer prices or sizes were saved with no tick or lot size.

    Such a folder was written by ``save_data`` without a config.  Its prices
    are ticks and its sizes lots of a step nothing records, so they cannot be
    turned back into the quote currency and the base asset.
    """
    missing = [
        name
        for name, step, column in (
            ("tick_size", tick_size, "price"),
            ("lot_size", lot_size, "volume"),
        )
        if step is None
        and any(
            column in df.columns and pd.api.types.is_integer_dtype(df[column])
            for df in data.values()
        )
    ]
    if missing:
        warn_at_caller(
            f"{path} holds whole-number prices or sizes but records no "
            f"{' or '.join(missing)}, so they cannot be shown in the "
            "instrument's own units. Save the run with save_data(result, path) "
            "so each file records its config.",
            UserWarning,
        )


def _named_writer(fmt: str, config: Any, ctx: Any) -> DataWriter:
    """Resolve *fmt* to a writer: a registered generic writer, or a source's own.

    A generic writer registered via :func:`register_writer` wins; otherwise a
    source name resolves to that source's ``create_writer`` (so a venue writer
    lives on the source, not in a parallel registry).

    Raises
    ------
    UnknownNameError
        If *fmt* names neither.  The message names the closest formats
        :func:`list_writers` gives.
    """
    from ob_analytics.protocols import RunContext, SupportsWriter

    # *config* is passed through as given, ``None`` included: every writer
    # defaults for itself, and a writer that records what the caller declared
    # must be able to tell "no config" from a default one.  Substituting a
    # ``PipelineConfig()`` here would tag a file with its default tick size
    # (#155) that the caller never asked for.  *ctx* is different: an empty
    # ``RunContext`` is an absence, not an invented value.
    rctx = ctx if ctx is not None else RunContext()

    if fmt in WRITERS:
        return WRITERS.get(fmt)(config, rctx)
    if _writes_a_format(fmt):
        from ob_analytics.sources import SOURCES

        source = SOURCES.get(fmt)()
        if isinstance(source, SupportsWriter):
            return source.create_writer(config, rctx)
    raise UnknownNameError("format", fmt, list_writers())


def _writes_a_format(name: str) -> bool:
    """Whether the source called *name* writes a format of its own.

    It does when its class has a ``create_writer`` method.  This is the one
    test of whether a source name is a format, so :func:`list_writers` and
    :func:`save_data` cannot disagree.
    """
    from ob_analytics.sources import SOURCES

    return name in SOURCES and callable(
        getattr(SOURCES.get(name), "create_writer", None)
    )


register_writer("parquet", lambda config, ctx: ParquetWriter(config))
