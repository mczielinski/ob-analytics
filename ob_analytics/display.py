"""Convert a run's tables from integer ticks and lots to display units.

A pipeline result stores each price as a whole number of ticks and each size
as a whole number of lots (see :mod:`ob_analytics.schemas`).  The plots, and
anyone who wants to read the numbers in the quote currency and the
instrument's own units, need floats instead.  :func:`display_result` makes
that conversion.  Which columns are prices and which are sizes comes from the
table contracts in :data:`ob_analytics.schemas.TABLES`, so this module keeps
no column list of its own.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, TypeVar, overload

import pandas as pd

from ob_analytics._utils import lots_to_size, ticks_to_price
from ob_analytics.exceptions import ConfigError, UnknownNameError
from ob_analytics.schemas import PRICE, SIZE, TABLES, TURNOVER, Kind, Table

if TYPE_CHECKING:
    from ob_analytics.config import PipelineConfig

__all__ = ["display_result"]

_ResultT = TypeVar("_ResultT")

#: The frame attrs each kind of column reads its step from, when no config
#: is given.
_STEP_ATTRS: dict[Kind, str] = {PRICE: "tick_size", SIZE: "lot_size"}


@overload
def display_result(
    result: pd.DataFrame, *, table: str, config: PipelineConfig | None = None
) -> pd.DataFrame: ...


@overload
def display_result(
    result: _ResultT, *, config: PipelineConfig | None = None
) -> _ResultT: ...


def display_result(
    result: Any, *, table: str | None = None, config: PipelineConfig | None = None
) -> Any:
    """Return *result* with prices and sizes converted to display units.

    Canonical prices are integer ticks and canonical sizes integer lots
    (:mod:`ob_analytics.schemas`).  This converts each price column to the
    ``ticks * tick_size`` float in the quote currency, and each size column to
    the ``lots * lot_size`` float in the instrument's units.  The table
    contracts in :data:`~ob_analytics.schemas.TABLES` say which columns are
    prices and which are sizes.

    It takes three kinds of input:

    * A pipeline result.  Each of its four tables is converted, with the
      steps and the display precision (``price_decimals``,
      ``volume_decimals``) read from ``result.config``.
      :meth:`~ob_analytics.pipeline.PipelineResult.display` does the same.
    * One table that has a contract, such as ``result.lifecycles()``,
      ``result.queue()`` or ``result.bars()``.  Name its contract with
      *table*, for example ``table="lifecycles"``.
    * A :class:`~ob_analytics.book.BookSnapshot`, such as ``result.book()``.
      Both sides are converted by the ``book`` contract.

    For a table or a book, pass the run's config as *config*, for example
    ``display_result(result.bars(), table="bars", config=result.config)``.
    Without it, the steps are read from the frame's ``attrs``
    (``tick_size`` and ``lot_size``) and nothing is rounded.

    The gallery and :func:`~ob_analytics.visualization.plot_result` call it
    once, so every face works in display units.  Call it yourself before the
    low-level ``prepare.*`` builders when you plot straight from a result, or
    to read a run's tables in the quote currency.

    A frame holds its prices in ticks when one of its price columns is an
    integer column, and the same for sizes in lots.  Then every price column
    is converted, including a float one such as the bars' ``vwap``, which is
    a float number of ticks.  The bars' ``turnover``, a price times a size, is
    scaled by both steps, so ``turnover / volume`` is still the ``vwap``.

    A frame with no integer price column and no integer size column (a file
    written before prices and sizes were integers, a table already passed
    through here, or the transaction costs, which are always in display
    units) is returned unchanged.  So converting twice changes nothing.

    Parameters
    ----------
    result : PipelineResult, pandas.DataFrame or BookSnapshot
        A pipeline result (or any dataclass with a ``config`` and table
        fields named as in :data:`~ob_analytics.schemas.TABLES`), one table,
        or a book snapshot.
    table : str, optional
        The name of the table's contract in
        :data:`~ob_analytics.schemas.TABLES`.  Required for a table; not
        taken for a result or a book.
    config : PipelineConfig, optional
        The run's config, for the steps and the display precision of a table
        or a book.  A result uses its own.

    Returns
    -------
    PipelineResult, pandas.DataFrame or BookSnapshot
        A new object of the same type, converted.

    Raises
    ------
    TypeError
        If *result* is none of the three, or *table* is missing for a table
        or given for a result or a book.
    UnknownNameError
        If *table* names no contract.
    ConfigError
        If a table holds integer prices or sizes and neither *config* nor
        the frame's ``attrs`` gives the step.
    """
    if isinstance(result, pd.DataFrame):
        if table is None:
            raise TypeError(
                "display_result needs table= for a single table, for example "
                f"table='lifecycles'. Contracts: {', '.join(TABLES)}."
            )
        contract = TABLES.get(table)
        if contract is None:
            raise UnknownNameError("table contract", table, list(TABLES))
        return _convert(result, contract, config)
    if table is not None:
        raise TypeError(
            "display_result takes table= only for a single table, not for "
            f"a {type(result).__name__}."
        )
    if _is_book(result):
        book = TABLES["book"]
        return dataclasses.replace(
            result,
            bids=_convert(result.bids, book, config),
            asks=_convert(result.asks, book, config),
        )
    run = _dataclass(result)
    run_config = getattr(run, "config", None)
    changes: dict[str, pd.DataFrame] = {}
    for field in dataclasses.fields(run):
        contract = TABLES.get(field.name)
        frame = getattr(run, field.name)
        if contract is None or not isinstance(frame, pd.DataFrame):
            continue
        converted = _convert(frame, contract, run_config, default_step=1.0)
        if converted is not frame:
            changes[field.name] = converted
    return dataclasses.replace(run, **changes)


def _convert(
    frame: pd.DataFrame,
    contract: Table,
    config: Any,
    *,
    default_step: float | None = None,
) -> pd.DataFrame:
    """Return *frame* with its price and size columns in display units.

    The steps come from *config* when it is given, else from the frame's
    ``attrs``, else *default_step*.  A turnover column (a price times a size)
    is scaled by the step of each of the two that is converted.  *frame*
    itself is returned when nothing needs converting.
    """
    if frame.empty:
        return frame
    converted = frame
    turnover_scale = 1.0
    for kind in (PRICE, SIZE):
        columns = contract.columns_of(frame.columns, kind)
        if not any(pd.api.types.is_integer_dtype(frame[c]) for c in columns):
            continue
        step, decimals = _step(frame, kind, config, default_step, contract.name)
        turnover_scale *= step
        convert = ticks_to_price if kind == PRICE else lots_to_size
        if converted is frame:
            converted = frame.copy()
        for column in columns:
            # Round a whole number of steps to the display precision, but
            # keep the fraction of a step a float column (vwap) holds.
            whole = pd.api.types.is_integer_dtype(frame[column])
            converted[column] = convert(
                converted[column].to_numpy(),
                step,
                decimals=decimals if whole else None,
            )
    if converted is not frame:
        for column in contract.columns_of(frame.columns, TURNOVER):
            converted[column] = converted[column].to_numpy(dtype=float) * turnover_scale
    return converted


def _step(
    frame: pd.DataFrame,
    kind: Kind,
    config: Any,
    default_step: float | None,
    table: str,
) -> tuple[float, int | None]:
    """The step and the display precision for columns of *kind*."""
    key = _STEP_ATTRS[kind]
    if config is not None:
        step = getattr(config, key, default_step)
        decimals = getattr(
            config, "price_decimals" if kind == PRICE else "volume_decimals", None
        )
    else:
        step = frame.attrs.get(key, default_step)
        decimals = None
    if step is None:
        raise ConfigError(
            f"display_result: the {table} table holds whole {key[:-5]}s, and "
            f"there is no {key} to convert them with. Pass config=result.config "
            f"or set frame.attrs[{key!r}]."
        )
    return step, decimals


def _is_book(obj: Any) -> bool:
    """Whether *obj* is a book snapshot: a dataclass of ``bids`` and ``asks``.

    This module is in the shared layer and may not import
    :mod:`ob_analytics.book`, so it knows a snapshot by its shape.  A pipeline
    result has a ``config`` and no ``bids``, so it is never taken for one.
    """
    return (
        dataclasses.is_dataclass(obj)
        and not isinstance(obj, type)
        and isinstance(getattr(obj, "bids", None), pd.DataFrame)
        and isinstance(getattr(obj, "asks", None), pd.DataFrame)
    )


def _dataclass(result: Any) -> Any:
    # ``dataclasses.fields`` and ``replace`` need a dataclass instance; say
    # what is wrong rather than letting them fail on a plain object.
    if not dataclasses.is_dataclass(result) or isinstance(result, type):
        raise TypeError(
            "display_result needs a pipeline result, a table or a book "
            f"snapshot, got {type(result).__name__}."
        )
    return result
