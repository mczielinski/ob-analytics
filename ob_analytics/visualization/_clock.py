"""Move a plot's times onto the clock of a time zone.

The tables of a run hold UTC times.  A plot of a run with a session time zone
(:attr:`~ob_analytics.pipeline.PipelineResult.session_tz`) shows the times a
person at the venue reads off the wall: 09:30 for the New York open, not
13:30 or 14:30.  Plotly and Bokeh draw a time axis with no zone of its own, so
the rule is applied to the data and not to the axis: :func:`on_clock` moves
every time in a renderer's payload to the wall clock of the zone, and each
backend then draws the payload as it always does.
:func:`~ob_analytics.visualization.plot` applies it once, for every backend.

A moved time keeps the UTC mark it had, so the frames keep their dtype.  Only
its clock reading changes, and the axis label names the zone
(:func:`~ob_analytics.visualization._labels.time_axis_label`).  On the night
the zone's clocks change, an hour of readings is missing or shown twice, as on
a wall clock.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

UTC = "UTC"


def on_clock(value: Any, zone: str) -> Any:
    """Return *value* with every time in it on the wall clock of *zone*.

    *value* is a renderer's payload or a part of one: a frame, a series, a
    datetime index, a timestamp, an array of timestamps, or a dict, list,
    tuple or dataclass that holds them.  A time with no zone is read as UTC
    and stays without a zone; a time with a zone comes back marked UTC.
    Anything that holds no time, and everything when *zone* is UTC, is
    returned as it is, not copied.  *value* itself is never changed.

    Times kept in another way are not moved: the keys of a dict, a set, an
    interval, a level of a multi-index, a categorical column and a frame's
    ``attrs``.
    """
    if zone == UTC:
        return value
    return _moved(value, zone)


def _wall(times: Any, zone: str) -> Any:
    """A timestamp or a datetime index on the wall clock of *zone*."""
    if times.tz is None:
        return times.tz_localize(UTC).tz_convert(zone).tz_localize(None)
    return times.tz_convert(zone).tz_localize(None).tz_localize(UTC)


def _is_instant(item: Any) -> bool:
    return isinstance(item, datetime | np.datetime64) and not pd.isna(item)


def _is_missing(item: Any) -> bool:
    return (
        item is None or item is pd.NaT or (isinstance(item, float) and math.isnan(item))
    )


def _holds_instants(items: np.ndarray) -> bool:
    """Whether an object array holds timestamps, told by its first value."""
    first = next((item for item in items.flat if not _is_missing(item)), None)
    return _is_instant(first)


def _moved_objects(items: np.ndarray, zone: str) -> np.ndarray:
    """An object array of timestamps moved, with its missing values kept."""
    flat = items.ravel()
    out = np.empty(flat.shape, dtype=object)
    try:
        moved = _wall(pd.DatetimeIndex(pd.to_datetime(flat, utc=True)), zone)
    except (TypeError, ValueError):
        out[:] = [
            _wall(pd.Timestamp(item), zone) if _is_instant(item) else item
            for item in flat
        ]
        return out.reshape(items.shape)
    first = next(item for item in flat if not _is_missing(item))
    if getattr(first, "tzinfo", None) is None:
        moved = moved.tz_localize(None)
    out[:] = list(moved)
    missing = np.fromiter((_is_missing(item) for item in flat), bool, len(flat))
    out[missing] = flat[missing]
    return out.reshape(items.shape)


def _timed(series: pd.Series) -> bool:
    """Whether *series* holds times: by its dtype, or as timestamp objects."""
    if isinstance(series.dtype, pd.DatetimeTZDtype) or series.dtype.kind == "M":
        return True
    return series.dtype == object and _holds_instants(series.to_numpy())


def _moved_series(series: pd.Series, zone: str) -> pd.Series:
    index = _moved(series.index, zone)
    if not _timed(series):
        return series if index is series.index else series.set_axis(index)
    if series.dtype == object:
        values: Any = _moved_objects(series.to_numpy(), zone)
    else:
        values = _wall(pd.DatetimeIndex(series), zone)
    out = pd.Series(values, index=index, name=series.name)
    out.attrs = dict(series.attrs)
    return out


def _moved_frame(frame: pd.DataFrame, zone: str) -> pd.DataFrame:
    timed = [place for place in range(frame.shape[1]) if _timed(frame.iloc[:, place])]
    index = _moved(frame.index, zone)
    if not timed and index is frame.index:
        return frame
    out = frame.copy(deep=False)
    out.index = index
    for place in timed:
        out.isetitem(place, _moved_series(frame.iloc[:, place], zone).array)
    return out


def _moved(value: Any, zone: str) -> Any:
    if isinstance(value, pd.DataFrame):
        return _moved_frame(value, zone)
    if isinstance(value, pd.Series):
        return _moved_series(value, zone)
    if isinstance(value, pd.DatetimeIndex):
        return _wall(value, zone)
    if isinstance(value, pd.Index):
        return value
    if _is_instant(value):
        moved = _wall(pd.Timestamp(value), zone)
        return moved.to_datetime64() if isinstance(value, np.datetime64) else moved
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "M":
            return _wall(pd.DatetimeIndex(value), zone).to_numpy()
        if value.dtype == object and _holds_instants(value):
            return _moved_objects(value, zone)
        return value
    if isinstance(value, dict):
        return _same_or(value, {k: _moved(v, zone) for k, v in value.items()})
    if isinstance(value, list):
        return _same_or(value, [_moved(v, zone) for v in value])
    if isinstance(value, tuple):
        items = [_moved(v, zone) for v in value]
        if all(a is b for a, b in zip(items, value)):
            return value
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        changes = {
            f.name: moved
            for f in dataclasses.fields(value)
            if f.init
            and (moved := _moved(getattr(value, f.name), zone))
            is not getattr(value, f.name)
        }
        return dataclasses.replace(value, **changes) if changes else value
    return value


def _same_or(old: Any, new: Any) -> Any:
    """*old* when *new* holds the very same items, else *new*."""
    old_items = old.values() if isinstance(old, dict) else old
    new_items = new.values() if isinstance(new, dict) else new
    same = all(a is b for a, b in zip(old_items, new_items))
    return old if same else new
