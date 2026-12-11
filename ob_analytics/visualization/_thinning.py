"""Thinning: keep only the rows a plot needs to draw a long series.

A plot is about :data:`SERIES_BINS` pixel columns wide, so a series of a
million rows draws the same picture from a few thousand of them.  Each
function here keeps the rows that hold what shows in a column: its first,
last, lowest and highest values, or its largest marker.

:func:`long_gaps` and :func:`break_at_gaps` do the opposite for a stretch
of time with no rows: they add a blank row there, so a line is not drawn
through time the data does not cover.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import pandas as pd

from ob_analytics.exceptions import ConfigError

SERIES_BINS = 1000


@dataclass(frozen=True)
class Thinned:
    """A payload whose data was thinned: *shown* of *total* rows kept.

    *kind* says which rule kept them: ``"lines"`` for :func:`thin_positions`
    over *bins* time bins, ``"points"`` for :func:`thin_points`,
    ``"ranks"`` for a queue grid
    cut to the ranks nearest the front, and ``"steps"`` for a grid whose time
    steps were joined in groups, each showing its value furthest from zero.
    *what* names the rows in the
    note, such as ``"trades"``.  *also* holds the other parts of the payload
    that were thinned (see :func:`join_thinned`).
    """

    shown: int
    total: int
    bins: int
    kind: Literal["lines", "points", "ranks", "steps"] = "lines"
    what: str = "rows"
    also: tuple[Thinned, ...] = ()

    @property
    def note(self) -> str:
        """The sentences for the card under the plot, one part after another."""
        return " ".join([self._own_note(), *(part.note for part in self.also)])

    def _own_note(self) -> str:
        shown = f"The plot shows {self.shown:,} of {self.total:,} {self.what}."
        if self.kind == "points":
            return (
                f"{shown} Where several {self.what} fall on the same spot of "
                "the screen, it shows the largest one."
            )
        if self.kind == "ranks":
            return f"{shown} The ranks further from the front are left out."
        if self.kind == "steps":
            return (
                f"{shown} Each one shows the value furthest from zero among the "
                "steps it stands for, so every spike is still drawn."
            )
        return (
            f"{shown} Each of {self.bins:,} time steps keeps its first, last, "
            "lowest and highest value, so every spike is still drawn."
        )


def join_thinned(*parts: Thinned | None) -> Thinned | None:
    """One :class:`Thinned` for a payload that thinned several parts.

    The first part that was thinned gives the counts, and the card's note
    says every part.  ``None`` when no part was thinned.
    """
    thinned = [part for part in parts if part is not None]
    if not thinned:
        return None
    first, *rest = thinned
    return replace(first, also=(*first.also, *rest))


def thin_positions(
    timestamp: pd.Series | pd.DatetimeIndex | np.ndarray,
    *series: pd.Series | np.ndarray,
    bins: int | None = SERIES_BINS,
) -> np.ndarray | None:
    """The row positions a plot *bins* columns wide needs to draw *series*.

    Splits the time span of *timestamp* into *bins* equal bins.  In each bin
    it keeps the first and the last row, and the rows that hold the lowest
    and the highest value of each of *series*.  A line through the kept rows
    has the same lowest and highest value in every bin as a line through all
    the rows, so every spike is still drawn.  It also keeps the rows where a
    series starts or stops having values, so the gaps in a line stay where
    they are.

    Returns the positions in increasing order, or ``None`` when there is
    nothing to thin: *bins* is ``None``, there are no more than four rows
    per bin, the times are not in order, or they span no time.
    """
    n = len(timestamp)
    if bins is None or n <= 4 * bins:
        return None
    t = pd.DatetimeIndex(timestamp).asi8
    span = t[-1] - t[0]
    if span <= 0 or (np.diff(t) < 0).any():
        return None
    b = np.minimum(((t - t[0]) / span * bins).astype(np.int64), bins - 1)
    starts = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    keep = np.zeros(n, dtype=bool)
    keep[starts] = True
    keep[np.r_[starts[1:] - 1, n - 1]] = True
    for values in series:
        v = np.asarray(values, dtype=float)
        if len(v) != n:
            raise ConfigError("Each series must have one value per timestamp.")
        missing = np.isnan(v)
        if missing.all():
            continue
        for key in (np.where(missing, np.inf, v), np.where(missing, np.inf, -v)):
            keep[np.lexsort((key, b))[starts]] = True
        edges = np.flatnonzero(missing[1:] != missing[:-1])
        keep[edges] = True
        keep[edges + 1] = True
    return np.flatnonzero(keep)


def thin_payload(payload: dict[str, Any], bins: int | None) -> dict[str, Any]:
    """Thin every series of *payload* that runs along ``payload["timestamp"]``.

    A series is a NumPy array or a pandas Series with one value per
    timestamp.  The lowest and highest values are kept by
    :func:`thin_positions` over all the numeric series at once, so the
    series stay aligned.  The payload gains ``"thinned"``: a
    :class:`Thinned`, or ``None`` when nothing was thinned.
    """
    timestamp = payload["timestamp"]
    n = len(timestamp)
    keys = [
        key
        for key, value in payload.items()
        if key != "timestamp"
        and isinstance(value, pd.Series | np.ndarray)
        and value.ndim == 1
        and len(value) == n
    ]
    numeric = [
        pd.Series(payload[k]).to_numpy(dtype=float, na_value=np.nan)
        for k in keys
        if pd.api.types.is_numeric_dtype(payload[k])
    ]
    keep = thin_positions(timestamp, *numeric, bins=bins)
    if keep is None or bins is None:
        return {**payload, "thinned": None}
    out = dict(payload)
    for key in ("timestamp", *keys):
        value = payload[key]
        out[key] = (
            value.iloc[keep].reset_index(drop=True)
            if isinstance(value, pd.Series)
            else value[keep]
        )
    out["thinned"] = Thinned(len(keep), n, bins)
    return out


def thin_frame(
    df: pd.DataFrame,
    time_col: str,
    columns: list[str],
    bins: int | None,
    *,
    what: str = "rows",
) -> tuple[pd.DataFrame, Thinned | None]:
    """Thin the rows of *df* by :func:`thin_positions` over *columns*.

    Columns of *columns* that *df* does not have are skipped.  *what* names
    the rows in the note.
    """
    present = [c for c in columns if c in df.columns]
    keep = thin_positions(df[time_col], *(df[c] for c in present), bins=bins)
    if keep is None or bins is None:
        return df, None
    return df.iloc[keep], Thinned(len(keep), len(df), bins, what=what)


def thin_points(
    df: pd.DataFrame,
    *,
    y: str,
    by: list[str],
    size: str,
    bins: int | None = SERIES_BINS,
    rows: int = 300,
    x: str = "timestamp",
    x_end: str | None = None,
    log_y: bool = False,
    what: str = "events",
) -> tuple[pd.DataFrame, Thinned | None]:
    """Keep one point of *df* per spot of the screen: the one with the largest *size*.

    The plot's *x* axis (by default ``timestamp``) is split into *bins*
    columns and the *y* axis into *rows* rows.  With *log_y*, the rows are
    cut on the log of *y*, as a log axis draws them, and a *y* at or below
    zero has no row.  In each cell, for each
    group of *by*, only the row with the largest *size* is kept, so the
    largest marker still shows.  Returns *df* unchanged and ``None`` when
    there are no more rows than *bins*, or *bins* is ``None``.

    With *x_end*, each row is a span from *x* to *x_end* at *y*.  A span's
    cell is then its row and the columns where it starts and ends, so of the
    spans that cover the same spots of the screen only the one with the
    largest *size* is kept.  *what* names the rows in the note.
    """
    if bins is None or len(df) <= bins:
        return df, None
    ends = [x] if x_end is None else [x, x_end]
    times = np.column_stack([_axis_values(df[c]) for c in ends])
    columns = _screen_cells(times.ravel(), bins).reshape(times.shape)
    v = df[y].to_numpy(dtype=float)
    if log_y:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(v > 0, np.log10(v), np.nan)

    cell_columns = [f"_col{i}" for i in range(len(ends))]
    cells = df.reset_index(drop=True).assign(
        **dict(zip(cell_columns, columns.T, strict=True)),
        _row=_screen_cells(v, rows),
    )
    keep = np.sort(
        cells.sort_values(size, ascending=False, kind="stable")
        .drop_duplicates([*by, *cell_columns, "_row"])
        .index.to_numpy()
    )
    if len(keep) == len(df):
        return df, None
    return df.iloc[keep], Thinned(len(keep), len(df), bins, kind="points", what=what)


def _axis_values(values: pd.Series) -> np.ndarray:
    """*values* as floats along a plot axis: nanoseconds for times, ``NaN`` where missing."""
    if pd.api.types.is_datetime64_any_dtype(values):
        ns = pd.DatetimeIndex(values).asi8.astype(float)
        return np.where(values.isna().to_numpy(), np.nan, ns)
    return values.to_numpy(dtype=float)


def _screen_cells(values: np.ndarray, count: int) -> np.ndarray:
    """The cell, from 0 to *count* - 1, of each of *values* on an axis that spans them.

    A missing value gets cell -1.
    """
    cells = np.full(len(values), -1, dtype=np.int64)
    present = ~np.isnan(values)
    if not present.any():
        return cells
    lo, hi = values[present].min(), values[present].max()
    if hi > lo:
        cells[present] = np.minimum(
            ((values[present] - lo) / (hi - lo) * count).astype(np.int64), count - 1
        )
    else:
        cells[present] = 0
    return cells


STRIP_COLUMNS = 4000


def step_envelope(
    x: np.ndarray,
    above: np.ndarray,
    below: np.ndarray,
    columns: int = STRIP_COLUMNS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce a stepped strip split at zero to its extremes per time column.

    *above* (``>= 0``) and *below* (``<= 0``) are stepped series over sorted
    *x* (``step="post"``).  The result has *columns* equal time columns; in
    each, *above* holds the highest and *below* the lowest of the steps that
    show in that column, which is what a full-resolution fill paints there.
    A column shows the step in force at its left edge, every step that
    starts inside it, and the first step of the next column.  A strip of up
    to *columns* steps comes back unchanged.  :data:`STRIP_COLUMNS` is well
    above the pixel width of a saved figure.
    """
    if len(x) <= columns or not x[-1] > x[0]:
        return x, above, below
    edges = np.linspace(x[0], x[-1], columns + 1)
    first = np.searchsorted(x, edges[:-1], side="right") - 1
    nxt = np.append(first[1:], first[-1])
    top = np.maximum(np.maximum.reduceat(above, first), above[nxt])
    bottom = np.minimum(np.minimum.reduceat(below, first), below[nxt])
    return edges, np.append(top, top[-1]), np.append(bottom, bottom[-1])


GAP_STEPS = 1000
"""The number of time steps :func:`long_gaps` splits a series' span into."""

GAP_QUANTILE = 0.75
"""The share of a series' gaps that are no longer than its usual gap."""

GAP_FACTOR = 10
"""How many times the usual gap a gap must exceed for :func:`long_gaps` to
call it long."""

GAP_MIN_SHARE = 0.02
"""The share of a series' span a gap must exceed for :func:`long_gaps` to
call it long."""

GAP_MIN_TIME = pd.Timedelta(minutes=5)
"""The time a gap must exceed for :func:`long_gaps` to call it long."""


def long_gaps(
    timestamp: pd.Series | pd.DatetimeIndex | np.ndarray,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The gaps between the times of *timestamp* that are much longer than the usual one.

    A market that closes for the night, or a capture that stopped and
    started again, leaves a stretch of time with no sample.  A line drawn
    through it shows values the data does not hold.  This finds those
    stretches, so that a face can break its line there
    (:func:`break_at_gaps`).

    The rule is the same for every face:

    1. The span from the first to the last time is split into
       :data:`GAP_STEPS` equal time steps, about one per pixel column of a
       plot.  Samples in the same step count as one, since a gap inside a
       step cannot be seen.
    2. The usual gap is the gap, from one step that holds a sample to the
       next one that does, that three of every four such gaps are no longer
       than (:data:`GAP_QUANTILE`).  It is never less than one step.
    3. A gap between two samples is long when it is more than
       :data:`GAP_FACTOR` times the usual gap, more than
       :data:`GAP_MIN_SHARE` of the span and more than :data:`GAP_MIN_TIME`.

    The table of a thin book holds a row for each change, so a quote that
    stands for a minute leaves a minute with no row, and that is not a gap
    in the data.  No market closes for as short a time as
    :data:`GAP_MIN_TIME`, so a shorter gap is never a break.

    A market that trades in bursts with long quiet times between them has a
    long usual gap, so its quiet times are not breaks.  Nights between
    trading days are, on a run of one day or of a month.

    Returns one ``(start, end)`` pair per long gap, in time order: the last
    sample before the gap and the first one after it.  Missing times are
    left out.  The list is empty when the times span no time.
    """
    stamps = pd.DatetimeIndex(timestamp).dropna()
    t = np.unique(stamps.as_unit("ns").asi8)
    if len(t) < 2:
        return []
    span = t[-1] - t[0]
    step = np.minimum(((t - t[0]) / span * GAP_STEPS).astype(np.int64), GAP_STEPS - 1)
    between = np.diff(np.unique(step))
    usual = float(np.quantile(between, GAP_QUANTILE, method="lower"))
    limit = max(GAP_FACTOR * usual, GAP_MIN_SHARE * GAP_STEPS) * span / GAP_STEPS
    limit = max(limit, GAP_MIN_TIME.value)
    longer = np.flatnonzero(np.diff(t) > limit)

    def as_time(ns: int) -> pd.Timestamp:
        stamp = pd.Timestamp(ns)
        if stamps.tz is None:
            return stamp
        return stamp.tz_localize("UTC").tz_convert(stamps.tz)

    return [(as_time(t[i]), as_time(t[i + 1])) for i in longer]


def break_at_gaps(
    frame: pd.DataFrame,
    on: str = "timestamp",
    *,
    clock: pd.Series | pd.DatetimeIndex | np.ndarray | None = None,
    held: bool = False,
    window: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """*frame* with a blank row in each long gap, so a line through it breaks there.

    *frame* holds a line: one row per point, in the time order of its *on*
    column.  The line breaks at the long gaps (:func:`long_gaps`) of *clock*;
    by default that is the line's own times.  Pass the times of a fuller
    table when the line holds only some of its samples: a line with one
    point per change of a quote has no point while the quote stands, and
    that is not a gap in the data.

    In each gap the result has one blank row: the time of the last sample
    before the gap, and a missing value in every other column.  Every
    renderer breaks a line at a missing value.  Rows inside a gap are left
    out.  A gap with no row of *frame* before it gets no blank row.

    With *held*, the line is a value held until the next point, drawn as
    steps.  The last value before the gap is then repeated at the start of
    the gap and again at its end, so the line runs level up to the gap and
    starts again at the same value after it.

    With *window*, each row is a window of that length that starts at its
    time.  A window that starts inside a gap and ends after it holds the
    first samples after the gap, so it is kept and starts at the gap's end.

    Returns *frame* itself when there is no gap to break at.  Otherwise the
    rows are numbered from 0.
    """
    if frame.empty:
        return frame
    gaps = long_gaps(frame[on] if clock is None else clock)
    if not gaps:
        return frame
    times = frame[on]
    kept: list[np.ndarray] = []
    added_at: list[int] = []
    added_time: list[pd.Timestamp] = []
    blank_at: list[int] = []

    def add(position: int, time: pd.Timestamp, *, blank: bool = False) -> None:
        at = sum(len(part) for part in kept)
        added_at.append(at)
        added_time.append(time)
        if blank:
            blank_at.append(at)
        kept.append(np.array([position]))

    done = 0
    for start, end in gaps:
        before = int(times.searchsorted(start, side="right"))
        after = int(times.searchsorted(end, side="left"))
        if before < done:
            continue
        kept.append(np.arange(done, before))
        done = max(after, before)
        if before > 0:
            if held and times.iloc[before - 1] != start:
                add(before - 1, start)
            add(before - 1, start, blank=True)
            if held and (after == len(frame) or times.iloc[after] != end):
                add(before - 1, end)
        straddles = window is not None and after > before
        if straddles and times.iloc[after - 1] + window > end:
            add(after - 1, end)
    kept.append(np.arange(done, len(frame)))

    out = frame.iloc[np.concatenate(kept)].reset_index(drop=True)
    if added_at:
        stamps = out[on].copy()
        stamps.iloc[added_at] = pd.DatetimeIndex(added_time).as_unit(stamps.dt.unit)
        out[on] = stamps
    is_blank = np.zeros(len(out), dtype=bool)
    is_blank[blank_at] = True
    for column in out.columns.drop(on):
        out[column] = out[column].mask(is_blank)
    return out
