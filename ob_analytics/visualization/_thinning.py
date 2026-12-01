"""Thinning: keep only the rows a plot needs to draw a long series.

A plot is about :data:`SERIES_BINS` pixel columns wide, so a series of a
million rows draws the same picture from a few thousand of them.  Each
function here keeps the rows that hold what shows in a column: its first,
last, lowest and highest values, or its largest marker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ob_analytics.exceptions import ConfigError

SERIES_BINS = 1000


@dataclass(frozen=True)
class Thinned:
    """A payload whose series were thinned: *shown* of *total* rows kept.

    The rows were kept by :func:`thin_positions` over *bins* time bins, by
    :func:`thin_points` when *points* is true, or by :func:`thin_order_lines`
    when *orders* is true.
    """

    shown: int
    total: int
    bins: int
    points: bool = False
    orders: bool = False

    @property
    def note(self) -> str:
        """One sentence for the card under the plot."""
        if self.points:
            return (
                f"The plot shows {self.shown:,} of {self.total:,} events. "
                "Where several events fall on the same spot of the screen, "
                "it shows the largest one."
            )
        if self.orders:
            return (
                f"The lines show {self.shown:,} of {self.total:,} rows. "
                f"In each of {self.bins:,} time steps, each order keeps its "
                "lowest, highest and last rank."
            )
        return (
            f"The lines show {self.shown:,} of {self.total:,} rows. "
            f"Each of {self.bins:,} time steps keeps its first, last, lowest "
            "and highest value, so every spike is still drawn."
        )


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
    df: pd.DataFrame, time_col: str, columns: list[str], bins: int | None
) -> tuple[pd.DataFrame, Thinned | None]:
    """Thin the rows of *df* by :func:`thin_positions` over *columns*.

    Columns of *columns* that *df* does not have are skipped.
    """
    present = [c for c in columns if c in df.columns]
    keep = thin_positions(df[time_col], *(df[c] for c in present), bins=bins)
    if keep is None or bins is None:
        return df, None
    return df.iloc[keep], Thinned(len(keep), len(df), bins)


def thin_points(
    df: pd.DataFrame,
    *,
    y: str,
    by: list[str],
    size: str,
    bins: int | None = SERIES_BINS,
    rows: int = 300,
    x: str = "timestamp",
    log_y: bool = False,
) -> tuple[pd.DataFrame, Thinned | None]:
    """Keep one point of *df* per spot of the screen: the one with the largest *size*.

    The plot's *x* axis (by default ``timestamp``) is split into *bins*
    columns and the *y* axis into *rows* rows.  With *log_y*, the rows are
    cut on the log of *y*, as a log axis draws them, and a *y* at or below
    zero has no row.  In each cell, for each
    group of *by*, only the row with the largest *size* is kept, so the
    largest marker still shows.  Returns *df* unchanged and ``None`` when
    there are no more rows than *bins*, or *bins* is ``None``.
    """
    if bins is None or len(df) <= bins:
        return df, None
    if pd.api.types.is_datetime64_any_dtype(df[x]):
        u = pd.DatetimeIndex(df[x]).asi8.astype(float)
    else:
        u = df[x].to_numpy(dtype=float)
    v = df[y].to_numpy(dtype=float)
    if log_y:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(v > 0, np.log10(v), np.nan)

    cells = df.reset_index(drop=True).assign(
        _col=_screen_cells(u, bins), _row=_screen_cells(v, rows)
    )
    keep = np.sort(
        cells.sort_values(size, ascending=False, kind="stable")
        .drop_duplicates([*by, "_col", "_row"])
        .index.to_numpy()
    )
    if len(keep) == len(df):
        return df, None
    return df.iloc[keep], Thinned(len(keep), len(df), bins, points=True)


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


def thin_order_lines(
    df: pd.DataFrame,
    *,
    y: str,
    order: str = "id",
    bins: int | None = SERIES_BINS,
) -> tuple[pd.DataFrame, Thinned | None]:
    """Thin the rows of *df* that draw one line per *order* along ``timestamp``.

    The time span of *df* is split into *bins* columns.  In each column,
    each order keeps the row with its lowest and the row with its highest
    *y*: a line through the kept rows covers the same span of *y* in every
    column as a line through all the rows.  Of rows with the same *y*, the
    latest is kept.  Each order also keeps its last row in each column, so
    its line leaves the column at the right *y* and ends where it ends.
    The rows stay in their order.

    Returns *df* unchanged and ``None`` when there are no more rows than
    *bins*, *bins* is ``None``, or no row can be dropped.
    """
    n = len(df)
    if bins is None or n <= bins:
        return df, None
    col = _screen_cells(pd.DatetimeIndex(df["timestamp"]).asi8.astype(float), bins)
    code = pd.factorize(df[order])[0]
    v = df[y].to_numpy(dtype=float)
    pos = np.arange(n)
    keep = np.zeros(n, dtype=bool)
    for key in (v, -v, np.zeros(n)):
        o = np.lexsort((-pos, key, col, code))
        c, k = code[o], col[o]
        keep[o[np.r_[True, (c[1:] != c[:-1]) | (k[1:] != k[:-1])]]] = True
    if keep.all():
        return df, None
    kept = np.flatnonzero(keep)
    return df.iloc[kept], Thinned(len(kept), n, bins, orders=True)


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
