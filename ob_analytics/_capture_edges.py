"""The rows a capture wrote at its two ends: the opening book and the close.

A live capture starts by writing the venue's opening book, one ``created`` row
per resting order, all at one instant.  It stops by writing a ``deleted`` row
for every order still open, all at its last instant.  Neither is market
activity: nobody placed or removed those orders at those instants.

A capture file with an ``origin`` column says which rows these are
(``snapshot`` and ``shutdown``).  A table with no such column (a capture made
before the column existed, or a venue file that starts with a book snapshot)
is read by its shape, under rules strict enough that ordinary trading does not
meet them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ob_analytics.schemas import ORIGIN_COLUMN, SHUTDOWN_ORIGIN, SNAPSHOT_ORIGIN

OPENING_BOOK_RATIO: int = 10
"""How many times more new orders the opening instant must hold than any other.

Used only for a table with no ``origin`` column.  The busiest instant of
ordinary trading holds tens of new orders; an opening book holds hundreds or
thousands.
"""


def _marked(events: pd.DataFrame, origin: str) -> np.ndarray:
    return events[ORIGIN_COLUMN].eq(origin).fillna(False).to_numpy(dtype=bool)


def _no_fill(events: pd.DataFrame) -> np.ndarray:
    if "fill" not in events.columns:
        return np.ones(len(events), dtype=bool)
    return ~(events["fill"].to_numpy(dtype=np.float64) > 0)


def closing_rows(events: pd.DataFrame) -> np.ndarray:
    """Mark the ``deleted`` rows a capture wrote for orders still open when it stopped.

    With an ``origin`` column these are the ``deleted`` rows marked
    ``shutdown``.

    Without one, they are the rows at the table's last timestamp, when all of
    the following hold: there are two or more of them, every one is a
    ``deleted`` row with no fill, and after them no order placed in the table
    is left open.  A venue's own stream does not end like that: its last
    instant holds one or two messages and leaves a book behind.

    Parameters
    ----------
    events : pandas.DataFrame
        Order events with ``id``, ``timestamp``, ``action`` and ``volume``;
        ``fill`` and ``origin`` are read when present.

    Returns
    -------
    numpy.ndarray
        One boolean per row of *events*.
    """
    deleted = events["action"].astype(str).to_numpy() == "deleted"
    if ORIGIN_COLUMN in events.columns:
        return deleted & _marked(events, SHUTDOWN_ORIGIN)

    none = np.zeros(len(events), dtype=bool)
    if events.empty:
        return none
    timestamp = events["timestamp"]
    at_end = (timestamp == timestamp.max()).to_numpy(dtype=bool)
    if at_end.sum() < 2 or not (deleted & _no_fill(events))[at_end].all():
        return none
    created = events["action"].astype(str).to_numpy() == "created"
    ends = deleted | (~created & (events["volume"].to_numpy() <= 0))
    order_id = events["id"].to_numpy()
    if not np.isin(order_id[created], order_id[ends]).all():
        return none
    return at_end


def opening_rows(events: pd.DataFrame) -> np.ndarray:
    """Mark the ``created`` rows that are a capture's opening book.

    With an ``origin`` column these are the ``created`` rows marked
    ``snapshot``.

    Without one, they are the ``created`` rows with no fill at the instant
    that holds the most of them, when that instant holds at least
    :data:`OPENING_BOOK_RATIO` times as many as any other instant.

    Parameters
    ----------
    events : pandas.DataFrame
        Order events with ``timestamp`` and ``action``; ``fill`` and
        ``origin`` are read when present.

    Returns
    -------
    numpy.ndarray
        One boolean per row of *events*.
    """
    created = events["action"].astype(str).to_numpy() == "created"
    if ORIGIN_COLUMN in events.columns:
        return created & _marked(events, SNAPSHOT_ORIGIN)

    placed = created & _no_fill(events)
    per_instant = events["timestamp"][placed].value_counts()
    if per_instant.empty:
        return np.zeros(len(events), dtype=bool)
    most = int(per_instant.iloc[0])
    next_most = int(per_instant.iloc[1]) if len(per_instant) > 1 else 1
    if most < OPENING_BOOK_RATIO * next_most:
        return np.zeros(len(events), dtype=bool)
    return placed & (events["timestamp"] == per_instant.index[0]).to_numpy(dtype=bool)
