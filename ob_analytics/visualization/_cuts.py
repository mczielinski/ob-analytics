"""The arithmetic of a time axis that leaves out the spans with no data.

Every backend takes the spans from
:func:`~ob_analytics.visualization._labels.time_cuts` and draws them its own
way.  The parts that do not depend on a backend are here: the place of a time
on such an axis, and the runs of image columns between the spans.  The times
are plain numbers in any one unit, so a backend passes its own (Matplotlib
date numbers, milliseconds).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ob_analytics.visualization._labels import time_cuts

CUT_GUTTER = 0.02
"""The width a time axis gives a span it leaves out, as a share of the time it shows."""

CUT_TICK_ROOM = 0.05
"""The least room between two time ticks next to a cut, as a share of the axis."""


def cuts_in_ms() -> np.ndarray:
    """The spans the time axis leaves out, in milliseconds, one row each."""
    spans = [
        (start.value / 1e6, end.value / 1e6)
        for start, end in time_cuts()
        if end > start
    ]
    return np.array(sorted(spans), dtype=np.float64).reshape(-1, 2)


def cuts_within(cuts: np.ndarray, low: float, high: float) -> np.ndarray:
    """The rows of *cuts* that have time between *low* and *high* in them."""
    return cuts[(cuts[:, 1] > low) & (cuts[:, 0] < high)]


def closed_time(cuts: np.ndarray, low: float, high: float) -> float:
    """The time between *low* and *high* that lies inside *cuts*."""
    inside = np.clip(cuts[:, 1], low, high) - np.clip(cuts[:, 0], low, high)
    return float(inside.sum())


class CutTime:
    """A time axis that gives each span with no data a narrow gutter.

    The time outside the spans keeps its scale.  Each span is drawn *gutter*
    wide, whatever its length, so the plot shows where the time was left out
    without giving it room.  ``knots`` holds the ends of the spans as times
    and ``places`` the same ends as places on the axis; a place between two
    of them is on the straight line between them.
    """

    def __init__(self, cuts: np.ndarray, gutter: float) -> None:
        self.cuts = cuts
        drawn = np.empty(cuts.size)
        drawn[0] = cuts[0, 0]
        for i in range(len(cuts)):
            if i:
                drawn[2 * i] = drawn[2 * i - 1] + cuts[i, 0] - cuts[i - 1, 1]
            drawn[2 * i + 1] = drawn[2 * i] + gutter
        self.knots, self.places = cuts.ravel(), drawn

    def forward(self, time: Any) -> np.ndarray:
        """The place on the axis of each of *time*."""
        return self._mapped(time, self.knots, self.places)

    def inverse(self, place: Any) -> np.ndarray:
        """The time at each *place* on the axis."""
        return self._mapped(place, self.places, self.knots)

    @staticmethod
    def _mapped(values: Any, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        out = np.interp(values, source, target)
        out = np.where(values < source[0], target[0] + values - source[0], out)
        return np.where(values > source[-1], target[-1] + values - source[-1], out)

    def closed(self, low: float, high: float) -> float:
        """The time between *low* and *high* that lies inside the spans."""
        return closed_time(self.cuts, low, high)


def columns_between_cuts(edges: np.ndarray, cuts: np.ndarray) -> list[tuple[int, int]]:
    """The runs of image columns between the spans the time axis leaves out.

    An image is drawn straight between its two ends, so one image over a
    span that the axis leaves out would be squeezed as a whole and its
    columns would not line up with the times of the other marks.  Each run
    of columns between two spans is drawn as an image of its own.  *edges*
    are the time edges of the columns, in the unit of *cuts*.  Returns
    ``(first, last)`` pairs, the last column not included; a column whose
    middle is inside a span is in no run.
    """
    middle = (edges[:-1] + edges[1:]) / 2
    shown = ~((middle[:, None] > cuts[:, 0]) & (middle[:, None] < cuts[:, 1])).any(
        axis=1
    )
    turns = np.flatnonzero(np.diff(np.r_[False, shown, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(turns[::2], turns[1::2])]
