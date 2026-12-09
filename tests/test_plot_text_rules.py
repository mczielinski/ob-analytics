"""Every face writes its title, labels, numbers and time the same way.

Each coordinate ``(concept, level, backend)`` of
:data:`~ob_analytics.visualization._concepts.PLOTS` is drawn from the bundled
sample, as :mod:`tests.test_every_face` draws it, and its text is read back:

* the figure shows the face's one title
  (:func:`~ob_analytics.visualization._concepts.face_title`); the generic
  time series face takes its title from the caller;
* an axis that draws time is labelled
  :data:`~ob_analytics.visualization._labels.TIME_AXIS_LABEL`, which names
  the zone;
* an axis label starts with a capital letter, and a label that names a size,
  volume or liquidity names its unit;
* a tick label is a number written in full: no power of ten, no ``1e6`` and no
  offset in a corner of the axis.
"""

from __future__ import annotations

import re
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import pandas as pd
import pytest

from ob_analytics.visualization import plot
from ob_analytics.visualization._concepts import face_title
from ob_analytics.visualization._labels import SIZE_UNIT, TIME_AXIS_LABEL
from tests import test_every_face
from tests.test_every_face import (
    Coordinate,
    Faces,
    _coordinates,
    _figure_text,
)

faces = test_every_face.faces

_SIZE = re.compile(r"\b(size|volume|liquidity)\b", re.IGNORECASE)
_POWER_OF_TEN = re.compile(r"\de[+-]?\d|10\^|\$|×")

_TITLED_BY_THE_CALLER = {"time_series"}

_SIZE_WORD_NOT_A_SIZE_AXIS = (
    "per unit of",
    "share of",
    "Size bucket",
)


def _is_matplotlib(fig: Any) -> bool:
    from matplotlib.figure import Figure

    return isinstance(fig, Figure)


def _is_time_value(value: Any) -> bool:
    return isinstance(value, pd.Timestamp | pd.DatetimeIndex) or (
        hasattr(value, "dtype") and str(value.dtype).startswith("datetime")
    )


def _plotly_axis_names(fig: Any) -> list[str]:
    return [
        name
        for name in fig.layout.to_plotly_json()
        if name.startswith(("xaxis", "yaxis"))
    ]


def _plotly_draws_time(fig: Any, name: str) -> bool:
    letter = name[0]
    ref = letter + name.removeprefix(f"{letter}axis")
    for trace in fig.data:
        if (getattr(trace, f"{letter}axis", None) or letter) != ref:
            continue
        values = getattr(trace, letter, None)
        if values is None or len(values) == 0:
            continue
        first = values[0]
        if isinstance(first, pd.Timestamp) or _is_time_value(values):
            return True
        if hasattr(first, "year") and hasattr(first, "hour"):
            return True
    return False


def _labels(fig: Any) -> list[tuple[str, bool]]:
    """Each axis label of *fig*, with whether the axis draws time."""
    if _is_matplotlib(fig):
        found = []
        for ax in fig.axes:
            time = isinstance(ax.xaxis.get_major_locator(), mdates.DateLocator)
            found.append((ax.get_xlabel(), time))
            found.append((ax.get_ylabel(), False))
        return found
    if hasattr(fig, "layout"):
        return [
            (
                fig.layout[name].title.text or "",
                fig.layout[name].type == "date" or _plotly_draws_time(fig, name),
            )
            for name in _plotly_axis_names(fig)
        ]
    from bokeh.models import Axis, DatetimeAxis

    return [
        (axis.axis_label or "", isinstance(axis, DatetimeAxis))
        for axis in fig.select({"type": Axis})
    ]


def _tick_problems(fig: Any) -> list[str]:
    """Each tick label or axis setting of *fig* that is not a number in full."""
    if _is_matplotlib(fig):
        fig.canvas.draw()
        problems = []
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                if isinstance(axis.get_major_locator(), mdates.DateLocator):
                    continue
                texts = [t.get_text() for t in axis.get_ticklabels(which="both")]
                texts.append(axis.get_offset_text().get_text())
                problems += [t for t in texts if _POWER_OF_TEN.search(t)]
        return problems
    if hasattr(fig, "layout"):
        problems = []
        for name in _plotly_axis_names(fig):
            axis = fig.layout[name]
            if axis.type in ("date", "category", "multicategory"):
                continue
            if _plotly_draws_time(fig, name):
                continue
            written = (
                axis.tickformat
                or axis.ticktext is not None
                or axis.exponentformat == "none"
            )
            if not written:
                problems.append(f"{name} keeps Plotly's default numbers")
        return problems
    from bokeh.models import BasicTickFormatter, LinearAxis, LogAxis, LogTickFormatter

    return [
        f"{type(axis).__name__} keeps Bokeh's default numbers"
        for axis in fig.select({"type": (LinearAxis, LogAxis)})
        if type(axis) in (LinearAxis, LogAxis)
        and type(axis.formatter) in (BasicTickFormatter, LogTickFormatter)
    ]


@pytest.mark.parametrize("coordinate", _coordinates())
def test_face_follows_the_text_rules(
    faces: Faces,
    coordinate: Coordinate,
) -> None:
    key, level, backend = coordinate
    if backend != "matplotlib":
        pytest.importorskip(backend)
    fig = plot(key, level, backend=backend, **faces.payload(key, level))

    if key not in _TITLED_BY_THE_CALLER:
        assert face_title(key) in _figure_text(fig), f"no title on {backend}"

    for label, draws_time in _labels(fig):
        if draws_time:
            assert label in ("", TIME_AXIS_LABEL), f"time axis reads {label!r}"
        if not label:
            continue
        assert label.strip().lower() != "time", "a time axis that names no zone"
        assert label[0] == label[0].upper(), f"{label!r} starts in lower case"
        names_a_size = _SIZE.search(label) and not any(
            words in label for words in _SIZE_WORD_NOT_A_SIZE_AXIS
        )
        if names_a_size:
            assert SIZE_UNIT in label, f"{label!r} names a size and no unit"

    assert _tick_problems(fig) == []
