"""Every face draws on the run's clock and names the run's unit.

Each coordinate ``(concept, level, backend)`` of
:data:`~ob_analytics.visualization._concepts.PLOTS` is drawn twice from one
payload of the bundled sample: once as it is, in UTC and "instrument units",
and once with a session time zone and a unit name.  The second figure must:

* label each time axis with the zone, and write "UTC" nowhere;
* hold every time of the first figure moved by the zone's offset from UTC, so
  no mark, line, span or axis limit is left on the UTC clock;
* write the unit name where the first figure wrote "instrument units".
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from ob_analytics.display import display_result
from ob_analytics.pipeline import PipelineResult
from ob_analytics.protocols import Level
from ob_analytics.visualization import _concepts, plot
from ob_analytics.visualization._labels import SIZE_UNIT, plot_words
from ob_analytics.visualization.gallery import PlotSpec, build_gallery_model
from tests.test_every_face import (
    _EXTRA_SPECS,
    Coordinate,
    Faces,
    _coordinates,
    _figure_text,
)

ZONE = "America/New_York"
UNIT = "BTC"

_ISO_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")


@pytest.fixture(scope="module")
def zoned(bundled_sample_result: PipelineResult) -> Faces:
    run = dataclasses.replace(bundled_sample_result, session_tz=ZONE)
    model = build_gallery_model(run)
    specs: dict[tuple[str, Level | None], PlotSpec] = {
        (concept.key, level): spec
        for concept in model.concepts
        for level, spec in concept.variants.items()
    }
    specs.update({(spec.plot_name, None): spec for spec in model.analytics})
    display = display_result(run)
    levels = {(key, level) for key, level, _ in _concepts.PLOTS}
    for key, level in levels - specs.keys():
        if key in _EXTRA_SPECS:
            specs[key, level] = _EXTRA_SPECS[key](display)
    return Faces(display, specs)


def _offset(faces: Faces) -> pd.Timedelta:
    start = faces.display.trades["timestamp"].min()
    return pd.Timedelta(start.tz_convert(ZONE).utcoffset())


def _is_matplotlib(fig: Any) -> bool:
    from matplotlib.figure import Figure

    return isinstance(fig, Figure)


def _labels(fig: Any) -> list[str]:
    if _is_matplotlib(fig):
        found = [
            label for ax in fig.axes for label in (ax.get_xlabel(), ax.get_ylabel())
        ]
    elif hasattr(fig, "layout"):
        found = []

        def titles(node: Any) -> None:
            if isinstance(node, dict):
                title = node.get("title")
                if isinstance(title, dict) and isinstance(title.get("text"), str):
                    found.append(title["text"])
                for value in node.values():
                    titles(value)
            elif isinstance(node, list | tuple):
                for value in node:
                    titles(value)

        drawn = fig.to_plotly_json()
        titles(drawn["data"])
        titles(
            [
                part
                for name, part in drawn["layout"].items()
                if name.startswith(("xaxis", "yaxis", "coloraxis"))
            ]
        )
    else:
        from bokeh.models import Axis, ColorBar

        found = [a.axis_label for a in fig.select({"type": Axis})]
        found += [bar.title for bar in fig.select({"type": ColorBar})]
    return [str(label) for label in found if label]


def _as_time(value: Any) -> pd.Timestamp | None:
    if isinstance(value, str):
        if not _ISO_TIME.match(value):
            return None
        value = pd.Timestamp(value)
    elif isinstance(value, np.datetime64):
        value = pd.Timestamp(value)
    if not isinstance(value, pd.Timestamp) and hasattr(value, "isoformat"):
        try:
            value = pd.Timestamp(value)
        except (TypeError, ValueError):
            return None
    if not isinstance(value, pd.Timestamp) or value is pd.NaT:
        return None
    return value.tz_localize(None) if value.tzinfo is not None else value


def _times_in(node: Any, found: list[pd.Timestamp]) -> None:
    if isinstance(node, dict):
        for value in node.values():
            _times_in(value, found)
    elif isinstance(node, list | tuple):
        for value in node:
            _times_in(value, found)
    elif isinstance(node, pd.Series | pd.Index):
        _times_in(node.to_numpy(), found)
    elif isinstance(node, np.ndarray):
        if node.dtype.kind == "M":
            found.extend(pd.Timestamp(v) for v in node.ravel() if not pd.isna(v))
        elif node.dtype == object:
            for value in node.ravel():
                _times_in(value, found)
    else:
        time = _as_time(node)
        if time is not None:
            found.append(time)


def _times(fig: Any) -> list[pd.Timestamp]:
    """Every time *fig* holds."""
    found: list[pd.Timestamp] = []
    if _is_matplotlib(fig):
        import matplotlib.dates as mdates

        for ax in fig.axes:
            if not isinstance(
                ax.xaxis.get_major_formatter(), mdates.ConciseDateFormatter
            ):
                continue
            limits = [*ax.get_xlim(), ax.dataLim.x0, ax.dataLim.x1]
            found.extend(
                pd.Timestamp(mdates.num2date(v)).tz_localize(None)
                for v in limits
                if np.isfinite(v)
            )
    elif hasattr(fig, "layout"):
        _times_in(fig.to_plotly_json(), found)
        for frame in fig.frames:
            _times_in(frame.to_plotly_json(), found)
    else:
        from bokeh.models import ColumnDataSource, Model

        for source in fig.select({"type": ColumnDataSource}):
            _times_in(dict(source.data), found)
        for model in fig.select({"type": Model}):
            if isinstance(model, ColumnDataSource):
                continue
            _times_in(
                list(model.properties_with_values(include_defaults=False).values()),
                found,
            )
    return found


@pytest.mark.parametrize("coordinate", _coordinates())
def test_face_draws_on_the_session_clock_in_the_run_unit(
    zoned: Faces, coordinate: Coordinate
) -> None:
    key, level, backend = coordinate
    if backend != "matplotlib":
        pytest.importorskip(backend)
    in_utc = plot(key, level, backend=backend, **zoned.payload(key, level))
    with plot_words(ZONE, UNIT):
        payload = zoned.payload(key, level)
    local = plot(
        key, level, backend=backend, session_tz=ZONE, size_unit=UNIT, **payload
    )

    renamed = sorted(
        label.replace("(UTC)", f"({ZONE})").replace(SIZE_UNIT, UNIT)
        for label in _labels(in_utc)
    )
    local_labels = sorted(_labels(local))
    assert local_labels == renamed
    shown = " ".join([*local_labels, _figure_text(local)])
    assert "UTC" not in shown
    assert SIZE_UNIT not in shown

    offset = _offset(zoned)
    utc_times, local_times = sorted(_times(in_utc)), sorted(_times(local))
    assert len(utc_times) == len(local_times)
    late = [
        (before, after)
        for before, after in zip(utc_times, local_times, strict=True)
        if abs((after - before) - offset) > pd.Timedelta(milliseconds=1)
    ]
    assert not late, f"{len(late)} of {len(utc_times)} times not moved: {late[:3]}"
