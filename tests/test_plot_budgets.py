"""Every plot face keeps to its point budget on a long day (#582).

The page-size test in ``test_plot_thinning.py`` runs on the bundled sample,
which has 284 trades.  This module draws every face of the concept table on
a generated day of about 500,000 trades and two million events, one face at
a time, and checks the Plotly figure against the face's declared budget.

The day takes about 30 seconds to generate and run through the pipeline, and
the module peaks at about 5 GB.  Deselect it with ``-m "not long_day"``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ob_analytics.protocols import Level
from ob_analytics.visualization import _concepts
from ob_analytics.visualization._thinning import Thinned

pytestmark = pytest.mark.long_day

_PAGE_BASE_BYTES = 512 * 1024
_PAGE_BYTES_PER_POINT = 48

pytest.importorskip("plotly")

_THINNED_ON_A_LONG_DAY = {
    ("trade_tape", Level.L2),
    ("trade_tape", Level.L3),
    ("depth_heatmap", Level.L2),
    ("order_activity", Level.L2),
    ("order_activity", Level.L3),
    ("queue_position", Level.L3),
    ("liquidity_at_touch", Level.L2),
    ("price_view", Level.L2),
    ("cumulative_signed_volume", Level.L2),
    ("hidden_executions", Level.L3),
    ("time_series", None),
    ("l1_ticker", None),
    ("book_signals", None),
    ("transaction_costs", None),
    ("trade_imbalance_by_window", None),
    ("trading_halts", None),
}

_FACES = [
    pytest.param(entry.key, level, id=f"{entry.key}-{level.name if level else 'any'}")
    for entry in _concepts.CONCEPTS
    for level in entry.faces
]


@pytest.fixture(scope="module")
def long_day() -> Any:
    from ob_analytics import Pipeline
    from ob_analytics.synth import SynthLoader, SynthTradeReader, generate_session

    session = generate_session(
        seed=1, duration=23_400, limit_rate=22, cancel_rate=11, market_rate=11
    )
    return Pipeline(
        loader=SynthLoader(session), trade_reader=SynthTradeReader(session)
    ).run(path=None)


@pytest.fixture(scope="module")
def faces(long_day) -> dict[tuple[str, Level | None], Any]:
    """How to prepare each face's payload from the long day, by coordinate."""
    from ob_analytics.bars import bars
    from ob_analytics.visualization import _data
    from ob_analytics.visualization.gallery import (
        _display,
        bars_card,
        build_gallery_model,
        trading_halts_card,
    )

    model = build_gallery_model(long_day)
    shown = _display(long_day)
    prepare: dict[tuple[str, Level | None], Any] = {}
    for card in model.concepts:
        for level, spec in card.variants.items():
            prepare[card.key, level] = lambda s=spec: s.prepare(**s.prep_kwargs)
    for spec in [
        *model.analytics,
        bars_card(bars(shown.trades, rule="time", threshold="1min")),
        trading_halts_card(shown.trades, shown.trades.iloc[::100_000]),
    ]:
        prepare[spec.plot_name, None] = lambda s=spec: s.prepare(**s.prep_kwargs)
    summary = shown.depth_summary
    prepare["time_series", None] = lambda: _data.prepare_time_series_data(
        summary["timestamp"], summary["best_bid_price"]
    )
    events = shown.events
    hidden = (events["fill"] > 0).to_numpy() & (np.arange(len(events)) % 10 == 0)
    prepare["hidden_executions", Level.L3] = lambda: (
        _data.prepare_hidden_executions_data(
            events.assign(raw_event_type=np.where(hidden, 5, 1)),
            shown.trades,
            level="L3",
        )
    )
    return prepare


def _points(fig: Any) -> int:
    """The data points a Plotly figure holds, over its traces and frames."""
    traces = [*fig.data, *(t for frame in fig.frames or () for t in frame.data)]
    total = 0
    for trace in traces:
        sizes = [
            np.size(np.asarray(values, dtype=object))
            for name in ("x", "y", "z")
            if name in trace and (values := trace[name]) is not None
        ]
        total += max(sizes, default=0)
    return total


@pytest.mark.parametrize(("key", "level"), _FACES)
def test_face_keeps_to_its_point_budget(
    faces, key: str, level: Level | None, tmp_path: Path
) -> None:
    from ob_analytics.visualization import plot

    face = _concepts.PLOTS[key, level, "plotly"]
    payload = faces[key, level]()
    fig = plot(key, level, backend="plotly", **payload)

    points = _points(fig)
    assert points <= face.points, f"{points:,} points > budget {face.points:,}"
    page = tmp_path / "page.html"
    fig.write_html(page, include_plotlyjs="cdn")
    assert page.stat().st_size <= _PAGE_BASE_BYTES + _PAGE_BYTES_PER_POINT * face.points

    thinned = payload.get("thinned")
    if (key, level) in _THINNED_ON_A_LONG_DAY:
        assert isinstance(thinned, Thinned)
        assert f"of {thinned.total:,}" in thinned.note
    else:
        assert thinned is None


def test_every_face_is_drawn(faces) -> None:
    assert set(faces) == {
        (entry.key, level) for entry in _concepts.CONCEPTS for level in entry.faces
    }
