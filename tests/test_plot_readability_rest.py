"""The cancelled colour, the side names, the gallery's notes and the WebGL note.

* Cancelled is far enough from ask for a reader with a red-green colour
  deficiency (``adr/0015-side-trade-and-outcome-colours.md``).
* A book face names its sides the same way in every backend.
* A gallery card says which stretch of the run it shows: a metric card, and
  a card whose faces leave out the first minute.  The times are on the run's
  clock.
* A run names its size unit when its symbol is a pair.
* A Plotly page that needs WebGL says so in a browser that has it off.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from ob_analytics.pipeline import PipelineResult
from ob_analytics.protocols import Level
from ob_analytics.visualization import plot
from ob_analytics.visualization._labels import SIZE_UNIT
from ob_analytics.visualization._palette import Palette
from ob_analytics.visualization.gallery import (
    NO_WEBGL_NOTE,
    _no_webgl_script,
    _project,
    build_gallery_model,
    generate_gallery,
    plot_result,
    size_unit_of,
)
from tests import test_every_face
from tests.test_every_face import Faces

faces = test_every_face.faces

NEW_YORK = "America/New_York"
L2 = Level.L2

_DEUTERANOPIA = np.array(
    [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ]
)
_PROTANOPIA = np.array(
    [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ]
)


def _rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def _linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _display(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(
        linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055
    )


def _as_seen(colour: str, deficiency: np.ndarray | None) -> np.ndarray:
    if deficiency is None:
        return _rgb(colour)
    return _display(deficiency @ _linear(_rgb(colour)))


def _least_distance(one: str, other: str) -> float:
    """The distance of two colours for the reader who sees them closest."""
    return min(
        float(np.linalg.norm(_as_seen(one, seen) - _as_seen(other, seen)) / 3**0.5)
        for seen in (None, _DEUTERANOPIA, _PROTANOPIA)
    )


class TestCancelledColour:
    def test_cancelled_is_apart_from_ask_for_a_colour_blind_reader(self) -> None:
        pal = Palette()

        assert _least_distance(pal.cancelled, pal.ask) >= 0.14

    @pytest.mark.parametrize("token", ["filled", "partial", "bid", "buy", "sell"])
    def test_cancelled_is_apart_from_the_other_outcomes_and_sides(
        self, token: str
    ) -> None:
        pal = Palette()

        assert _least_distance(pal.cancelled, getattr(pal, token)) >= 0.14

    def test_the_measure_gives_the_distances_the_record_states(self) -> None:
        assert _least_distance("#E69F00", "#D55E00") == pytest.approx(0.14, abs=0.005)
        assert _least_distance("#A67C00", "#D55E00") == pytest.approx(0.03, abs=0.005)


def _legend_names(fig: Any) -> set[str]:
    from matplotlib.figure import Figure

    if isinstance(fig, Figure):
        return {label for ax in fig.axes for label in ax.get_legend_handles_labels()[1]}
    if hasattr(fig, "layout"):
        return {t.name for t in fig.data if t.name and t.showlegend is not False}
    return {
        item.label.value for legend in fig.legend for item in legend.items if item.label
    }


class TestSideNames:
    @pytest.mark.parametrize("concept", ["book_snapshot", "depth_chart"])
    @pytest.mark.parametrize("backend", ["matplotlib", "plotly", "bokeh"])
    def test_a_book_face_names_its_sides_in_lower_case(
        self, faces: Faces, concept: str, backend: str
    ) -> None:
        pytest.importorskip(backend)
        fig = plot(concept, L2, backend=backend, **faces.payload(concept, L2))

        assert {"bid", "ask"} <= _legend_names(fig)


def _note(result: PipelineResult, key: str) -> str:
    model = build_gallery_model(result)
    return next(c.note for c in model.concepts if c.key == key)


class TestGalleryNotes:
    def test_a_metric_card_says_it_shows_the_whole_run(
        self, bundled_sample_result: PipelineResult
    ) -> None:
        model = build_gallery_model(bundled_sample_result)
        metrics = {spec.title for spec in model.analytics}
        cards = _project(model, "l2", ["matplotlib"])

        notes = {card.title: card.note for card in cards if card.title in metrics}

        assert notes
        assert all(note == "Shows the whole run." for note in notes.values())

    def test_a_face_of_the_depth_summary_says_it_leaves_out_the_first_minute(
        self, bundled_sample_result: PipelineResult
    ) -> None:
        note = _note(bundled_sample_result, "spread")

        assert note.endswith(
            "Shows the whole run except its first minute, while the book fills."
        )

    def test_a_face_of_the_whole_run_does_not(
        self, bundled_sample_result: PipelineResult
    ) -> None:
        assert _note(bundled_sample_result, "trade_tape").endswith(
            "Shows the whole run."
        )

    def test_a_run_shorter_than_a_minute_leaves_nothing_out(
        self, bundled_sample_result: PipelineResult
    ) -> None:
        run = bundled_sample_result
        end = run.depth["timestamp"].min() + pd.Timedelta(seconds=30)
        short = dataclasses.replace(
            run,
            **{
                name: frame[frame["timestamp"] <= end]
                for name, frame in run.tables().items()
            },
        )

        assert _note(short, "spread").endswith("Shows the whole run.")

    def test_a_window_is_written_on_the_session_clock(
        self, bundled_sample_result: PipelineResult
    ) -> None:
        in_utc = _note(bundled_sample_result, "price_view")
        local = _note(
            dataclasses.replace(bundled_sample_result, session_tz=NEW_YORK),
            "price_view",
        )
        offset = pd.Timedelta(
            bundled_sample_result.trades["timestamp"]
            .min()
            .tz_convert(NEW_YORK)
            .utcoffset()
        )

        utc_start = pd.Timestamp(in_utc.split("Shows ")[1].split(" to ")[0])
        local_start = pd.Timestamp(local.split("Shows ")[1].split(" to ")[0])

        assert in_utc.endswith("UTC, not the whole run.")
        assert local.endswith(f"{NEW_YORK}, not the whole run.")
        assert (local_start - utc_start) % pd.Timedelta(
            days=1
        ) == offset % pd.Timedelta(days=1)

    def test_the_book_card_title_is_on_the_session_clock(
        self, bundled_sample_result: PipelineResult
    ) -> None:
        def title(run: PipelineResult) -> str:
            model = build_gallery_model(run)
            return next(c.title for c in model.concepts if c.key == "book_snapshot")

        in_utc = title(bundled_sample_result)
        local = title(dataclasses.replace(bundled_sample_result, session_tz=NEW_YORK))
        scene = bundled_sample_result._keep("gallery_scene", lambda: None)
        on_the_wall = scene.zoom_end.tz_convert(NEW_YORK)

        assert in_utc == f"Book Snapshot ({scene.zoom_end:%H:%M})"
        assert local == f"Book Snapshot ({on_the_wall:%H:%M})"
        assert in_utc != local


def _tagged(run: PipelineResult, *symbols: str) -> PipelineResult:
    trades = run.trades.copy()
    trades["symbol"] = [symbols[i % len(symbols)] for i in range(len(trades))]
    return dataclasses.replace(run, trades=trades)


class TestSizeUnit:
    @pytest.mark.parametrize(
        ("symbol", "unit"),
        [
            ("BTC/USD", "BTC"),
            ("eth/eur", "ETH"),
            ("AAPL", None),
            ("KXBTC-26-T1", None),
            ("BTC-PERPETUAL", None),
            ("BRK-B", None),
            ("BTC/USD:USD", None),
        ],
    )
    def test_a_pair_names_its_base_asset(
        self, bundled_sample_result: PipelineResult, symbol: str, unit: str | None
    ) -> None:
        assert size_unit_of(_tagged(bundled_sample_result, symbol)) == unit

    def test_a_run_with_no_symbol_or_two_symbols_names_no_unit(
        self, bundled_sample_result: PipelineResult
    ) -> None:
        assert size_unit_of(bundled_sample_result) is None
        assert (
            size_unit_of(_tagged(bundled_sample_result, "BTC/USD", "ETH/USD")) is None
        )

    def test_plot_result_writes_the_unit_of_the_run(
        self, bundled_sample_result: PipelineResult
    ) -> None:
        fig = plot_result(_tagged(bundled_sample_result, "BTC/USD"), "volume_profile")

        assert fig.axes[0].get_xlabel() == "Volume traded (BTC)"

    def test_the_caller_can_name_the_unit(
        self, bundled_sample_result: PipelineResult
    ) -> None:
        named = plot_result(bundled_sample_result, "volume_profile", size_unit="shares")
        plain = plot_result(bundled_sample_result, "volume_profile")

        assert named.axes[0].get_xlabel() == "Volume traded (shares)"
        assert plain.axes[0].get_xlabel() == f"Volume traded ({SIZE_UNIT})"

    def test_the_gallery_draws_on_the_run_clock_in_the_run_unit(
        self, bundled_sample_result: PipelineResult, tmp_path: Path
    ) -> None:
        pytest.importorskip("plotly")
        run = dataclasses.replace(bundled_sample_result, session_tz=NEW_YORK)
        model = build_gallery_model(run)
        model.concepts = [c for c in model.concepts if c.key == "depth_heatmap"]
        model.analytics = []

        generate_gallery(
            None, tmp_path, model=model, view="l2", backends=["plotly"], size_unit="BTC"
        )
        page = (tmp_path / "plotly" / "depth_heatmap.L2.html").read_text()
        page = page.replace("\\u002f", "/")

        assert f"Time ({NEW_YORK})" in page
        assert "Resting size (BTC" in page
        assert "Time (UTC)" not in page


class TestNoWebGLNote:
    def test_a_page_with_a_webgl_trace_says_what_to_do_without_webgl(
        self, tmp_path: Path
    ) -> None:
        go = pytest.importorskip("plotly.graph_objects")
        fig = go.Figure(go.Scattergl(x=[1, 2], y=[1, 2]))
        script = _no_webgl_script(fig)
        assert script is not None

        fig.write_html(
            tmp_path / "page.html", include_plotlyjs=False, post_script=script
        )
        page = (tmp_path / "page.html").read_text()

        assert NO_WEBGL_NOTE in page
        assert "{plot_id}" not in page

    def test_a_page_with_no_webgl_trace_has_no_script(self) -> None:
        go = pytest.importorskip("plotly.graph_objects")

        assert _no_webgl_script(go.Figure(go.Scatter(x=[1, 2], y=[1, 2]))) is None
