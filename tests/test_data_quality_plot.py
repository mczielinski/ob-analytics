"""The data quality plot and the audit's times behind it (#623).

Covers the times the audit now keeps (the ``timestamp`` of each sequence
break, :attr:`~ob_analytics.quality.DataQualitySummary.sequence_breaks` and
:attr:`~ob_analytics.quality.DataQualitySummary.crossed_intervals`), the
payload of :func:`~ob_analytics.visualization.prepare.data_quality`, and the
faces on each backend.  ``test_every_face.py`` also draws each face on the
bundled sample.
"""

from __future__ import annotations

import dataclasses

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from ob_analytics import data_quality_summary, detect_sequence_gaps
from ob_analytics._utils import empty_events, empty_trades
from ob_analytics.protocols import Level, SequenceKind
from ob_analytics.visualization import plot, prepare

T0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
BACKENDS = ("matplotlib", "plotly", "bokeh")


def _at(seconds: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(seconds=seconds)


def _depth(rows: list[tuple[float, float, float, str]]) -> pd.DataFrame:
    """A price-level-volume frame; each row is ``(seconds, price, volume, side)``."""
    return pd.DataFrame(
        {
            "event_id": np.arange(len(rows), dtype=np.int64),
            "timestamp": pd.DatetimeIndex([_at(r[0]) for r in rows]),
            "price": [r[1] for r in rows],
            "volume": [r[2] for r in rows],
            "direction": [r[3] for r in rows],
        }
    )


def _l2_summary(depth: pd.DataFrame):
    return data_quality_summary(empty_events(), empty_trades(), depth=depth)


CROSSED_TWICE = _depth(
    [
        (0, 100.0, 1.0, "bid"),
        (1, 101.0, 1.0, "ask"),
        (2, 102.0, 1.0, "bid"),
        (4, 102.0, 0.0, "bid"),
        (6, 103.0, 1.0, "bid"),
        (10, 101.0, 2.0, "ask"),
    ]
)


class TestSequenceGapTimes:
    def test_each_break_has_the_time_of_its_first_row(self) -> None:
        frame = pd.DataFrame(
            {
                "sequence": pd.array([1, 2, 2, 5, 5, 4], dtype="Int64"),
                "timestamp": [_at(s) for s in range(6)],
            }
        )
        gaps = detect_sequence_gaps(frame)
        assert list(gaps["sequence"]) == [5, 4]
        assert list(gaps["timestamp"]) == [_at(3), _at(5)]

    def test_rows_with_no_sequence_are_skipped(self) -> None:
        frame = pd.DataFrame(
            {
                "sequence": pd.array([1, None, 3], dtype="Int64"),
                "timestamp": [_at(s) for s in range(3)],
            }
        )
        assert list(detect_sequence_gaps(frame)["timestamp"]) == [_at(2)]

    def test_each_channel_keeps_its_own_rows(self) -> None:
        frame = pd.DataFrame(
            {
                "venue": ["a", "b", "a", "b", "a", "b"],
                "sequence": pd.array([1, 10, 2, 11, 4, 13], dtype="Int64"),
                "timestamp": [_at(s) for s in range(6)],
            }
        )
        gaps = detect_sequence_gaps(frame)
        assert list(gaps["venue"]) == ["a", "b"]
        assert list(gaps["timestamp"]) == [_at(4), _at(5)]

    def test_no_timestamp_column_gives_nat(self) -> None:
        frame = pd.DataFrame({"sequence": pd.array([1, 3], dtype="Int64")})
        gaps = detect_sequence_gaps(frame)
        assert gaps["timestamp"].isna().all()
        assert str(gaps["timestamp"].dtype) == "datetime64[ns, UTC]"

    def test_a_clean_sequence_keeps_the_frame_dtype(self) -> None:
        frame = pd.DataFrame(
            {
                "sequence": pd.array([1, 2], dtype="Int64"),
                "timestamp": [_at(0), _at(1)],
            }
        )
        gaps = detect_sequence_gaps(frame)
        assert gaps.empty
        assert gaps["timestamp"].dtype == frame["timestamp"].dtype


class TestSummaryTimes:
    def test_one_crossed_interval_per_episode(self) -> None:
        summary = _l2_summary(CROSSED_TWICE)
        crossed = summary.crossed_intervals
        assert summary.crossed_episodes == 2
        assert list(crossed["start"]) == [_at(2), _at(6)]
        assert list(crossed["end"]) == [_at(4), _at(10)]

    def test_the_intervals_add_up_to_crossed_pct(self) -> None:
        summary = _l2_summary(CROSSED_TWICE)
        crossed = summary.crossed_intervals
        seconds = (crossed["end"] - crossed["start"]).dt.total_seconds().sum()
        assert 100 * seconds / 10 == pytest.approx(summary.crossed_pct)

    def test_a_book_never_crossed_has_no_interval(self) -> None:
        summary = _l2_summary(CROSSED_TWICE.iloc[:2])
        assert summary.crossed_intervals.empty
        assert list(summary.crossed_intervals.columns) == ["start", "end"]

    def test_the_gap_rows_are_those_of_detect_sequence_gaps(self) -> None:
        depth = CROSSED_TWICE.assign(
            sequence=pd.array([1, 2, 3, 7, 8, 6], dtype="Int64")
        )
        summary = _l2_summary(depth)
        pd.testing.assert_frame_equal(
            summary.sequence_breaks, detect_sequence_gaps(depth)
        )
        assert summary.sequence_gaps == summary.sequence_breaks["missing"].sum()

    def test_the_frames_are_not_in_the_dict(self) -> None:
        out = _l2_summary(CROSSED_TWICE).to_dict()
        assert "crossed_intervals" not in out
        assert "sequence_breaks" not in out

    def test_the_sample_intervals_match_the_audit(self, bundled_sample_result) -> None:
        summary = bundled_sample_result.audit()
        crossed = summary.crossed_intervals
        assert len(crossed) == summary.crossed_episodes
        clock = bundled_sample_result.depth["timestamp"]
        seconds = (crossed["end"] - crossed["start"]).dt.total_seconds().sum()
        run = (clock.max() - clock.min()).total_seconds()
        assert 100 * seconds / run == pytest.approx(summary.crossed_pct)


def _with_gaps(summary, rows: list[tuple[float, int, bool]]):
    """*summary* with sequence breaks; each row is ``(seconds, missing, out_of_order)``."""
    gaps = pd.DataFrame(
        {
            "previous_sequence": np.zeros(len(rows), dtype=np.int64),
            "sequence": np.ones(len(rows), dtype=np.int64),
            "missing": np.array([r[1] for r in rows], dtype=np.int64),
            "out_of_order": np.array([r[2] for r in rows], dtype=bool),
            "timestamp": pd.DatetimeIndex([_at(r[0]) for r in rows]),
        }
    )
    return dataclasses.replace(
        summary,
        sequence_breaks=gaps,
        events_with_sequence=100,
        sequence_gaps=int(gaps["missing"].sum()),
        sequence_out_of_order=int(gaps["out_of_order"].sum()),
    )


class TestPayload:
    def test_the_lanes_carry_the_audit_counts(self) -> None:
        data = prepare.data_quality(_l2_summary(CROSSED_TWICE), level="L2")
        labels = [lane["label"] for lane in data["lanes"]]
        assert labels[0].startswith("Crossed book\n")
        assert "2 episodes" in labels[0]
        assert labels[1] == "Stale orders\nnot checked: no per-order events"
        assert labels[2] == "Sequence gaps\nnot checked: no venue sequence"

    def test_the_axis_runs_over_the_problems_by_default(self) -> None:
        data = prepare.data_quality(_l2_summary(CROSSED_TWICE), level="L2")
        assert data["x_range"] == (_at(2), _at(10))

    def test_a_short_span_is_drawn_a_thousandth_of_the_axis_wide(self) -> None:
        summary = _l2_summary(CROSSED_TWICE)
        tiny = summary.crossed_intervals.iloc[:1].assign(start=_at(2), end=_at(2))
        data = prepare.data_quality(
            dataclasses.replace(summary, crossed_intervals=tiny),
            level="L2",
            start_time=_at(0),
            end_time=_at(1000),
        )
        spans = data["lanes"][0]["spans"]
        assert spans["end"][0] - spans["start"][0] == pd.Timedelta(seconds=1)

    def test_spans_closer_than_a_thousandth_are_one(self) -> None:
        summary = _l2_summary(CROSSED_TWICE)
        data = prepare.data_quality(
            summary, level="L2", start_time=_at(0), end_time=_at(10_000)
        )
        spans = data["lanes"][0]["spans"]
        assert len(spans["start"]) == 1
        assert spans["text"] == ["2 crossed intervals, crossed for 6 s"]
        assert "apart are drawn as one" in data["notice"]

    def test_the_window_clips_the_spans(self) -> None:
        data = prepare.data_quality(
            _l2_summary(CROSSED_TWICE),
            level="L2",
            start_time=_at(3),
            end_time=_at(8),
        )
        spans = data["lanes"][0]["spans"]
        assert list(spans["start"]) == [_at(3), _at(6)]
        assert list(spans["end"]) == [_at(4), _at(8)]
        assert data["notice"] == ""

    def test_breaks_are_marked_by_kind(self) -> None:
        summary = _with_gaps(
            _l2_summary(CROSSED_TWICE), [(3, 4, False), (3.001, 2, False), (5, 0, True)]
        )
        data = prepare.data_quality(summary, level="L2")
        lane = data["lanes"][2]
        assert lane["label"] == "Sequence gaps\n6 missing, 1 out of order"
        skipped, back = lane["marks"]
        assert skipped["label"] == "skipped numbers"
        assert skipped["text"] == ["6 messages missing in 2 gaps"]
        assert list(back["times"]) == [_at(5)]
        assert back["text"] == ["1 step back"]

    def test_a_sequence_that_only_rises_has_no_gap_count(self) -> None:
        summary = dataclasses.replace(
            _with_gaps(_l2_summary(CROSSED_TWICE), [(5, 0, True)]),
            sequence_kind=SequenceKind.MONOTONIC,
        )
        data = prepare.data_quality(summary, level="L2")
        assert data["lanes"][2]["label"] == (
            "Sequence gaps\ngaps not checked (sequence only rises), 1 out of order"
        )

    def test_no_trades_leaves_the_stale_check_undone(self) -> None:
        summary = dataclasses.replace(
            _l2_summary(CROSSED_TWICE), n_events=10, n_trades=0
        )
        data = prepare.data_quality(summary, level="L3")
        assert data["lanes"][1]["label"] == "Stale orders\nnot checked: no trades"

    def test_stale_orders_on_the_venue_clock_say_so(
        self, bundled_sample_result
    ) -> None:
        summary = bundled_sample_result.audit()
        stale = summary.stale_orders.copy()
        stale.attrs["clock"] = "exchange_timestamp"
        data = prepare.data_quality(
            dataclasses.replace(summary, stale_orders=stale), level="L3"
        )
        assert data["lanes"][1]["label"] == (
            "Stale orders\n2 orders, on the venue's clock"
        )

    def test_stale_spans_run_for_their_stale_time(self, bundled_sample_result) -> None:
        summary = bundled_sample_result.audit()
        stale = summary.stale_orders
        first = stale["disproved_at"].min()
        data = prepare.data_quality(
            summary,
            level="L3",
            start_time=first,
            end_time=first + pd.Timedelta(minutes=5),
        )
        spans = data["lanes"][1]["spans"]
        assert list(spans["start"]) == [first]
        assert list(spans["end"]) == [first + pd.Timedelta(minutes=5)]
        whole = prepare.data_quality(summary, level="L3")["lanes"][1]["spans"]
        ends = stale["disproved_at"] + pd.to_timedelta(stale["stale_seconds"], "s")
        assert whole["start"][0] == first
        assert whole["end"][-1] == ends.max()

    def test_a_stale_check_that_did_not_run_says_so(self) -> None:
        summary = dataclasses.replace(
            _l2_summary(CROSSED_TWICE), n_events=10, n_trades=5
        )
        data = prepare.data_quality(summary, level="L3")
        assert data["lanes"][1]["label"] == "Stale orders\nnot checked"

    def test_a_time_with_no_zone_is_read_in_the_data_zone(self) -> None:
        depth = CROSSED_TWICE.assign(
            timestamp=CROSSED_TWICE["timestamp"].dt.tz_convert("America/New_York")
        )
        data = prepare.data_quality(
            _l2_summary(depth),
            level="L2",
            start_time="2025-12-31 19:00:03",
            end_time=pd.Timestamp("2025-12-31 19:00:08"),
        )
        lo, hi = data["x_range"]
        assert (lo, hi) == (_at(3), _at(8))
        assert str(lo.tz) == "America/New_York"
        spans = data["lanes"][0]["spans"]
        assert str(spans["start"].tz) == "America/New_York"
        assert list(spans["start"]) == [_at(3), _at(6)]

    def test_nothing_with_a_time_says_so(self) -> None:
        data = prepare.data_quality(_l2_summary(CROSSED_TWICE.iloc[:2]), level="L2")
        assert data["too_few"].startswith("No data quality problem")

    def test_a_clean_run_draws_empty_lanes_over_a_given_window(self) -> None:
        data = prepare.data_quality(
            _l2_summary(CROSSED_TWICE.iloc[:2]),
            level="L2",
            start_time=_at(0),
            end_time=_at(10),
        )
        assert not data["too_few"]
        assert "never crossed" in data["lanes"][0]["label"]


@pytest.mark.parametrize("backend", BACKENDS)
class TestFaces:
    def test_draws_at_both_levels_from_the_sample(
        self, bundled_sample_result, backend
    ) -> None:
        pytest.importorskip(backend)
        from ob_analytics.visualization import plot_result
        from tests._drawn import drawn

        for level in (Level.L2, Level.L3):
            assert drawn(
                plot_result(
                    bundled_sample_result, "data_quality", level, backend=backend
                )
            )

    def test_draws_sequence_marks(self, backend) -> None:
        pytest.importorskip(backend)
        from tests._drawn import drawn

        summary = _with_gaps(_l2_summary(CROSSED_TWICE), [(3, 4, False), (5, 0, True)])
        assert drawn(
            plot(
                "data_quality",
                "L3",
                backend=backend,
                **prepare.data_quality(summary, level="L3"),
            )
        )

    def test_nothing_to_place_draws_the_reason(self, backend) -> None:
        pytest.importorskip(backend)
        from tests._drawn import drawn

        data = prepare.data_quality(_l2_summary(CROSSED_TWICE.iloc[:2]), level="L2")
        assert not drawn(plot("data_quality", "L2", backend=backend, **data))


class TestGallery:
    def test_the_l2_face_reads_the_depth_table_alone(
        self, bundled_sample_result
    ) -> None:
        from ob_analytics.visualization.gallery import build_gallery_model

        card = next(
            c
            for c in build_gallery_model(bundled_sample_result).concepts
            if c.key == "data_quality"
        )
        specs = [card.at(Level.L2), card.at(Level.L3)]
        assert None not in specs
        l2, l3 = (spec.prepare(**spec.prep_kwargs) for spec in specs if spec)
        assert l2["lanes"][1]["label"] == (
            "Stale orders\nnot checked: no per-order events"
        )
        assert l3["lanes"][1]["label"] == "Stale orders\n2 orders"
        assert l2["lanes"][0]["label"] == l3["lanes"][0]["label"]

    def test_the_audit_runs_only_when_the_card_is_drawn(
        self, bundled_sample_result, monkeypatch
    ) -> None:
        from ob_analytics.visualization import gallery

        calls: list[Level] = []
        real = gallery._audit_at

        def counted(raw_result, level):
            calls.append(level)
            return real(raw_result, level)

        monkeypatch.setattr(gallery, "_audit_at", counted)
        result = dataclasses.replace(bundled_sample_result)
        card = next(
            c
            for c in gallery.build_gallery_model(result).concepts
            if c.key == "data_quality"
        )
        assert calls == []
        spec = card.at(Level.L3)
        assert spec is not None
        spec.prepare(**spec.prep_kwargs)
        spec.prepare(**spec.prep_kwargs)
        assert calls == [Level.L3]
