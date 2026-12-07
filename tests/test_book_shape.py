"""The average shape of the book and its plot (#620)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from ob_analytics.depth import book_shape
from ob_analytics.exceptions import ConfigError

T0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")

BACKENDS = ("matplotlib", "plotly", "bokeh")


def _at(seconds: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(seconds=seconds)


def _summary(rows: list[tuple[float, float, float, float, float]]) -> pd.DataFrame:
    """A depth summary with two 25 bps bins a side, from (seconds, bid25, bid50, ask25, ask50)."""
    return pd.DataFrame(
        {
            "timestamp": [_at(r[0]) for r in rows],
            "bid_vol25bps": [r[1] for r in rows],
            "bid_vol50bps": [r[2] for r in rows],
            "ask_vol25bps": [r[3] for r in rows],
            "ask_vol50bps": [r[4] for r in rows],
        }
    ).astype(
        {f"{side}_vol{bps}bps": float for side in ("bid", "ask") for bps in (25, 50)}
    )


class TestBookShape:
    def test_one_row_per_side_and_bin_bids_first(self) -> None:
        out = book_shape(_summary([(0, 1.0, 2.0, 3.0, 4.0), (1, 1.0, 2.0, 3.0, 4.0)]))
        assert list(out.columns) == ["side", "bps", "volume"]
        assert out["side"].tolist() == ["bid", "bid", "ask", "ask"]
        assert out["bps"].tolist() == [25, 50, 25, 50]
        assert out["volume"].tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_each_row_counts_for_as_long_as_it_held(self) -> None:
        out = book_shape(
            _summary(
                [
                    (0, 10.0, 0.0, 0.0, 0.0),
                    (3, 20.0, 0.0, 0.0, 0.0),
                    (4, 99.0, 0.0, 0.0, 0.0),
                ]
            )
        )
        assert out["volume"].iloc[0] == pytest.approx((10 * 3 + 20 * 1) / 4)

    def test_rows_that_share_a_timestamp_count_as_the_last_one(self) -> None:
        out = book_shape(
            _summary(
                [
                    (0, 50.0, 0.0, 0.0, 0.0),
                    (0, 10.0, 0.0, 0.0, 0.0),
                    (2, 0.0, 0.0, 0.0, 0.0),
                ]
            )
        )
        assert out["volume"].iloc[0] == pytest.approx(10.0)

    def test_one_timestamp_gives_the_last_row(self) -> None:
        out = book_shape(_summary([(0, 5.0, 6.0, 7.0, 8.0), (0, 1.0, 2.0, 3.0, 4.0)]))
        assert out["volume"].tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_integer_lots_are_read_in_the_instruments_units(self) -> None:
        summary = _summary([(0, 200, 0, 0, 0), (1, 200, 0, 0, 0)])
        bins = summary.columns[1:]
        summary[bins] = summary[bins].astype("int64")
        summary.attrs["lot_size"] = 0.01
        assert book_shape(summary)["volume"].iloc[0] == pytest.approx(2.0)

    def test_no_rows_give_no_volume(self) -> None:
        out = book_shape(_summary([]))
        assert out["bps"].tolist() == [25, 50, 25, 50]
        assert out["volume"].isna().all()

    def test_no_depth_bins_is_an_error(self) -> None:
        with pytest.raises(ConfigError, match="bid_vol"):
            book_shape(pd.DataFrame({"timestamp": [T0]}))


class TestBookShapePayload:
    def test_the_state_at_the_window_start_counts_from_there(self) -> None:
        from ob_analytics.visualization import prepare

        summary = _summary(
            [(0, 10.0, 0.0, 1.0, 0.0), (10, 20.0, 0.0, 1.0, 0.0), (20, 0, 0, 1, 0)]
        )
        data = prepare.book_shape(summary, start_time=_at(5), end_time=_at(15))
        assert data["bid_volume"][0] == pytest.approx(15.0)
        assert data["bps"].tolist() == [25, 50]
        assert data["width"].tolist() == [25.0, 25.0]

    def test_the_ticks_are_signed_and_labelled_by_distance(self) -> None:
        from ob_analytics.visualization import prepare

        data = prepare.book_shape(_summary([(0, 1, 2, 3, 4), (1, 1, 2, 3, 4)]))
        assert data["x_range"] == (-50.0, 50.0)
        assert data["x_ticks"] == sorted(data["x_ticks"])
        assert 0.0 in data["x_ticks"]
        assert data["x_tick_labels"] == [str(abs(int(t))) for t in data["x_ticks"]]

    def test_the_notice_names_where_most_volume_rests(self) -> None:
        from ob_analytics.visualization import prepare

        same = prepare.book_shape(_summary([(0, 9, 1, 9, 1), (60, 9, 1, 9, 1)]))
        assert "each side rests 0 to 25 bps out" in same["notice"]
        apart = prepare.book_shape(_summary([(0, 9, 1, 1, 9), (60, 9, 1, 1, 9)]))
        assert "most bids rest 0 to 25 bps out" in apart["notice"]
        assert "most asks 25 to 50 bps" in apart["notice"]

    def test_the_window_is_cut_to_the_summary(self) -> None:
        from ob_analytics.visualization import prepare

        summary = _summary([(10, 10.0, 0, 1, 0), (20, 30.0, 0, 1, 0), (70, 0, 0, 1, 0)])
        data = prepare.book_shape(summary, start_time=_at(0), end_time=_at(100))
        assert data["bid_volume"][0] == pytest.approx((10 * 10 + 30 * 50) / 60)
        assert data["notice"].startswith("Average over 60 s")

    @pytest.mark.parametrize(
        ("start", "end"),
        [(0, 5), (80, 90), (15, 12)],
        ids=["before", "after", "reversed"],
    )
    def test_a_window_with_no_rows_says_so(self, start, end) -> None:
        from ob_analytics.visualization import prepare

        summary = _summary([(10, 1, 0, 1, 0), (20, 1, 0, 1, 0), (70, 1, 0, 1, 0)])
        data = prepare.book_shape(summary, start_time=_at(start), end_time=_at(end))
        assert "no rows in this window" in data["too_few"]

    def test_one_row_draws_that_book(self) -> None:
        from ob_analytics.visualization import prepare

        data = prepare.book_shape(_summary([(0, 1, 2, 3, 4)]))
        assert data["bid_volume"].tolist() == [1.0, 2.0]
        assert data["ask_volume"].tolist() == [3.0, 4.0]

    def test_integer_lots_keep_their_lot_size_through_the_window(self) -> None:
        from ob_analytics.visualization import prepare

        summary = _summary([(0, 200, 0, 100, 0), (10, 200, 0, 100, 0)])
        bins = summary.columns[1:]
        summary[bins] = summary[bins].astype("int64")
        summary.attrs["lot_size"] = 0.01
        data = prepare.book_shape(summary, start_time=_at(5))
        assert data["bid_volume"][0] == pytest.approx(2.0)
        assert data["ask_volume"][0] == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "summary",
        [_summary([]), _summary([(0, 0, 0, 0, 0), (1, 0, 0, 0, 0)])],
        ids=["no-rows", "empty-book"],
    )
    def test_nothing_to_draw_says_why(self, summary) -> None:
        from ob_analytics.visualization import prepare

        assert prepare.book_shape(summary)["too_few"]


@pytest.mark.parametrize("backend", BACKENDS)
class TestBookShapeFace:
    def test_it_draws_one_bar_per_bin_and_side(
        self, bundled_sample_result, backend
    ) -> None:
        pytest.importorskip(backend)
        from ob_analytics.visualization import plot_result
        from tests._drawn import drawn

        bins = book_shape(bundled_sample_result.depth_summary)
        marks = drawn(plot_result(bundled_sample_result, "book_shape", backend=backend))
        bar = {"matplotlib": "rectangle", "plotly": "bar", "bokeh": "vbar"}[backend]
        assert marks[bar] == len(bins)

    def test_nothing_to_draw_draws_the_reason(self, backend) -> None:
        pytest.importorskip(backend)
        from ob_analytics.protocols import Level
        from ob_analytics.visualization import plot, prepare
        from tests._drawn import drawn

        data = prepare.book_shape(_summary([]))
        fig = plot("book_shape", Level.L2, backend=backend, **data)
        assert not drawn(fig)


def test_the_concept_is_drawn_next_to_depth_bands() -> None:
    from ob_analytics.visualization import _concepts

    keys = [c.key for c in _concepts.CONCEPTS]
    assert keys.index("book_shape") == keys.index("depth_bands") + 1
