"""Floors and bins that follow the data's clock and tick.

The cancellations and queue-wait faces take their time floor from the clock
that wrote the timestamps, and the cancellations, events-histogram and
volume-profile faces cut prices into whole ticks.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ob_analytics.protocols import Level
from ob_analytics.visualization import _concepts, _data, plot, prepare

T0 = pd.Timestamp("2024-03-01 14:30:00", tz="UTC")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _cancels(
    orders: list[tuple[str, float, int, float]], *, tick_size: float = 0.01
) -> pd.DataFrame:
    """Cancelled orders, each ``(side, price, age in nanoseconds, signed bps)``.

    Order ``i`` is placed ``i`` seconds after the start and deleted its age
    later, with nothing in between.
    """
    rows: list[dict] = []
    for i, (direction, price, age_ns, bps) in enumerate(orders):
        placed = T0 + pd.Timedelta(seconds=i)
        shared = {
            "id": i + 1,
            "price": price,
            "volume": 1.0,
            "fill": 0.0,
            "direction": direction,
            "type": "cancelled-limit",
        }
        rows.append(
            {
                **shared,
                "timestamp": placed,
                "action": "created",
                "aggressiveness_bps": bps,
            }
        )
        rows.append(
            {
                **shared,
                "timestamp": placed + pd.Timedelta(age_ns, unit="ns"),
                "action": "deleted",
                "aggressiveness_bps": np.nan,
            }
        )
    frame = pd.DataFrame(rows)
    frame.attrs["tick_size"] = tick_size
    return frame


def _behind(ticks: int, price: float = 100.0, tick_size: float = 0.01) -> float:
    """The signed bps of a bid at *price* placed *ticks* behind the best bid."""
    best = price + ticks * tick_size
    return 1e4 * (price - best) / best


def _inside(ticks: int, price: float = 100.0, tick_size: float = 0.01) -> float:
    """The signed bps of a bid at *price* placed *ticks* inside the spread."""
    return _behind(-ticks, price, tick_size)


def _queue_frames(
    waits_ns: list[int], outcomes: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A touch queue and lifecycles: order ``i`` joins first and waits *waits_ns*."""
    joined = [T0 + pd.Timedelta(seconds=i) for i in range(len(waits_ns))]
    queue = pd.DataFrame(
        {
            "timestamp": joined,
            "id": range(len(waits_ns)),
            "direction": "bid",
            "rank": 1,
        }
    )
    life = pd.DataFrame(
        {
            "id": range(len(waits_ns)),
            "end_ts": [
                at + pd.Timedelta(wait, unit="ns")
                for at, wait in zip(joined, waits_ns, strict=True)
            ],
            "outcome": outcomes,
        }
    )
    return queue, life


def _changes(prices: list[float], sides: list[str], tick_size: float) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "timestamp": [T0 + pd.Timedelta(seconds=i) for i in range(len(prices))],
            "price": prices,
            "volume": 1.0,
            "direction": sides,
        }
    )
    frame.attrs["tick_size"] = tick_size
    return frame


def _trades(prices: list[float], tick_size: float) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "timestamp": [T0 + pd.Timedelta(seconds=i) for i in range(len(prices))],
            "price": prices,
            "volume": 1.0,
            "direction": pd.Categorical(
                ["buy", "sell"] * (len(prices) // 2) + ["buy"] * (len(prices) % 2),
                categories=["buy", "sell"],
            ),
        }
    )
    frame.attrs.update(tick_size=tick_size, lot_size=1.0)
    return frame


class TestClockStep:
    @pytest.mark.parametrize(
        ("offsets_ns", "step_s"),
        [
            ([0, 1_000_000_000, 5_000_000_000], 1.0),
            ([0, 3_000_000, 1_250_000_000], 1e-3),
            ([0, 17_000, 1_000_000], 1e-6),
            ([0, 190, 1_000_000], 1e-8),
            ([0, 191, 1_000_000], 1e-9),
        ],
    )
    def test_is_the_finest_unit_every_timestamp_is_a_whole_number_of(
        self, offsets_ns: list[int], step_s: float
    ) -> None:
        stamps = pd.Series([T0 + pd.Timedelta(o, unit="ns") for o in offsets_ns])
        assert _data._clock_step_s(stamps) == pytest.approx(step_s)

    def test_reads_a_microsecond_column_in_its_own_unit(self) -> None:
        stamps = pd.Series([T0, T0 + pd.Timedelta(milliseconds=7)]).dt.as_unit("us")
        assert _data._clock_step_s(stamps) == pytest.approx(1e-3)

    def test_no_timestamp_gives_a_nanosecond(self) -> None:
        assert _data._clock_step_s(pd.Series([], dtype="datetime64[ns, UTC]")) == 1e-9


class TestWholeStepBounds:
    @pytest.mark.parametrize("highest", [1, 2, 7, 30, 1_000, 780_000])
    def test_cells_are_whole_steps_with_none_left_out(self, highest: int) -> None:
        bounds = _data._whole_step_bounds(1, highest, 30)
        assert bounds[0] == 1 and bounds[-1] == highest + 1
        assert (np.diff(bounds) >= 1).all()
        assert len(bounds) - 1 <= 30

    def test_the_first_cells_hold_one_step_each(self) -> None:
        bounds = _data._whole_step_bounds(1, 1_000, 30)
        assert bounds[:4].tolist() == [1, 2, 3, 4]


class TestCancellationsAgeFloor:
    def test_sub_millisecond_ages_keep_their_own_columns(self) -> None:
        events = _cancels(
            [
                ("bid", 100.0, 20_000, _behind(1)),
                ("bid", 100.0, 200_000, _behind(1)),
                ("bid", 100.0, 2_000_000, _behind(1)),
            ]
        )
        data = prepare.cancellations(events)
        filled = np.flatnonzero(np.nansum(data["counts"], axis=0))
        assert len(filled) == 3
        assert data["age_edges"][0] < 20e-6

    def test_an_age_under_one_clock_step_has_a_marked_column(self) -> None:
        events = _cancels(
            [
                ("bid", 100.0, 0, _behind(1)),
                ("bid", 100.0, 1_000_000, _behind(1)),
                ("ask", 100.0, 250_000_000, _behind(1)),
            ]
        )
        data = prepare.cancellations(events)
        assert data["age_cells"][0] == "less than 1 ms"
        assert data["age_tick_labels"][0] == "< 1 ms"
        assert np.nansum(data["counts"][:, 0]) == 1
        low, high = data["age_edges"][:2]
        assert low < data["age_ticks"][0] < high <= 0.5e-3

    def test_no_marked_column_when_every_age_is_a_step_or_more(self) -> None:
        events = _cancels(
            [("bid", 100.0, 1_000_000, 0.0), ("bid", 100.0, 9_000_000, 0.0)]
        )
        data = prepare.cancellations(events)
        assert not any(label.startswith("<") for label in data["age_tick_labels"])
        assert not any(cell.startswith("less than") for cell in data["age_cells"])

    def test_a_gap_sets_the_floor_column_apart_from_much_longer_ages(self) -> None:
        events = _cancels(
            [
                ("bid", 100.0, 0, 0.0),
                ("bid", 100.0, 50_000_001, 0.0),
                ("bid", 100.0, 900_000_001, 0.0),
            ]
        )
        data = prepare.cancellations(events)
        assert data["age_cells"][:2] == ["less than 1 ns", ""]
        assert np.isnan(data["counts"][:, 1]).all()

    def test_a_floor_of_the_callers_replaces_the_clock(self) -> None:
        events = _cancels([("bid", 100.0, 20_000, 0.0), ("bid", 100.0, 5_000_000, 0.0)])
        data = prepare.cancellations(events, age_floor_s=1e-3)
        assert data["age_cells"][0] == "less than 1 ms"
        assert data["bids"]["age_steps"].tolist() == [0, 5]


class TestCancellationsDistanceBins:
    def test_rows_follow_the_tick_with_no_row_between_two_ticks(self) -> None:
        events = _cancels(
            [("bid", 100.0, 1_000_000_000, _behind(t)) for t in (1, 2, 3, 4)]
        )
        data = prepare.cancellations(events)
        assert data["bids"]["ticks_from_touch"].tolist() == [-1, -2, -3, -4]
        per_row = np.nansum(data["counts"], axis=1)
        assert per_row.tolist() == [1, 1, 1, 1, 0]
        assert data["distance_cells"][-2].startswith("1 tick behind the touch")
        assert data["distance_cells"][-1] == "at the touch"

    def test_far_rows_hold_several_whole_ticks(self) -> None:
        events = _cancels(
            [("bid", 100.0, 1_000_000_000, _behind(t)) for t in range(1, 500, 7)]
        )
        data = prepare.cancellations(events, bins=10)
        assert np.nansum(data["counts"]) == len(range(1, 500, 7))
        assert "ticks behind the touch" in data["distance_cells"][0]
        assert len(data["distance_cells"]) <= 10 + 1

    def test_inside_the_spread_is_drawn_apart_from_behind_the_touch(self) -> None:
        events = _cancels(
            [
                ("bid", 100.0, 1_000_000_000, _inside(2)),
                ("bid", 100.0, 1_000_000_000, 0.0),
                ("bid", 100.0, 1_000_000_000, _behind(2)),
                ("ask", 100.0, 1_000_000_000, 1.0),
                ("ask", 100.0, 1_000_000_000, -1.0),
            ]
        )
        data = prepare.cancellations(events)
        assert data["bids"]["ticks_from_touch"].tolist() == [2, 0, -2]
        assert data["asks"]["ticks_from_touch"].tolist() == [1, -1]
        rows = [int(np.flatnonzero(~np.isnan(r)).size > 0) for r in data["counts"]]
        assert rows == [1, 1, 1, 1, 1]
        low, high = data["touch_band"]
        edges = data["distance_edges"]
        assert list(edges[2:4]) == [low, high]
        assert data["distance_cells"] == [
            "2 ticks behind the touch (2 bps)",
            "1 tick behind the touch (1 bps)",
            "at the touch",
            "1 tick inside the spread (1 bps)",
            "2 ticks inside the spread (2 bps)",
        ]

    def test_ticks_carry_a_sign_and_zero_marks_the_touch(self) -> None:
        events = _cancels(
            [("bid", 100.0, 1_000_000_000, _behind(t)) for t in (1, 10, 200)]
            + [("bid", 100.0, 1_000_000_000, _inside(t)) for t in (1, 20)]
        )
        data = prepare.cancellations(events)
        labels = data["distance_tick_labels"]
        assert labels == ["−100", "−10", "−1", "0", "+1", "+10"]
        assert data["distance_ticks"] == sorted(data["distance_ticks"])
        assert "1 tick ≈ 1 bps" in data["distance_label"]

    def test_the_tick_is_the_smallest_price_gap_without_a_tick_size(self) -> None:
        events = _cancels(
            [
                ("bid", 100.0, 1_000_000_000, _behind(1, tick_size=0.05)),
                ("bid", 100.05, 1_000_000_000, _behind(2, 100.05, 0.05)),
            ]
        )
        events.attrs.clear()
        data = prepare.cancellations(events)
        assert data["bids"]["ticks_from_touch"].tolist() == [-1, -2]

    def test_nothing_to_count_leaves_every_key_empty(self) -> None:
        events = _cancels([("bid", 100.0, 1_000_000, 0.0)])
        data = prepare.cancellations(
            events,
            start_time=T0 + pd.Timedelta(hours=1),
            end_time=T0 + pd.Timedelta(hours=2),
        )
        assert data["counts"] is None and data["age_ticks"] is None
        assert plot("cancellations", Level.L3, **data) is not None


class TestCancellationsBackendsAgree:
    @pytest.fixture
    def data(self) -> dict:
        return prepare.cancellations(
            _cancels(
                [
                    ("bid", 100.0, 0, 0.0),
                    ("bid", 100.0, 2_000_000, _behind(3)),
                    ("ask", 100.0, 40_000_000, _behind(30)),
                    ("ask", 100.0, 900_000_000, _inside(2)),
                ]
            )
        )

    def test_matplotlib_draws_the_payload_ticks_and_no_population_labels(
        self, data: dict
    ) -> None:
        fig = plot("cancellations", Level.L3, **data)
        for ax in fig.axes[:2]:
            assert list(ax.get_xticks()) == data["age_ticks"]
            assert [t.get_text() for t in ax.get_xticklabels()] == data[
                "age_tick_labels"
            ]
            assert list(ax.get_yticks()) == data["distance_ticks"]
            assert not ax.texts
            assert sorted(line.get_ydata()[0] for line in ax.lines) == list(
                data["touch_band"]
            )
        assert fig.axes[0].get_ylabel() == data["distance_label"]

    def test_the_matplotlib_cursor_readout_names_the_cell_as_plotly_hover_does(
        self, data: dict
    ) -> None:
        pytest.importorskip("plotly.graph_objects")
        ax = plot("cancellations", Level.L3, **data).axes[0]
        hover = plot("cancellations", Level.L3, backend="plotly", **data).data[0].text
        age_edges, distance_edges = data["age_edges"], data["distance_edges"]
        for row in range(len(distance_edges) - 1):
            for column in range(len(age_edges) - 1):
                x = float(np.sqrt(age_edges[column] * age_edges[column + 1]))
                y = float((distance_edges[row] + distance_edges[row + 1]) / 2)
                readout = ax.format_coord(x, y)
                assert data["age_cells"][column] in readout
                assert data["distance_cells"][row] in readout
                assert data["distance_cells"][row] in hover[row][column]
        assert ax.format_coord(float(age_edges[-1]) * 10, 0.0) == ""

    def test_plotly_draws_the_same_ticks_edges_and_touch_lines(
        self, data: dict
    ) -> None:
        pytest.importorskip("plotly.graph_objects")
        fig = plot("cancellations", Level.L3, backend="plotly", **data)
        for axis in (fig.layout.xaxis, fig.layout.xaxis2):
            assert list(axis.tickvals) == data["age_ticks"]
            assert list(axis.ticktext) == data["age_tick_labels"]
        for axis in (fig.layout.yaxis, fig.layout.yaxis2):
            assert list(axis.tickvals) == data["distance_ticks"]
            assert list(axis.ticktext) == data["distance_tick_labels"]
        for trace in fig.data:
            np.testing.assert_allclose(trace.x, data["age_edges"])
            np.testing.assert_allclose(trace.y, data["distance_edges"])
        assert sorted({shape.y0 for shape in fig.layout.shapes}) == list(
            data["touch_band"]
        )
        assert not any("human" in a.text for a in fig.layout.annotations)


class TestQueueWaitFloor:
    def test_the_floor_is_the_clock_step_not_a_millisecond(self) -> None:
        queue, life = _queue_frames([20_000, 70_000, 0], ["cancelled"] * 3)
        data = prepare.queue_position(pd.DataFrame(), queue=queue, lifecycles=life)
        assert data["wait_floor_s"] == pytest.approx(1e-5)
        assert sorted(data["dots"]["wait_s"]) == pytest.approx([1e-5, 2e-5, 7e-5])
        assert data["notice"].startswith("1 of 3 orders ended within 10 µs")
        assert data["y_tick_labels"][0] == "< 10 µs"

    def test_no_floor_tick_when_nothing_is_drawn_at_the_floor(self) -> None:
        queue, life = _queue_frames([3_000_000, 40_000_000], ["filled"] * 2)
        data = prepare.queue_position(pd.DataFrame(), queue=queue, lifecycles=life)
        assert data["notice"] == ""
        assert not any(label.startswith("<") for label in data["y_tick_labels"])

    def test_a_floor_of_the_callers_replaces_the_clock(self) -> None:
        queue, life = _queue_frames([20_000, 5_000_000], ["cancelled"] * 2)
        data = prepare.queue_position(
            pd.DataFrame(), queue=queue, lifecycles=life, wait_floor_s=1e-3
        )
        assert data["wait_floor_s"] == 1e-3
        assert data["dots"]["wait_s"].min() == 1e-3
        assert data["y_tick_labels"][0] == "< 1 ms"

    def test_the_axis_ends_near_the_whiskers_not_the_longest_wait(self) -> None:
        waits = [1_000_000_000] * 19 + [10_000_000_000_000]
        queue, life = _queue_frames(waits, ["cancelled"] * 20)
        data = prepare.queue_position(pd.DataFrame(), queue=queue, lifecycles=life)
        p90 = float(data["boxes"]["p90"].iloc[0])
        assert p90 == pytest.approx(1.0)
        assert p90 < data["y_range"][1] <= 3 * p90
        assert max(data["y_ticks"]) <= data["y_range"][1]

    def test_both_backends_draw_the_payload_ticks(self) -> None:
        pytest.importorskip("plotly.graph_objects")
        queue, life = _queue_frames([0, 20_000, 3_000_000], ["cancelled"] * 3)
        data = prepare.queue_position(pd.DataFrame(), queue=queue, lifecycles=life)
        ax = plot("queue_position", Level.L3, **data).axes[0]
        assert list(ax.get_yticks()) == data["y_ticks"]
        assert [t.get_text() for t in ax.get_yticklabels()] == data["y_tick_labels"]
        assert ax.get_ylim() == pytest.approx(data["y_range"])
        fig = plot("queue_position", Level.L3, backend="plotly", **data)
        assert list(fig.layout.yaxis.tickvals) == data["y_ticks"]
        assert list(fig.layout.yaxis.ticktext) == data["y_tick_labels"]
        assert list(fig.layout.yaxis.range) == pytest.approx(
            np.log10(data["y_range"]).tolist()
        )


class TestEventsHistogramBins:
    def test_one_price_is_one_bar_a_tick_wide_centred_on_the_price(self) -> None:
        events = _changes([0.30] * 5, ["ask"] * 5, tick_size=0.01)
        data = prepare.events_histogram(events, val="price")
        assert data["edges"] == pytest.approx([0.295, 0.305])
        assert data["ask_counts"].tolist() == [5]
        assert data["bid_counts"] is None
        low, high = data["x_range"]
        assert 0 <= low < 0.295 and high > 0.305

    def test_bins_are_one_tick_on_a_fine_tick(self) -> None:
        prices = [0.462, 0.463, 0.463, 0.471, 0.499]
        events = _changes(prices, ["bid"] * 5, tick_size=0.001)
        data = prepare.events_histogram(events, val="price")
        assert np.diff(data["edges"]) == pytest.approx(0.001)
        assert data["edges"][0] == pytest.approx(0.4615)
        assert data["edges"][-1] == pytest.approx(0.4995)
        assert data["bid_counts"].sum() == 5
        assert data["bid_counts"][1] == 2

    def test_a_bin_is_a_whole_number_of_ticks(self) -> None:
        prices = list(np.round(np.arange(100.0, 103.0, 0.01), 2))
        events = _changes(prices, ["bid"] * len(prices), tick_size=0.01)
        data = prepare.events_histogram(events, val="price", bw=0.25)
        widths = np.diff(data["edges"]) / 0.01
        assert widths == pytest.approx(25)
        assert data["bid_counts"].tolist() == [25] * 12

    def test_bins_are_capped_and_stay_whole_ticks(self) -> None:
        prices = list(np.round(np.arange(100.0, 130.0, 0.01), 2))
        events = _changes(prices, ["bid"] * len(prices), tick_size=0.01)
        data = prepare.events_histogram(events, val="price")
        assert len(data["edges"]) - 1 == 100
        assert np.diff(data["edges"]) / 0.01 == pytest.approx(30)

    @pytest.mark.parametrize("prices", [[0.0, 0.01], [0.01], [0.01, 0.02, 0.05]])
    def test_no_edge_and_no_axis_below_zero(self, prices: list[float]) -> None:
        events = _changes(prices, ["bid"] * len(prices), tick_size=0.01)
        data = prepare.events_histogram(events, val="price")
        assert data["edges"][0] >= 0
        assert data["x_range"][0] >= 0
        assert data["bid_counts"].sum() == len(prices)

    def test_one_volume_does_not_put_the_axis_below_zero(self) -> None:
        events = _changes([0.3, 0.3], ["bid", "ask"], tick_size=0.01)
        events["volume"] = 0.2
        data = prepare.events_histogram(events, val="volume")
        assert data["edges"][0] >= 0 and data["x_range"][0] >= 0
        assert data["bid_counts"].sum() == data["ask_counts"].sum() == 1

    def test_the_tick_is_the_smallest_gap_without_a_tick_size(self) -> None:
        events = _changes([10.0, 10.5, 12.0], ["bid"] * 3, tick_size=0.5)
        events.attrs.clear()
        data = prepare.events_histogram(events, val="price")
        assert np.diff(data["edges"]) == pytest.approx(0.5)
        assert data["edges"][0] == pytest.approx(9.75)

    def test_integer_tick_prices_are_binned_one_tick_at_a_time(self) -> None:
        events = _changes([29, 30, 30, 31], ["bid"] * 4, tick_size=0.01)
        events["price"] = events["price"].astype(np.int64)
        data = prepare.events_histogram(events, val="price")
        assert data["edges"] == pytest.approx([28.5, 29.5, 30.5, 31.5])
        assert data["bid_counts"].tolist() == [1, 2, 1]

    def test_the_gallery_card_bins_a_fine_tick_book_by_the_tick(self) -> None:
        stamps = [T0 + pd.Timedelta(seconds=i) for i in range(6)]
        depth = pd.DataFrame(
            {
                "timestamp": stamps,
                "price": [0.462, 0.462, 0.463, 0.463, 0.464, 0.464],
                "volume": [5.0, 7.0, 5.0, 2.0, 1.0, 4.0],
                "direction": ["bid"] * 6,
            }
        )
        depth.attrs["tick_size"] = 0.001
        data = _concepts._prepare_level_change_histogram(
            depth, price_from=0.45, price_to=0.50
        )
        assert np.diff(data["edges"]) == pytest.approx(0.001)
        assert data["edges"][0] >= 0


class TestEventsHistogramBackendsAgree:
    @pytest.fixture
    def data(self) -> dict:
        events = _changes(
            [0.29, 0.30, 0.30, 0.31], ["bid", "bid", "ask", "ask"], tick_size=0.01
        )
        return prepare.events_histogram(events, val="price")

    def test_matplotlib_draws_outlines_with_no_fill_and_no_legend_title(
        self, data: dict
    ) -> None:
        ax = plot("events_histogram", **data).axes[0]
        assert len(ax.patches) == 2
        assert not any(patch.get_fill() for patch in ax.patches)
        legend = ax.get_legend()
        assert legend.get_title().get_text() == ""
        assert [t.get_text() for t in legend.get_texts()] == ["bid", "ask"]
        assert ax.get_xlim() == pytest.approx(data["x_range"])
        assert ax.get_xlim()[0] >= 0

    def test_plotly_draws_the_same_outlines_and_range(self, data: dict) -> None:
        pytest.importorskip("plotly.graph_objects")
        fig = plot("events_histogram", backend="plotly", **data)
        assert [trace.name for trace in fig.data] == ["bid", "ask"]
        for trace in fig.data:
            assert trace.marker.color == "rgba(0,0,0,0)"
            np.testing.assert_allclose(trace.x, data["edges"][:-1])
            np.testing.assert_allclose(trace.width, np.diff(data["edges"]))
        assert list(fig.layout.xaxis.range) == pytest.approx(data["x_range"])


class TestVolumeProfileBars:
    def test_a_bar_is_centred_on_its_price(self) -> None:
        data = prepare.volume_profile(_trades([0.30, 0.30, 0.29], tick_size=0.01))
        profile = data["profile"]
        assert profile["price_mid"].tolist() == pytest.approx([0.29, 0.30])
        assert profile["price_last"].tolist() == pytest.approx([0.29, 0.30])
        assert data["bin_height"] == pytest.approx(0.01)

    def test_a_bin_of_several_ticks_is_centred_on_its_prices(self) -> None:
        prices = [100.00 + 0.01 * i for i in range(10)]
        data = prepare.volume_profile(_trades(prices, tick_size=0.01), price_bins=5)
        profile = data["profile"]
        assert profile["price_mid"].tolist() == pytest.approx(
            [100.005, 100.025, 100.045, 100.065, 100.085]
        )
        assert profile["price_last"].iloc[0] == pytest.approx(100.01)
        assert data["bin_height"] == pytest.approx(0.02)

    def test_integer_tick_prices_are_centred_the_same_way(self) -> None:
        trades = _trades([30, 30, 29], tick_size=0.01)
        trades["price"] = trades["price"].astype(np.int64)
        data = prepare.volume_profile(trades)
        assert data["profile"]["price_mid"].tolist() == pytest.approx([0.29, 0.30])

    def test_one_price_has_room_around_it_and_stays_above_zero(self) -> None:
        data = prepare.volume_profile(_trades([0.02, 0.02], tick_size=0.01))
        low, high = data["y_range"]
        assert low >= 0
        assert high - low >= 5 * data["bin_height"]
        assert low <= 0.015 and high >= 0.025

    @pytest.mark.parametrize("backend", ["matplotlib", "plotly", "bokeh"])
    def test_every_backend_draws_the_bar_around_its_price(self, backend: str) -> None:
        pytest.importorskip(backend)
        data = prepare.volume_profile(_trades([0.30, 0.30], tick_size=0.01))
        fig = plot("volume_profile", backend=backend, **data)
        if backend == "matplotlib":
            bars = [p for p in fig.axes[0].patches if p.get_width() > 0]
            spans = {(round(b.get_y(), 6), round(b.get_height(), 6)) for b in bars}
        elif backend == "plotly":
            spans = {
                (round(float(t.y[0]) - t.width / 2, 6), round(t.width, 6))
                for t in fig.data
            }
        else:
            spans = {
                (
                    round(
                        float(r.data_source.data["price"][0]) - r.glyph.height / 2, 6
                    ),
                    round(r.glyph.height, 6),
                )
                for r in fig.renderers
            }
        assert spans == {(0.295, 0.01)}
