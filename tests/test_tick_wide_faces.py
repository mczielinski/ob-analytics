"""Depth Bands, L1 Quote, Price View and Transaction Costs on a book a few ticks wide."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ob_analytics.depth import _tick_bands, depth_bands, summarize_depth
from ob_analytics.visualization import plot, prepare
from ob_analytics.visualization._data import (
    DEPTH_BAND_LEGEND,
    _held_average,
    _held_segments,
    _with_room,
)

T0 = pd.Timestamp("2026-12-07 14:00:00", tz="UTC")
TICK = 0.01


def _at(seconds: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(seconds=seconds)


def _depth(rows: list[tuple[float, str, int, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": [_at(r[0]) for r in rows],
            "price": [r[2] for r in rows],
            "volume": [r[3] for r in rows],
            "direction": pd.Categorical([r[1] for r in rows], ["bid", "ask"]),
        }
    )


def _prediction_market_summary(depth_bps: int = 25) -> pd.DataFrame:
    """A book near 0.37 with a 0.01 tick: the best bid steps down at 10 s."""
    summary = summarize_depth(
        _depth(
            [
                (0, "bid", 37, 100.0),
                (0, "bid", 36, 5000.0),
                (0, "bid", 35, 70.0),
                (0, "ask", 38, 200.0),
                (0, "ask", 39, 3000.0),
                (0, "ask", 40, 40.0),
                (10, "bid", 37, 0.0),
                (20, "bid", 37, 100.0),
            ]
        ),
        depth_bps=depth_bps,
    )
    display = summary.astype({"best_bid_price": float, "best_ask_price": float})
    display[["best_bid_price", "best_ask_price"]] *= TICK
    display.attrs["tick_size"] = TICK
    return display


def _state(bands: pd.DataFrame, seconds: float) -> pd.Series:
    return bands.loc[bands["timestamp"] == _at(seconds)].iloc[0]


class TestTickBands:
    def test_each_tick_keeps_its_column_when_the_best_price_moves(self) -> None:
        bands = _tick_bands(_prediction_market_summary())
        assert bands is not None

        before, during = _state(bands, 0), _state(bands, 10)

        assert before["bid_vol0ticks"] == 100.0
        assert before["bid_vol1ticks"] == 5000.0
        assert during["bid_vol0ticks"] == 5000.0
        assert during["bid_vol1ticks"] == 70.0
        assert before["ask_vol0ticks"] == during["ask_vol0ticks"] == 200.0
        assert before["ask_vol1ticks"] == during["ask_vol1ticks"] == 3000.0

    def test_holds_the_same_volume_as_the_depth_bins(self) -> None:
        summary = _prediction_market_summary()
        by_tick = _tick_bands(summary)
        by_bin = depth_bands(summary)
        assert by_tick is not None

        for side in ("bid", "ask"):
            ticks = by_tick.filter(regex=f"^{side}_vol").sum(axis=1)
            bins = by_bin.filter(regex=f"^{side}_vol").sum(axis=1)
            assert ticks.tolist() == bins.tolist()

    def test_integer_tick_prices_need_no_tick_size(self) -> None:
        summary = _prediction_market_summary()
        raw = summary.copy()
        raw[["best_bid_price", "best_ask_price"]] = (
            (raw[["best_bid_price", "best_ask_price"]] / TICK).round().astype("int64")
        )
        raw.attrs = {}

        bands = _tick_bands(raw)
        from_display_prices = _tick_bands(summary)

        assert bands is not None
        assert from_display_prices is not None
        pd.testing.assert_frame_equal(bands, from_display_prices)

    def test_float_prices_without_a_tick_size_are_not_read(self) -> None:
        summary = _prediction_market_summary()
        summary.attrs = {}
        assert _tick_bands(summary) is None

    def test_bins_wider_than_a_tick_are_not_read(self) -> None:
        assert _tick_bands(_prediction_market_summary(depth_bps=500)) is None


class TestHeldAverage:
    def test_weights_each_state_by_the_time_it_was_held(self) -> None:
        times = pd.DatetimeIndex([_at(0), _at(1.5)])
        values = np.array([[10.0], [30.0]])

        index, means = _held_average(times, values, _at(0), _at(4), pd.Timedelta("2s"))

        assert index.tolist() == [_at(0), _at(2), _at(4)]
        assert means[:, 0].tolist() == [15.0, 30.0, 30.0]

    def test_a_step_with_no_row_keeps_the_state_it_began_with(self) -> None:
        times = pd.DatetimeIndex([_at(0)])
        index, means = _held_average(
            times, np.array([[7.0]]), _at(0), _at(3), pd.Timedelta("1s")
        )
        assert means[:, 0].tolist() == [7.0, 7.0, 7.0, 7.0]
        assert len(index) == 4

    def test_steps_before_the_first_row_are_left_out(self) -> None:
        times = pd.DatetimeIndex([_at(2.5)])
        index, means = _held_average(
            times, np.array([[4.0]]), _at(0), _at(4), pd.Timedelta("1s")
        )
        assert index[0] == _at(2)
        assert means[:, 0].tolist() == [4.0, 4.0, 4.0]


class TestDepthBandsOnATickWideBook:
    def test_bands_are_whole_ticks_named_in_ticks(self) -> None:
        data = prepare.depth_bands(_prediction_market_summary())

        assert data["unit"] == "ticks"
        assert data["bids_cols"][:2] == ["best bid", "bid, 1 tick away"]
        assert data["asks_cols"][:3] == [
            "best ask",
            "ask, 1 tick away",
            "ask, 2 ticks away",
        ]
        assert "1 tick = 0.01" in data["legend_title"]
        assert "each band is one tick" in data["notice"]

    def test_resting_size_stays_in_its_band_while_the_best_bid_moves(self) -> None:
        data = prepare.depth_bands(_prediction_market_summary())
        asks = data["asks_cumsum"]

        one_tick_away = asks["ask, 1 tick away"] - asks["best ask"]

        assert one_tick_away.nunique() == 1
        assert one_tick_away.iloc[0] == 3000.0

    def test_the_legend_lists_only_bands_that_hold_size(self) -> None:
        data = prepare.depth_bands(_prediction_market_summary())
        labels = [label for label, _ in data["legend_entries"]]

        assert "bid, 2 ticks away" in data["bids_cols"]
        assert labels == [
            "ask, 2 ticks away",
            "ask, 1 tick away",
            "best ask",
            "best bid",
            "bid, 1 tick away",
        ]

    def test_the_volume_axis_has_room_and_no_negative_labels(self) -> None:
        data = prepare.depth_bands(_prediction_market_summary())
        low, high = data["y_range"]

        assert low < -data["max_bid"] and high > data["max_ask"]
        assert 0.0 in data["y_ticks"]
        assert not any(text.startswith("-") for text in data["y_tick_text"])
        assert any(tick < 0 for tick in data["y_ticks"])

    def test_the_payload_names_the_size_of_each_side(self) -> None:
        data = prepare.depth_bands(_prediction_market_summary())

        assert data["ask_volume"].max() == data["max_ask"] == 3240.0
        assert data["bid_volume"].max() == data["max_bid"]
        assert (data["bid_volume"] >= 0).all()
        assert len(data["ask_volume"]) == len(data["asks_cumsum"])

    def test_the_notice_names_the_window_and_the_step(self) -> None:
        data = prepare.depth_bands(_prediction_market_summary())
        assert data["notice"].startswith(
            "14:00:00 to 14:00:20 UTC (20 s), averaged over steps of 1 s."
        )

    def test_the_window_opens_on_the_state_before_it(self) -> None:
        data = prepare.depth_bands(
            _prediction_market_summary(), start_time=_at(12), end_time=_at(18)
        )
        bids = -data["bids_cumsum_neg"]

        assert bids.index[0] == _at(12)
        assert (bids["best bid"] == 5000.0).all()

    def test_edges_are_left_out_of_a_long_window(self) -> None:
        summary = _prediction_market_summary()
        assert prepare.depth_bands(summary)["edges"]
        assert not prepare.depth_bands(summary, end_time=_at(400))["edges"]
        assert not prepare.depth_bands(summary, perc_line=False)["edges"]


class TestDepthBandsWhenABinIsAFewTicksWide:
    @staticmethod
    def _summary(price: float, tick_size: float | None) -> pd.DataFrame:
        columns: dict = {
            "timestamp": [_at(s) for s in range(5)],
            "best_bid_price": price,
            "best_ask_price": price + 0.01,
        }
        for bps in range(25, 501, 25):
            columns[f"bid_vol{bps}bps"] = 1.0
            columns[f"ask_vol{bps}bps"] = 2.0
        summary = pd.DataFrame(columns)
        if tick_size is not None:
            summary.attrs["tick_size"] = tick_size
        return summary

    def test_narrow_bins_are_added_up_into_wider_bands(self) -> None:
        data = prepare.depth_bands(self._summary(0.47, 0.001))

        assert data["unit"] == "bps"
        assert data["asks_cols"] == [
            "ask, 0–1%",
            "ask, 1–2%",
            "ask, 2–3%",
            "ask, 3–4%",
            "ask, 4–5%",
        ]
        assert data["asks_cumsum"].iloc[0].tolist() == [8.0, 16.0, 24.0, 32.0, 40.0]
        assert "adds up 4 depth bins" in data["notice"]

    def test_wide_bins_are_drawn_one_band_each(self) -> None:
        data = prepare.depth_bands(self._summary(350.0, 0.01))

        assert len(data["asks_cols"]) == 20
        assert data["asks_cols"][0] == "ask, 0–25 bps"
        assert len(data["legend_entries"]) == 2 * DEPTH_BAND_LEGEND

    def test_an_unknown_tick_draws_one_band_per_bin(self) -> None:
        data = prepare.depth_bands(self._summary(0.47, None))
        assert len(data["asks_cols"]) == 20


class TestPriceAxisRoom:
    def test_a_one_tick_span_gains_half_a_tick_each_side(self) -> None:
        assert _with_room((0.29, 0.30), 0.01) == pytest.approx((0.285, 0.305))

    def test_a_wide_span_gains_a_share_of_itself(self) -> None:
        assert _with_room((100.0, 200.0), 0.01) == pytest.approx((92.0, 208.0))

    def test_a_single_price_still_gets_room(self) -> None:
        room = _with_room((0.5, 0.5))
        assert room is not None
        assert room[0] < 0.5 < room[1]

    def test_nothing_to_frame_stays_nothing(self) -> None:
        assert _with_room(None) is None


def _one_tick_l1() -> pd.DataFrame:
    rows = [
        (0, 0.29, 0.30, np.nan),
        (1, 0.29, 0.30, 0.30),
        (2, 0.29, 0.30, 0.29),
        (3, 0.29, 0.30, 0.30),
        (4, 0.29, 0.30, 0.30),
    ]
    frame = pd.DataFrame(
        rows, columns=["s", "best_bid_price", "best_ask_price", "last_price"]
    )
    frame.insert(0, "timestamp", [_at(s) for s in frame.pop("s")])
    return frame


class TestL1QuoteOnAOneTickMarket:
    def test_the_quotes_are_off_the_frame(self) -> None:
        low, high = prepare.l1_ticker(_one_tick_l1())["y_range"]
        assert low == pytest.approx(0.285)
        assert high == pytest.approx(0.305)

    def test_the_last_trade_is_level_lines_with_no_vertical_line(self) -> None:
        data = prepare.l1_ticker(_one_tick_l1())
        times, prices = data["last_held_time"], data["last_held_price"]

        drawn = pd.DataFrame({"t": times, "p": prices})
        segments = drawn.assign(run=drawn["p"].isna().cumsum()).dropna()
        assert len(segments) > 0
        assert (segments.groupby("run")["p"].nunique() == 1).all()
        assert segments.groupby("run")["p"].first().tolist() == [0.30, 0.29, 0.30]
        assert segments["t"].iloc[-1] == _at(4)

    def test_held_segments_end_each_level_where_the_next_begins(self) -> None:
        stamps = pd.Series([_at(0), _at(1), _at(2)])
        times, prices = _held_segments(stamps, np.array([5.0, 5.0, 6.0]))

        assert prices[:2].tolist() == [5.0, 5.0]
        assert prices[2] == 5.0 and times[2] == _at(2)
        assert np.isnan(prices[3]) and pd.isna(times[3])
        assert prices[4] == 6.0 and times[4] == _at(2)

    def test_a_quote_inside_the_axis_is_not_marked(self) -> None:
        data = prepare.l1_ticker(_one_tick_l1())
        assert data["clipped"].empty
        assert data["notice"] == ""

    def test_a_quote_off_the_axis_is_marked_where_it_leaves(self) -> None:
        rows = [(s, 99.0, 101.0, 100.0) for s in range(300)]
        rows[150] = (150, 99.0, 500.0, 100.0)
        rows[151] = (151, 99.0, 500.0, 100.0)
        rows[200] = (200, 1.0, 101.0, 100.0)
        frame = pd.DataFrame(
            rows, columns=["s", "best_bid_price", "best_ask_price", "last_price"]
        )
        frame.insert(0, "timestamp", [_at(s) for s in frame.pop("s")])

        data = prepare.l1_ticker(frame)

        clipped = data["clipped"]
        assert clipped["timestamp"].tolist() == [_at(150), _at(200)]
        assert clipped["side"].tolist() == ["ask", "bid"]
        assert clipped["edge"].tolist() == ["high", "low"]
        assert "(2 times)" in data["notice"]


class TestPriceViewOnAOneTickBook:
    def test_the_quotes_are_off_the_frame(self) -> None:
        summary = pd.DataFrame(
            {
                "timestamp": [_at(s) for s in range(4)],
                "best_bid_price": 0.29,
                "best_ask_price": 0.30,
                "best_bid_vol": 10.0,
                "best_ask_vol": 30.0,
            }
        )
        data = prepare.price_view(summary)
        low, high = data["y_range"]

        assert low < 0.29 - 0.004 and high > 0.30 + 0.004
        assert low < float(np.nanmin(data["microprice"]))


def _costs(mid: float, spread: float, trades: int = 40) -> pd.DataFrame:
    bps = spread / mid * 1e4
    costs = pd.DataFrame(
        {
            "timestamp": [_at(s) for s in range(trades)],
            "volume": 1.0,
            "mid_price": mid,
            "effective_spread": spread,
            "effective_spread_bps": bps,
            "realized_spread_bps": bps,
            "price_impact_bps": 0.0,
        }
    )
    costs.attrs["horizon"] = "1min"
    return costs


class TestTransactionCostsNearZero:
    def test_the_axis_runs_from_zero(self) -> None:
        data = prepare.transaction_costs(_costs(0.0145, 0.001))
        low, high = data["y_range"]

        assert low < 0
        assert high > 689

    def test_a_cost_of_hundreds_of_bps_is_also_given_in_price(self) -> None:
        data = prepare.transaction_costs(_costs(0.0145, 0.001))
        assert data["notice"] == (
            "The median effective spread is 0.001 in price: "
            "690 bps of a mid-price near 0.0145."
        )

    def test_a_small_cost_is_given_in_bps_only(self) -> None:
        data = prepare.transaction_costs(_costs(100.0, 0.02))
        assert data["notice"] == ""

    def test_costs_without_price_columns_draw_as_before(self) -> None:
        costs = _costs(0.0145, 0.001).drop(columns=["mid_price", "effective_spread"])
        assert prepare.transaction_costs(costs)["notice"] == ""


@pytest.fixture
def close_figures():
    yield
    plt.close("all")


@pytest.mark.usefixtures("close_figures")
class TestMatplotlibFaces:
    def test_depth_bands_draws_steps_with_plain_labels(self) -> None:
        data = prepare.depth_bands(_prediction_market_summary())
        fig = plot("depth_bands", "L2", **data)
        ax = fig.axes[0]

        assert ax.get_xlabel() == "Time (UTC)"
        assert ax.get_ylabel().startswith("Resting volume")
        assert not any("−" in t.get_text() for t in ax.get_yticklabels())
        legend = ax.get_legend()
        assert legend.get_title().get_text().startswith("Distance from the best price")
        assert [t.get_text() for t in legend.get_texts()] == [
            label for label, _ in data["legend_entries"]
        ]

    def test_l1_quote_legend_is_outside_the_axes(self) -> None:
        fig = plot("l1_ticker", **prepare.l1_ticker(_one_tick_l1()))
        ax = fig.axes[0]
        fig.canvas.draw()

        legend_box = ax.get_legend().get_window_extent()
        assert legend_box.x0 >= ax.get_window_extent().x1
        low, high = ax.get_ylim()
        assert low < 0.29 and high > 0.30

    def test_price_view_names_the_quote_lines(self) -> None:
        summary = pd.DataFrame(
            {
                "timestamp": [_at(s) for s in range(4)],
                "best_bid_price": 0.29,
                "best_ask_price": 0.30,
                "best_bid_vol": 10.0,
                "best_ask_vol": 30.0,
            }
        )
        fig = plot("price_view", "L2", **prepare.price_view(summary))
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]

        assert {"best bid", "best ask", "spread", "mid", "microprice"} <= set(labels)

    def test_transaction_costs_shows_zero(self) -> None:
        fig = plot(
            "transaction_costs", **prepare.transaction_costs(_costs(0.0145, 0.001))
        )
        low, high = fig.axes[0].get_ylim()
        assert low < 0
        assert high > 690


class TestPlotlyFaces:
    def test_depth_bands_matches_the_matplotlib_face(self) -> None:
        pytest.importorskip("plotly")
        data = prepare.depth_bands(_prediction_market_summary())
        fig = plot("depth_bands", "L2", backend="plotly", **data)

        bands = [t for t in fig.data if not t.showlegend]
        assert len(bands) == len(data["all_cols"])
        assert all(t.line.shape == "hv" for t in bands)
        assert [t.name for t in fig.data if t.showlegend] == [
            label for label, _ in data["legend_entries"]
        ]
        assert list(fig.layout.yaxis.ticktext) == data["y_tick_text"]
        assert tuple(fig.layout.yaxis.range) == data["y_range"]

    def test_l1_quote_marks_a_quote_off_the_axis(self) -> None:
        pytest.importorskip("plotly")
        rows = [(s, 99.0, 101.0, 100.0) for s in range(300)]
        rows[150] = (150, 99.0, 500.0, 100.0)
        frame = pd.DataFrame(
            rows, columns=["s", "best_bid_price", "best_ask_price", "last_price"]
        )
        frame.insert(0, "timestamp", [_at(s) for s in frame.pop("s")])
        data = prepare.l1_ticker(frame)

        fig = plot("l1_ticker", backend="plotly", **data)

        marks = [t for t in fig.data if t.name == "quote off the axis"]
        assert len(marks) == 1
        assert marks[0].marker.symbol == "triangle-up"
        assert tuple(fig.layout.yaxis.range) == data["y_range"]

    def test_price_view_and_costs_use_the_payload_range(self) -> None:
        pytest.importorskip("plotly")
        costs = prepare.transaction_costs(_costs(0.0145, 0.001))
        fig = plot("transaction_costs", backend="plotly", **costs)
        assert tuple(fig.layout.yaxis.range) == costs["y_range"]


def test_plotly_price_view_lists_the_legend_from_ask_to_bid() -> None:
    pytest.importorskip("plotly")
    summary = pd.DataFrame(
        {
            "timestamp": [_at(s) for s in range(4)],
            "best_bid_price": 0.29,
            "best_ask_price": 0.30,
            "best_bid_vol": 10.0,
            "best_ask_vol": 30.0,
        }
    )
    data = prepare.price_view(summary)
    fig = plot("price_view", "L2", backend="plotly", **data)

    ranked = sorted(fig.data, key=lambda t: t.legendrank)
    assert [t.name for t in ranked] == [
        "best ask",
        "spread",
        "mid",
        "microprice",
        "best bid",
    ]
    assert fig.layout.legend.traceorder == "normal"
    assert tuple(fig.layout.yaxis.range) == data["y_range"]


class TestBookShapeOnATickWideBook:
    def test_each_bar_is_one_tick(self) -> None:
        data = prepare.book_shape(_prediction_market_summary())

        assert data["bps"].tolist()[:3] == [1, 2, 3]
        assert set(data["width"].tolist()) == {1.0}
        assert "ticks; 1 tick = 0.01" in data["x_label"]
        assert "each bar is one tick" in data["notice"]

    def test_the_size_one_tick_away_is_one_bar_while_the_best_bid_moves(self) -> None:
        data = prepare.book_shape(_prediction_market_summary())

        assert data["ask_volume"][:3].tolist() == [200.0, 3000.0, 40.0]
        assert data["bid_volume"].max() > 2500.0

    def test_wide_bins_keep_the_axis_in_bps(self) -> None:
        data = prepare.book_shape(_prediction_market_summary(depth_bps=500))

        assert "(bps)" in data["x_label"]
