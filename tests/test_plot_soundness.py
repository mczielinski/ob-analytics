"""Rules that keep a plot from showing what the data does not say."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ob_analytics.visualization._data_book import (
    BOOK_BARS_PER_AXIS,
    REPLAY_SIZE_TIMES_USUAL,
    book_bar_thickness,
    prepare_book_replay_data,
)
from ob_analytics.visualization._data_common import (
    WIDE_TICK_BPS,
    blank_off_axis,
    held_until,
    wide_tick_note,
)
from ob_analytics.visualization._data_depth import (
    COARSE_LEVEL_MAX_STEPS,
    DEPTH_COLORMAP,
    _reach_of_a_coarse_level,
)
from ob_analytics.visualization._data_events import (
    _rate_text,
    _share_text,
    _usual_price_step,
    _whole_tick_bins,
)
from ob_analytics.visualization._data_measures import (
    _flow_axis,
    _vpin_without_pauses,
)
from ob_analytics.visualization._data_orders import (
    _one_row_per_level,
    prepare_order_lifetime_data,
)
from ob_analytics.visualization._data_trades import (
    prepare_cumulative_signed_volume_data,
    prepare_trade_tape_l2_data,
    prepare_volume_profile_data,
    without_stub_quotes,
)
from ob_analytics.visualization._labels import (
    NOTICE_LINE_CHARS,
    notice_lines,
    plot_words,
    price_label,
)
from ob_analytics.visualization._palette import (
    SEQUENTIAL_RAMP,
    sequential_colorscale,
)
from ob_analytics.visualization.gallery import (
    PREDICTION_PRICE_UNIT,
    _kyle_window,
    price_unit_of,
    size_unit_of,
)

T0 = pd.Timestamp("2026-12-07 14:00:00", tz="UTC")


def _at(seconds: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(seconds=seconds)


def _luminance(colour: Any) -> float:
    red, green, blue = mcolors.to_rgb(colour)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


class TestHeldUntil:
    def test_the_last_row_is_repeated_at_the_end(self) -> None:
        line = pd.DataFrame({"timestamp": [_at(0), _at(5)], "mid": [1.0, 2.0]})

        held = held_until(line, _at(60))

        assert held["timestamp"].tolist() == [_at(0), _at(5), _at(60)]
        assert held["mid"].tolist() == [1.0, 2.0, 2.0]

    def test_a_line_that_reaches_the_end_is_returned_as_it_is(self) -> None:
        line = pd.DataFrame({"timestamp": [_at(0), _at(60)], "mid": [1.0, 2.0]})

        assert held_until(line, _at(60)) is line
        assert held_until(line, None) is line


class TestBlankOffAxis:
    def test_a_value_outside_the_axis_is_blank(self) -> None:
        line = pd.DataFrame({"mid": [100.0, 5.0, 101.0, 900.0]})

        blanked = blank_off_axis(line, "mid", (90.0, 110.0))

        assert blanked["mid"].isna().tolist() == [False, True, False, True]
        assert line["mid"].notna().all()

    def test_a_line_inside_the_axis_is_returned_as_it_is(self) -> None:
        line = pd.DataFrame({"mid": [100.0, 101.0]})

        assert blank_off_axis(line, "mid", (90.0, 110.0)) is line
        assert blank_off_axis(line, "mid", None) is line


class TestWideTickNote:
    def test_a_tick_of_many_bps_is_named(self) -> None:
        note = wide_tick_note(0.001, 0.008)

        assert "One tick (0.001)" in note
        assert "1,200 bps" in note or "1,300 bps" in note

    def test_a_narrow_tick_has_no_note(self) -> None:
        assert 1e4 * 0.01 / 280.0 < WIDE_TICK_BPS
        assert wide_tick_note(0.01, 280.0) == ""

    def test_an_unknown_tick_or_price_has_no_note(self) -> None:
        assert wide_tick_note(None, 0.5) == ""
        assert wide_tick_note(0.01, None) == ""
        assert wide_tick_note(0.01, float("nan")) == ""
        assert wide_tick_note(0.01, 0.0) == ""


class TestColourRamps:
    def test_the_lowest_count_colour_is_not_near_white(self) -> None:
        assert _luminance(SEQUENTIAL_RAMP[0]) < 0.9

    def test_the_count_ramp_gets_darker_with_the_value(self) -> None:
        shades = [_luminance(colour) for colour in SEQUENTIAL_RAMP]

        assert shades == sorted(shades, reverse=True)

    def test_the_colorscale_runs_from_zero_to_one(self) -> None:
        scale = sequential_colorscale()

        assert scale[0] == [0.0, SEQUENTIAL_RAMP[0]]
        assert scale[-1] == [1.0, SEQUENTIAL_RAMP[-1]]

    def test_the_depth_heatmap_is_light_for_a_small_size(self) -> None:
        cmap = plt.get_cmap(DEPTH_COLORMAP)

        assert _luminance(cmap(0.0)) > _luminance(cmap(1.0))


class TestFlowAxis:
    def test_one_far_window_does_not_set_the_axis(self) -> None:
        flow = pd.Series(np.r_[np.linspace(-100.0, 100.0, 99), -50_000.0])

        x_range, sentence = _flow_axis(flow)

        assert x_range is not None
        assert -500.0 < x_range[0] <= -100.0
        assert 100.0 <= x_range[1] < 500.0
        assert "1 window is beyond it" in sentence
        assert "-50,000" in sentence

    def test_an_even_spread_leaves_the_axis_to_the_data(self) -> None:
        assert _flow_axis(pd.Series(np.linspace(-100.0, 100.0, 100))) == (None, "")

    def test_a_few_windows_leave_the_axis_to_the_data(self) -> None:
        assert _flow_axis(pd.Series([1.0, 2.0, 1e9])) == (None, "")


class TestVpinBucketsAcrossAPause:
    def _buckets(self) -> pd.DataFrame:
        starts = [_at(60 * i) for i in range(60)]
        ends = [_at(60 * (i + 1)) for i in range(60)]
        ends[29] = _at(60 * 30 + 6 * 3600)
        for i in range(30, 60):
            starts[i] += pd.Timedelta(hours=6)
            ends[i] += pd.Timedelta(hours=6)
        return pd.DataFrame({"timestamp_start": starts, "timestamp_end": ends})

    def test_the_bucket_that_spans_the_pause_has_no_width(self) -> None:
        table = self._buckets()

        drawn, changed = _vpin_without_pauses(table)

        assert changed == 1
        width = drawn["timestamp_end"] - drawn["timestamp_start"]
        assert width.iloc[29] == pd.Timedelta(0)
        assert (width.drop(index=29) == pd.Timedelta(minutes=1)).all()

    def test_steady_buckets_are_returned_as_they_are(self) -> None:
        table = pd.DataFrame(
            {
                "timestamp_start": [_at(60 * i) for i in range(60)],
                "timestamp_end": [_at(60 * (i + 1)) for i in range(60)],
            }
        )

        drawn, changed = _vpin_without_pauses(table)

        assert changed == 0
        assert drawn is table


class TestALevelOnACoarsePriceGrid:
    def test_a_level_on_the_coarse_grid_fills_its_grid_step(self) -> None:
        levels = np.array([0.096, 0.097, 0.098, 0.099, 0.10, 0.11, 0.12, 0.13])

        below, above = _reach_of_a_coarse_level(levels, 0.001)

        assert np.allclose(below[:4], 0.0)
        assert np.allclose(above[:3], 0.0)
        assert np.allclose(above[5:7], 0.005)
        assert np.allclose(below[5:7], 0.004)

    def test_the_first_level_of_the_coarse_grid_fills_its_grid_step(self) -> None:
        levels = np.r_[np.arange(95, 100) / 1000, np.arange(10, 15) / 100]

        _, above = _reach_of_a_coarse_level(levels, 0.001)

        assert above[5] == pytest.approx(0.005)

    def test_a_level_never_reaches_past_half_the_way_to_the_next(self) -> None:
        levels = np.array([0.096, 0.097, 0.098, 0.099, 0.10, 0.11, 0.12, 0.13])

        below, above = _reach_of_a_coarse_level(levels, 0.001)

        assert (levels[:-1] + above[:-1] < levels[1:] - below[1:] + 1e-12).all()

    def test_a_fine_grid_is_drawn_one_row_per_level(self) -> None:
        levels = np.arange(100.0, 100.2, 0.01)

        below, above = _reach_of_a_coarse_level(levels, 0.01)

        assert not below.any()
        assert not above.any()

    def test_levels_far_apart_are_not_taken_for_a_grid(self) -> None:
        step = (COARSE_LEVEL_MAX_STEPS + 100) * 0.01
        levels = np.arange(0.0, 10 * step, step)

        below, above = _reach_of_a_coarse_level(levels, 0.01)

        assert not below.any()
        assert not above.any()


class TestEventRateAtTheEndsOfTheWindow:
    def _payload(self, seconds: np.ndarray) -> dict:
        from ob_analytics.visualization._data_events import _event_rate_payload

        changes = pd.DataFrame(
            {
                "timestamp": [_at(s) for s in seconds],
                "action": pd.Categorical(["created"] * len(seconds)),
            }
        )
        return _event_rate_payload(
            changes,
            {"created": "created"},
            start_time=None,
            end_time=None,
            time_bins=4,
            what="events",
        )

    def test_a_steady_rate_is_level_to_both_ends(self) -> None:
        data = self._payload(np.arange(50.0, 130.0, 0.1))

        rate = data["layers"][0]["top"]

        assert np.allclose(rate, 10.0, rtol=0.05)

    def test_the_bars_start_at_the_first_event_and_end_one_gap_after_the_last(
        self,
    ) -> None:
        data = self._payload(np.arange(50.0, 130.0, 0.1))

        assert pd.Timestamp(data["times"][0]) == _at(50.0)
        assert pd.Timestamp(data["times"][-1]) == _at(130.0)


class TestStubQuotes:
    def _quotes(self, asks: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "timestamp": [_at(i) for i in range(len(asks))],
                "best_bid_price": 100.0,
                "best_ask_price": asks,
            }
        )

    def test_a_quote_far_wider_than_usual_is_left_out(self) -> None:
        quotes = self._quotes([100.01, 100.01, 106.36, 100.02, 100.01])

        kept = without_stub_quotes(quotes)

        assert kept["best_ask_price"].tolist() == [100.01, 100.01, 100.02, 100.01]

    def test_a_market_that_is_always_wide_keeps_its_quotes(self) -> None:
        quotes = self._quotes([106.0, 106.5, 107.0])

        assert without_stub_quotes(quotes) is quotes

    def test_the_tape_holds_the_last_mid_through_a_stub_quote(self) -> None:
        quotes = self._quotes([100.02, 100.02, 106.36, 100.02, 100.02])
        trades = pd.DataFrame(
            {
                "timestamp": [_at(0.5), _at(2.5), _at(3.5)],
                "price": [100.02, 100.02, 100.0],
                "volume": 1.0,
                "direction": ["buy", "buy", "sell"],
            }
        )

        data = prepare_trade_tape_l2_data(trades, quotes)

        assert data["mid_line"]["mid"].dropna().max() == pytest.approx(100.01)
        assert data["y_range"][1] < 101


class TestPredictionMarketWords:
    def _run(self, venue: str | None) -> Any:
        depth = pd.DataFrame({"timestamp": [_at(0)]})
        if venue is not None:
            depth["venue"] = venue
        empty = pd.DataFrame({"timestamp": pd.DatetimeIndex([], tz="UTC")})
        return SimpleNamespace(
            trades=empty,
            events=empty,
            depth=depth,
            _keep=lambda key, build: build(),
        )

    @pytest.mark.parametrize(
        ("venue", "unit"), [("kalshi", "contracts"), ("polymarket", "shares")]
    )
    def test_a_prediction_venue_names_its_unit_and_its_price(
        self, venue: str, unit: str
    ) -> None:
        run = self._run(venue)

        assert size_unit_of(run) == unit
        assert price_unit_of(run) == PREDICTION_PRICE_UNIT

    @pytest.mark.parametrize("venue", ["bitstamp", None])
    def test_any_other_run_says_nothing(self, venue: str | None) -> None:
        run = self._run(venue)

        assert size_unit_of(run) is None
        assert price_unit_of(run) is None

    def test_a_price_axis_says_what_a_price_is(self) -> None:
        assert price_label() == "Price"
        with plot_words(price_unit=PREDICTION_PRICE_UNIT):
            assert price_label() == f"Price ({PREDICTION_PRICE_UNIT})"
            assert price_label("Execution price").startswith("Execution price (0")


class TestSmallTexts:
    def test_a_share_that_rounds_to_zero_says_under_a_tenth(self) -> None:
        assert _share_text(0.004) == "under 0.1%"
        assert _share_text(0.0) == "under 0.1%"
        assert _share_text(1.26) == "1.3%"

    def test_a_rate_under_ten_keeps_two_figures(self) -> None:
        assert _rate_text(0.43) == "0.43"
        assert _rate_text(414.2) == "414"
        assert _rate_text(0.0) == "0"

    def test_a_bitstamp_symbol_names_its_base(self) -> None:
        events = pd.DataFrame({"venue": ["bitstamp"], "symbol": ["btcusd"]})
        empty = pd.DataFrame({"timestamp": []})
        run: Any = SimpleNamespace(
            trades=empty, events=events, depth=empty, _keep=lambda key, build: build()
        )

        assert size_unit_of(run) == "BTC"


class TestSecondReview:
    def test_a_ladder_bar_is_never_thinner_than_the_axis_can_show(self) -> None:
        side = pd.DataFrame({"price": [47_260.00, 47_260.01, 47_340.00]})

        assert book_bar_thickness(side) == pytest.approx(80.0 / BOOK_BARS_PER_AXIS)

    def test_a_ladder_of_neighbouring_ticks_keeps_bars_one_tick_thick(self) -> None:
        side = pd.DataFrame({"price": [347.00, 347.01, 347.02, 347.60]})

        assert book_bar_thickness(side) == pytest.approx(0.01)

    def test_histogram_bins_hold_whole_steps_of_the_coarse_grid(self) -> None:
        ticks = np.r_[np.arange(1, 101), np.arange(110, 830, 10)]

        assert _usual_price_step(ticks) == 10
        _edges, index = _whole_tick_bins(ticks * 0.001, 0.001, None)
        coarse = np.bincount(index[ticks >= 100])
        assert coarse[coarse.nonzero()[0][0] :].min() == 1

    def test_the_changes_map_gives_each_price_level_one_row(self) -> None:
        edges = _one_row_per_level(np.array([0.67, 0.68, 0.68, 0.70]), 80)

        assert edges == pytest.approx([0.665, 0.675, 0.685, 0.695, 0.705])
        assert _one_row_per_level(np.arange(200.0), 80) is None

    def test_orders_that_ended_at_once_have_a_bar_apart(self) -> None:
        placed = pd.Timestamp("2026-01-05 10:00", tz="UTC")
        waits = [0.0, 0.0, 0.01, 0.1, 1.0, 10.0]
        life = pd.DataFrame(
            {
                "placed_ts": placed,
                "end_ts": [placed + pd.Timedelta(seconds=s) for s in waits],
                "outcome": [
                    "filled",
                    "cancelled",
                    "cancelled",
                    "filled",
                    "cancelled",
                    "filled",
                ],
            }
        )

        data = prepare_order_lifetime_data(life.iloc[:0], level="L3", lifecycles=life)

        assert data["x_tick_labels"][0] == "instant"
        assert data["filled_share"][0] == pytest.approx(100 / 3)
        assert data["cancelled_share"][0] == pytest.approx(100 / 3)
        assert data["filled_share"][1] == data["cancelled_share"][1] == 0
        assert data["edges"][0] < data["x_ticks"][0] < data["edges"][1]

    def test_the_signed_volume_line_covers_the_span_it_is_given(self) -> None:
        start = pd.Timestamp("2026-01-05 10:00", tz="UTC")
        trades = pd.DataFrame(
            {
                "timestamp": [start + pd.Timedelta(minutes=m) for m in (5, 6)],
                "price": [1.0, 1.0],
                "volume": [2.0, 3.0],
                "direction": ["buy", "sell"],
            }
        )
        end = start + pd.Timedelta(minutes=20)

        data = prepare_cumulative_signed_volume_data(
            trades, start_time=start, end_time=end, level="L2"
        )

        assert data["timestamp"].iloc[0] == start
        assert data["timestamp"].iloc[-1] == end
        assert list(data["cumulative_signed_volume"]) == [0.0, 2.0, -1.0, -1.0]

    def test_the_volume_profile_by_value_weighs_size_by_price(self) -> None:
        start = pd.Timestamp("2026-01-05 10:00", tz="UTC")
        trades = pd.DataFrame(
            {
                "timestamp": [start, start + pd.Timedelta(seconds=1)],
                "price": [0.01, 0.50],
                "volume": [1000.0, 100.0],
                "direction": ["buy", "buy"],
            }
        )
        trades.attrs["tick_size"] = 0.01

        size = prepare_volume_profile_data(trades, level="L2")["profile"]
        value = prepare_volume_profile_data(trades, level="L2", by="value")

        assert size["volume"].idxmax() == 0
        assert value["profile"]["volume"].idxmax() == len(value["profile"]) - 1
        assert value["x_label"].startswith("Value traded")

    def test_a_short_run_gets_a_short_kyle_window(self) -> None:
        start = pd.Timestamp("2026-01-05 10:00", tz="UTC")
        trades = pd.DataFrame({"timestamp": [start, start + pd.Timedelta(minutes=20)]})
        run: Any = SimpleNamespace(trades=trades)

        assert _kyle_window(run) == "15s"


class TestInteractiveBackends:
    def test_a_long_note_is_cut_into_lines(self) -> None:
        note = " ".join(["word"] * 80)

        lines = notice_lines(note)

        assert len(lines) > 1
        assert max(map(len, lines)) <= NOTICE_LINE_CHARS
        assert " ".join(lines) == note
        assert notice_lines("one\ntwo") == ["one", "two"]

    def test_one_huge_order_does_not_set_the_replay_size_axis(self) -> None:
        start = pd.Timestamp("2026-01-05 10:00", tz="UTC")
        rows = []
        for step in range(11):
            at = start + pd.Timedelta(seconds=step)
            big = 5000.0 if step == 5 else 10.0
            rows.append((at, 99.0, big, "bid"))
            rows.append((at, 101.0, 10.0, "ask"))
        depth = pd.DataFrame(
            rows, columns=["timestamp", "price", "volume", "direction"]
        )

        data = prepare_book_replay_data(depth=depth, level="L2", max_frames=11)

        assert data["size_max"] == pytest.approx(REPLAY_SIZE_TIMES_USUAL * 10.0)

    def test_bokeh_writes_the_lines_of_a_note_from_the_top_down(self) -> None:
        pytest.importorskip("bokeh")
        from bokeh.models import Title

        from ob_analytics.visualization._bokeh import _base_figure, _import_bokeh
        from ob_analytics.visualization._theme import DEFAULT_THEME

        note = "first " * 30 + "last " * 30

        fig = _base_figure(_import_bokeh(), DEFAULT_THEME, title="T", notice=note)

        outward = [t.text for t in fig.above if isinstance(t, Title)]
        assert outward == list(reversed(notice_lines(note)))
        assert len(outward) > 1
