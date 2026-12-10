"""Times move to the wall clock of a zone, and the plot words name it."""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest

from ob_analytics.exceptions import ConfigError
from ob_analytics.visualization import plot
from ob_analytics.visualization._clock import on_clock
from ob_analytics.visualization._labels import (
    SIZE_UNIT,
    instant_text,
    plot_words,
    size_label,
    time_axis_label,
)

NEW_YORK = "America/New_York"

_OPEN = pd.Timestamp("2026-11-10 14:30:00", tz="UTC")
_OPEN_ON_THE_WALL = pd.Timestamp("2026-11-10 09:30:00", tz="UTC")


class _Window(NamedTuple):
    start: pd.Timestamp
    end: pd.Timestamp


@dataclasses.dataclass(frozen=True)
class _Mark:
    at: pd.Timestamp
    label: str


class TestOnClock:
    def test_a_timestamp_reads_the_wall_clock_and_keeps_its_utc_mark(self) -> None:
        moved = on_clock(_OPEN, NEW_YORK)

        assert moved == _OPEN_ON_THE_WALL
        assert str(moved.tz) == "UTC"

    def test_a_frame_moves_its_time_columns_and_its_time_index_only(self) -> None:
        frame = pd.DataFrame(
            {"timestamp": [_OPEN, _OPEN + pd.Timedelta("1s")], "price": [1.0, 2.0]},
            index=pd.DatetimeIndex([_OPEN, _OPEN], name="at"),
        )
        frame.attrs["tick_size"] = 0.01

        moved = on_clock(frame, NEW_YORK)

        assert moved["timestamp"].iloc[0] == _OPEN_ON_THE_WALL
        assert moved["timestamp"].dtype == frame["timestamp"].dtype
        assert moved.index[0] == _OPEN_ON_THE_WALL
        assert moved["price"].tolist() == [1.0, 2.0]
        assert moved.attrs == {"tick_size": 0.01}
        assert frame["timestamp"].iloc[0] == _OPEN

    def test_times_inside_containers_move(self) -> None:
        payload = {
            "window": _Window(_OPEN, _OPEN + pd.Timedelta("1h")),
            "times": np.array([_OPEN, None], dtype=object),
            "edges": pd.DatetimeIndex([_OPEN]),
            "marks": [_Mark(_OPEN, "open")],
            "naive": np.array([_OPEN.tz_localize(None)], dtype="datetime64[ns]"),
            "step": pd.Timedelta("1s"),
        }

        moved = on_clock(payload, NEW_YORK)

        assert moved["window"] == _Window(
            _OPEN_ON_THE_WALL, _OPEN_ON_THE_WALL + pd.Timedelta("1h")
        )
        assert moved["times"][0] == _OPEN_ON_THE_WALL
        assert moved["times"][1] is None
        assert moved["edges"][0] == _OPEN_ON_THE_WALL
        assert moved["marks"] == [_Mark(_OPEN_ON_THE_WALL, "open")]
        assert moved["naive"][0] == np.datetime64("2026-11-10T09:30:00")
        assert moved["step"] == pd.Timedelta("1s")

    def test_an_object_array_that_starts_with_a_missing_time_moves(self) -> None:
        times = np.array([pd.NaT, None, _OPEN], dtype=object)

        moved = on_clock(times, NEW_YORK)

        assert moved[0] is pd.NaT
        assert moved[1] is None
        assert moved[2] == _OPEN_ON_THE_WALL

    def test_a_time_in_another_zone_comes_back_marked_utc(self) -> None:
        in_the_london_gap = pd.DatetimeIndex(
            [pd.Timestamp("2026-03-29 05:30", tz="UTC")]
        ).tz_convert("Europe/London")

        moved = on_clock(in_the_london_gap, NEW_YORK)

        assert moved[0] == pd.Timestamp("2026-03-29 01:30", tz="UTC")

    def test_a_frame_with_two_columns_of_one_name_moves(self) -> None:
        frame = pd.DataFrame([[_OPEN, _OPEN, 1.0]], columns=["at", "at", "size"])

        moved = on_clock(frame, NEW_YORK)

        assert moved.iloc[0, 0] == _OPEN_ON_THE_WALL
        assert moved.iloc[0, 1] == _OPEN_ON_THE_WALL
        assert moved.iloc[0, 2] == 1.0

    def test_a_numpy_instant_moves(self) -> None:
        moved = on_clock(np.datetime64("2026-11-10T14:30:00"), NEW_YORK)

        assert moved == np.datetime64("2026-11-10T09:30:00")

    def test_what_holds_no_time_is_the_same_object(self) -> None:
        sizes = pd.DataFrame({"volume": [1.0, 2.0]})
        payload = {"sizes": sizes, "bins": np.arange(3), "note": "text"}

        moved = on_clock(payload, NEW_YORK)

        assert moved is payload
        assert moved["sizes"] is sizes

    def test_utc_changes_nothing(self) -> None:
        payload = {"at": _OPEN}

        assert on_clock(payload, "UTC") is payload

    def test_the_offset_follows_the_season(self) -> None:
        summer = pd.Timestamp("2026-07-10 13:30:00", tz="UTC")

        assert on_clock(summer, NEW_YORK).hour == 9
        assert on_clock(_OPEN, NEW_YORK).hour == 9


class TestPlotWords:
    def test_the_default_is_utc_and_instrument_units(self) -> None:
        assert time_axis_label() == "Time (UTC)"
        assert size_label("Volume") == f"Volume ({SIZE_UNIT})"
        assert instant_text(_OPEN) == "2026-11-10 14:30:00 UTC"

    def test_the_words_hold_inside_the_block_and_end_with_it(self) -> None:
        with plot_words(NEW_YORK, "shares"):
            assert time_axis_label() == f"Time ({NEW_YORK})"
            assert size_label("Volume", "log scale") == "Volume (shares; log scale)"
            assert instant_text(_OPEN_ON_THE_WALL) == f"2026-11-10 09:30:00 {NEW_YORK}"
        assert time_axis_label() == "Time (UTC)"
        assert size_label("Volume") == f"Volume ({SIZE_UNIT})"

    def test_a_value_left_out_keeps_what_the_outer_block_set(self) -> None:
        with plot_words(NEW_YORK, "shares"), plot_words(size_unit="lots"):
            assert time_axis_label() == f"Time ({NEW_YORK})"
            assert size_label("Volume") == "Volume (lots)"

    def test_the_words_end_when_the_block_raises(self) -> None:
        with pytest.raises(RuntimeError), plot_words(NEW_YORK):
            raise RuntimeError

        assert time_axis_label() == "Time (UTC)"


class TestPlotTakesTheZone:
    def test_a_name_that_is_no_time_zone_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="not a time zone"):
            plot("trade_tape", "L2", session_tz="New York", trades=pd.DataFrame())
