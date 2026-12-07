"""Time-of-day profiles over runs of several days.

:func:`~ob_analytics.analytics.time_of_day_profile` is checked on small
tables built by hand, and the ``time_of_day`` plot on the bundled sample
shifted across several days, on every backend.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from ob_analytics import display_result, time_of_day_profile
from ob_analytics.exceptions import ConfigError
from ob_analytics.visualization import plot, prepare
from ob_analytics.visualization._data import TIME_OF_DAY_MIN_DAYS


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def _quotes(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.Series(
                [_ts(t) for t, _, _ in rows], dtype="datetime64[ns, UTC]"
            ),
            "best_bid_price": [bid for _, bid, _ in rows],
            "best_ask_price": [ask for _, _, ask in rows],
        }
    )


def _trades(rows: list[tuple[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.Series(
                [_ts(t) for t, _ in rows], dtype="datetime64[ns, UTC]"
            ),
            "volume": [v for _, v in rows],
        }
    )


def _events(times: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.Series(
                [_ts(t) for t in times], dtype="datetime64[ns, UTC]"
            ),
            "action": ["created"] * len(times),
        }
    )


def _row(profile: pd.DataFrame, measure: str, time_of_day: str) -> pd.Series:
    hit = profile[
        (profile["measure"] == measure)
        & (profile["time_of_day"] == pd.Timedelta(time_of_day))
    ]
    assert len(hit) == 1, hit
    return hit.iloc[0]


class TestTimeOfDayProfile:
    def test_volume_compares_each_window_across_days(self) -> None:
        trades = _trades(
            [
                ("2024-01-02 10:05", 1.0),
                ("2024-01-02 10:40", 2.0),
                ("2024-01-03 10:10", 3.0),
                ("2024-01-03 10:20", 4.0),
                ("2024-01-03 10:50", 5.0),
                ("2024-01-04 10:15", 9.0),
                ("2024-01-04 10:45", 1.0),
            ]
        )
        profile = time_of_day_profile(trades=trades)
        assert list(profile["measure"].unique()) == ["volume"]
        first = _row(profile, "volume", "10:00:00")
        assert first["n_days"] == 3
        assert first["median"] == 7.0
        assert (first["min"], first["max"]) == (1.0, 9.0)
        assert (first["q25"], first["q75"]) == (4.0, 8.0)
        second = _row(profile, "volume", "10:30:00")
        assert (second["median"], second["min"], second["max"]) == (2.0, 1.0, 5.0)

    def test_a_quiet_window_inside_a_day_counts_as_zero(self) -> None:
        trades = _trades(
            [
                ("2024-01-02 10:05", 1.0),
                ("2024-01-02 11:05", 1.0),
                ("2024-01-03 10:05", 1.0),
                ("2024-01-03 10:35", 3.0),
                ("2024-01-03 11:05", 1.0),
            ]
        )
        quiet = _row(time_of_day_profile(trades=trades), "volume", "10:30:00")
        assert quiet["n_days"] == 2
        assert (quiet["min"], quiet["max"]) == (0.0, 3.0)

    def test_the_night_between_sessions_is_not_counted(self) -> None:
        trades = _trades(
            [
                ("2024-01-02 14:35", 1.0),
                ("2024-01-02 20:55", 1.0),
                ("2024-01-03 14:35", 1.0),
                ("2024-01-03 20:55", 1.0),
            ]
        )
        profile = time_of_day_profile(trades=trades, window="1h")
        hours = profile["time_of_day"] / pd.Timedelta(hours=1)
        assert hours.min() == 14 and hours.max() == 20
        assert (profile["n_days"] == 2).all()

    def test_spread_is_weighted_by_time_and_event_rate_is_per_second(self) -> None:
        quotes = _quotes(
            [
                ("2024-01-02 10:00", 100.0, 100.02),
                ("2024-01-02 10:20", 100.0, 100.11),
                ("2024-01-02 10:30", 100.0, 100.02),
                ("2024-01-03 10:00", 100.0, 100.04),
                ("2024-01-03 10:30", 100.0, 100.04),
            ]
        )
        events = _events(["2024-01-02 10:01", "2024-01-02 10:02", "2024-01-03 10:03"])
        profile = time_of_day_profile(quotes, events=events)
        assert list(profile["measure"].unique()) == ["spread", "event_rate"]
        spread = _row(profile, "spread", "10:00:00")
        assert spread["min"] == pytest.approx(0.04)
        assert spread["max"] == pytest.approx((20 * 0.02 + 10 * 0.11) / 30)
        rate = _row(profile, "event_rate", "10:00:00")
        assert rate["min"] == pytest.approx(1 / 1800)
        assert rate["max"] == pytest.approx(2 / 1800)

    def test_tz_lines_up_an_equity_session_across_daylight_saving(self) -> None:
        trades = _trades([("2024-03-08 14:35", 1.0), ("2024-03-11 13:35", 3.0)])
        on_utc = time_of_day_profile(trades=trades)
        assert sorted(on_utc["time_of_day"].astype(str)) == [
            "0 days 13:30:00",
            "0 days 14:30:00",
        ]
        assert (on_utc["n_days"] == 1).all()
        local = time_of_day_profile(trades=trades, tz="America/New_York")
        opening = _row(local, "volume", "09:30:00")
        assert opening["n_days"] == 2
        assert opening["median"] == 2.0

    def test_days_are_calendar_days_on_the_tz_clock(self) -> None:
        trades = _trades([("2024-01-02 23:30", 1.0), ("2024-01-03 00:30", 1.0)])
        assert time_of_day_profile(trades=trades, tz="UTC")["n_days"].max() == 1
        tokyo = time_of_day_profile(trades=trades, tz="Asia/Tokyo", window="1h")
        assert set(tokyo["time_of_day"].astype(str)) == {
            "0 days 08:00:00",
            "0 days 09:00:00",
        }

    def test_the_repeated_hour_is_merged_when_the_clocks_go_back(self) -> None:
        trades = _trades(
            [
                ("2024-11-03 05:10", 1.0),
                ("2024-11-03 06:10", 2.0),
            ]
        )
        profile = time_of_day_profile(trades=trades, window="1h", tz="America/New_York")
        repeated = _row(profile, "volume", "01:00:00")
        assert repeated["n_days"] == 1
        assert repeated["median"] == 3.0

    def test_timestamps_without_a_zone_count_as_utc(self) -> None:
        trades = _trades([("2024-01-02 10:05", 1.0), ("2024-01-03 10:05", 3.0)])
        naive = trades.assign(timestamp=trades["timestamp"].dt.tz_localize(None))
        pd.testing.assert_frame_equal(
            time_of_day_profile(trades=naive, tz="Europe/Paris"),
            time_of_day_profile(trades=trades, tz="Europe/Paris"),
        )

    def test_a_half_hour_zone_needs_a_window_that_divides_its_offset(self) -> None:
        trades = _trades(
            [
                ("2024-01-02 18:10", 1.0),
                ("2024-01-02 18:40", 2.0),
                ("2024-01-03 18:10", 4.0),
            ]
        )
        with pytest.raises(
            ConfigError, match=r"offset of Asia/Kolkata from UTC \(\+05:30\)"
        ):
            time_of_day_profile(trades=trades, window="1h", tz="Asia/Kolkata")
        profile = time_of_day_profile(trades=trades, window="30min", tz="Asia/Kolkata")
        midnight = _row(profile, "volume", "00:00:00")
        assert (midnight["n_days"], midnight["median"]) == (1, 2.0)
        late = _row(profile, "volume", "23:30:00")
        assert (late["n_days"], late["min"], late["max"]) == (2, 1.0, 4.0)

    def test_integer_lots_are_read_in_the_instruments_units(self) -> None:
        trades = _trades([("2024-01-02 10:05", 0), ("2024-01-03 10:05", 0)])
        trades["volume"] = np.array([150, 250], dtype="int64")
        trades.attrs["lot_size"] = 0.01
        row = _row(time_of_day_profile(trades=trades), "volume", "10:00:00")
        assert (row["min"], row["max"]) == (1.5, 2.5)

    def test_no_table_gives_an_empty_frame_with_the_columns(self) -> None:
        empty = time_of_day_profile(trades=_trades([]))
        assert empty.empty
        assert list(empty.columns) == [
            "measure",
            "time_of_day",
            "n_days",
            "median",
            "q25",
            "q75",
            "min",
            "max",
        ]
        assert list(time_of_day_profile().columns) == list(empty.columns)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"window": "7min"}, "divide a day"),
            ({"window": 30}, "bare number"),
            ({"tz": "Mars/Olympus"}, "not a time zone"),
        ],
    )
    def test_bad_settings_are_refused(self, kwargs: dict, message: str) -> None:
        with pytest.raises(ConfigError, match=message):
            time_of_day_profile(trades=_trades([("2024-01-02 10:05", 1.0)]), **kwargs)

    def test_a_missing_column_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="time_of_day_profile"):
            time_of_day_profile(
                trades=_trades([("2024-01-02 10:05", 1.0)])[["timestamp"]]
            )


def _over_days(result, days: int):
    """*result* in display units, its tables repeated on *days* days in a row."""
    shown = display_result(result)
    tables = {}
    for name in ("depth_summary", "trades", "depth"):
        frame = getattr(shown, name)
        copies = []
        for k in range(days):
            copy = frame.copy()
            copy["timestamp"] = copy["timestamp"] + pd.Timedelta(days=k)
            if name == "trades":
                copy["volume"] = copy["volume"] * (1 + k / 2)
            copies.append(copy)
        joined = pd.concat(copies, ignore_index=True)
        joined.attrs.update(frame.attrs)
        tables[name] = joined
    return dataclasses.replace(shown, **tables)


class TestTimeOfDayPlot:
    def test_a_single_day_draws_the_reason_in_place_of_the_chart(
        self, bundled_sample_result
    ) -> None:
        shown = display_result(bundled_sample_result)
        data = prepare.time_of_day(
            shown.depth_summary, trades=shown.trades, depth=shown.depth
        )
        assert data["panels"] == []
        assert f"needs {TIME_OF_DAY_MIN_DAYS} days" in data["too_few"]
        assert "more than 1 day on the UTC clock" in data["too_few"]

    @pytest.mark.parametrize("backend", ["matplotlib", "plotly", "bokeh"])
    def test_the_reason_is_drawn_on_every_backend(
        self, bundled_sample_result, backend
    ) -> None:
        if backend != "matplotlib":
            pytest.importorskip(backend)
        shown = display_result(bundled_sample_result)
        data = prepare.time_of_day(shown.depth_summary, trades=shown.trades)
        fig = plot("time_of_day", backend=backend, **data)
        if backend == "matplotlib":
            import matplotlib.pyplot as plt

            text = " ".join(t.get_text() for t in fig.axes[0].texts)
            plt.close(fig)
        elif backend == "plotly":
            text = " ".join(a.text for a in fig.layout.annotations)
        else:
            from bokeh.embed import json_item

            text = str(json_item(fig))
        assert "needs 2 days or more" in text

    def test_several_days_give_one_panel_per_measure(
        self, bundled_sample_result
    ) -> None:
        run = _over_days(bundled_sample_result, 4)
        data = prepare.time_of_day(
            run.depth_summary, trades=run.trades, depth=run.depth, window="5min"
        )
        assert not data["too_few"]
        assert data["n_days"] == 4
        assert [p["measure"] for p in data["panels"]] == [
            "spread",
            "volume",
            "event_rate",
        ]
        assert "UTC clock" in data["notice"]
        assert "exchange's zone" in data["notice"]
        volume = data["panels"][1]
        assert len(volume["hours"]) == len(volume["median"])
        assert np.nanmax(volume["max"]) > np.nanmax(volume["min"])
        start, end = data["x_range"]
        assert start == pytest.approx(2 + 35 / 60) and end == pytest.approx(3 + 10 / 60)
        assert data["hour_labels"] == [
            "02:35",
            "02:40",
            "02:45",
            "02:50",
            "02:55",
            "03:00",
            "03:05",
            "03:10",
        ]

    def test_a_window_no_day_covers_is_a_gap(self) -> None:
        empty = pd.DataFrame(
            {
                "timestamp": pd.Series([], dtype="datetime64[ns, UTC]"),
                "best_bid_price": pd.Series([], dtype="float64"),
                "best_ask_price": pd.Series([], dtype="float64"),
            }
        )
        trades = _trades(
            [
                ("2024-01-02 10:05", 1.0),
                ("2024-01-02 10:35", 1.0),
                ("2024-01-03 10:05", 2.0),
                ("2024-01-03 13:05", 3.0),
                ("2024-01-04 13:05", 3.0),
                ("2024-01-04 13:35", 3.0),
            ]
        )
        data = prepare.time_of_day(empty, trades=trades, window="1h")
        (volume,) = data["panels"]
        assert list(volume["n_days"]) == [2, 1, 1, 2]
        trades = _trades(
            [
                ("2024-01-02 10:05", 1.0),
                ("2024-01-03 10:05", 2.0),
                ("2024-01-04 13:05", 3.0),
                ("2024-01-05 13:05", 3.0),
            ]
        )
        (volume,) = prepare.time_of_day(empty, trades=trades, window="1h")["panels"]
        assert list(volume["n_days"]) == [2, 0, 0, 2]
        assert np.isnan(volume["median"][2:6]).all()
        assert not np.isnan(volume["median"][:2]).any()

    def test_the_notice_names_the_clock_it_was_given(
        self, bundled_sample_result
    ) -> None:
        run = _over_days(bundled_sample_result, 2)
        data = prepare.time_of_day(run.depth_summary, tz="America/New_York")
        assert "America/New_York clock" in data["notice"]
        assert [p["measure"] for p in data["panels"]] == ["spread"]

    @pytest.mark.parametrize("backend", ["matplotlib", "plotly", "bokeh"])
    def test_it_draws_on_every_backend(self, bundled_sample_result, backend) -> None:
        if backend != "matplotlib":
            pytest.importorskip(backend)
        run = _over_days(bundled_sample_result, 3)
        data = prepare.time_of_day(
            run.depth_summary, trades=run.trades, depth=run.depth, window="5min"
        )
        fig = plot("time_of_day", backend=backend, **data)
        if backend == "matplotlib":
            import matplotlib.pyplot as plt

            assert len(fig.axes) == 3
            plt.close(fig)
        elif backend == "plotly":
            assert len(fig.data) == 3 * 5
        else:
            from bokeh.models import GridPlot

            assert isinstance(fig, GridPlot)
            assert len(fig.children) == 3

    def test_into_a_callers_axes_it_draws_the_first_measure(
        self, bundled_sample_result
    ) -> None:
        import matplotlib.pyplot as plt

        run = _over_days(bundled_sample_result, 2)
        data = prepare.time_of_day(run.depth_summary, trades=run.trades)
        fig, ax = plt.subplots()
        assert plot("time_of_day", ax=ax, **data) is fig
        assert len(fig.axes) == 1
        assert ax.get_ylabel() == "Spread (quote currency)"
        plt.close(fig)

    def test_plot_result_draws_the_gallery_face(self, bundled_sample_result) -> None:
        import matplotlib.pyplot as plt

        fig = _over_days(bundled_sample_result, 2).plot("time_of_day")
        assert len(fig.axes) == 3
        plt.close(fig)

    @pytest.mark.parametrize(
        ("session_tz", "clock"),
        [(None, "UTC clock"), ("America/New_York", "America/New_York clock")],
    )
    def test_the_gallery_face_reads_the_clock_of_the_session(
        self, bundled_sample_result, session_tz, clock
    ) -> None:
        from ob_analytics.protocols import Level
        from ob_analytics.visualization.gallery import build_gallery_model

        run = dataclasses.replace(
            _over_days(bundled_sample_result, 2), session_tz=session_tz
        )
        card = next(
            c for c in build_gallery_model(run).concepts if c.key == "time_of_day"
        )
        spec = card.at(Level.L2)
        assert spec is not None
        assert spec.prep_kwargs["tz"] == (session_tz or "UTC")
        assert clock in spec.prepare(**spec.prep_kwargs)["notice"]
