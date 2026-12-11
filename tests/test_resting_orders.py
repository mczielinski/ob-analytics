"""Orders a capture closed only because it stopped are resting, not cancelled.

Also the faces that read the outcome or count the rows at a capture's two
ends: order lifetime, order outcome, order activity and event rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ob_analytics import engine
from ob_analytics._capture_edges import (
    OPENING_BOOK_RATIO,
    closing_rows,
    opening_rows,
)
from ob_analytics.analytics import cancelled_orders
from ob_analytics.book import order_lifecycles, outcomes_by_lifetime
from ob_analytics.capture_files import ORIGIN_SHUTDOWN, ORIGIN_SNAPSHOT, ORIGIN_STREAM
from ob_analytics.schemas import SHUTDOWN_ORIGIN, SNAPSHOT_ORIGIN
from ob_analytics.visualization import _data, prepare

_START = pd.Timestamp("2026-05-02 02:36:00", tz="UTC")
_COLUMNS = ["id", "secs", "price", "volume", "action", "fill", "direction", "origin"]


def _events(rows: list[tuple], *, origin: bool = True) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=_COLUMNS)
    frame["timestamp"] = _START + pd.to_timedelta(frame.pop("secs"), unit="s")
    return frame if origin else frame.drop(columns="origin")


def _capture(*, origin: bool = True, opening: int = 30) -> pd.DataFrame:
    """A capture: an opening book, some trading, and a close at second 60.

    Order 1001 is cancelled by the venue and 1002 fills.  Order 1003 fills
    in part and is still open at the end, as is every opening-book order.
    """
    book = [
        (i, 0, 100.0 - i, 5.0, "created", 0.0, "bid", ORIGIN_SNAPSHOT)
        for i in range(1, opening + 1)
    ]
    stream = [
        (1001, 10, 101.0, 4.0, "created", 0.0, "ask", ORIGIN_STREAM),
        (1002, 12, 102.0, 4.0, "created", 0.0, "ask", ORIGIN_STREAM),
        (1003, 14, 103.0, 4.0, "created", 0.0, "ask", ORIGIN_STREAM),
        (1001, 20, 101.0, 4.0, "deleted", 0.0, "ask", ORIGIN_STREAM),
        (1002, 30, 102.0, 0.0, "changed", 4.0, "ask", ORIGIN_STREAM),
        (1002, 30, 102.0, 0.0, "deleted", 0.0, "ask", ORIGIN_STREAM),
        (1003, 40, 103.0, 3.0, "changed", 1.0, "ask", ORIGIN_STREAM),
    ]
    close = [
        (i, 60, 100.0 - i, 5.0, "deleted", 0.0, "bid", ORIGIN_SHUTDOWN)
        for i in range(1, opening + 1)
    ]
    close.append((1003, 60, 103.0, 3.0, "deleted", 0.0, "ask", ORIGIN_SHUTDOWN))
    return _events(book + stream + close, origin=origin)


def _outcomes(events: pd.DataFrame) -> pd.Series:
    return order_lifecycles(events).set_index("id")["outcome"]


class TestSchemaNames:
    def test_the_capture_files_and_the_schema_share_the_origin_values(self) -> None:
        assert ORIGIN_SHUTDOWN == SHUTDOWN_ORIGIN == "shutdown"
        assert ORIGIN_SNAPSHOT == SNAPSHOT_ORIGIN


@pytest.mark.parametrize("origin", [True, False], ids=["origin", "no-origin"])
class TestOutcomeOfAClosedCapture:
    def test_orders_open_at_the_end_are_resting(self, origin: bool) -> None:
        life = order_lifecycles(_capture(origin=origin)).set_index("id")
        still_open = life.drop(index=[1001, 1002])
        assert (still_open["outcome"] == "resting").all()
        assert still_open["end_ts"].isna().all()

    def test_orders_the_venue_ended_keep_their_outcome(self, origin: bool) -> None:
        outcome = _outcomes(_capture(origin=origin))
        assert outcome[1001] == "cancelled"
        assert outcome[1002] == "filled"

    def test_a_part_filled_order_open_at_the_end_keeps_its_fill(
        self, origin: bool
    ) -> None:
        row = order_lifecycles(_capture(origin=origin)).set_index("id").loc[1003]
        assert row["outcome"] == "resting"
        assert row["filled_vol"] == 1.0

    def test_no_consumer_of_cancelled_sees_them(self, origin: bool) -> None:
        events = _capture(origin=origin)
        life = order_lifecycles(events)
        by_lifetime = outcomes_by_lifetime(life)
        assert by_lifetime["n_cancelled"].sum() == 1
        assert by_lifetime["n_orders"].sum() == 2
        typed = events.assign(type="cancelled-limit", aggressiveness_bps=-1.0)
        assert list(cancelled_orders(typed)["id"]) == [1001]


class TestClosingRows:
    def test_only_shutdown_deletes_are_marked(self) -> None:
        events = _capture()
        marked = closing_rows(events)
        assert marked.sum() == 31
        assert (events.loc[marked, "origin"] == ORIGIN_SHUTDOWN).all()

    def test_a_stream_delete_at_the_last_instant_ends_its_order(self) -> None:
        events = _events(
            [
                (1, 0, 100.0, 5.0, "created", 0.0, "bid", ORIGIN_STREAM),
                (2, 0, 99.0, 5.0, "created", 0.0, "bid", ORIGIN_STREAM),
                (1, 9, 100.0, 5.0, "deleted", 0.0, "bid", ORIGIN_STREAM),
                (2, 9, 99.0, 5.0, "deleted", 0.0, "bid", ORIGIN_SHUTDOWN),
            ]
        )
        outcome = _outcomes(events)
        assert outcome[1] == "cancelled"
        assert outcome[2] == "resting"

    def test_a_blank_origin_is_a_venue_row(self) -> None:
        events = _capture().astype({"origin": "string"})
        events["origin"] = pd.NA
        assert not closing_rows(events).any()
        assert not opening_rows(events).any()
        outcome = _outcomes(events)
        assert outcome[1003] == "partial"
        assert (outcome.drop(index=[1002, 1003]) == "cancelled").all()

    def test_without_origin_one_cancel_at_the_end_is_a_cancel(self) -> None:
        events = _events(
            [
                (1, 0, 100.0, 5.0, "created", 0.0, "bid", None),
                (1, 9, 100.0, 5.0, "deleted", 0.0, "bid", None),
            ],
            origin=False,
        )
        assert not closing_rows(events).any()
        assert _outcomes(events)[1] == "cancelled"

    def test_without_origin_cancels_that_leave_a_book_are_cancels(self) -> None:
        events = _events(
            [
                (1, 0, 100.0, 5.0, "created", 0.0, "bid", None),
                (2, 0, 99.0, 5.0, "created", 0.0, "bid", None),
                (3, 0, 98.0, 5.0, "created", 0.0, "bid", None),
                (1, 9, 100.0, 5.0, "deleted", 0.0, "bid", None),
                (2, 9, 99.0, 5.0, "deleted", 0.0, "bid", None),
            ],
            origin=False,
        )
        assert not closing_rows(events).any()
        assert list(_outcomes(events)) == ["cancelled", "cancelled", "resting"]

    def test_without_origin_a_fill_at_the_end_is_not_a_close(self) -> None:
        events = _events(
            [
                (1, 0, 100.0, 5.0, "created", 0.0, "bid", None),
                (2, 0, 99.0, 5.0, "created", 0.0, "bid", None),
                (1, 9, 100.0, 0.0, "deleted", 5.0, "bid", None),
                (2, 9, 99.0, 5.0, "deleted", 0.0, "bid", None),
            ],
            origin=False,
        )
        assert not closing_rows(events).any()
        assert list(_outcomes(events)) == ["filled", "cancelled"]

    def test_an_empty_table_has_no_closing_rows(self) -> None:
        empty = _capture(origin=False).iloc[:0]
        assert closing_rows(empty).shape == (0,)
        assert opening_rows(empty).shape == (0,)


class TestOpeningRows:
    def test_snapshot_creates_are_marked(self) -> None:
        events = _capture()
        marked = opening_rows(events)
        assert marked.sum() == 30
        assert (events.loc[marked, "action"] == "created").all()

    def test_without_origin_one_instant_far_busier_than_the_rest(self) -> None:
        events = _capture(origin=False, opening=OPENING_BOOK_RATIO)
        marked = opening_rows(events)
        assert marked.sum() == OPENING_BOOK_RATIO
        assert (events.loc[marked, "timestamp"] == _START).all()

    def test_without_origin_a_small_burst_is_not_an_opening_book(self) -> None:
        events = _capture(origin=False, opening=OPENING_BOOK_RATIO - 1)
        assert not opening_rows(events).any()


class TestEngine:
    def test_a_closing_row_does_not_end_an_order(self) -> None:
        def lifecycles(is_closing: np.ndarray | None) -> engine.OrderLifecycles:
            return engine.order_lifecycles(
                engine.OrderEvents(
                    order_id=np.array([7, 7]),
                    timestamp=np.array([10, 20]),
                    price=np.array([100, 100]),
                    volume=np.array([5, 5]),
                    direction=np.array([0, 0]),
                    action=np.array([engine.Action.CREATED, engine.Action.DELETED]),
                    fill=np.array([0, 0]),
                    is_closing=is_closing,
                )
            )

        ended = lifecycles(None)
        assert ended.outcome[0] == engine.Outcome.CANCELLED
        assert ended.end_ts[0] == 20
        open_ = lifecycles(np.array([False, True]))
        assert open_.outcome[0] == engine.Outcome.RESTING
        assert open_.end_ts[0] == engine.NAT_NS

    def test_is_closing_must_match_the_other_columns(self) -> None:
        with pytest.raises(ValueError, match="unequal lengths"):
            engine.OrderEvents(
                order_id=np.array([7]),
                timestamp=np.array([10]),
                price=np.array([100]),
                volume=np.array([5]),
                direction=np.array([0]),
                action=np.array([0]),
                is_closing=np.array([False, True]),
            )


def _busy_capture(*, origin: bool = True) -> pd.DataFrame:
    """A capture with one order placed and cancelled in each of 50 seconds."""
    capture = _capture(origin=origin)
    stream = _events(
        [
            row
            for i in range(50)
            for row in (
                (2000 + i, 5 + i, 104.0, 1.0, "created", 0.0, "ask", ORIGIN_STREAM),
                (2000 + i, 5.5 + i, 104.0, 1.0, "deleted", 0.0, "ask", ORIGIN_STREAM),
            )
        ],
        origin=origin,
    )
    return (
        pd.concat([capture, stream], ignore_index=True)
        .sort_values("timestamp", kind="stable")
        .reset_index(drop=True)
    )


@pytest.mark.parametrize("origin", [True, False], ids=["origin", "no-origin"])
class TestEventRateEdges:
    def test_opening_and_closing_rows_are_not_counted(self, origin: bool) -> None:
        events = _busy_capture(origin=origin)
        data = prepare.event_rate(events, level="L3")
        counted = len(events) - 30 - 31
        assert data["notice"].startswith(f"{counted:,} order events")
        assert data["notice"].endswith(
            "Left out: 30 opening-book rows, 31 closing rows."
        )
        edges = pd.DatetimeIndex(
            pd.DatetimeIndex(data["times"][::2]).append(
                pd.DatetimeIndex(data["times"][-1:])
            )
        )
        seconds = np.diff(edges.asi8) / 1e9
        total = sum(
            ((layer["top"] - layer["bottom"])[::2] * seconds).sum()
            for layer in data["layers"]
        )
        assert total == pytest.approx(counted)

    def test_the_busiest_window_is_not_an_edge(self, origin: bool) -> None:
        events = _busy_capture(origin=origin)
        data = prepare.event_rate(events, level="L3")
        peak = max(layer["top"].max() for layer in data["layers"])
        assert peak * data["window"].total_seconds() <= 4
        times = pd.DatetimeIndex(data["times"])
        assert times[0] > _START
        assert times[-1] < _START + pd.Timedelta("60s")

    def test_the_price_level_face_leaves_out_the_same_instants(
        self, origin: bool
    ) -> None:
        events = _busy_capture(origin=origin)
        late_book = events.assign(
            timestamp=events["timestamp"].where(
                events["timestamp"] != _START, _START + pd.Timedelta("2s")
            )
        )
        early = _events(
            [
                (9001, 0, 90.0, 1.0, "created", 0.0, "bid", ORIGIN_STREAM),
                (9001, 1, 90.0, 1.0, "deleted", 0.0, "bid", ORIGIN_STREAM),
            ],
            origin=origin,
        )
        events = pd.concat([early, late_book], ignore_index=True)
        depth = _depth_of(events)
        with_edges = _data.prepare_event_rate_l2_data(depth)
        without = _data.prepare_event_rate_l2_data(depth, events=events)
        assert "Left out" not in with_edges["notice"]
        assert without["notice"].endswith(
            "Left out: 30 opening-book changes, 31 closing changes."
        )
        peak = max(layer["top"].max() for layer in without["layers"])
        assert peak * without["window"].total_seconds() <= 4


def _depth_of(events: pd.DataFrame) -> pd.DataFrame:
    """The price-level table of *events*: each level's size after every event."""
    removed = np.where(events["action"] == "changed", events["fill"], events["volume"])
    signed = np.where(events["action"] == "created", events["volume"], -removed)
    size = pd.Series(signed).groupby([events["direction"], events["price"]]).cumsum()
    return pd.DataFrame(
        {
            "timestamp": events["timestamp"],
            "price": events["price"],
            "volume": size.clip(lower=0.0).to_numpy(),
            "direction": events["direction"],
        }
    )


class TestEventRateWithoutEdges:
    def test_a_venue_stream_says_nothing_is_left_out(self) -> None:
        events = _busy_capture()
        stream = events[events["origin"] == ORIGIN_STREAM].drop(columns="origin")
        data = prepare.event_rate(stream, level="L3")
        assert "Left out" not in data["notice"]
        assert data["notice"].startswith(f"{len(stream):,} order events")

    def test_only_edge_rows_draws_the_message(self) -> None:
        events = _capture()
        edges = events[events["origin"] != ORIGIN_STREAM]
        data = prepare.event_rate(edges, level="L3")
        assert data["too_few"]


def _lifecycles(distance: list[float], outcome: list[str]) -> pd.DataFrame:
    n = len(distance)
    placed = _START + pd.to_timedelta(np.arange(n), unit="s")
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "placed_ts": placed,
            "end_ts": [
                pd.NaT if o == "resting" else t + pd.Timedelta("1s")
                for o, t in zip(outcome, placed, strict=True)
            ],
            "outcome": outcome,
            "aggressiveness_bps": distance,
        }
    )


def _placed(n: int) -> pd.DataFrame:
    return pd.DataFrame({"timestamp": _START + pd.to_timedelta(np.arange(n), unit="s")})


class TestOrderOutcomeBins:
    def _data(self, distance: list[float], outcome: list[str], **kwargs) -> dict:
        life = _lifecycles(distance, outcome)
        return prepare.order_outcome(
            _placed(len(life)), lifecycles=life, min_bin_orders=1, **kwargs
        )

    def test_orders_that_joined_the_touch_have_a_bar_of_their_own(self) -> None:
        distance = [-8.0, -6.0, -4.0, -2.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0]
        bins = self._data(distance, ["cancelled"] * 10, distance_bins=5)["bins"]
        at_touch = bins[bins["label"] == "0"].iloc[0]
        assert at_touch["n_orders"] == 3
        assert at_touch["distance_low"] == 0.0
        below = bins[bins["distance_high"] <= 0.0]
        above = bins[bins["distance_low"] > 0.0]
        assert below["n_orders"].sum() == 4
        assert above["n_orders"].sum() == 3
        assert bins["n_orders"].sum() == 10

    def test_labels_say_which_side_of_the_touch(self) -> None:
        distance = [-8.0, -6.0, -4.0, -2.0, 0.0, 1.0, 2.0, 3.0, 4.0]
        bins = self._data(distance, ["cancelled"] * 9, distance_bins=5)["bins"]
        labels = list(bins["label"])
        assert labels[0].startswith("< ")
        assert labels[labels.index("0") - 1].endswith(" to 0")
        assert labels[labels.index("0") + 1].startswith("> 0")

    def test_one_bar_above_the_touch_is_labelled_above_zero(self) -> None:
        distance = [-8.0, -6.0, -4.0, -2.0, -1.0, -0.5, 0.0, 1.0]
        bins = self._data(distance, ["cancelled"] * 8, distance_bins=4)["bins"]
        assert list(bins["label"])[-2:] == ["0", "> 0"]

    def test_the_touch_bar_replaces_the_touch_line(self) -> None:
        data = self._data([-1.0, 0.0, 1.0], ["cancelled"] * 3)
        assert data["touch_at"] is None

    def test_resting_orders_are_not_in_any_bar(self) -> None:
        distance = [-2.0, -2.0, 0.0, 0.0, 1.0, 1.0]
        outcome = ["cancelled", "resting", "filled", "resting", "partial", "resting"]
        bins = self._data(distance, outcome, distance_bins=3)["bins"]
        assert list(bins["n_orders"]) == [1, 1, 1]
        assert list(bins["label"]) == ["< 0", "0", "> 0"]

    def test_a_closed_capture_counts_only_orders_the_venue_ended(self) -> None:
        events = _capture().assign(aggressiveness_bps=-1.0)
        data = prepare.order_outcome(events, min_bin_orders=1)
        assert data["bins"]["n_orders"].sum() == 2

    def test_two_bins_have_no_room_for_a_touch_bar(self) -> None:
        distance = [-2.0, -1.0, 0.0, 0.0, 1.0, 2.0]
        bins = self._data(distance, ["cancelled"] * 6, distance_bins=2)["bins"]
        assert len(bins) == 2
        assert "0" not in list(bins["label"])

    def test_given_edges_are_used_as_they_are(self) -> None:
        data = self._data([-1.0, 0.0, 1.0], ["cancelled"] * 3, distance_bins=[0.0])
        assert list(data["bins"]["label"]) == ["< 0", "≥ 0"]
        assert data["touch_at"] == 0.5


class TestOrderLifetimeLeavesOutResting:
    def test_the_notice_counts_the_resting_orders(self) -> None:
        events = _capture()
        data = prepare.order_lifetime(events)
        assert data["n_cancelled"] == 1
        assert data["n_filled"] == 1
        assert data["n_resting"] == 31
        assert data["notice"].endswith("Left out: 31 orders still resting.")

    def test_no_notice_when_every_order_ended(self) -> None:
        events = _capture()
        ended = events[events["id"].isin([1001, 1002])]
        data = prepare.order_lifetime(ended)
        assert data["n_resting"] == 0
        assert "Left out" not in data["notice"]


class TestOrderActivityDrawsThemResting:
    def test_closed_orders_are_resting_spans_to_the_window_end(self) -> None:
        events = _capture().assign(type="cancelled-limit")
        data = prepare.order_activity(
            events, level="L3", time_bins=None, price_from=0.0, price_to=200.0
        )
        assert list(data["cancelled"]["id"]) == [1001]
        assert list(data["filled"]["id"]) == [1002]
        assert len(data["resting"]) == 31
        assert (data["resting"]["end_ts"] == events["timestamp"].max()).all()


class TestBundledSample:
    def test_no_order_is_cancelled_by_the_end_of_the_capture(
        self, bundled_sample_result
    ) -> None:
        events = bundled_sample_result.events
        life = order_lifecycles(events)
        last = events["timestamp"].max()
        closed = closing_rows(events)
        assert closed.sum() == 6518
        assert not ((life["outcome"] == "cancelled") & (life["end_ts"] == last)).any()
        assert (life["outcome"] == "resting").sum() == 6518
