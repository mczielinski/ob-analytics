"""The event-rate, order-lifetime and queue-wait plots, and the thin-data floors (#607).

Covers the three measures the plots read, each callable without the plotting
package (:func:`~ob_analytics.analytics.event_rate`,
:func:`~ob_analytics.book.outcomes_by_lifetime` and
:func:`~ob_analytics.queue.queue_waits`), the binned L2 order activity, and
the floor of the Kyle's lambda, transaction-cost and trade-imbalance-by-window
cards.  ``test_every_face.py`` draws each face on the bundled sample.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from ob_analytics.analytics import event_rate
from ob_analytics.book import outcomes_by_lifetime
from ob_analytics.exceptions import ConfigError
from ob_analytics.queue import queue_waits

T0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")


def _at(seconds: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(seconds=seconds)


def _events(rows: list[tuple[float, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": [_at(s) for s, _ in rows],
            "action": [a for _, a in rows],
        }
    )


class TestEventRate:
    def test_counts_each_action_per_window(self) -> None:
        events = _events(
            [
                (0.1, "created"),
                (0.2, "created"),
                (0.9, "deleted"),
                (1.5, "changed"),
                (1.6, "deleted"),
            ]
        )
        out = event_rate(events, window="1s")
        assert list(out.columns) == [
            "timestamp",
            "created",
            "changed",
            "deleted",
            "n_events",
            "events_per_second",
        ]
        assert out["timestamp"].tolist() == [_at(0), _at(1)]
        assert out["created"].tolist() == [2, 0]
        assert out["changed"].tolist() == [0, 1]
        assert out["deleted"].tolist() == [1, 1]
        assert out["n_events"].tolist() == [3, 2]

    def test_a_quiet_window_is_a_row_of_zeros(self) -> None:
        out = event_rate(_events([(0.0, "created"), (2.5, "deleted")]), window="1s")
        assert out["n_events"].tolist() == [1, 0, 1]

    def test_the_rate_is_per_second(self) -> None:
        events = _events([(s, "created") for s in np.linspace(0, 9.9, 20)])
        out = event_rate(events, window="10s")
        assert out["n_events"].tolist() == [20]
        assert out["events_per_second"].tolist() == [2.0]

    def test_windows_count_from_the_epoch(self) -> None:
        out = event_rate(_events([(7.0, "created")]), window="5s")
        assert out["timestamp"].tolist() == [_at(5)]

    def test_price_level_changes_are_counted(self) -> None:
        from ob_analytics.depth import price_level_changes

        depth = pd.DataFrame(
            {
                "timestamp": [_at(0), _at(0.5), _at(1.2)],
                "price": [100.0, 100.0, 100.0],
                "volume": [2.0, 5.0, 0.0],
                "direction": ["bid", "bid", "bid"],
            }
        )
        out = event_rate(price_level_changes(depth), window="1s")
        assert out["created"].tolist() == [1, 0]
        assert out["deleted"].tolist() == [0, 1]

    def test_no_events_gives_an_empty_frame(self) -> None:
        out = event_rate(_events([]).astype({"timestamp": "datetime64[ns, UTC]"}))
        assert out.empty
        assert "events_per_second" in out.columns

    def test_window_must_be_a_duration(self) -> None:
        with pytest.raises(ConfigError, match="window"):
            event_rate(_events([(0.0, "created")]), window="1M")


def _lifecycles(lifetimes: list[float], outcomes: list[str]) -> pd.DataFrame:
    placed = [_at(i) for i in range(len(lifetimes))]
    return pd.DataFrame(
        {
            "placed_ts": placed,
            "end_ts": pd.Series(
                [
                    pd.NaT if np.isnan(life) else p + pd.Timedelta(seconds=life)
                    for p, life in zip(placed, lifetimes, strict=True)
                ],
                dtype="datetime64[ns, UTC]",
            ),
            "outcome": outcomes,
        }
    )


class TestOutcomesByLifetime:
    def test_bins_are_even_on_a_log_scale(self) -> None:
        life = _lifecycles([0.001, 0.01, 0.1, 1.0], ["cancelled"] * 4)
        out = outcomes_by_lifetime(life, lifetime_bins=3)
        np.testing.assert_allclose(
            out["lifetime_low"].tolist() + [out["lifetime_high"].iloc[-1]],
            [0.001, 0.01, 0.1, 1.0],
        )
        assert out["n_orders"].tolist() == [2, 1, 1]

    def test_counts_each_outcome_and_leaves_out_resting_orders(self) -> None:
        life = _lifecycles(
            [0.5, 0.5, 0.5, 5.0, np.nan, 5.0],
            ["filled", "partial", "cancelled", "cancelled", "resting", "resting"],
        )
        out = outcomes_by_lifetime(life, lifetime_bins=1)
        assert out["n_orders"].tolist() == [4]
        assert out["n_filled"].tolist() == [1]
        assert out["n_partial"].tolist() == [1]
        assert out["n_cancelled"].tolist() == [2]

    def test_a_lifetime_of_zero_counts_in_the_first_bin(self) -> None:
        life = _lifecycles([0.0, 0.0, 0.01, 1.0], ["cancelled"] * 4)
        out = outcomes_by_lifetime(life, lifetime_bins=2)
        assert out["lifetime_low"].iloc[0] == 0.0
        assert out["n_orders"].tolist() == [3, 1]

    def test_one_lifetime_gets_a_bin_around_it(self) -> None:
        out = outcomes_by_lifetime(_lifecycles([2.0, 2.0], ["filled"] * 2))
        assert out["n_orders"].sum() == 2
        assert out["lifetime_low"].iloc[0] < 2.0 < out["lifetime_high"].iloc[-1]

    def test_no_ended_order_gives_an_empty_frame(self) -> None:
        out = outcomes_by_lifetime(_lifecycles([np.nan], ["resting"]))
        assert out.empty
        assert "n_cancelled" in out.columns

    def test_lifetime_bins_must_be_positive(self) -> None:
        with pytest.raises(ConfigError, match="lifetime_bins"):
            outcomes_by_lifetime(_lifecycles([1.0], ["filled"]), lifetime_bins=0)


class TestQueueWaits:
    def test_the_first_row_gives_the_start_rank_and_the_end_gives_the_wait(
        self,
    ) -> None:
        queue = pd.DataFrame(
            {
                "timestamp": [_at(1), _at(2), _at(3), _at(4)],
                "id": [7, 7, 8, 9],
                "direction": ["bid", "bid", "ask", "ask"],
                "rank": [3, 1, 2, 1],
            }
        )
        life = pd.DataFrame(
            {
                "id": [7, 8, 9],
                "end_ts": [_at(6), _at(3.5), pd.NaT],
                "outcome": ["filled", "cancelled", "resting"],
            }
        )
        out = queue_waits(queue, life)
        assert list(out.columns) == [
            "id",
            "direction",
            "joined",
            "start_rank",
            "wait_s",
            "outcome",
        ]
        assert out["id"].tolist() == [7, 8]
        assert out["start_rank"].tolist() == [3, 2]
        assert out["wait_s"].tolist() == [5.0, 0.5]
        assert out["outcome"].tolist() == ["filled", "cancelled"]
        assert out["joined"].tolist() == [_at(1), _at(3)]

    def test_an_order_with_no_lifecycle_is_left_out(self) -> None:
        queue = pd.DataFrame(
            {"timestamp": [_at(0)], "id": [1], "direction": ["bid"], "rank": [1]}
        )
        life = pd.DataFrame({"id": [2], "end_ts": [_at(1)], "outcome": ["filled"]})
        assert queue_waits(queue, life).empty

    def test_a_missing_column_is_an_error(self) -> None:
        with pytest.raises(ConfigError, match="rank"):
            queue_waits(
                pd.DataFrame({"timestamp": [], "id": [], "direction": []}),
                pd.DataFrame({"id": [], "end_ts": [], "outcome": []}),
            )


def _trades(seconds: list[float], *, takers: list[int] | None = None) -> pd.DataFrame:
    n = len(seconds)
    frame = pd.DataFrame(
        {
            "timestamp": [_at(s) for s in seconds],
            "price": np.full(n, 100.0),
            "volume": np.ones(n),
            "direction": pd.Categorical(["buy"] * n, categories=["buy", "sell"]),
        }
    )
    if takers is not None:
        frame["taker"] = pd.array(takers, dtype="Int64")
    return frame


class TestTradeImbalanceByWindowFloor:
    def test_a_window_with_too_few_trades_has_no_value(self) -> None:
        from ob_analytics.flow_toxicity import trade_imbalance_by_window

        trades = _trades([0.5, 1.5, 2.5, 7.5])
        out = trade_imbalance_by_window(
            trades, windows=("5s",), grid="5s", min_trades=3
        )
        by_time = out.set_index("timestamp")["5s"]
        assert by_time[_at(5)] == 1.0
        assert np.isnan(by_time[_at(10)])
        assert out.attrs == {"min_trades": 3, "counted": "trades"}

    def test_taker_orders_are_counted_once(self) -> None:
        from ob_analytics.flow_toxicity import trade_imbalance_by_window

        trades = _trades([0.5, 0.5, 0.5, 1.0], takers=[1, 1, 1, 2])
        out = trade_imbalance_by_window(
            trades, windows=("5s",), grid="5s", min_trades=3
        )
        assert out["5s"].isna().all()
        assert out.attrs["counted"] == "taker orders"
        out = trade_imbalance_by_window(
            trades, windows=("5s",), grid="5s", min_trades=2
        )
        assert out.set_index("timestamp")["5s"][_at(5)] == 1.0

    def test_the_default_keeps_every_window_that_traded(self) -> None:
        from ob_analytics.flow_toxicity import trade_imbalance_by_window

        out = trade_imbalance_by_window(_trades([0.5]), windows=("5s",), grid="5s")
        assert out.set_index("timestamp")["5s"][_at(5)] == 1.0

    def test_min_trades_must_be_positive(self) -> None:
        from ob_analytics.flow_toxicity import trade_imbalance_by_window

        with pytest.raises(ConfigError, match="min_trades"):
            trade_imbalance_by_window(_trades([0.5]), min_trades=0)

    def test_the_card_says_what_it_left_out(self) -> None:
        from ob_analytics.visualization import prepare

        trades = _trades([0.1 * i for i in range(30)] + [100.0])
        data = prepare.trade_imbalance_by_window(trades, windows=("5s",), grid="5s")
        assert data["notice"] == "Blank where a window holds fewer than 10 trades"
        assert not data["too_few"]

    def test_the_card_says_when_every_window_is_thin(self) -> None:
        from ob_analytics.visualization import prepare

        data = prepare.trade_imbalance_by_window(_trades([0.5, 9.0]))
        assert data["too_few"].startswith("Too few trades to draw.")


def _costs(seconds: list[float]) -> pd.DataFrame:
    n = len(seconds)
    frame = pd.DataFrame(
        {
            "timestamp": [_at(s) for s in seconds],
            "volume": np.ones(n),
            "effective_spread_bps": np.full(n, 4.0),
            "realized_spread_bps": np.full(n, 1.0),
            "price_impact_bps": np.full(n, 3.0),
        }
    )
    frame.attrs["horizon"] = "1min"
    return frame


class TestTransactionCostsFloor:
    def test_a_thin_window_is_a_gap(self) -> None:
        from ob_analytics.visualization import prepare

        costs = _costs(
            [1.0 * i for i in range(12)]
            + [65.0, 130.0]
            + [180.0 + i for i in range(12)]
        )
        data = prepare.transaction_costs(costs)
        assert data["notice"] == "2 of 4 windows left out: fewer than 10 trades each"
        times = pd.DatetimeIndex(data["times"])
        assert times[0] == _at(0) and times[1] == _at(60)
        assert np.isnan(data["effective"][2])
        assert times[-2] == _at(180) and times[-1] == _at(240)
        assert np.nanmax(data["effective"]) == 4.0

    def test_a_lone_window_still_draws_its_full_width(self) -> None:
        from ob_analytics.visualization import prepare

        data = prepare.transaction_costs(_costs([1.0 * i for i in range(10)]))
        assert pd.DatetimeIndex(data["times"]).tolist() == [_at(0), _at(60)]
        assert data["effective"].tolist() == [4.0, 4.0]

    def test_no_window_with_enough_trades_says_so(self) -> None:
        from ob_analytics.visualization import prepare

        data = prepare.transaction_costs(_costs([1.0, 70.0]))
        assert data["too_few"].startswith("Too few trades to draw.")


def _kyle(n: int):
    from ob_analytics.flow_toxicity import KyleLambdaResult

    rng = np.random.default_rng(0)
    flow = rng.normal(size=n)
    return KyleLambdaResult(
        lambda_=2.0,
        t_stat=5.0,
        r_squared=0.8,
        n_windows=n,
        table=pd.DataFrame(
            {"signed_volume": flow, "delta_price": 2.0 * flow + rng.normal(size=n)}
        ),
    )


class TestKyleLambdaFloor:
    def test_fewer_windows_than_the_floor_have_no_fit_line(self) -> None:
        from ob_analytics.visualization import prepare

        data = prepare.kyle_lambda(_kyle(7))
        assert data["fit_line"] is None
        assert data["notice"] == "No fit line: 7 windows; a fit needs at least 30."
        assert len(data["reg_df"]) == 7

    def test_enough_windows_draw_the_fit_line(self) -> None:
        from ob_analytics.visualization import prepare

        data = prepare.kyle_lambda(_kyle(30))
        assert data["fit_line"] is not None
        assert data["notice"] == ""


BACKENDS = ("matplotlib", "plotly", "bokeh")


def _card_text(fig) -> str:
    from matplotlib.figure import Figure

    if isinstance(fig, Figure):
        return " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
    if type(fig).__module__.startswith("bokeh"):
        return " ".join(getattr(r, "text", "") or "" for r in fig.center)
    return " ".join(a.text for a in fig.layout.annotations)


@pytest.mark.parametrize("backend", BACKENDS)
class TestNewFaces:
    def test_event_rate_draws_at_both_levels(
        self, bundled_sample_result, backend
    ) -> None:
        pytest.importorskip(backend)
        from ob_analytics.protocols import Level
        from ob_analytics.visualization import plot_result
        from tests._drawn import drawn

        for level in (Level.L2, Level.L3):
            assert drawn(
                plot_result(bundled_sample_result, "event_rate", level, backend=backend)
            )

    def test_order_lifetime_draws(self, bundled_sample_result, backend) -> None:
        pytest.importorskip(backend)
        from ob_analytics.visualization import plot_result
        from tests._drawn import drawn

        assert drawn(
            plot_result(bundled_sample_result, "order_lifetime", backend=backend)
        )

    def test_thin_data_draws_the_reason(self, backend) -> None:
        pytest.importorskip(backend)
        from ob_analytics.protocols import Level
        from ob_analytics.visualization import plot, prepare
        from tests._drawn import drawn

        rate = prepare.event_rate(
            _events([]).astype({"timestamp": "datetime64[ns, UTC]"}), level="L3"
        )
        life = prepare.order_lifetime(
            pd.DataFrame(), lifecycles=_lifecycles([np.nan], ["resting"])
        )
        for key, level, data in (
            ("event_rate", Level.L3, rate),
            ("order_lifetime", Level.L3, life),
        ):
            assert data["too_few"]
            fig = plot(key, level, backend=backend, **data)
            assert not drawn(fig)
            assert data["too_few"].splitlines()[0] in _card_text(fig)


class TestEventRatePayload:
    def test_the_layers_stack_to_the_total_rate(self) -> None:
        from ob_analytics.visualization import prepare

        events = _events(
            [(s, "created") for s in np.arange(0, 10, 0.5)]
            + [(s, "deleted") for s in np.arange(0, 10, 1.0)]
        )
        data = prepare.event_rate(events, level="L3", time_bins=10)
        assert data["window"] == pd.Timedelta("1s")
        assert [layer["action"] for layer in data["layers"]] == ["created", "deleted"]
        created, deleted = data["layers"]
        np.testing.assert_array_equal(created["bottom"], 0.0)
        np.testing.assert_array_equal(deleted["bottom"], created["top"])
        assert deleted["top"].max() == 3.0
        assert len(data["times"]) == len(created["top"])

    def test_a_long_run_counts_in_round_windows(self) -> None:
        from ob_analytics.visualization import prepare

        events = _events([(s, "created") for s in np.arange(0, 3600, 0.25)])
        data = prepare.event_rate(events, level="L3")
        assert data["window"] == pd.Timedelta("15s")
        assert "per 15 s" in data["notice"]


class TestOrderLifetimePayload:
    def test_each_outcome_adds_up_to_all_its_orders(self) -> None:
        from ob_analytics.visualization import prepare

        life = _lifecycles(
            [0.0, 0.01, 1.0, 1.0, 10.0],
            ["cancelled", "cancelled", "filled", "partial", "cancelled"],
        )
        data = prepare.order_lifetime(pd.DataFrame(), lifecycles=life, lifetime_bins=3)
        assert data["n_filled"] == 2 and data["n_cancelled"] == 3
        assert data["filled_share"].sum() == pytest.approx(100.0)
        assert data["cancelled_share"].sum() == pytest.approx(100.0)
        assert data["edges"][0] > 0
        assert "lifetime 0" in data["notice"]


class TestTakerOrdersAcrossGridSteps:
    def test_a_taker_order_counts_in_each_window_it_traded_in(self) -> None:
        from ob_analytics.flow_toxicity import trade_imbalance_by_window

        trades = _trades([4.9, 5.1], takers=[7, 7])
        out = trade_imbalance_by_window(trades, windows=("5s",), grid="5s")
        by_time = out.set_index("timestamp")["5s"]
        assert by_time[_at(5)] == 1.0
        assert by_time[_at(10)] == 1.0

    def test_it_counts_once_in_a_window_that_holds_all_its_trades(self) -> None:
        from ob_analytics.flow_toxicity import trade_imbalance_by_window

        trades = _trades([4.9, 5.1, 5.2], takers=[7, 7, 8])
        out = trade_imbalance_by_window(
            trades, windows=("10s",), grid="5s", min_trades=2
        )
        assert out.set_index("timestamp")["10s"][_at(10)] == 1.0
        out = trade_imbalance_by_window(
            trades, windows=("10s",), grid="5s", min_trades=3
        )
        assert out["10s"].isna().all()


def _queue_frames(ranks: list[int], waits: list[float], outcomes: list[str]):
    queue = pd.DataFrame(
        {
            "timestamp": [_at(i) for i in range(len(ranks))],
            "id": range(len(ranks)),
            "direction": "bid",
            "rank": ranks,
        }
    )
    life = pd.DataFrame(
        {
            "id": range(len(ranks)),
            "end_ts": [_at(i) + pd.Timedelta(seconds=w) for i, w in enumerate(waits)],
            "outcome": outcomes,
        }
    )
    return queue, life


class TestQueuePositionPayload:
    def test_deep_ranks_merge_into_the_last_group(self) -> None:
        from ob_analytics.visualization import prepare

        queue, life = _queue_frames([1, 3, 4, 9], [1.0] * 4, ["cancelled"] * 4)
        data = prepare.queue_position(
            pd.DataFrame(), queue=queue, lifecycles=life, ranks=3, min_box_orders=1
        )
        assert data["rank_labels"] == ["1", "2", "3+"]
        boxes = data["boxes"].set_index("rank_group")
        assert boxes.loc[2, "n_orders"] == 3
        assert boxes.loc[0, "n_orders"] == 1

    def test_a_wait_below_the_floor_is_drawn_at_the_floor_and_said(self) -> None:
        from ob_analytics.visualization import prepare

        queue, life = _queue_frames([1, 1], [0.0, 2.0], ["cancelled", "filled"])
        data = prepare.queue_position(pd.DataFrame(), queue=queue, lifecycles=life)
        assert data["wait_floor_s"] == 1.0
        assert data["dots"]["wait_s"].min() == 1.0
        assert data["notice"].startswith("1 of 2 orders ended within 1 s")

    def test_an_outcome_drawn_only_as_dots_has_one_legend_entry(self) -> None:
        from ob_analytics.protocols import Level
        from ob_analytics.visualization import plot, prepare

        queue, life = _queue_frames([1] * 6, [0.1] * 6, ["cancelled"] * 5 + ["filled"])
        data = prepare.queue_position(pd.DataFrame(), queue=queue, lifecycles=life)
        fig = plot("queue_position", Level.L3, **data)
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert sorted(labels) == ["cancelled", "filled"]
