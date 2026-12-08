"""The mid move after buys and after sells, and its plot (#621).

Covers :func:`~ob_analytics.analytics.mid_response` on hand-built quotes and
trades, the payload the face draws, and the face on each backend.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from ob_analytics import mid_response
from ob_analytics.exceptions import ConfigError

T0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")

BACKENDS = ("matplotlib", "plotly", "bokeh")

COLUMNS = ["mid_move", "mid_move_bps", "mid_move_bps_sem"]


def _at(seconds: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(seconds=seconds)


def _quotes(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": [_at(s) for s, _, _ in rows],
            "best_bid_price": [b for _, b, _ in rows],
            "best_ask_price": [a for _, _, a in rows],
        }
    )


def _trades(rows: list[tuple[float, float, str]], **extra: object) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": [_at(s) for s, _, _ in rows],
            "price": [p for _, p, _ in rows],
            "volume": [1.0] * len(rows),
            "direction": [d for _, _, d in rows],
            **extra,
        }
    )


def _row(out: pd.DataFrame, horizon: str, direction: str) -> pd.Series:
    match = out[
        (out["horizon"] == pd.Timedelta(horizon)) & (out["direction"] == direction)
    ]
    assert len(match) == 1
    return match.iloc[0]


QUOTES = _quotes(
    [
        (0.0, 99.0, 101.0),
        (1.5, 100.0, 102.0),
        (5.0, 98.0, 100.0),
        (20.0, 98.0, 100.0),
    ]
)


class TestMidResponse:
    def test_mean_move_per_side_and_horizon(self) -> None:
        trades = _trades([(1.0, 101.0, "buy"), (3.0, 101.0, "sell")])
        out = mid_response(trades, QUOTES, horizons=("1s", "5s"))
        assert list(out.columns) == ["horizon", "direction", "n_trades", *COLUMNS]
        assert list(out["direction"]) == ["buy", "sell", "buy", "sell"]
        buy_1s = _row(out, "1s", "buy")
        assert buy_1s["n_trades"] == 1
        assert buy_1s["mid_move"] == pytest.approx(1.0)
        assert buy_1s["mid_move_bps"] == pytest.approx(100.0)
        sell_5s = _row(out, "5s", "sell")
        assert sell_5s["mid_move"] == pytest.approx(-2.0)
        assert sell_5s["mid_move_bps"] == pytest.approx(-2.0 / 101.0 * 1e4)

    def test_the_mid_before_is_strictly_before_the_trade(self) -> None:
        quotes = _quotes([(0.0, 99.0, 101.0), (1.0, 101.0, 103.0), (9.0, 1, 3)])
        trades = _trades([(1.0, 101.0, "buy")])
        out = mid_response(trades, quotes, horizons=("1s",))
        assert _row(out, "1s", "buy")["mid_move"] == pytest.approx(2.0)

    def test_the_mean_and_its_standard_error(self) -> None:
        quotes = _quotes(
            [(0.0, 99.0, 101.0), (2.0, 101.0, 103.0), (3.5, 99.0, 101.0), (9.0, 1, 3)]
        )
        trades = _trades([(1.0, 101.0, "buy"), (3.0, 103.0, "buy")])
        out = mid_response(trades, quotes, horizons=("1s",))
        row = _row(out, "1s", "buy")
        moves = np.array([200.0, -2.0 / 102.0 * 1e4])
        assert row["n_trades"] == 2
        assert row["mid_move_bps"] == pytest.approx(moves.mean())
        assert row["mid_move_bps_sem"] == pytest.approx(moves.std(ddof=1) / 2**0.5)

    def test_a_horizon_past_the_last_quote_is_left_out(self) -> None:
        trades = _trades([(1.0, 101.0, "buy"), (18.0, 99.0, "sell")])
        out = mid_response(trades, QUOTES, horizons=("1s", "5s"))
        assert _row(out, "1s", "sell")["n_trades"] == 1
        late = _row(out, "5s", "sell")
        assert late["n_trades"] == 0
        assert late[COLUMNS].isna().all()

    def test_a_trade_with_no_quote_before_it_is_left_out(self) -> None:
        trades = _trades([(0.0, 101.0, "buy"), (1.0, 101.0, "buy")])
        out = mid_response(trades, QUOTES, horizons=("1s",))
        assert _row(out, "1s", "buy")["n_trades"] == 1

    def test_the_fills_of_one_taker_order_count_once(self) -> None:
        trades = _trades(
            [(1.0, 101.0, "buy"), (1.0, 102.0, "buy"), (3.0, 101.0, "sell")],
            taker=[7, 7, 8],
        )
        out = mid_response(trades, QUOTES, horizons=("1s",))
        assert list(out.columns) == [
            "horizon",
            "direction",
            "n_trades",
            "n_takers",
            *COLUMNS,
        ]
        assert _row(out, "1s", "buy")["n_takers"] == 1
        assert _row(out, "1s", "buy")["n_trades"] == 2
        assert _row(out, "1s", "buy")["mid_move"] == pytest.approx(1.0)

    def test_a_trade_with_no_taker_counts_as_its_own_order(self) -> None:
        trades = _trades(
            [(1.0, 101.0, "buy"), (1.0, 102.0, "buy"), (1.2, 101.0, "buy")],
            taker=pd.array([7, 7, pd.NA], dtype="Int64"),
        )
        out = mid_response(trades, QUOTES, horizons=("1s",))
        row = _row(out, "1s", "buy")
        assert row["n_takers"] == 2
        assert row["n_trades"] == 3

    def test_a_single_horizon_can_be_given_alone(self) -> None:
        trades = _trades([(1.0, 101.0, "buy")])
        out = mid_response(trades, QUOTES, horizons="5s")
        assert list(out["horizon"].unique()) == [pd.Timedelta("5s")]

    def test_a_missing_side_is_inferred_from_the_quotes(self) -> None:
        trades = _trades([(1.0, 101.0, "buy"), (3.0, 100.0, "sell")]).drop(
            columns="direction"
        )
        out = mid_response(trades, QUOTES, horizons=("1s",))
        assert _row(out, "1s", "buy")["n_trades"] == 1
        assert _row(out, "1s", "sell")["n_trades"] == 1

    def test_integer_ticks_give_moves_in_the_quote_currency(self) -> None:
        quotes = _quotes([(0.0, 9900, 10100), (1.5, 10000, 10200), (9.0, 1, 3)])
        quotes = quotes.astype({"best_bid_price": "int64", "best_ask_price": "int64"})
        quotes.attrs["tick_size"] = 0.01
        trades = _trades([(1.0, 10100, "buy")]).astype({"price": "int64"})
        trades.attrs["tick_size"] = 0.01
        out = mid_response(trades, quotes, horizons=("1s",))
        row = _row(out, "1s", "buy")
        assert row["mid_move"] == pytest.approx(1.0)
        assert row["mid_move_bps"] == pytest.approx(100.0)

    def test_horizons_are_sorted_and_counted_once(self) -> None:
        trades = _trades([(1.0, 101.0, "buy")])
        out = mid_response(trades, QUOTES, horizons=("5s", "1s", "1000ms"))
        assert list(out["horizon"].unique()) == [
            pd.Timedelta("1s"),
            pd.Timedelta("5s"),
        ]

    @pytest.mark.parametrize("horizons", [(), ("0s",), ("-1s",), (5,)])
    def test_a_bad_horizon_raises(self, horizons) -> None:
        trades = _trades([(1.0, 101.0, "buy")])
        with pytest.raises(ConfigError):
            mid_response(trades, QUOTES, horizons=horizons)

    def test_trades_that_name_takers_need_volume(self) -> None:
        trades = _trades([(1.0, 101.0, "buy")], taker=[7]).drop(columns="volume")
        with pytest.raises(ConfigError, match="mid_response"):
            mid_response(trades, QUOTES)

    def test_no_trades_raises(self) -> None:
        with pytest.raises(ConfigError):
            mid_response(_trades([]), QUOTES)

    def test_the_sample_moves_up_after_buys_and_down_after_sells(
        self, bundled_sample_result
    ) -> None:
        r = bundled_sample_result
        out = mid_response(r.trades, r.depth_summary)
        assert (
            list(out["horizon"].unique())
            == pd.to_timedelta(["100ms", "1s", "5s", "30s", "1min"]).tolist()
        )
        assert (out.loc[out["direction"] == "buy", "mid_move_bps"] > 0).all()
        assert (out.loc[out["direction"] == "sell", "mid_move_bps"] < 0).all()


class TestMidResponsePayload:
    def test_each_side_holds_one_point_per_horizon(self) -> None:
        from ob_analytics.visualization import prepare

        trades = _trades([(1.0, 101.0, "buy"), (3.0, 101.0, "sell")])
        data = prepare.mid_response(
            trades, QUOTES, horizons=("500ms", "1s", "5s"), min_trades=1
        )
        assert data["x_labels"] == ["500 ms", "1 s", "5 s"]
        assert [side["side"] for side in data["sides"]] == ["buy", "sell"]
        for side in data["sides"]:
            assert len(side["mean"]) == len(data["x"]) == 3
        lo, hi = data["y_range"]
        assert lo < -2.0 / 101.0 * 1e4 and hi > 100.0
        assert data["notice"] == (
            "Mean mid move 5 s after the trade: after a buy it fell 100.0 bps; "
            "after a sell it fell 198.0 bps."
        )

    def test_no_measured_trade_draws_the_reason(self) -> None:
        from ob_analytics.visualization import prepare

        data = prepare.mid_response(_trades([(0.0, 101.0, "buy")]), QUOTES)
        assert data["too_few"].startswith("No trades to draw.")

    def test_taker_orders_name_the_count(self) -> None:
        from ob_analytics.visualization import prepare

        trades = _trades(
            [(1.0, 101.0, "buy"), (1.0, 102.0, "buy"), (3.0, 101.0, "sell")],
            taker=[7, 7, 8],
        )
        data = prepare.mid_response(trades, QUOTES, horizons="1s")
        assert data["too_few"].startswith("Too few taker orders to draw.")
        assert "2 taker orders;" in data["too_few"]
        data = prepare.mid_response(trades, QUOTES, horizons="1s", min_trades=1)
        assert data["sides"][0]["label"] == "after buys (1 taker order)"

    def test_too_few_trades_draw_the_reason(self) -> None:
        from ob_analytics.visualization import prepare

        trades = _trades([(1.0, 101.0, "buy")])
        data = prepare.mid_response(trades, QUOTES)
        assert data["too_few"].startswith("Too few trades to draw.")
        assert "1 trade; the mid response needs 10." in data["too_few"]


def _card_text(fig) -> str:
    from matplotlib.figure import Figure

    if isinstance(fig, Figure):
        return " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
    if type(fig).__module__.startswith("bokeh"):
        return " ".join(getattr(r, "text", "") or "" for r in fig.center)
    return " ".join(a.text for a in fig.layout.annotations)


def _legend_text(fig) -> str:
    from matplotlib.figure import Figure

    if isinstance(fig, Figure):
        return " ".join(
            t.get_text()
            for ax in fig.axes
            if ax.get_legend()
            for t in ax.get_legend().texts
        )
    if type(fig).__module__.startswith("bokeh"):
        return " ".join(
            str(getattr(item.label, "value", item.label))
            for legend in fig.legend
            for item in legend.items
        )
    return " ".join(trace.name or "" for trace in fig.data)


@pytest.mark.parametrize("backend", BACKENDS)
class TestMidResponseFace:
    def test_draws_buys_and_sells_from_the_sample(
        self, bundled_sample_result, backend
    ) -> None:
        pytest.importorskip(backend)
        from ob_analytics.visualization import plot_result
        from tests._drawn import drawn

        fig = plot_result(bundled_sample_result, "mid_response", backend=backend)
        assert drawn(fig)
        legend = _legend_text(fig)
        assert "after buys" in legend and "after sells" in legend

    def test_a_band_with_a_missing_bound_still_draws(self, backend) -> None:
        pytest.importorskip(backend)
        from ob_analytics.visualization import plot, prepare
        from tests._drawn import drawn

        trades = _trades(
            [(1.0 + 0.1 * i, 101.0, "buy") for i in range(10)] + [(3.0, 99.0, "sell")]
        )
        data = prepare.mid_response(trades, QUOTES, horizons=("1s", "5s"))
        sell = data["sides"][1]
        assert np.isnan(sell["low"]).all()
        fig = plot("mid_response", backend=backend, **data)
        assert drawn(fig)
        if backend == "plotly":
            bands = [t for t in fig.data if t.fill == "toself"]
            for band in bands:
                assert not any(
                    isinstance(v, float) and np.isnan(v) for v in (band.y or ())
                )

    def test_thin_data_draws_the_reason(self, backend) -> None:
        pytest.importorskip(backend)
        from ob_analytics.visualization import plot, prepare
        from tests._drawn import drawn

        data = prepare.mid_response(_trades([(1.0, 101.0, "buy")]), QUOTES)
        fig = plot("mid_response", backend=backend, **data)
        assert not drawn(fig)
        assert data["too_few"].splitlines()[0] in _card_text(fig)
