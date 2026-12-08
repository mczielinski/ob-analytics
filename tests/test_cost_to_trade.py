"""cost_to_trade: the cost of buying and selling a size against the book."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ob_analytics.cost import cost_to_trade
from ob_analytics.depth import price_level_snapshots
from ob_analytics.exceptions import ConfigError

_T0 = pd.Timestamp("2026-01-02 10:00:00", tz="UTC")


def _depth(rows: list[tuple[float, str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": [_T0 + pd.Timedelta(seconds=r[0]) for r in rows],
            "price": [r[2] for r in rows],
            "volume": [r[3] for r in rows],
            "direction": pd.Categorical([r[1] for r in rows], ["bid", "ask"]),
        }
    )


def _book() -> pd.DataFrame:
    return _depth(
        [
            (0.0, "bid", 100.0, 1.0),
            (0.0, "bid", 99.0, 2.0),
            (0.0, "ask", 101.0, 1.0),
            (0.0, "ask", 102.0, 5.0),
            (90.0, "ask", 101.0, 0.0),
        ]
    )


def test_walks_each_side_from_the_best_price() -> None:
    out = cost_to_trade(_book(), size=2.0, every="1min")
    row = out.iloc[0]
    assert row["timestamp"] == _T0
    assert row["mid_price"] == pytest.approx(100.5)
    assert row["buy_bps"] == pytest.approx(1e4 * (101.5 - 100.5) / 100.5)
    assert row["sell_bps"] == pytest.approx(1e4 * (100.5 - 99.5) / 100.5)
    assert row["bid_volume"] == pytest.approx(3.0)
    assert row["ask_volume"] == pytest.approx(6.0)


def test_a_size_inside_the_best_level_pays_half_the_spread() -> None:
    row = cost_to_trade(_book(), size=0.5, every="1min").iloc[0]
    half_spread = 1e4 * 0.5 / 100.5
    assert row["buy_bps"] == pytest.approx(half_spread)
    assert row["sell_bps"] == pytest.approx(half_spread)


def test_a_size_larger_than_one_side_gives_nan_for_that_side() -> None:
    row = cost_to_trade(_book(), size=4.0, every="1min").iloc[0]
    assert np.isnan(row["sell_bps"])
    assert row["buy_bps"] == pytest.approx(1e4 * ((101 + 3 * 102) / 4 - 100.5) / 100.5)
    assert row["mid_price"] == pytest.approx(100.5)


def test_a_size_larger_than_the_whole_book_gives_nan_costs() -> None:
    out = cost_to_trade(_book(), size=1_000.0, every="1min")
    assert out["buy_bps"].isna().all()
    assert out["sell_bps"].isna().all()
    assert out["mid_price"].notna().all()


def test_samples_fall_on_multiples_of_every_and_see_rows_at_that_time() -> None:
    out = cost_to_trade(_book(), size=1.0, every="30s")
    assert list(out["timestamp"]) == [
        _T0 + pd.Timedelta(seconds=s) for s in (0, 30, 60, 90)
    ]
    assert out["mid_price"].tolist() == pytest.approx([100.5, 100.5, 100.5, 101.0])
    assert out["ask_volume"].tolist() == pytest.approx([6.0, 6.0, 6.0, 5.0])


def test_an_empty_side_gives_no_mid_and_no_costs() -> None:
    depth = _depth([(0.0, "bid", 100.0, 1.0), (60.0, "ask", 101.0, 1.0)])
    out = cost_to_trade(depth, size=0.5, every="1min")
    first, second = out.iloc[0], out.iloc[1]
    assert np.isnan(first["mid_price"])
    assert np.isnan(first["buy_bps"]) and np.isnan(first["sell_bps"])
    assert first["ask_volume"] == 0.0
    assert second["mid_price"] == pytest.approx(100.5)


def test_size_is_in_the_instruments_units_on_ticks_and_lots() -> None:
    display = _book()
    raw = display.assign(
        price=(display["price"] * 100).astype("int64"),
        volume=(display["volume"] * 1e8).round().astype("int64"),
    )
    raw.attrs.update(tick_size=0.01, lot_size=1e-8)
    expected = cost_to_trade(display, size=2.0, every="30s")
    got = cost_to_trade(raw, size=2.0, every="30s")
    pd.testing.assert_frame_equal(got, expected)


def test_a_run_shorter_than_every_gives_an_empty_frame() -> None:
    depth = _depth([(1.0, "bid", 100.0, 1.0), (2.0, "ask", 101.0, 1.0)])
    out = cost_to_trade(depth, size=1.0, every="1min")
    assert out.empty
    assert list(out.columns) == [
        "timestamp",
        "mid_price",
        "buy_bps",
        "sell_bps",
        "bid_volume",
        "ask_volume",
    ]


@pytest.mark.parametrize("size", [0.0, -1.0, float("nan"), float("inf"), "one", None])
def test_size_must_be_a_positive_number(size: object) -> None:
    with pytest.raises(ConfigError, match="size"):
        cost_to_trade(_book(), size=size)  # ty: ignore[invalid-argument-type]


def test_every_must_be_a_duration() -> None:
    with pytest.raises(ConfigError, match="every"):
        cost_to_trade(_book(), size=1.0, every=5)  # ty: ignore[invalid-argument-type]


def test_agrees_with_the_snapshots_on_the_bundled_sample(bundled_sample_result) -> None:
    depth = bundled_sample_result.depth
    out = cost_to_trade(depth, size=0.5, every="5min")
    snapshots = price_level_snapshots(depth, times=out["timestamp"])
    tick = depth.attrs["tick_size"]
    lot = depth.attrs["lot_size"]
    for row, snap in zip(out.to_dict("records"), snapshots, strict=True):
        mid = (snap.bids["price"].iloc[0] + snap.asks["price"].iloc[-1]) / 2 * tick
        assert row["mid_price"] == pytest.approx(mid)
        asks = snap.asks.iloc[::-1]
        held = asks["volume"].cumsum() * lot
        whole = int((held < 0.5).sum())
        taken = asks["volume"].iloc[:whole] * lot
        paid = (asks["price"].iloc[:whole] * tick * taken).sum()
        rest = 0.5 - taken.sum()
        fill = (paid + rest * asks["price"].iloc[whole] * tick) / 0.5
        assert row["buy_bps"] == pytest.approx(1e4 * (fill - mid) / mid)
        assert float(row["sell_bps"]) > 0


def test_the_face_trades_the_99th_percentile_trade_by_default() -> None:
    from ob_analytics.visualization import prepare

    trades = pd.DataFrame({"volume": np.linspace(0.01, 1.0, 100)})
    data = prepare.cost_to_trade(_book(), trades=trades)
    assert data["size"] == float(f"{np.quantile(trades['volume'], 0.99):.2g}")
    assert data["every"] == pd.Timedelta("1s")
    assert len(data["buy_bps"]) == len(data["timestamp"]) == 91
    assert "Buying or selling 0.99" in data["notice"]


def test_the_face_counts_the_samples_that_were_too_thin() -> None:
    from ob_analytics.visualization import prepare

    data = prepare.cost_to_trade(_book(), size=4.0, samples=4)
    assert data["every"] == pd.Timedelta("30s")
    assert "4 of 8 side samples are gaps" in data["notice"]
    assert "to sell" not in data["notice"]
    assert not data["too_few"]


def test_the_face_needs_a_size_or_trades() -> None:
    from ob_analytics.visualization import prepare

    with pytest.raises(ConfigError, match="size"):
        prepare.cost_to_trade(_book())


@pytest.mark.parametrize("backend", ["matplotlib", "plotly", "bokeh"])
def test_a_book_thinner_than_the_size_draws_the_reason(backend: str) -> None:
    pytest.importorskip(backend)
    from ob_analytics.protocols import Level
    from ob_analytics.visualization import plot, prepare
    from tests._drawn import drawn

    data = prepare.cost_to_trade(_book(), size=1_000.0)
    assert data["too_few"].startswith("No cost to draw.")
    fig = plot("cost_to_trade", Level.L2, backend=backend, **data)
    assert not drawn(fig)


def test_a_run_with_no_sample_time_says_so() -> None:
    from ob_analytics.visualization import prepare

    depth = _depth([(1.2, "bid", 100.0, 1.0), (1.4, "ask", 101.0, 1.0)])
    data = prepare.cost_to_trade(depth, size=1.0)
    assert data["too_few"].startswith("No cost to draw.\nThe run is too short")


def test_a_side_holding_exactly_the_size_fills_it_on_lots() -> None:
    display = _depth(
        [
            (0.0, "bid", 100.0, 0.07),
            (0.0, "ask", 101.0, 0.03),
            (0.0, "ask", 102.0, 0.04),
        ]
    )
    raw = display.assign(
        price=(display["price"] * 100).astype("int64"),
        volume=(display["volume"] * 1e8).round().astype("int64"),
    )
    raw.attrs.update(tick_size=0.01, lot_size=1e-8)
    for depth in (display, raw):
        row = cost_to_trade(depth, size=0.07, every="1min").iloc[0]
        assert row["sell_bps"] == pytest.approx(1e4 * 0.5 / 100.5)
        assert row["buy_bps"] == pytest.approx(
            1e4 * ((0.03 * 101 + 0.04 * 102) / 0.07 - 100.5) / 100.5
        )


def test_samples_on_a_non_utc_clock_fall_on_the_same_instants() -> None:
    utc = _book()
    local = utc.assign(timestamp=utc["timestamp"].dt.tz_convert("America/New_York"))
    got = cost_to_trade(local, size=1.0, every="30s")
    expected = cost_to_trade(utc, size=1.0, every="30s")
    assert str(got["timestamp"].dt.tz) == "America/New_York"
    pd.testing.assert_series_equal(
        got["timestamp"].dt.tz_convert("UTC"), expected["timestamp"]
    )
    pd.testing.assert_frame_equal(
        got.drop(columns="timestamp"), expected.drop(columns="timestamp")
    )


def test_a_size_below_one_lot_still_has_a_cost() -> None:
    display = _book()
    raw = display.assign(
        price=(display["price"] * 100).astype("int64"),
        volume=(display["volume"] * 10).round().astype("int64"),
    )
    raw.attrs.update(tick_size=0.01, lot_size=0.1)
    row = cost_to_trade(raw, size=0.01, every="1min").iloc[0]
    assert row["buy_bps"] == pytest.approx(1e4 * 0.5 / 100.5)
