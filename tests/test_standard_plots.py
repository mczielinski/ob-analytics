"""The fill-rate, trade-size, spread, volume-profile and signed-volume plots (#583).

Covers the four measures the plots read, each callable without the plotting
package (:func:`~ob_analytics.depth.quoted_spread`,
:func:`~ob_analytics.bars.volume_profile`,
:func:`~ob_analytics.flow_toxicity.cumulative_signed_volume` and
:func:`~ob_analytics.book.fill_rate_by_distance`), the card each face draws
when its data is too thin, on every backend, and the binning that keeps a
long run's page small.  ``test_every_face.py`` draws each face on the
bundled sample and ``test_l2_ingestion.py`` on a price-level run.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from ob_analytics.bars import volume_profile
from ob_analytics.book import fill_rate_by_distance
from ob_analytics.depth import quoted_spread
from ob_analytics.exceptions import ConfigError
from ob_analytics.flow_toxicity import cumulative_signed_volume
from ob_analytics.protocols import Level
from ob_analytics.visualization import plot, prepare
from ob_analytics.visualization._data import SERIES_BINS
from tests._drawn import drawn

T0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")


def _quotes(rows: list[tuple[float, int, int]]) -> pd.DataFrame:
    """A depth summary from ``(seconds, bid, ask)`` rows, in whole ticks of 0.5."""
    frame = pd.DataFrame(
        {
            "timestamp": [T0 + pd.Timedelta(seconds=s) for s, _, _ in rows],
            "best_bid_price": np.array([b for _, b, _ in rows], dtype=np.int64),
            "best_ask_price": np.array([a for _, _, a in rows], dtype=np.int64),
        }
    )
    frame.attrs["tick_size"] = 0.5
    return frame


def _trades(
    prices: list[int], volumes: list[int], directions: list[str] | None = None
) -> pd.DataFrame:
    """Trades one second apart, in whole ticks of 0.01 and lots of 0.1."""
    n = len(prices)
    frame = pd.DataFrame(
        {
            "timestamp": [T0 + pd.Timedelta(seconds=i) for i in range(n)],
            "price": np.array(prices, dtype=np.int64),
            "volume": np.array(volumes, dtype=np.int64),
        }
    )
    if directions is not None:
        frame["direction"] = pd.Categorical(directions, categories=["buy", "sell"])
    frame.attrs.update(tick_size=0.01, lot_size=0.1)
    return frame


# ---------------------------------------------------------------------------
# quoted_spread
# ---------------------------------------------------------------------------


class TestQuotedSpread:
    def test_one_row_per_readable_quote_in_the_quote_currency(self) -> None:
        quotes = _quotes(
            [
                (0, 200, 202),  # spread 2 ticks = 1.0
                (1, 0, 202),  # empty bid side: not a quote
                (2, 203, 202),  # crossed: not a quote
                (3, 200, 200),  # locked: a spread of zero
            ]
        )
        out = quoted_spread(quotes)
        assert list(out.columns) == ["timestamp", "spread", "spread_bps"]
        assert out["spread"].tolist() == [1.0, 0.0]
        assert out["spread_bps"].iloc[0] == pytest.approx(1e4 * 2 / 201)

    def test_display_prices_give_the_same_spread(self) -> None:
        quotes = _quotes([(0, 200, 202), (5, 200, 206)])
        display = quotes.astype({"best_bid_price": float, "best_ask_price": float})
        display[["best_bid_price", "best_ask_price"]] *= 0.5
        pd.testing.assert_frame_equal(quoted_spread(quotes), quoted_spread(display))

    def test_window_weights_each_spread_by_how_long_it_held(self) -> None:
        # 1.0 for 15 s, then 3.0 for 45 s, then 2.0 at 60 s, held to 90 s.
        quotes = _quotes(
            [(0, 200, 202), (15, 200, 206), (60, 200, 204), (90, 200, 204)]
        )
        out = quoted_spread(quotes, window="1min")
        assert out["timestamp"].tolist() == [T0, T0 + pd.Timedelta("1min")]
        assert out["spread"].iloc[0] == pytest.approx((1.0 * 15 + 3.0 * 45) / 60)
        assert (out["spread_min"].iloc[0], out["spread_max"].iloc[0]) == (1.0, 3.0)
        assert out["spread"].iloc[1] == pytest.approx(2.0)

    def test_a_window_with_no_quote_holds_the_spread_before_it(self) -> None:
        quotes = _quotes([(0, 200, 204), (130, 200, 202)])
        out = quoted_spread(quotes, window="1min")
        # The middle minute has no quote of its own: 2.0 held through it.
        assert out["spread"].tolist()[:2] == [2.0, 2.0]
        assert len(out) == 3

    def test_no_readable_quote_gives_an_empty_frame(self) -> None:
        out = quoted_spread(_quotes([(0, 0, 202)]), window="1min")
        assert out.empty
        assert {"spread", "spread_min", "spread_max"} <= set(out.columns)

    def test_window_must_be_a_duration(self) -> None:
        with pytest.raises(ConfigError, match="quoted_spread"):
            quoted_spread(_quotes([(0, 200, 202)]), window=5)  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# volume_profile
# ---------------------------------------------------------------------------


class TestVolumeProfile:
    def test_bins_hold_whole_ticks_and_sum_the_volume(self) -> None:
        trades = _trades(
            [10000, 10001, 10003, 10009],
            [10, 20, 30, 40],
            ["buy", "sell", "buy", "buy"],
        )
        out = volume_profile(trades, price_bins=5)
        # Ten prices (100.00 to 100.09) in bins of two ticks.
        assert len(out) == 5
        assert out["price_low"].iloc[0] == pytest.approx(100.0)
        assert np.diff(out["price_low"]).tolist() == pytest.approx([0.02] * 4)
        assert out["volume"].sum() == pytest.approx(10.0)  # lots of 0.1
        first = out.iloc[0]
        assert (first["buy_volume"], first["sell_volume"]) == pytest.approx((1.0, 2.0))
        assert out["n_trades"].tolist() == [2, 1, 0, 0, 1]

    def test_display_prices_give_the_same_profile(self) -> None:
        trades = _trades([10000, 10004, 10010], [1, 2, 3], ["buy", "sell", "buy"])
        display = trades.astype({"price": float, "volume": float})
        display["price"] *= 0.01
        display["volume"] *= 0.1
        pd.testing.assert_frame_equal(
            volume_profile(trades, price_bins=4), volume_profile(display, price_bins=4)
        )

    def test_one_price_is_one_bin(self) -> None:
        out = volume_profile(_trades([500, 500], [1, 1], ["buy", "sell"]))
        assert len(out) == 1

    def test_display_prices_at_a_high_level_land_one_per_bin(self) -> None:
        # Floats such as 99999.99 sit a rounding error off their tick; every
        # trade must still land in its own one-tick bin.
        prices = 99_999.99 + 0.01 * np.arange(40)
        trades = pd.DataFrame(
            {
                "timestamp": [T0 + pd.Timedelta(seconds=i) for i in range(40)],
                "price": prices,
                "volume": 1.0,
                "direction": "buy",
            }
        )
        trades.attrs["tick_size"] = 0.01
        out = volume_profile(trades, price_bins=40)
        assert len(out) == 40
        assert (out["n_trades"] == 1).all()

    def test_without_a_tick_size_the_step_is_the_smallest_price_gap(self) -> None:
        trades = pd.DataFrame(
            {
                "timestamp": [T0 + pd.Timedelta(seconds=i) for i in range(3)],
                "price": [0.50, 0.53, 0.80],
                "volume": 1.0,
                "direction": "buy",
            }
        )
        out = volume_profile(trades, price_bins=50)
        # 0.50 to 0.80 in steps of 0.03: eleven bins, never empty alternates.
        assert len(out) == 11
        assert out["n_trades"].sum() == 3

    def test_a_single_display_price_has_a_bin_of_some_width(self) -> None:
        trades = pd.DataFrame(
            {"timestamp": [T0], "price": [0.55], "volume": [1.0], "direction": ["buy"]}
        )
        out = volume_profile(trades)
        assert out["price_high"].iloc[0] > out["price_low"].iloc[0]

    def test_infers_a_missing_direction(self) -> None:
        # The tick rule: an uptick is a buy.
        out = volume_profile(_trades([100, 101], [1, 1]), price_bins=2)
        assert out["buy_volume"].sum() > 0

    def test_price_bins_must_be_positive(self) -> None:
        with pytest.raises(ConfigError, match="price_bins"):
            volume_profile(_trades([1, 2], [1, 1], ["buy", "buy"]), price_bins=0)


# ---------------------------------------------------------------------------
# cumulative_signed_volume
# ---------------------------------------------------------------------------


class TestCumulativeSignedVolume:
    def test_running_sum_in_the_instruments_units(self) -> None:
        trades = _trades([1, 1, 1], [10, 30, 5], ["buy", "sell", "buy"])
        out = cumulative_signed_volume(trades)
        assert out["signed_volume"].tolist() == pytest.approx([1.0, -3.0, 0.5])
        assert out["cumulative_signed_volume"].tolist() == pytest.approx(
            [1.0, -2.0, -1.5]
        )

    def test_sorts_by_time(self) -> None:
        trades = _trades([1, 1], [10, 30], ["buy", "sell"]).iloc[::-1]
        out = cumulative_signed_volume(trades)
        assert out["timestamp"].is_monotonic_increasing
        assert out["cumulative_signed_volume"].iloc[0] == pytest.approx(1.0)

    def test_empty_trades_raise(self) -> None:
        with pytest.raises(ConfigError, match="cumulative_signed_volume"):
            cumulative_signed_volume(_trades([], []))


# ---------------------------------------------------------------------------
# fill_rate_by_distance
# ---------------------------------------------------------------------------


def _lifecycles(distances: list[float], outcomes: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"aggressiveness_bps": distances, "outcome": outcomes})


class TestFillRateByDistance:
    def test_edges_split_the_orders_and_resting_ones_are_left_out(self) -> None:
        life = _lifecycles(
            [-5.0, -1.0, 0.0, 0.0, 2.0, 3.0, np.nan],
            ["cancelled", "filled", "filled", "partial", "filled", "resting", "filled"],
        )
        out = fill_rate_by_distance(life, distance_bins=[0.0])
        assert out["distance_low"].tolist() == [-np.inf, 0.0]
        assert out["distance_high"].tolist() == [0.0, np.inf]
        assert out["n_orders"].tolist() == [2, 3]
        assert out["fill_rate"].tolist() == pytest.approx([0.5, 2 / 3])
        assert out["partial_rate"].tolist() == pytest.approx([0.0, 1 / 3])

    def test_a_number_of_bins_cuts_round_equal_count_edges(self) -> None:
        rng = np.random.default_rng(0)
        life = _lifecycles(rng.normal(0, 3, 2000).tolist(), ["cancelled"] * 2000)
        out = fill_rate_by_distance(life, distance_bins=4)
        assert len(out) == 4
        inner = out["distance_low"].iloc[1:]
        assert all(float(f"{edge:.2g}") == edge for edge in inner)
        assert out["n_orders"].between(400, 600).all()

    def test_a_shared_distance_merges_bins(self) -> None:
        life = _lifecycles([0.0] * 90 + [1.0] * 10, ["filled"] * 100)
        assert len(fill_rate_by_distance(life, distance_bins=10)) == 2

    def test_no_ended_order_gives_an_empty_frame(self) -> None:
        out = fill_rate_by_distance(_lifecycles([1.0], ["resting"]))
        assert out.empty
        assert "fill_rate" in out.columns

    def test_distance_bins_must_be_positive(self) -> None:
        with pytest.raises(ConfigError, match="distance_bins"):
            fill_rate_by_distance(_lifecycles([1.0], ["filled"]), distance_bins=0)

    def test_edges_must_be_finite(self) -> None:
        with pytest.raises(ConfigError, match="finite"):
            fill_rate_by_distance(
                _lifecycles([1.0], ["filled"]), distance_bins=[0.0, np.nan]
            )


# ---------------------------------------------------------------------------
# The faces
# ---------------------------------------------------------------------------

BACKENDS = ("matplotlib", "plotly", "bokeh")


def _card_text(fig) -> str:
    """Every piece of text a figure shows, joined, on any backend."""
    from matplotlib.figure import Figure

    if isinstance(fig, Figure):
        return " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
    if type(fig).__module__.startswith("bokeh"):
        return " ".join(getattr(r, "text", "") or "" for r in fig.center)
    return " ".join(a.text for a in fig.layout.annotations)


def _empty_quotes() -> pd.DataFrame:
    return _quotes([(0, 0, 202), (1, 0, 202)])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("key", "level", "payload"),
    [
        (
            "trade_size",
            Level.L2,
            lambda: prepare.trade_size(_trades([1] * 3, [1] * 3, ["buy"] * 3)),
        ),
        (
            "volume_profile",
            Level.L2,
            lambda: prepare.volume_profile(_trades([1], [1], ["buy"]), min_trades=2),
        ),
        (
            "cumulative_signed_volume",
            Level.L2,
            lambda: prepare.cumulative_signed_volume(
                _trades([1], [1], ["buy"]), min_trades=2
            ),
        ),
        ("spread", Level.L2, lambda: prepare.spread(_empty_quotes())),
    ],
)
def test_thin_data_draws_the_reason(key, level, payload, backend) -> None:
    pytest.importorskip(backend)
    data = payload()
    assert data["too_few"]
    fig = plot(key, level, backend=backend, **data)
    assert not drawn(fig)
    assert data["too_few"].splitlines()[0] in _card_text(fig)


@pytest.mark.parametrize("backend", BACKENDS)
def test_order_outcome_with_too_few_orders_draws_the_reason(
    sample_executed_orders, backend
) -> None:
    pytest.importorskip(backend)
    events, _ = sample_executed_orders
    fig = plot(
        "order_outcome", Level.L3, backend=backend, **prepare.order_outcome(events)
    )
    assert not drawn(fig)
    assert "Too few orders" in _card_text(fig)


@pytest.fixture(scope="module")
def long_session() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A day's worth of quotes and trades: 60,000 of each, one a second-ish."""
    rng = np.random.default_rng(3)
    n = 60_000
    stamps = T0 + pd.to_timedelta(np.cumsum(rng.uniform(0.5, 2.5, n)), unit="s")
    bid = 10_000 + rng.integers(-5, 5, n)
    quotes = pd.DataFrame(
        {
            "timestamp": stamps,
            "best_bid_price": bid.astype(np.int64),
            "best_ask_price": (bid + rng.integers(1, 6, n)).astype(np.int64),
        }
    )
    quotes.attrs["tick_size"] = 0.01
    trades = pd.DataFrame(
        {
            "timestamp": stamps,
            "price": bid.astype(np.int64),
            "volume": rng.integers(1, 1_000, n).astype(np.int64),
            "direction": pd.Categorical(
                rng.choice(["buy", "sell"], n), categories=["buy", "sell"]
            ),
        }
    )
    trades.attrs.update(tick_size=0.01, lot_size=0.001)
    return quotes, trades


class TestLongRunsStaySmall:
    def test_spread_averages_into_round_windows(self, long_session) -> None:
        quotes, _ = long_session
        data = prepare.spread(quotes)
        assert data["window"] is not None
        assert len(data["timestamp"]) <= SERIES_BINS
        assert data["window"] in {pd.Timedelta(w) for w in ("1min", "2min", "5min")}
        # The band holds every spread the window saw.
        assert np.nanmax(data["spread_max"]) == pytest.approx(0.05)
        assert "weighted by time" in data["notice"]

    def test_short_spread_draws_every_quote(self) -> None:
        data = prepare.spread(_quotes([(0, 200, 202), (5, 200, 206)]))
        assert data["window"] is None and data["spread_min"] is None
        assert data["spread"].tolist() == [1.0, 3.0]

    def test_windowed_spread_ends_at_the_end_of_its_last_window(
        self, long_session
    ) -> None:
        quotes, _ = long_session
        data = prepare.spread(quotes)
        stamps = data["timestamp"]
        assert stamps.iloc[-1] - stamps.iloc[-2] == data["window"]
        assert data["spread"][-1] == data["spread"][-2]

    def test_cumulative_signed_volume_is_thinned(self, long_session) -> None:
        _, trades = long_session
        data = prepare.cumulative_signed_volume(trades)
        assert data["thinned"] is not None
        assert len(data["timestamp"]) <= 4 * SERIES_BINS + 2
        # Thinning keeps the extremes, and the line starts at zero.
        full = cumulative_signed_volume(trades)["cumulative_signed_volume"]
        assert data["cumulative_signed_volume"].max() == pytest.approx(full.max())
        assert data["cumulative_signed_volume"][0] == 0.0

    def test_trade_size_and_volume_profile_are_binned(self, long_session) -> None:
        _, trades = long_session
        size = prepare.trade_size(trades)
        assert len(size["buy_counts"]) == len(size["sell_counts"]) == 30
        assert size["buy_counts"].sum() + size["sell_counts"].sum() <= len(trades)
        profile = prepare.volume_profile(trades)["profile"]
        assert len(profile) <= 50


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "key", ["spread", "trade_size", "volume_profile", "cumulative_signed_volume"]
)
def test_long_run_faces_draw(long_session, key, backend) -> None:
    pytest.importorskip(backend)
    quotes, trades = long_session
    data = prepare.spread(quotes) if key == "spread" else getattr(prepare, key)(trades)
    assert drawn(plot(key, Level.L2, backend=backend, **data))


class TestTradeSizeUnitsAndTicks:
    def test_integer_lots_give_the_same_axis_as_display_sizes(self) -> None:
        rng = np.random.default_rng(1)
        lots = rng.integers(1, 10**6, 200)
        raw = _trades([1] * 200, lots.tolist(), ["buy", "sell"] * 100)
        display = raw.astype({"volume": float})
        display["volume"] *= 0.1
        a, b = prepare.trade_size(raw), prepare.trade_size(display)
        np.testing.assert_allclose(a["size_edges"], b["size_edges"])
        assert a["x_tick_labels"] == b["x_tick_labels"]

    def test_a_trade_with_no_side_is_counted(self) -> None:
        trades = _trades(list(range(100, 112)), [1] * 12)  # no direction
        data = prepare.trade_size(trades)
        assert data["buy_counts"].sum() + data["sell_counts"].sum() == 12

    def test_tiny_sizes_keep_their_digits(self) -> None:
        trades = _trades([1] * 12, [1, 2, 5, 10, 20, 50] * 2, ["buy"] * 12)
        trades.attrs["lot_size"] = 1e-8
        data = prepare.trade_size(trades)
        assert data["x_tick_labels"][0] == "0.00000001"
        assert "0" not in data["x_tick_labels"]

    def test_a_narrow_range_still_has_ticks(self) -> None:
        trades = _trades([1] * 12, list(range(100, 112)), ["buy"] * 12)
        data = prepare.trade_size(trades)  # sizes 10.0 to 11.1
        assert len(data["x_ticks"]) >= 2
        assert all("e" not in label for label in data["x_tick_labels"])


def test_order_outcome_has_no_touch_line_when_no_edge_is_at_zero(
    sample_executed_orders,
) -> None:
    events, _ = sample_executed_orders
    data = prepare.order_outcome(events, min_bin_orders=1, distance_bins=[1.5])
    assert data["touch_at"] is None
