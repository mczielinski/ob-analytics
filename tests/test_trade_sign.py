"""Tests for trade_sign.py — tick rule, Lee–Ready, BVC, and the classifier.

Includes the #107 acceptance harness: on the bundled L3 Bitstamp sample the
per-trade classifiers must agree with the true maker/taker side well above
chance, and VPIN / trade imbalance must run end-to-end once the native ``direction`` is
stripped (the L2 / aggregated-feed scenario).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ob_analytics.exceptions import ConfigError, ObAnalyticsError
from ob_analytics.flow_toxicity import (
    kyle_lambda,
    trade_imbalance,
    vpin,
)
from ob_analytics.trade_sign import (
    bulk_volume_classification,
    classify_trade_sign,
    lee_ready,
    resolve_direction,
    tick_rule,
)

# ── Helpers ──────────────────────────────────────────────────────────


def _trades(prices, volumes=None, sec_offsets=None, index=None):
    """Build a minimal trades DataFrame (no native ``direction``)."""
    n = len(prices)
    base = pd.Timestamp("2015-05-01 00:00:00")
    if sec_offsets is None:
        sec_offsets = list(range(n))
    if volumes is None:
        volumes = [1.0] * n
    return pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(seconds=s) for s in sec_offsets],
            "price": np.asarray(prices, dtype=float),
            "volume": np.asarray(volumes, dtype=float),
        },
        index=index,
    )


# ── Tick rule ────────────────────────────────────────────────────────


class TestTickRule:
    def test_up_down_ticks(self):
        # up, up, down, down, up
        signs = tick_rule([10, 11, 12, 11, 10, 12])
        assert signs.tolist() == [1, 1, 1, -1, -1, 1]
        assert signs.dtype == np.int8

    def test_zero_tick_inherits_previous_sign(self):
        # 10→11 up(+1); 11→11 zero → inherit +1; 11→10 down(-1); 10→10 → -1
        assert tick_rule([10, 11, 11, 10, 10]).tolist() == [1, 1, 1, -1, -1]

    def test_leading_zero_run_backfilled(self):
        # First move is a downtick; the flat lead-in inherits it.
        assert tick_rule([5, 5, 4]).tolist() == [-1, -1, -1]

    def test_flat_series_defaults_to_buy(self):
        assert tick_rule([7, 7, 7, 7]).tolist() == [1, 1, 1, 1]

    def test_single_trade(self):
        assert tick_rule([42.0]).tolist() == [1]

    def test_empty(self):
        out = tick_rule([])
        assert out.shape == (0,)
        assert out.dtype == np.int8

    def test_accepts_series(self):
        s = pd.Series([1.0, 2.0, 1.0])
        assert tick_rule(s).tolist() == [1, 1, -1]


# ── Lee–Ready ────────────────────────────────────────────────────────


class TestLeeReady:
    def test_above_below_mid(self):
        prices = np.array([10.0, 9.0])
        mid = np.array([9.5, 9.5])
        assert lee_ready(prices, mid).tolist() == [1, -1]

    def test_at_mid_falls_back_to_tick(self):
        # Second trade sits exactly at the mid → tick rule (uptick 9→10 = buy).
        prices = np.array([9.0, 10.0])
        mid = np.array([9.5, 10.0])
        assert lee_ready(prices, mid).tolist() == [-1, 1]

    def test_nan_mid_falls_back_to_tick(self):
        prices = np.array([10.0, 11.0, 10.0])
        mid = np.array([np.nan, np.nan, np.nan])
        # No quote anywhere → pure tick rule.
        assert lee_ready(prices, mid).tolist() == tick_rule(prices).tolist()

    def test_shape_mismatch_raises(self):
        with pytest.raises(ConfigError, match="same length"):
            lee_ready(np.array([1.0, 2.0]), np.array([1.0]))


# ── classify_trade_sign ──────────────────────────────────────────────


class TestClassifyTradeSign:
    def test_tick_preserves_index_and_order(self):
        # Rows out of chronological order and with a non-default index.
        trades = _trades(
            [11.0, 10.0, 10.5],
            sec_offsets=[2, 0, 1],
            index=[7, 3, 5],
        )
        out = classify_trade_sign(trades, sign_method="tick")
        assert out.name == "direction"
        assert list(out.index) == [7, 3, 5]
        assert list(out.cat.categories) == ["buy", "sell"]
        # Chronological prices 10.0 → 10.5 → 11.0 are all upticks → all buy.
        assert out.astype(str).tolist() == ["buy", "buy", "buy"]

    def test_lee_ready_with_bid_ask_quotes(self):
        trades = _trades([10.0, 10.6], sec_offsets=[1, 2])
        quotes = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2015-05-01 00:00:00")],
                "best_bid_price": [10.2],
                "best_ask_price": [10.4],  # mid 10.3
            }
        )
        out = classify_trade_sign(trades, sign_method="lee_ready", quotes=quotes)
        # 10.0 < 10.3 → sell; 10.6 > 10.3 → buy
        assert out.astype(str).tolist() == ["sell", "buy"]

    def test_lee_ready_accepts_mid_column(self):
        trades = _trades([10.0, 10.6], sec_offsets=[1, 2])
        quotes = pd.DataFrame(
            {"timestamp": [pd.Timestamp("2015-05-01 00:00:00")], "mid": [10.3]}
        )
        out = classify_trade_sign(trades, sign_method="lee_ready", quotes=quotes)
        assert out.astype(str).tolist() == ["sell", "buy"]

    def test_lee_ready_trade_before_first_quote_uses_tick(self):
        # Trade at t=0 precedes the only quote (t=5) → NaN mid → tick fallback.
        trades = _trades([10.0, 11.0], sec_offsets=[0, 1])
        quotes = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2015-05-01 00:00:05")],
                "mid": [10.5],
            }
        )
        out = classify_trade_sign(trades, sign_method="lee_ready", quotes=quotes)
        # Both fall back to tick: 10→11 uptick, backfilled first → buy, buy.
        assert out.astype(str).tolist() == ["buy", "buy"]

    def test_lee_ready_requires_quotes(self):
        with pytest.raises(ConfigError, match="requires quotes"):
            classify_trade_sign(_trades([1.0, 2.0]), sign_method="lee_ready")

    def test_lee_ready_bad_quote_columns(self):
        trades = _trades([10.0])
        quotes = pd.DataFrame({"timestamp": [pd.Timestamp("2015-05-01")], "foo": [1]})
        with pytest.raises(ConfigError, match="mid column"):
            classify_trade_sign(trades, sign_method="lee_ready", quotes=quotes)

    def test_bvc_method_is_rejected_with_guidance(self):
        with pytest.raises(ConfigError, match="bulk_volume_classification"):
            classify_trade_sign(_trades([1.0, 2.0]), sign_method="bvc")

    def test_unknown_method(self):
        with pytest.raises(ConfigError, match="unknown sign_method"):
            classify_trade_sign(_trades([1.0]), sign_method="nope")

    def test_missing_columns(self):
        with pytest.raises(ConfigError, match="missing required columns"):
            classify_trade_sign(pd.DataFrame({"timestamp": [1]}), sign_method="tick")

    def test_empty(self):
        with pytest.raises(ObAnalyticsError):
            classify_trade_sign(_trades([]).iloc[0:0], sign_method="tick")

    def test_method_case_insensitive(self):
        out = classify_trade_sign(_trades([1.0, 2.0]), sign_method="TICK")
        assert out.astype(str).tolist() == ["buy", "buy"]


class TestTheQuoteATradeArrivedInto:
    """Lee-Ready reads the quote standing strictly before the trade.

    On a feed whose trades and book events share one clock, the quote stamped
    at the trade's own instant is the book after the trade took the touch.
    """

    T0 = pd.Timestamp("2026-01-01", tz="UTC")
    T1 = T0 + pd.Timedelta(seconds=1)

    def _after_a_buy_took_the_ask(self):
        # 99/101 stands; a buy at 101 takes the ask, and the book after it
        # (stamped at the trade's own instant) shows 99/104.
        quotes = pd.DataFrame(
            {
                "timestamp": [self.T0, self.T1],
                "best_bid_price": [99, 99],
                "best_ask_price": [101, 104],
            }
        )
        trades = pd.DataFrame({"timestamp": [self.T1], "price": [101], "volume": [1]})
        return trades, quotes

    def test_lee_ready_labels_the_buy_that_took_the_ask_a_buy(self):
        trades, quotes = self._after_a_buy_took_the_ask()

        side = classify_trade_sign(trades, sign_method="lee_ready", quotes=quotes)

        assert list(side) == ["buy"]

    def test_a_naive_quote_clock_against_a_utc_trade_clock_is_refused(self):
        trades, quotes = self._after_a_buy_took_the_ask()
        naive = quotes.assign(timestamp=quotes["timestamp"].dt.tz_localize(None))

        with pytest.raises(ConfigError, match="time-zone"):
            classify_trade_sign(trades, sign_method="lee_ready", quotes=naive)

    def test_its_effective_spread_is_positive(self):
        from ob_analytics.cost import transaction_costs

        trades, quotes = self._after_a_buy_took_the_ask()
        # One tick per dollar and one lot per unit: the prices read as given.
        for frame in (trades, quotes):
            frame.attrs.update(tick_size=1.0, lot_size=1.0)

        costs = transaction_costs(trades, quotes, horizon="1s")

        assert list(costs["direction"]) == ["buy"]
        assert costs["mid_price"].iloc[0] == pytest.approx(100.0)
        assert costs["effective_spread"].iloc[0] == pytest.approx(2.0)


# ── Bulk volume classification (BVC) ─────────────────────────────────


class TestResolveDirection:
    """The column it returns holds only buy and sell -- see the docstring.

    Every consumer (`vpin`, `trade_imbalance`, `bars`, the cost
    metrics) reads the column as ``== "buy"`` and takes everything else as a
    sell, so a value that is neither is not a gap to them: it is the wrong
    side.  These tests hold the guarantee that makes that idiom safe.
    """

    def test_fully_labelled_frame_is_passed_straight_through(self):
        """The common case does not copy and does not reclassify."""
        trades = _trades([100, 101, 102]).assign(direction=["buy", "sell", "buy"])

        out = resolve_direction(trades, sign_method=None, quotes=None, context="ctx")

        assert out is trades

    def test_unlabelled_rows_are_inferred_not_left_to_read_as_sells(self):
        """Blanks are filled by the classifier; labelled rows are untouched."""
        # Rising prices, so the tick rule calls every inferred row a buy.
        trades = _trades([100, 101, 102, 103]).assign(
            direction=["sell", None, None, "sell"]
        )

        out = resolve_direction(trades, sign_method=None, quotes=None, context="ctx")

        assert list(out["direction"]) == ["sell", "buy", "buy", "sell"]
        # The caller's frame is not mutated.
        assert trades["direction"].isna().sum() == 2

    def test_filled_column_holds_only_the_two_sides(self):
        trades = _trades([100, 101, 102]).assign(direction=["buy", None, np.nan])

        out = resolve_direction(trades, sign_method=None, quotes=None, context="ctx")

        assert set(out["direction"]) <= {"buy", "sell"}
        assert list(out["direction"].cat.categories) == ["buy", "sell"]

    def test_a_value_that_is_neither_side_is_replaced(self):
        """A stray label is not a side, so it is inferred rather than trusted.

        Left in place it would read as a sell to every consumer.
        """
        trades = _trades([100, 101, 102]).assign(direction=["buy", "BUY", "unknown"])

        out = resolve_direction(trades, sign_method=None, quotes=None, context="ctx")

        assert list(out["direction"]) == ["buy", "buy", "buy"]

    def test_lee_ready_used_for_the_blanks_when_quotes_are_given(self):
        trades = _trades([101, 99]).assign(direction=[None, None])
        # Each trade reads the quote strictly before it, so the quotes lead
        # the trades by a second.
        quotes = _trades([100, 100], sec_offsets=[-1, 0]).rename(
            columns={"price": "mid"}
        )

        out = resolve_direction(trades, sign_method=None, quotes=quotes, context="ctx")

        assert list(out["direction"]) == ["buy", "sell"]

    def test_no_direction_column_classifies_every_row(self):
        trades = _trades([100, 101, 102])

        out = resolve_direction(trades, sign_method=None, quotes=None, context="ctx")

        assert set(out["direction"]) <= {"buy", "sell"}

    def test_bvc_is_rejected(self):
        trades = _trades([100, 101]).assign(direction=["buy", "sell"])

        with pytest.raises(ConfigError, match="bvc"):
            resolve_direction(trades, sign_method="bvc", quotes=None, context="ctx")

    def test_the_column_has_the_trades_schema_dtype(self):
        trades = _trades([100, 101, 102]).assign(direction=["buy", None, "sell"])

        out = resolve_direction(trades, sign_method=None, quotes=None, context="ctx")

        assert out["direction"].dtype == pd.CategoricalDtype(
            ["buy", "sell"], ordered=True
        )

    def test_without_quotes_and_no_fallback_the_blanks_stay_empty(self):
        """The pipeline's rule: no quotes means no estimate, and a warning."""
        trades = _trades([100, 101, 102]).assign(direction=["buy", None, "BUY"])

        with pytest.warns(UserWarning, match="2 of 3 trades"):
            out = resolve_direction(
                trades, sign_method=None, quotes=None, context="ctx", fallback=None
            )

        assert out["direction"].tolist()[0] == "buy"
        assert out["direction"].isna().tolist() == [False, True, True]
        assert out["direction"].dtype == pd.CategoricalDtype(
            ["buy", "sell"], ordered=True
        )

    def test_with_quotes_the_fallback_does_not_apply(self):
        trades = _trades([101, 99], sec_offsets=[1, 2]).assign(direction=[None, None])
        quotes = _trades([100], sec_offsets=[0]).rename(columns={"price": "mid"})

        out = resolve_direction(
            trades, sign_method=None, quotes=quotes, context="ctx", fallback=None
        )

        assert list(out["direction"]) == ["buy", "sell"]


class TestThePipelineFillsDirectionsLikeResolveDirection:
    """The pipeline labels a trade the venue left unlabelled by the same rule."""

    @pytest.fixture
    def blanked(self, tmp_path):
        from ob_analytics.datasets import toy_l2_depth, toy_l2_trades
        from ob_analytics.depth_csv import DepthCsvWriter

        trades = toy_l2_trades()
        trades["direction"] = pd.Categorical(
            ["buy", None, None, "sell"], categories=["buy", "sell"], ordered=True
        )
        DepthCsvWriter().write({"depth": toy_l2_depth(), "trades": trades}, tmp_path)
        return trades, tmp_path

    def test_same_directions_and_dtype(self, blanked):
        from ob_analytics import Pipeline

        trades, folder = blanked
        result = Pipeline.from_source("depth_csv").run(folder)

        expected = resolve_direction(
            trades, sign_method=None, quotes=result.depth_summary, context="ctx"
        )

        assert result.trades["direction"].tolist() == expected["direction"].tolist()
        assert result.trades["direction"].dtype == expected["direction"].dtype


class TestPartlyLabelledFeedReachesTheMetrics:
    """The guarantee is what `vpin`, `trade_imbalance` and `bars` actually depend on."""

    @staticmethod
    def _half_labelled():
        # Ten prints on steadily rising prices -- the tick rule calls them all
        # buys -- but the venue labelled only the first five.
        trades = _trades(list(range(100, 110)))
        trades["direction"] = ["buy"] * 5 + [None] * 5
        return trades

    def test_trade_imbalance_does_not_count_the_blanks_as_sells(self):
        imbalance = trade_imbalance(self._half_labelled(), window="1min")

        assert float(imbalance["sell_volume"].iloc[0]) == 0.0
        assert float(imbalance["trade_imbalance"].iloc[0]) == pytest.approx(1.0)

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_vpin_does_not_count_the_blanks_as_sells(self):
        vpin_df = vpin(self._half_labelled(), bucket_volume=2.0).table

        assert vpin_df["sell_volume"].sum() == 0.0
        assert vpin_df["vpin"].eq(1.0).all()

    def test_bars_do_not_count_the_blanks_as_sells(self):
        from ob_analytics.bars import bars

        built = bars(self._half_labelled(), rule="tick", threshold=5)

        assert list(built["sell_volume"]) == [0.0, 0.0]
        assert list(built["buy_volume"]) == [5.0, 5.0]

    def test_kyle_lambda_does_not_sign_the_blanks_the_wrong_way(self):
        """Kyle requires a direction, which is not the same as trusting it.

        Every print here is a buy on a rising tape, so the signed volume of
        each window is its whole volume.  Counting the five blanks as sells
        would cancel most of it out and flip the regression's slope.
        """
        result = kyle_lambda(self._half_labelled(), window="1min")

        signed = result.table["signed_volume"]
        assert (signed > 0).all()
        assert float(signed.sum()) == pytest.approx(10.0)


class TestBulkVolumeClassification:
    def test_buckets_partition_volume(self):
        trades = _trades([100, 101, 102, 101], volumes=[1.0] * 4)
        bvc = bulk_volume_classification(trades, bucket_volume=2.0)
        assert len(bvc) == 2
        # Each bucket's buy + sell volume equals the bucket volume.
        np.testing.assert_allclose(bvc["buy_volume"] + bvc["sell_volume"], 2.0)
        assert set(bvc["buy_fraction"].between(0, 1)) == {True}

    def test_rising_prices_lean_buy(self):
        trades = _trades(list(range(100, 120)), volumes=[1.0] * 20)
        bvc = bulk_volume_classification(trades, bucket_volume=4.0)
        assert (bvc["buy_fraction"] > 0.5).all()

    def test_falling_prices_lean_sell(self):
        trades = _trades(list(range(120, 100, -1)), volumes=[1.0] * 20)
        bvc = bulk_volume_classification(trades, bucket_volume=4.0)
        assert (bvc["buy_fraction"] < 0.5).all()

    def test_flat_prices_are_neutral(self):
        trades = _trades([100.0] * 10, volumes=[1.0] * 10)
        bvc = bulk_volume_classification(trades, bucket_volume=2.0)
        np.testing.assert_allclose(bvc["buy_fraction"], 0.5)

    def test_explicit_sigma(self):
        trades = _trades([100, 101, 102, 103], volumes=[1.0] * 4)
        bvc = bulk_volume_classification(trades, bucket_volume=2.0, sigma=1.0)
        assert len(bvc) == 2
        assert (bvc["buy_fraction"] > 0.5).all()

    def test_incomplete_bucket_returns_empty(self):
        # 1.5 units of volume, bucket needs 2.0 → no completed bucket.
        trades = _trades([100, 101], volumes=[0.5, 1.0])
        bvc = bulk_volume_classification(trades, bucket_volume=2.0)
        assert bvc.empty
        assert "buy_fraction" in bvc.columns

    def test_bad_bucket_volume(self):
        with pytest.raises(ValueError, match="bucket_volume must be positive"):
            bulk_volume_classification(_trades([1.0]), bucket_volume=0.0)

    def test_too_many_buckets(self):
        trades = _trades([100.0, 101.0], volumes=[1_000_000, 1_000_000])
        with pytest.raises(ValueError, match="MAX_VOLUME_BUCKETS"):
            bulk_volume_classification(trades, bucket_volume=1.0)

    def test_bad_sigma(self):
        with pytest.raises(ValueError, match="sigma must be positive"):
            bulk_volume_classification(_trades([1.0]), bucket_volume=1.0, sigma=-1.0)

    def test_missing_columns(self):
        with pytest.raises(ConfigError):
            bulk_volume_classification(
                pd.DataFrame({"timestamp": [1], "price": [1.0]}), bucket_volume=1.0
            )


# ── Fallback wiring in flow_toxicity ─────────────────────────────────


class TestFlowToxicityFallback:
    def _prices(self):
        return [100, 101, 102, 101, 100, 99, 100, 101, 102, 103, 102, 101]

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_vpin_without_direction_uses_tick(self):
        trades = _trades(self._prices())
        got = vpin(trades, bucket_volume=2.0).table
        # Equivalent to classifying first, then running the native path.
        seeded = trades.copy()
        seeded["direction"] = classify_trade_sign(trades, sign_method="tick")
        expected = vpin(seeded, bucket_volume=2.0).table
        pd.testing.assert_frame_equal(got, expected)

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_vpin_native_direction_is_backward_compatible(self):
        trades = _trades(self._prices())
        trades["direction"] = ["buy", "sell"] * 6
        # sign_method=None must honor the native direction (not reclassify).
        got = vpin(trades, bucket_volume=2.0).table
        # Reclassifying would change the split; assert it did NOT.
        reclassified = vpin(trades, bucket_volume=2.0, sign_method="tick").table
        assert not np.allclose(got["vpin"].to_numpy(), reclassified["vpin"].to_numpy())

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_vpin_lee_ready_with_quotes(self):
        trades = _trades(self._prices())
        quotes = pd.DataFrame(
            {
                "timestamp": trades["timestamp"],
                "best_bid_price": trades["price"] - 0.5,
                "best_ask_price": trades["price"] + 0.5,
            }
        )
        got = vpin(
            trades, bucket_volume=2.0, sign_method="lee_ready", quotes=quotes
        ).table
        assert not got.empty
        assert {"vpin", "vpin_avg"}.issubset(got.columns)

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_vpin_bvc_path(self):
        trades = _trades(self._prices())
        got = vpin(trades, bucket_volume=2.0, sign_method="bvc").table
        assert list(got.columns) == [
            "bucket",
            "timestamp_start",
            "timestamp_end",
            "buy_volume",
            "sell_volume",
            "n_trades",
            "vpin",
            "vpin_avg",
        ]
        assert (got["vpin"].between(0, 1)).all()

    def test_trade_imbalance_without_direction_uses_tick(self):
        trades = _trades(self._prices())
        got = trade_imbalance(trades, window="5s")
        seeded = trades.copy()
        seeded["direction"] = classify_trade_sign(trades, sign_method="tick")
        expected = trade_imbalance(seeded, window="5s")
        pd.testing.assert_frame_equal(got, expected)

    def test_trade_imbalance_bvc_rejected(self):
        trades = _trades(self._prices())
        with pytest.raises(ConfigError, match="only supported by vpin"):
            trade_imbalance(trades, sign_method="bvc")

    def test_vpin_missing_price_for_classification(self):
        # No direction and no price → the classifier fallback can't run.
        trades = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2015-05-01 00:00:00"]),
                "volume": [1.0],
            }
        )
        with pytest.raises(ConfigError):
            trade_imbalance(trades)


# ── #107 acceptance harness: Bitstamp L3 sample ──────────────────────

# Documented tolerances: the per-trade classifiers must agree with the true
# maker/taker side well above the 0.5 chance level.  Observed on the bundled
# sample (284 trades): tick ≈ 0.83, Lee–Ready ≈ 0.79.  Thresholds sit a
# margin below to stay stable across pandas/numpy point releases.
_TICK_MIN_AGREEMENT = 0.75
_LEE_READY_MIN_AGREEMENT = 0.70


def _agreement(true_side: pd.Series, predicted: pd.Series) -> float:
    return float((true_side.to_numpy() == predicted.astype(str).to_numpy()).mean())


@pytest.fixture(scope="module")
def sample_pipeline_result(bundled_sample_result):
    """Full pipeline run on the bundled Bitstamp sample (loaded once)."""
    return bundled_sample_result


class TestBitstampValidationHarness:
    def test_classifiers_beat_chance_and_meet_tolerance(self, sample_pipeline_result):
        res = sample_pipeline_result
        trades = res.trades
        true = trades["direction"].astype(str)
        classifiable = true.isin(["buy", "sell"])
        assert classifiable.sum() > 0
        true = true[classifiable]

        tick = classify_trade_sign(trades, sign_method="tick")[classifiable]
        quotes = res.depth_summary[["timestamp", "best_bid_price", "best_ask_price"]]
        lee = classify_trade_sign(trades, sign_method="lee_ready", quotes=quotes)[
            classifiable
        ]

        tick_agreement = _agreement(true, tick)
        lee_agreement = _agreement(true, lee)

        # Both must beat chance and clear the documented tolerance.
        assert tick_agreement > 0.5
        assert lee_agreement > 0.5
        assert tick_agreement >= _TICK_MIN_AGREEMENT
        assert lee_agreement >= _LEE_READY_MIN_AGREEMENT

    def test_vpin_trade_imbalance_run_on_direction_stripped_sample(
        self, sample_pipeline_result
    ):
        # Simulate an L2 / aggregated capture: same trades + quotes, but with
        # the native aggressor side removed.  VPIN and trade imbalance must still run.
        res = sample_pipeline_result
        l2_trades = res.trades.drop(columns=["direction"])
        quotes = res.depth_summary[["timestamp", "best_bid_price", "best_ask_price"]]
        # In BTC: a size setting is in the instrument's units.
        total_volume = float(res.trades["volume"].sum()) * res.config.lot_size
        bucket = total_volume / 10.0

        vpin_tick = vpin(l2_trades, bucket_volume=bucket, n_buckets=5).table
        assert not vpin_tick.empty
        assert vpin_tick["vpin"].between(0, 1).all()

        vpin_lee = vpin(
            l2_trades,
            bucket_volume=bucket,
            n_buckets=5,
            sign_method="lee_ready",
            quotes=quotes,
        ).table
        assert not vpin_lee.empty

        vpin_bvc = vpin(
            l2_trades, bucket_volume=bucket, n_buckets=5, sign_method="bvc"
        ).table
        assert not vpin_bvc.empty

        imbalance = trade_imbalance(l2_trades, window="1min")
        assert not imbalance.empty
        assert imbalance["trade_imbalance"].between(-1, 1).all()
