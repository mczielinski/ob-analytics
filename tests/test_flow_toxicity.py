"""Tests for flow_toxicity.py — VPIN, Kyle's Lambda, and trade imbalance."""

import warnings

import numpy as np
import pandas as pd
import pytest

from ob_analytics._utils import window_start
from ob_analytics.bars import bars
from ob_analytics.cost import amihud, roll_spread
from ob_analytics.exceptions import ConfigError, ObAnalyticsError
from ob_analytics.flow_toxicity import (
    KYLE_MIN_T_STAT,
    KYLE_MIN_WINDOWS,
    KyleLambdaResult,
    VpinResult,
    kyle_lambda,
    trade_imbalance,
    trade_imbalance_by_window,
    vpin,
    vpin_bucket_volume,
)
from ob_analytics.visualization import prepare

# ── Helpers ──────────────────────────────────────────────────────────


def _trades(directions, volumes=None, prices=None, base_sec_offsets=None):
    """Build a minimal trades DataFrame."""
    n = len(directions)
    base = pd.Timestamp("2015-05-01 00:00:00")
    if base_sec_offsets is None:
        base_sec_offsets = list(range(n))
    if volumes is None:
        volumes = [1.0] * n
    if prices is None:
        prices = [100.0] * n
    return pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(seconds=s) for s in base_sec_offsets],
            "price": prices,
            "volume": volumes,
            "direction": directions,
        }
    )


# ── VPIN ─────────────────────────────────────────────────────────────


@pytest.mark.filterwarnings("ignore::UserWarning")
class TestComputeVpin:
    """VPIN computation correctness; not about the too-few-buckets warning.

    bucket_volume is small on purpose here to keep the fixtures readable, so
    most of these trip vpin's too-few-buckets warning as a side
    effect. TestVpinDiagnostics covers that warning directly.
    """

    def test_uniform_buys_vpin_one(self):
        """All-buy trades → VPIN = 1.0 for every bucket."""
        trades = _trades(["buy"] * 10, volumes=[1.0] * 10)
        result = vpin(trades, bucket_volume=2.0).table
        assert len(result) == 5
        assert all(abs(v - 1.0) < 1e-10 for v in result["vpin"])

    def test_balanced_flow_vpin_zero(self):
        """Alternating buy/sell with equal volume → VPIN ≈ 0."""
        directions = ["buy", "sell"] * 5
        trades = _trades(directions, volumes=[2.0] * 10)
        result = vpin(trades, bucket_volume=4.0).table
        # Each bucket gets one buy (2.0) and one sell (2.0) → perfectly balanced
        assert all(abs(v) < 1e-10 for v in result["vpin"])

    def test_bucket_boundaries(self):
        """A large trade split across two buckets is handled correctly."""
        # One 3-unit trade, bucket_volume=2.0 → first bucket full (2.0),
        # second gets 1.0 (incomplete, not in output)
        trades = _trades(["buy"], volumes=[3.0])
        result = vpin(trades, bucket_volume=2.0).table
        assert len(result) == 1  # only one complete bucket
        assert abs(result.iloc[0]["vpin"] - 1.0) < 1e-10

    def test_output_columns(self):
        """Returns the expected column set."""
        trades = _trades(["buy"] * 4, volumes=[1.0] * 4)
        result = vpin(trades, bucket_volume=2.0).table
        expected = {
            "bucket",
            "timestamp_start",
            "timestamp_end",
            "buy_volume",
            "sell_volume",
            "n_trades",
            "vpin",
            "vpin_avg",
        }
        assert set(result.columns) == expected

    def test_vpin_avg_is_rolling_mean(self):
        """vpin_avg is a rolling mean over n_buckets."""
        trades = _trades(
            ["buy"] * 6 + ["sell"] * 6,
            volumes=[1.0] * 12,
        )
        result = vpin(trades, bucket_volume=2.0, n_buckets=3).table
        # First 3 buckets are all-buy (vpin=1), next 3 are all-sell (vpin=1)
        # Rolling mean with window=3 and min_periods=1
        assert len(result) == 6
        assert abs(result.iloc[0]["vpin_avg"] - 1.0) < 1e-10

    def test_empty_trades_raises(self):
        """Empty DataFrame raises ObAnalyticsError."""
        empty = pd.DataFrame(columns=["timestamp", "price", "volume", "direction"])
        with pytest.raises(ObAnalyticsError):
            vpin(empty, bucket_volume=1.0)

    @pytest.mark.parametrize("sign_method", [None, "bvc"])
    def test_no_full_bucket_returns_typed_empty_frame(self, sign_method):
        """Too little volume for one bucket gives zero rows, standard dtypes."""
        trades = _trades(["buy", "sell", "buy"], prices=[100.0, 101.0, 100.5])
        trades["timestamp"] = trades["timestamp"].dt.tz_localize("UTC")
        result = vpin(trades, bucket_volume=100.0, sign_method=sign_method).table
        assert result.empty
        assert result.dtypes.to_dict() == {
            "bucket": np.dtype("int64"),
            "timestamp_start": trades["timestamp"].dtype,
            "timestamp_end": trades["timestamp"].dtype,
            "buy_volume": np.dtype("float64"),
            "sell_volume": np.dtype("float64"),
            "n_trades": np.dtype("int64"),
            "vpin": np.dtype("float64"),
            "vpin_avg": np.dtype("float64"),
        }

    def test_missing_columns_raises(self):
        """Missing required columns raises ConfigError."""
        bad = pd.DataFrame({"timestamp": [1], "price": [100]})
        with pytest.raises(ConfigError):
            vpin(bad, bucket_volume=1.0)

    def test_negative_bucket_volume_raises(self):
        """Non-positive bucket_volume raises ValueError."""
        trades = _trades(["buy"])
        with pytest.raises(ValueError, match="positive"):
            vpin(trades, bucket_volume=-1.0)

    @pytest.mark.parametrize("sign_method", [None, "bvc"])
    def test_bucket_volume_in_the_wrong_units_raises(self, sign_method):
        """A bucket far smaller than the volume is refused before any bucket is built.

        A bucket of one satoshi (1e-8 BTC, the size of one lot) against two
        0.01 BTC trades asks for two million buckets.  The message says the
        setting is in the instrument's units, not lots.
        """
        trades = _trades(["buy", "sell"], volumes=[1_000_000, 1_000_000])
        trades.attrs["lot_size"] = 1e-8
        with pytest.raises(ValueError, match="MAX_VOLUME_BUCKETS.*not lots"):
            vpin(trades, bucket_volume=1e-8, sign_method=sign_method)

    def test_default_bucket_over_a_bad_time_span_blames_the_timestamps(self):
        """The default rule makes ~50 buckets a day, so decades trip the cap.

        The bucket was not passed in, so the error points at the time span,
        not at bucket_volume's units.
        """
        trades = _trades(["buy", "sell"], base_sec_offsets=[0, 100 * 365 * 86_400])
        with pytest.raises(ValueError, match="MAX_VOLUME_BUCKETS.*time span"):
            vpin(trades)


# ── Kyle's Lambda ────────────────────────────────────────────────────


class TestComputeKyleLambda:
    def test_positive_impact(self):
        """Buys push price up → positive lambda."""
        # Window 1: all buys, price goes 100 → 105
        # Window 2: all sells, price goes 105 → 100
        trades = _trades(
            ["buy", "buy", "sell", "sell"],
            volumes=[10.0, 10.0, 10.0, 10.0],
            prices=[100.0, 105.0, 105.0, 100.0],
            base_sec_offsets=[0, 60, 300, 360],
        )
        result = kyle_lambda(trades, window="5min")
        assert isinstance(result, KyleLambdaResult)
        assert result.lambda_ > 0
        assert result.n_windows == 2

    def test_single_window_returns_nan(self):
        """Only 1 data point → can't run OLS → NaN."""
        trades = _trades(["buy"], volumes=[1.0], prices=[100.0])
        result = kyle_lambda(trades, window="5min")
        assert np.isnan(result.lambda_)
        assert result.n_windows == 1

    def test_lambda_matches_independent_lstsq(self):
        """λ must equal an independent lstsq fit of its own table.

        Guards the OLS implementation against drift: the slope reported by
        ``kyle_lambda`` is compared (rtol=1e-10) to a fresh
        ``np.linalg.lstsq`` fit of the same (signed_volume, delta_price)
        points. Run against the normal-equations code it passes too — which
        is precisely why swapping in ``lstsq`` is behaviour-preserving.
        """
        rng = np.random.default_rng(0)
        directions: list[str] = []
        volumes: list[float] = []
        prices: list[float] = []
        offsets: list[int] = []
        # 12 distinct 5-min windows, two trades each so delta_price != 0 and
        # signed_volume varies across windows (non-degenerate design matrix).
        for w in range(12):
            base = w * 300
            p0 = 100.0 + float(rng.normal(0, 5))
            p1 = p0 + float(rng.normal(0, 2))
            directions += ["buy", "sell"]
            volumes += [float(rng.uniform(1, 10)), float(rng.uniform(1, 10))]
            prices += [p0, p1]
            offsets += [base, base + 60]
        trades = _trades(
            directions, volumes=volumes, prices=prices, base_sec_offsets=offsets
        )
        result = kyle_lambda(trades, window="5min")

        reg = result.table
        x = reg["signed_volume"].to_numpy(dtype=float)
        y = reg["delta_price"].to_numpy(dtype=float)
        assert len(reg) >= 2
        assert np.ptp(x) > 0  # design matrix has full rank
        X = np.column_stack([np.ones(len(x)), x])
        beta_ref = np.linalg.lstsq(X, y, rcond=None)[0]
        assert np.isclose(result.lambda_, beta_ref[1], rtol=1e-10)

    def test_result_fields(self):
        """KyleLambdaResult has all expected attributes."""
        trades = _trades(
            ["buy", "sell"],
            volumes=[1.0, 1.0],
            prices=[100.0, 99.0],
            base_sec_offsets=[0, 300],
        )
        result = kyle_lambda(trades, window="5min")
        assert hasattr(result, "lambda_")
        assert hasattr(result, "t_stat")
        assert hasattr(result, "r_squared")
        assert hasattr(result, "n_windows")
        assert hasattr(result, "table")
        assert isinstance(result.table, pd.DataFrame)

    def test_table_columns(self):
        """Regression DataFrame has expected columns."""
        trades = _trades(
            ["buy", "sell"],
            volumes=[1.0, 1.0],
            prices=[100.0, 99.0],
            base_sec_offsets=[0, 300],
        )
        result = kyle_lambda(trades, window="5min")
        assert set(result.table.columns) == {
            "timestamp",
            "delta_price",
            "signed_volume",
        }

    def test_empty_raises(self):
        """Empty DataFrame raises ObAnalyticsError."""
        empty = pd.DataFrame(columns=["timestamp", "price", "volume", "direction"])
        with pytest.raises(ObAnalyticsError):
            kyle_lambda(empty)

    def test_missing_columns_raises(self):
        """Missing columns raises ConfigError."""
        bad = pd.DataFrame({"timestamp": [1]})
        with pytest.raises(ConfigError):
            kyle_lambda(bad)


class TestKyleLambdaSigning:
    """λ infers a missing aggressor side the way VPIN and trade imbalance do."""

    def test_runs_without_a_direction_column(self):
        tape = _busy_tape(n_windows=40)
        unlabelled = tape.drop(columns="direction")

        result = kyle_lambda(unlabelled, window="1min", n_boot=0)

        # The tick rule labels each window's closing trade by its price move.
        assert np.isfinite(result.lambda_)
        assert result.n_windows == 40

    def test_sign_method_overrides_the_native_side(self):
        tape = _busy_tape(n_windows=40)
        native = kyle_lambda(tape, window="1min", n_boot=0)
        flipped = tape.assign(
            direction=tape["direction"].map({"buy": "sell", "sell": "buy"})
        )

        ticked = kyle_lambda(flipped, window="1min", sign_method="tick", n_boot=0)
        kept = kyle_lambda(flipped, window="1min", n_boot=0)

        assert kept.lambda_ == pytest.approx(-native.lambda_)
        assert ticked.lambda_ == pytest.approx(
            kyle_lambda(tape, window="1min", sign_method="tick", n_boot=0).lambda_
        )

    def test_lee_ready_reads_the_quotes(self):
        tape = _busy_tape(n_windows=40)
        # A mid far below every trade: Lee-Ready calls every trade a buy.
        quotes = pd.DataFrame(
            {
                "timestamp": [tape["timestamp"].iloc[0] - pd.Timedelta("1s")],
                "mid": [1.0],
            }
        )

        result = kyle_lambda(
            tape, window="1min", sign_method="lee_ready", quotes=quotes, n_boot=0
        )

        assert (result.table["signed_volume"] > 0).all()


# ── Robustness diagnostics (#119) ────────────────────────────────────


def _busy_tape(n_windows: int = 200, seed: int = 1) -> pd.DataFrame:
    """A tape with many 1-minute windows and a real λ = 0.5 plus noise.

    Each window holds two trades: the first sets the window's opening price,
    the second closes it at ``open + 0.5 * signed_volume + noise``.  Both
    trades share one side, so the window's signed volume is their summed size.
    """
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2026-01-05 00:00:00")
    rows = []
    price = 1000.0
    for w in range(n_windows):
        side = "buy" if rng.random() < 0.5 else "sell"
        sizes = rng.uniform(1.0, 5.0, size=2)
        signed = sizes.sum() * (1.0 if side == "buy" else -1.0)
        close = price + 0.5 * signed + rng.normal(0.0, 1.0)
        t0 = base + pd.Timedelta(minutes=w)
        rows.append((t0, price, sizes[0], side))
        rows.append((t0 + pd.Timedelta(seconds=30), close, sizes[1], side))
        price = close
    return pd.DataFrame(rows, columns=["timestamp", "price", "volume", "direction"])


def _thin_tape() -> pd.DataFrame:
    """Five 1-minute windows: a fit exists, but it cannot mean much."""
    return _busy_tape(n_windows=5, seed=3)


class TestKyleLambdaDiagnostics:
    def test_thin_tape_is_flagged(self):
        result = kyle_lambda(_thin_tape(), window="1min")
        assert result.n_windows == 5
        assert not result.significant
        assert any("windows" in d for d in result.diagnostics)

    def test_fit_keeps_the_default_when_it_fills_the_window(self):
        trades = _trades(
            ["buy", "sell"] * 100,
            base_sec_offsets=[i * 1800 for i in range(200)],  # about 4 days
        )
        fit = vpin(trades, bucket_volume="fit")
        assert fit.bucket_volume_rule == "adv/50"
        assert fit.bucket_volume == pytest.approx(vpin_bucket_volume(trades))
        # Nothing changed, so the gallery card has nothing to explain.
        assert prepare.vpin(fit)["note"] == ""

    def test_fit_sizes_a_short_capture_from_its_total(self):
        trades = _trades(["buy", "sell"] * 50)  # 100 trades over 99 seconds
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fit = vpin(trades, bucket_volume="fit", n_buckets=10)
        assert fit.bucket_volume_rule == "total/20"
        assert fit.bucket_volume == pytest.approx(trades["volume"].sum() / 20)
        assert len(fit.table) >= 10
        assert fit.diagnostics == ()

    def test_unknown_bucket_volume_word_raises(self):
        with pytest.raises(ConfigError, match="'fit'"):
            vpin(_trades(["buy"] * 10), bucket_volume="auto")  # ty: ignore[invalid-argument-type]

    def test_busy_tape_is_not_flagged(self):
        result = kyle_lambda(_busy_tape(), window="1min")
        assert result.n_windows == 200
        assert abs(result.t_stat) > KYLE_MIN_T_STAT
        assert result.significant
        assert result.diagnostics == ()

    def test_low_t_stat_is_flagged(self):
        """Enough windows but no relationship: flagged on |t| alone."""
        trades = _busy_tape()
        rng = np.random.default_rng(9)
        # Shuffle closes against flow so the slope carries no signal.
        closes = trades["price"].to_numpy().copy()
        closes[1::2] = closes[0::2] + rng.normal(0.0, 1.0, size=len(closes) // 2)
        trades["price"] = closes
        result = kyle_lambda(trades, window="1min")
        assert result.n_windows >= KYLE_MIN_WINDOWS
        assert abs(result.t_stat) < KYLE_MIN_T_STAT
        assert not result.significant
        assert len(result.diagnostics) == 1
        assert "|t|" in result.diagnostics[0]

    def test_undefined_fit_is_flagged(self):
        result = kyle_lambda(_trades(["buy"]), window="5min")
        assert np.isnan(result.lambda_)
        assert not result.significant
        assert any("undefined" in d for d in result.diagnostics)

    def test_hand_built_result_reports_diagnostics(self):
        """The flag is derived from the fields, so a hand-built result has it."""
        weak = KyleLambdaResult(lambda_=1.0, t_stat=1.2, r_squared=0.1, n_windows=5)
        assert not weak.significant
        strong = KyleLambdaResult(lambda_=1.0, t_stat=8.0, r_squared=0.6, n_windows=100)
        assert strong.significant


class TestKyleLambdaBootstrap:
    def test_ci_contains_estimate_on_busy_tape(self):
        result = kyle_lambda(_busy_tape(), window="1min")
        assert result.ci_low < result.lambda_ < result.ci_high
        # The true slope is 0.5; the interval should sit around it.
        assert result.ci_low < 0.5 < result.ci_high

    def test_ci_is_deterministic_under_a_seed(self):
        a = kyle_lambda(_busy_tape(), window="1min", seed=42)
        b = kyle_lambda(_busy_tape(), window="1min", seed=42)
        c = kyle_lambda(_busy_tape(), window="1min", seed=43)
        assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)
        assert (a.ci_low, a.ci_high) != (c.ci_low, c.ci_high)

    def test_accepts_a_generator(self):
        a = kyle_lambda(_busy_tape(), window="1min", seed=np.random.default_rng(5))
        b = kyle_lambda(_busy_tape(), window="1min", seed=np.random.default_rng(5))
        assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)

    def test_wider_level_gives_wider_interval(self):
        narrow = kyle_lambda(_busy_tape(), window="1min", ci_level=0.5)
        wide = kyle_lambda(_busy_tape(), window="1min", ci_level=0.99)
        assert wide.ci_low < narrow.ci_low
        assert wide.ci_high > narrow.ci_high

    def test_bootstrap_can_be_turned_off(self):
        result = kyle_lambda(_busy_tape(), window="1min", n_boot=0)
        assert np.isnan(result.ci_low) and np.isnan(result.ci_high)
        assert np.isfinite(result.lambda_)

    def test_undefined_fit_has_no_interval(self):
        result = kyle_lambda(_trades(["buy"]), window="5min")
        assert np.isnan(result.ci_low) and np.isnan(result.ci_high)

    def test_bad_ci_level_raises(self):
        with pytest.raises(ValueError, match="ci_level"):
            kyle_lambda(_busy_tape(), window="1min", ci_level=1.5)


class TestVpinBucketVolume:
    def test_hand_built_one_day(self):
        """Exactly one day of trading: average daily volume is the total."""
        trades = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    ["2026-01-05 00:00", "2026-01-05 12:00", "2026-01-06 00:00"]
                ),
                "price": [100.0, 100.0, 100.0],
                "volume": [100.0, 200.0, 200.0],
            }
        )
        assert vpin_bucket_volume(trades) == pytest.approx(500.0 / 50)

    def test_short_session_scales_to_a_day(self):
        """Six hours of trading at 60 units: 240 units a day, /50 = 4.8."""
        trades = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2026-01-05 00:00", "2026-01-05 06:00"]),
                "price": [100.0, 100.0],
                "volume": [30.0, 30.0],
            }
        )
        assert vpin_bucket_volume(trades) == pytest.approx(4.8)

    def test_trading_day_and_buckets_per_day(self):
        """A 6-hour session on a 6-hour trading day is one full day."""
        trades = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2026-01-05 09:00", "2026-01-05 15:00"]),
                "price": [100.0, 100.0],
                "volume": [30.0, 30.0],
            }
        )
        got = vpin_bucket_volume(trades, buckets_per_day=10, trading_day="6h")
        assert got == pytest.approx(6.0)

    def test_zero_span_raises(self):
        with pytest.raises(ValueError, match="span"):
            vpin_bucket_volume(_trades(["buy", "sell"], base_sec_offsets=[0, 0]))


class TestVpinDiagnostics:
    def test_explicit_bucket_is_recorded(self):
        fit = vpin(_trades(["buy"] * 10), bucket_volume=2.0, n_buckets=3)
        assert fit.bucket_volume == 2.0
        assert fit.bucket_volume_rule == "given"
        assert fit.n_buckets == 3
        assert fit.diagnostics == ()

    def test_too_few_buckets_is_flagged(self):
        with pytest.warns(UserWarning):
            fit = vpin(_trades(["buy"] * 10), bucket_volume=2.0)
        assert len(fit.table) == 5
        (message,) = fit.diagnostics
        assert "5 complete buckets" in message

    def test_too_few_buckets_warns_with_given_bucket_volume(self):
        with pytest.warns(UserWarning, match="5 complete buckets"):
            fit = vpin(_trades(["buy"] * 10), bucket_volume=2.0)
        assert len(fit.table) == 5

    def test_too_few_buckets_warns_to_shrink_default_bucket_volume(self):
        trades = _busy_tape()
        with pytest.warns(UserWarning, match="Pass a smaller bucket_volume"):
            vpin(trades, n_buckets=10**9)

    def test_warning_names_no_cause_it_cannot_know(self):
        """A big n_buckets, not a short capture, can trigger this (#276).

        The default bucket_volume is sized from a fixed 50-buckets-per-day
        rule, independent of n_buckets, so a multi-day capture can still
        produce fewer buckets than a caller-chosen n_buckets. The warning
        must not claim the capture ran "well under a day" when it didn't.
        """
        trades = _trades(
            ["buy", "sell"] * 100,
            base_sec_offsets=[i * 900 for i in range(200)],  # 2-day span
        )
        with pytest.warns(UserWarning) as records:
            fit = vpin(trades, n_buckets=200)
        assert len(fit.table) < 200
        message = str(records[0].message)
        assert "day" not in message

    def test_full_window_raises_no_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fit = vpin(_trades(["buy"] * 10), bucket_volume=2.0, n_buckets=3)
        assert fit.diagnostics == ()

    def test_bvc_path_is_recorded_and_flagged(self):
        with pytest.warns(UserWarning):
            fit = vpin(
                _trades(["buy"] * 10, prices=[100.0 + i for i in range(10)]),
                bucket_volume=2.0,
                sign_method="bvc",
            )
        assert fit.bucket_volume == 2.0
        assert fit.diagnostics

    def test_no_complete_bucket_keeps_the_columns(self):
        """A short tape under the default rule fills no bucket (#119)."""
        for sign_method in (None, "bvc"):
            trades = _trades(["buy", "sell"] * 3, prices=[100.0, 101.0] * 3)
            with pytest.warns(UserWarning):
                fit = vpin(trades, sign_method=sign_method)
            assert fit.table.empty
            assert "vpin_avg" in fit.table.columns
            assert fit.diagnostics

    def test_bucket_volume_defaults_to_adv_rule(self):
        trades = _busy_tape()
        with pytest.warns(UserWarning):
            fit = vpin(trades)
        assert fit.bucket_volume == pytest.approx(vpin_bucket_volume(trades))
        assert fit.bucket_volume_rule == "adv/50"

    def test_busy_tape_is_not_flagged(self):
        trades = _busy_tape()
        fit = vpin(trades, bucket_volume=trades["volume"].sum() / 120)
        assert len(fit.table) >= 50
        assert fit.diagnostics == ()


@pytest.fixture(scope="module")
def sample_trades(bundled_sample_result) -> pd.DataFrame:
    return bundled_sample_result.trades


class TestBundledSampleDiagnostics:
    def test_kyle_lambda_not_significant(self, sample_trades):
        trades = sample_trades
        result = kyle_lambda(trades, window="5min")
        assert not result.significant
        assert len(result.diagnostics) == 2  # too few windows, and |t| < 2
        assert result.ci_low < result.lambda_ < result.ci_high

    def test_vpin_reports_bucket_and_diagnostic(self, sample_trades):
        trades = sample_trades
        with pytest.warns(UserWarning, match="only 1 complete bucket"):
            fit = vpin(trades)
        assert fit.bucket_volume == pytest.approx(vpin_bucket_volume(trades))
        assert fit.diagnostics

    def test_vpin_fit_fills_the_window_without_a_warning(self, sample_trades):
        # The sample is half an hour, so a day's volume ÷ 50 fills one bucket;
        # "fit" sizes the buckets from the total and the window fills.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fit = vpin(sample_trades, bucket_volume="fit")
        assert fit.bucket_volume_rule == "total/100"
        assert len(fit.table) >= 50
        assert fit.diagnostics == ()


# ── Trade Imbalance ──────────────────────────────────────────────────


class TestTradeImbalance:
    def test_output_columns(self):
        """Returns expected columns."""
        trades = _trades(["buy", "sell"], volumes=[1.0, 1.0])
        result = trade_imbalance(trades, window="1min")
        expected = {
            "timestamp",
            "buy_volume",
            "sell_volume",
            "signed_volume",
            "n_trades",
            "trade_imbalance",
        }
        assert set(result.columns) == expected

    def test_all_buys_trade_imbalance_one(self):
        """All buys → trade imbalance = 1.0."""
        trades = _trades(["buy"] * 5, volumes=[1.0] * 5)
        result = trade_imbalance(trades, window="1min")
        assert all(abs(v - 1.0) < 1e-10 for v in result["trade_imbalance"])

    def test_all_sells_trade_imbalance_negative_one(self):
        """All sells → trade imbalance = −1.0."""
        trades = _trades(["sell"] * 5, volumes=[1.0] * 5)
        result = trade_imbalance(trades, window="1min")
        assert all(abs(v - (-1.0)) < 1e-10 for v in result["trade_imbalance"])

    def test_balanced_trade_imbalance_zero(self):
        """Equal buy and sell volume in the same window → trade imbalance = 0."""
        trades = _trades(
            ["buy", "sell"],
            volumes=[5.0, 5.0],
            base_sec_offsets=[0, 1],
        )
        result = trade_imbalance(trades, window="1min")
        assert all(abs(v) < 1e-10 for v in result["trade_imbalance"])

    def test_empty_raises(self):
        """Empty DataFrame raises ObAnalyticsError."""
        empty = pd.DataFrame(columns=["timestamp", "volume", "direction"])
        with pytest.raises(ObAnalyticsError):
            trade_imbalance(empty)

    def test_missing_columns_raises(self):
        """Missing columns raises ConfigError."""
        bad = pd.DataFrame({"timestamp": [1]})
        with pytest.raises(ConfigError):
            trade_imbalance(bad)


class TestOneWindowAnchor:
    """Every time window counts from the Unix epoch (#350).

    ``7s`` does not divide a day, so a window counted from the first day's
    midnight starts somewhere else than one counted from the epoch.
    """

    def test_trade_imbalance_matches_time_bars(self, sample_trades):
        imbalance = trade_imbalance(sample_trades, window="7s")
        time_bars = bars(sample_trades, rule="time", threshold="7s")
        assert len(imbalance) == len(time_bars) == 94
        starts = time_bars["timestamp_start"].dt.floor("7s")
        assert (imbalance["timestamp"].to_numpy() == starts.to_numpy()).all()
        np.testing.assert_allclose(
            imbalance["trade_imbalance"],
            time_bars["signed_volume"] / time_bars["volume"],
        )
        # The bars keep the run's integer lots; trade imbalance reports the
        # instrument's units.
        lot = sample_trades.attrs["lot_size"]
        np.testing.assert_allclose(
            imbalance["signed_volume"], time_bars["signed_volume"] * lot
        )

    def test_one_step_horizon_matches_trades_through_each_grid_end(self, sample_trades):
        by_horizon = trade_imbalance_by_window(
            sample_trades, windows=("7s",), grid="7s"
        )
        ends = sample_trades["timestamp"].dt.ceil("7s")
        volume = sample_trades["volume"]
        signed = volume.where(sample_trades["direction"] == "buy", -volume)
        expected = signed.groupby(ends).sum() / volume.groupby(ends).sum()

        traded = by_horizon.set_index("timestamp")["7s"].dropna()
        pd.testing.assert_index_equal(traded.index, expected.index, check_names=False)
        np.testing.assert_allclose(traded, expected)

    def test_kyle_windows_match_time_bars(self, sample_trades):
        reg = kyle_lambda(sample_trades, window="7s", n_boot=0).table
        time_bars = bars(sample_trades, rule="time", threshold="7s")
        imbalance = trade_imbalance(sample_trades, window="7s")
        assert (reg["timestamp"].to_numpy() == imbalance["timestamp"].to_numpy()).all()
        # λ's data is in the quote currency and the instrument's units.
        tick = sample_trades.attrs["tick_size"]
        lot = sample_trades.attrs["lot_size"]
        np.testing.assert_allclose(
            reg["delta_price"], (time_bars["close"] - time_bars["open"]) * tick
        )
        np.testing.assert_allclose(
            reg["signed_volume"], time_bars["signed_volume"] * lot
        )

    def test_window_starts_on_the_epoch_grid(self):
        # Midnight is not on the 7 s epoch grid, so counting from midnight
        # would open the first window at the first trade instead.
        start = pd.Timestamp("2026-05-02 00:00:00", tz="UTC")
        offset = (start - pd.Timestamp(0, tz="UTC")) % pd.Timedelta("7s")
        assert offset > pd.Timedelta(0)
        trades = _trades(["buy", "sell"], base_sec_offsets=[0, 1])
        trades["timestamp"] = [start, start + pd.Timedelta("1s")]
        imbalance = trade_imbalance(trades, window="7s")
        assert imbalance["timestamp"].iloc[0] == start - offset

    @pytest.mark.parametrize(
        "call",
        [
            lambda t: trade_imbalance(t, window="1ME"),
            lambda t: kyle_lambda(t, window="1ME", n_boot=0),
            lambda t: trade_imbalance_by_window(t, grid="1ME"),
            lambda t: trade_imbalance_by_window(t, windows=("1ME",)),
            lambda t: amihud(t, window="1ME"),
            lambda t: roll_spread(t, window="1ME"),
        ],
        ids=[
            "trade_imbalance",
            "kyle",
            "horizon_grid",
            "horizon",
            "amihud",
            "roll_spread",
        ],
    )
    def test_calendar_window_is_a_config_error(self, call):
        # A month has no fixed length; the error names the function called.
        trades = _trades(["buy", "sell"])
        with pytest.raises(ConfigError, match="fixed duration") as info:
            call(trades)
        assert not str(info.value).startswith("bars")

    def test_window_start_survives_a_dst_change(self):
        # 01:30 happens twice in New York on 2026-11-01; flooring local
        # times there raises, flooring in UTC does not.
        utc = pd.Series(
            pd.date_range("2026-11-01 05:00", periods=4, freq="30min", tz="UTC")
        )
        local = utc.dt.tz_convert("America/New_York")
        starts = window_start(local, "1h")
        assert (starts.dt.tz_convert("UTC") == utc.dt.floor("1h")).all()

    def test_zero_size_window_is_kept_as_nan(self):
        trades = _trades(["buy", "sell"], volumes=[0.0, 2.0], base_sec_offsets=[0, 90])
        imbalance = trade_imbalance(trades, window="1min")
        assert len(imbalance) == 2
        assert np.isnan(imbalance["trade_imbalance"].iloc[0])
        assert imbalance["trade_imbalance"].iloc[1] == -1.0


# ── Visualization ────────────────────────────────────────────────────

import matplotlib

matplotlib.use("Agg")

from ob_analytics.visualization import plot
from tests._drawn import drawn

# Built at import time (parametrize arguments are evaluated on collection,
# where a pytest mark does not apply), so the warning is silenced inline.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    _NO_BUCKET_VPIN = vpin(_trades(["buy"]), bucket_volume=100.0)


@pytest.mark.filterwarnings("ignore::UserWarning")
class TestFlowToxicityPlots:
    def test_plot_vpin_returns_figure(self):
        """plot_vpin returns a Figure."""
        trades = _trades(["buy"] * 10, volumes=[1.0] * 10)
        fit = vpin(trades, bucket_volume=2.0)
        # Two trades a bucket: below the card's floor, so lower it to draw.
        fig = plot("vpin", **prepare.vpin(fit, min_trades=1))
        assert drawn(fig)["rectangle"] == len(fit.table)  # a bar for each bucket

    @pytest.mark.parametrize(
        "fit",
        [
            # What vpin returns when the trades fill no bucket.
            _NO_BUCKET_VPIN,
            # An untyped empty frame: every column is object dtype.
            VpinResult(
                table=pd.DataFrame(columns=["timestamp_end", "vpin", "vpin_avg"]),
                bucket_volume=100.0,
                bucket_volume_rule="given",
                n_buckets=50,
            ),
        ],
        ids=["typed", "object"],
    )
    def test_plot_vpin_empty_draws_no_buckets(self, fit):
        """Zero buckets draws an empty panel instead of raising."""
        ax = plot("vpin", **prepare.vpin(fit)).axes[0]
        # The theme places titles on the left; read every slot.
        title = " ".join(ax.get_title(loc=s) for s in ("left", "center", "right"))
        assert "no complete buckets" in title
        assert not ax.patches and not ax.lines

    def test_plot_trade_imbalance_returns_figure(self):
        """plot_trade_imbalance returns a Figure."""
        trades = _trades(
            ["buy", "sell"] * 5,
            volumes=[1.0] * 10,
        )
        imbalance_df = trade_imbalance(trades, window="1min")
        fig = plot("trade_imbalance", **prepare.trade_imbalance(imbalance_df))
        assert drawn(fig)["rectangle"] == len(imbalance_df)  # a bar for each window

    def test_plot_trade_imbalance_with_price_overlay(self):
        """plot_trade_imbalance with trades overlay returns a Figure."""
        trades = _trades(
            ["buy", "sell"] * 5,
            volumes=[1.0] * 10,
            prices=[100.0 + i for i in range(10)],
        )
        imbalance_df = trade_imbalance(trades, window="1min")
        fig = plot("trade_imbalance", **prepare.trade_imbalance(imbalance_df, trades))
        marks = drawn(fig)
        assert marks["rectangle"] == len(imbalance_df)
        # The overlay adds the trade price, one point for each trade, to the
        # zero line the plot without it draws.
        assert marks["line"] == 2 + len(trades)

    def test_plot_kyle_lambda_returns_figure(self):
        """plot_kyle_lambda returns a Figure."""
        trades = _trades(
            ["buy", "buy", "sell", "sell"],
            volumes=[10.0, 10.0, 10.0, 10.0],
            prices=[100.0, 105.0, 105.0, 100.0],
            base_sec_offsets=[0, 60, 300, 360],
        )
        result = kyle_lambda(trades, window="5min")
        fig = plot("kyle_lambda", **prepare.kyle_lambda(result))
        # A point for each window in the regression.
        assert drawn(fig)["pathcollection"] == len(result.table)
