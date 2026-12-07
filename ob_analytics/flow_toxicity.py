"""Order flow toxicity and imbalance metrics.

Implements market microstructure measures for detecting informed trading and
quantifying price impact:

* :func:`vpin` — Volume-Synchronized Probability of Informed
  Trading (Easley, López de Prado & O'Hara, 2012).
* :func:`kyle_lambda` — Kyle's Lambda price-impact coefficient
  (Kyle, 1985).
* :func:`trade_imbalance` — Normalised buy/sell volume imbalance
  per time window.
* :func:`trade_imbalance_by_window` — the same imbalance over several trailing windows
  on one time grid.

All functions accept a trades DataFrame from the pipeline (or any
DataFrame with the required columns).  Every result is in the instrument's
own units — prices in the quote currency, sizes in BTC, shares or contracts —
whether the trades hold integer ticks and lots (with ``tick_size`` and
``lot_size`` on the frame's ``attrs``, as on a pipeline result) or display
prices and sizes.

VPIN and Kyle's λ were designed for markets that trade thousands of times a
minute.  On a thin tape they still return a number, so both results say when
that number rests on too little data: :class:`KyleLambdaResult` and
:class:`VpinResult` each carry ``significant`` and ``diagnostics``.  The
thresholds are the module constants :data:`KYLE_MIN_T_STAT` and
:data:`KYLE_MIN_WINDOWS`; for VPIN the threshold is the ``n_buckets`` argument
itself.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from ob_analytics._utils import (
    fixed_window,
    has_takers,
    price_scale,
    size_scale,
    taker_codes,
    validate_non_empty,
    window_start,
)
from ob_analytics.bars import bars
from ob_analytics.exceptions import ConfigError
from ob_analytics.schemas import validate_columns
from ob_analytics.trade_sign import (
    _bucket_bounds,
    _bucket_takers,
    _bulk_volume_classification,
    _rows_at,
    resolve_direction,
    volume_buckets,
)

__all__ = [
    "KYLE_MIN_T_STAT",
    "KYLE_MIN_WINDOWS",
    "TRADE_IMBALANCE_WINDOWS",
    "VPIN_BUCKETS_PER_DAY",
    "KyleLambdaResult",
    "VpinResult",
    "cumulative_signed_volume",
    "kyle_lambda",
    "trade_imbalance",
    "trade_imbalance_by_window",
    "vpin",
    "vpin_bucket_volume",
]

#: Smallest ``|t|`` at which λ counts as distinguishable from zero.  The
#: usual rule of thumb, about a 5% two-sided test on a large sample.
KYLE_MIN_T_STAT = 2.0

#: Fewest regression windows for λ to mean much.  Below this the t-statistic
#: itself is unstable, whatever its value.
KYLE_MIN_WINDOWS = 30

#: Buckets in one average day of volume, for :func:`vpin_bucket_volume`.
#: Fifty is the rule used by Easley, López de Prado and O'Hara (2012), and
#: matches the default ``n_buckets`` of :func:`vpin`: the trailing
#: average then covers about one day.
VPIN_BUCKETS_PER_DAY = 50

# Most window values the λ bootstrap holds in one array at a time.
_BOOTSTRAP_CHUNK = 1 << 20


@dataclass(frozen=True)
class KyleLambdaResult:
    """Result of a Kyle's λ OLS regression.

    Attributes
    ----------
    lambda_ : float
        Slope — price change in the quote currency per unit of signed order
        flow in the instrument's units (higher = less liquid).
    t_stat : float
        t-statistic for ``lambda_``.
    r_squared : float
        Fraction of ΔPrice variance explained by signed order flow.
    n_windows : int
        Number of time windows in the regression.
    table : pandas.DataFrame
        The regression data, one row per window: ``timestamp``,
        ``delta_price`` and ``signed_volume``, in the quote currency and the
        instrument's units.
    ci_low, ci_high : float
        Bounds of a block-bootstrap confidence interval for ``lambda_``.
        ``NaN`` when the bootstrap was turned off or the fit is undefined.
    ci_level : float
        Coverage of that interval, for example ``0.95``.
    """

    lambda_: float
    t_stat: float
    r_squared: float
    n_windows: int
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    ci_level: float = 0.95

    @property
    def diagnostics(self) -> tuple[str, ...]:
        """Reasons ``lambda_`` should not be relied on; empty when there are none.

        Checks the fit is defined, that there are at least
        :data:`KYLE_MIN_WINDOWS` windows, and that ``|t_stat|`` reaches
        :data:`KYLE_MIN_T_STAT`.
        """
        if not np.isfinite(self.lambda_):
            undefined = (
                "λ is undefined: fewer than 2 windows, or the signed volume "
                "is the same in every window"
            )
            return (undefined,)
        reasons = []
        if self.n_windows < KYLE_MIN_WINDOWS:
            reasons.append(
                f"only {self.n_windows} windows; at least {KYLE_MIN_WINDOWS} "
                "are needed for the fit to mean much"
            )
        if not np.isfinite(self.t_stat):
            reasons.append("the t-statistic is undefined")
        elif abs(self.t_stat) < KYLE_MIN_T_STAT:
            reasons.append(
                f"|t| = {abs(self.t_stat):.2f} is below {KYLE_MIN_T_STAT:g}; "
                "λ is not distinguishable from zero"
            )
        return tuple(reasons)

    @property
    def significant(self) -> bool:
        """``True`` when :attr:`diagnostics` found nothing wrong."""
        return not self.diagnostics


@dataclass(frozen=True)
class VpinResult:
    """Result of :func:`vpin`: the per-bucket table and how it was computed.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per completed bucket.  :func:`vpin` lists the columns.
    bucket_volume : float
        The bucket size used, in the instrument's own units.
    bucket_volume_rule : str
        How the bucket size was chosen: ``"given"`` when it was passed in,
        ``"adv/50"`` when :func:`vpin_bucket_volume` picked it, and
        ``"total/100"`` (for ``n_buckets`` 50) when ``"fit"`` sized it from
        the total volume.
    n_buckets : int
        The trailing window of ``vpin_avg``, in buckets.
    """

    table: pd.DataFrame
    bucket_volume: float
    bucket_volume_rule: str
    n_buckets: int

    @property
    def diagnostics(self) -> tuple[str, ...]:
        """Reasons the result should not be relied on; empty when there are none.

        The one check is that there are at least :attr:`n_buckets` complete
        buckets.  With fewer, ``vpin_avg`` never averages a full trailing
        window.
        """
        n = len(self.table)
        if n >= self.n_buckets:
            return ()
        plural = "" if n == 1 else "s"
        too_few = (
            f"only {n} complete bucket{plural}, fewer than "
            f"n_buckets={self.n_buckets}; vpin_avg never averages a full window"
        )
        return (too_few,)

    @property
    def significant(self) -> bool:
        """``True`` when :attr:`diagnostics` found nothing wrong."""
        return not self.diagnostics


def vpin_bucket_volume(
    trades: pd.DataFrame,
    *,
    buckets_per_day: int = VPIN_BUCKETS_PER_DAY,
    trading_day: str | pd.Timedelta = "24h",
) -> float:
    """Pick a VPIN ``bucket_volume`` from the trades: average daily volume ÷ 50.

    Average daily volume is the traded volume per unit of time, scaled to one
    *trading_day*::

        daily volume = total volume × trading_day / (last timestamp − first timestamp)

    The same formula covers every session length.  A 30-minute capture is
    scaled up to a full day at the rate it traded; a week-long one is averaged
    down to a day.  On a short capture the result is therefore a large bucket,
    and VPIN will fill only a few of them, which :func:`vpin` then
    reports in its diagnostics.

    Parameters
    ----------
    trades : pandas.DataFrame
        Trades with at least ``timestamp`` and ``volume``.
    buckets_per_day : int, optional
        How many buckets one average day of volume fills.  Default 50.
    trading_day : str or pandas.Timedelta, optional
        Length of one trading day, on the same clock as the span between the
        first and last trade.  Default ``"24h"``, which is right for venues
        that trade around the clock and for any capture that runs over several
        days, closed hours included.  Use a session length, for example
        ``"6.5h"`` for US equities, only when the capture falls inside a
        single session.

    Returns
    -------
    float
        The bucket volume, in the instrument's own units (BTC, shares,
        contracts), ready to pass to :func:`vpin` as
        ``bucket_volume``.

    Raises
    ------
    ConfigError
        If required columns are missing, or the sizes are integer lots and
        the frame carries no ``lot_size``.
        Also if *trades* is empty.
        Also if the trades span no time, or *buckets_per_day* or *trading_day* is
        not positive.
    """
    validate_columns(trades, {"timestamp", "volume"}, "vpin_bucket_volume")
    validate_non_empty(trades, "vpin_bucket_volume")
    scale = size_scale(trades, "vpin_bucket_volume")
    if buckets_per_day <= 0:
        raise ConfigError(f"buckets_per_day must be positive, got {buckets_per_day}")
    day = pd.Timedelta(trading_day)
    if day <= pd.Timedelta(0):
        raise ConfigError(f"trading_day must be positive, got {trading_day!r}")
    span = trades["timestamp"].max() - trades["timestamp"].min()
    if span <= pd.Timedelta(0):
        raise ConfigError(
            "vpin_bucket_volume: the trades span no time, so there is no rate "
            "to scale to a day; pass bucket_volume explicitly."
        )
    daily_volume = float(trades["volume"].sum()) / scale * (day / span)
    return daily_volume / buckets_per_day


def _empty_vpin_frame(
    timestamp_dtype: np.dtype | pd.api.extensions.ExtensionDtype,
    takers: bool,
) -> pd.DataFrame:
    """Zero-row :func:`vpin` result with the standard columns and dtypes.

    *timestamp_dtype* is the trades' ``timestamp`` dtype, so the bucket
    bounds keep the same time zone as a non-empty result.  *takers* adds the
    ``n_takers`` column, as a non-empty result from the same trades has.
    """
    columns = {
        "bucket": pd.Series(dtype="int64"),
        "timestamp_start": pd.Series(dtype=timestamp_dtype),
        "timestamp_end": pd.Series(dtype=timestamp_dtype),
        "buy_volume": pd.Series(dtype="float64"),
        "sell_volume": pd.Series(dtype="float64"),
        "n_trades": pd.Series(dtype="int64"),
    }
    if takers:
        columns["n_takers"] = pd.Series(dtype="int64")
    columns["vpin"] = pd.Series(dtype="float64")
    columns["vpin_avg"] = pd.Series(dtype="float64")
    return pd.DataFrame(columns)


def vpin(
    trades: pd.DataFrame,
    *,
    bucket_volume: float | Literal["fit"] | None = None,
    n_buckets: int = 50,
    sign_method: str | None = None,
    quotes: pd.DataFrame | None = None,
) -> VpinResult:
    """Compute the Volume-Synchronized Probability of Informed Trading.

    Partitions cumulative trade volume into equal-sized *buckets* and
    measures the normalised buy/sell imbalance within each bucket.  The
    trailing average of ``vpin`` over *n_buckets* is the headline VPIN
    metric.

    Works on feeds without a native aggressor side.  When the trades frame
    has no ``direction``, the buy/sell split is inferred with a trade-sign
    classifier (see *sign_method*), so VPIN runs on L2 / aggregated captures
    too.

    Parameters
    ----------
    trades : pandas.DataFrame
        Trades with at least ``timestamp``, ``price``, and ``volume``.  A
        ``direction`` column (``"buy"`` / ``"sell"``, the taker side) is used
        when present; otherwise it is inferred — see *sign_method*.
    bucket_volume : float, optional
        Total volume per bucket, in the instrument's own units (BTC, shares,
        contracts).  It means the same amount whether ``trades["volume"]``
        holds integer lots (with ``trades.attrs["lot_size"]``, as on a
        pipeline result) or display sizes (see
        :func:`~ob_analytics.display.display_result`).  This is highly
        instrument-specific, so size it from the data.  When left out, it is
        picked by :func:`vpin_bucket_volume` (average daily volume ÷ 50, with
        a 24-hour trading day).  ``"fit"`` picks it the same way, unless that
        bucket would fill fewer than *n_buckets* buckets, as it does on a
        capture shorter than a day; then each bucket is the trades' total
        volume ÷ (2 × *n_buckets*), so they fill about twice *n_buckets*.
        The gallery uses ``"fit"``, so a short capture still plots.
    n_buckets : int, optional
        Window length (in buckets) for the trailing VPIN average.
        Default is 50, following the original paper.  Fewer complete buckets
        than this is reported in the result's ``diagnostics``.
    sign_method : str, optional
        How to obtain the buy/sell split when there is no native
        ``direction``.  ``None`` (default) uses an existing ``direction`` if
        present, else falls back to a per-trade classifier (Lee–Ready when
        *quotes* are given, otherwise the tick rule).  ``"tick"`` /
        ``"lee_ready"`` force a per-trade classifier
        (:func:`~ob_analytics.trade_sign.classify_trade_sign`), overriding
        any native ``direction``.  ``"bvc"`` splits each *volume bar* with
        bulk volume classification
        (:func:`~ob_analytics.trade_sign.bulk_volume_classification`) — the
        VPIN-native estimator, which needs no per-trade sign at all.
    quotes : pandas.DataFrame, optional
        Quote frame for ``sign_method="lee_ready"`` (or the ``None`` fallback
        when quotes are available) — passed through to
        :func:`~ob_analytics.trade_sign.classify_trade_sign`.

    Returns
    -------
    VpinResult
        The per-bucket ``table``, the settings it was computed with
        (``bucket_volume``, ``bucket_volume_rule``, ``n_buckets``), and
        ``significant`` / ``diagnostics``, which say when the result rests on
        too few buckets to rely on.  Fewer than *n_buckets* complete buckets
        also raises a :class:`UserWarning`.

        ``table`` has one row per completed bucket (zero rows, same columns
        and dtypes, when the trades fill no bucket) with columns:

        * ``bucket`` — zero-based bucket index
        * ``timestamp_start`` — first trade timestamp in the bucket
        * ``timestamp_end`` — last trade timestamp in the bucket
        * ``buy_volume`` — total buy volume in the bucket, in the
          instrument's own units
        * ``sell_volume`` — total sell volume in the bucket, likewise
        * ``n_trades`` — the number of trades with volume in the bucket; a
          trade split across two buckets counts in both
        * ``n_takers`` — only when the trades name their taker orders (the
          ``taker`` column of an L3 feed): the number of distinct taker
          orders with volume in the bucket.  One taker order that fills
          several resting orders makes several trades but counts as one
          taker; a trade with no taker id counts as one taker of its own
        * ``vpin`` — ``|buy_volume - sell_volume| / bucket_volume``
        * ``vpin_avg`` — trailing mean of ``vpin`` over *n_buckets*

    Raises
    ------
    ConfigError
        If required columns are missing, or the sizes are integer lots and
        the frame carries no ``lot_size``.
        Also if *trades* is empty.
        Also if *bucket_volume* is a string other than ``"fit"``, is not
        positive, would make more than
        :data:`~ob_analytics.trade_sign.MAX_VOLUME_BUCKETS` buckets, or is
        left out and the trades span no time (see :func:`vpin_bucket_volume`).
    """
    validate_columns(trades, {"timestamp", "price", "volume"}, "vpin")
    validate_non_empty(trades, "vpin")
    rule = "given"
    advice: str | None = None
    if isinstance(bucket_volume, str) and bucket_volume != "fit":
        raise ConfigError(
            f"vpin: bucket_volume must be a number, None or 'fit', "
            f"got {bucket_volume!r}"
        )
    if bucket_volume is None or bucket_volume == "fit":
        fit = bucket_volume == "fit"
        bucket_volume = vpin_bucket_volume(trades)
        rule = f"adv/{VPIN_BUCKETS_PER_DAY}"
        if fit:
            total = float(trades["volume"].sum()) / size_scale(trades, "vpin")
            if total < n_buckets * bucket_volume:
                # A day's volume ÷ 50 fills fewer than n_buckets buckets: size
                # them from the total so the trades fill about 2 × n_buckets.
                bucket_volume = total / (2 * n_buckets)
                rule = f"total/{2 * n_buckets}"
        # The default rule makes about 50 buckets per day the trades span, so
        # only a span of decades trips the cap: a timestamp problem, not units.
        span = trades["timestamp"].max() - trades["timestamp"].min()
        advice = (
            f"vpin_bucket_volume sized the bucket from the trades' time span "
            f"of {span}; check the timestamps, or pass bucket_volume."
        )

    if sign_method == "bvc":
        result = _vpin_from_bvc(trades, bucket_volume, n_buckets, advice)
    else:
        result = _vpin_from_signs(
            trades, bucket_volume, n_buckets, sign_method, quotes, advice
        )

    out = VpinResult(
        table=result,
        bucket_volume=float(bucket_volume),
        bucket_volume_rule=rule,
        n_buckets=n_buckets,
    )
    if out.diagnostics:
        reasons = "; ".join(out.diagnostics)
        # Both a given and a defaulted bucket_volume are named here — the
        # default rule sizes buckets from a fixed 50-per-day constant, not
        # from n_buckets, so a caller who raises n_buckets above 50 can see
        # this even on a capture that runs well over a day; naming a cause
        # (e.g. "too large for a capture under a day") would be wrong there.
        see_rule = " (see vpin_bucket_volume)" if rule != "given" else ""
        advice = f"Pass a smaller bucket_volume{see_rule} or a smaller n_buckets."
        warnings.warn(f"vpin: {reasons}. {advice}", stacklevel=2)
    return out


def _vpin_from_signs(
    trades: pd.DataFrame,
    bucket_volume: float,
    n_buckets: int,
    sign_method: str | None,
    quotes: pd.DataFrame | None,
    advice: str | None,
) -> pd.DataFrame:
    """VPIN from a per-trade buy/sell sign (every ``sign_method`` but ``"bvc"``).

    The bucket volumes are summed in the frame's units, as
    :func:`~ob_analytics.trade_sign.volume_buckets` gives them, and reported in
    the instrument's.
    """
    scale = size_scale(trades, "vpin")
    trades = resolve_direction(
        trades, sign_method=sign_method, quotes=quotes, context="vpin"
    )
    df = trades.sort_values("timestamp").reset_index(drop=True)
    buckets = volume_buckets(
        df, bucket_volume=bucket_volume, context="vpin", advice=advice
    )
    if buckets.empty:
        return _empty_vpin_frame(df["timestamp"].dtype, has_takers(df))

    # A trade is all buy or all sell, so each part of it in a bucket is too.
    is_buy = (df["direction"] == "buy").to_numpy()[buckets["row"].to_numpy()]
    volume = buckets["volume"]
    buy = volume.where(is_buy, 0.0).groupby(buckets["bucket"]).sum()
    sell = volume.where(~is_buy, 0.0).groupby(buckets["bucket"]).sum()
    starts, ends = _bucket_bounds(buckets)
    result = pd.DataFrame(
        {
            "bucket": buy.index.to_numpy(),
            "timestamp_start": _rows_at(df["timestamp"], starts),
            "timestamp_end": _rows_at(df["timestamp"], ends),
            "buy_volume": buy.to_numpy() / scale,
            "sell_volume": sell.to_numpy() / scale,
            "n_trades": buckets.groupby("bucket")["row"].nunique().to_numpy(),
        }
    )
    if has_takers(df):
        result["n_takers"] = _bucket_takers(df, buckets)
    result["vpin"] = (buy - sell).abs().to_numpy() / (bucket_volume * scale)
    result["vpin_avg"] = result["vpin"].rolling(n_buckets, min_periods=1).mean()
    return result


def _vpin_from_bvc(
    trades: pd.DataFrame,
    bucket_volume: float,
    n_buckets: int,
    advice: str | None,
) -> pd.DataFrame:
    """VPIN from bulk volume classification (``sign_method="bvc"``).

    Splits each volume bar with
    :func:`~ob_analytics.trade_sign.bulk_volume_classification` instead of a
    per-trade sign, then measures the same normalised bucket imbalance.
    Returns the standard :func:`vpin` schema.
    """
    bvc = _bulk_volume_classification(trades, bucket_volume, None, "vpin", advice)
    if bvc.empty:
        return _empty_vpin_frame(trades["timestamp"].dtype, has_takers(trades))
    keep = [
        "bucket",
        "timestamp_start",
        "timestamp_end",
        "buy_volume",
        "sell_volume",
        "n_trades",
    ]
    if "n_takers" in bvc.columns:
        keep.append("n_takers")
    result = bvc[keep].copy()
    result["vpin"] = (
        result["buy_volume"] - result["sell_volume"]
    ).abs() / bucket_volume
    result["vpin_avg"] = result["vpin"].rolling(n_buckets, min_periods=1).mean()
    return result


def kyle_lambda(
    trades: pd.DataFrame,
    *,
    window: str = "5min",
    sign_method: str | None = None,
    quotes: pd.DataFrame | None = None,
    n_boot: int = 1000,
    ci_level: float = 0.95,
    seed: int | np.random.Generator | None = 0,
) -> KyleLambdaResult:
    """Estimate Kyle's Lambda via OLS regression.

    For each time *window*, computes:

    * **ΔPrice** = last trade price − first trade price
    * **signed_volume** = Σ(buy volume) − Σ(sell volume)

    Then regresses ΔPrice on signed_volume across all windows.  The
    slope (λ) measures how much the price moves per unit of net order
    flow — a proxy for market illiquidity and adverse selection.

    λ is in the quote currency per unit of size (for example USD per BTC),
    whether the trades hold integer ticks and lots (with ``tick_size`` and
    ``lot_size`` on the frame's ``attrs``, as on a pipeline result) or
    display prices and sizes.  ``table`` is in the same units.

    Works on feeds without a native aggressor side.  When the trades frame
    has no ``direction``, the side is inferred with a trade-sign classifier
    (see *sign_method*), as for :func:`vpin` and
    :func:`trade_imbalance`.

    Parameters
    ----------
    trades : pandas.DataFrame
        Trades with ``timestamp``, ``price`` and ``volume``.  A ``direction``
        column (``"buy"`` / ``"sell"``, the taker side) is used when present;
        otherwise it is inferred — see *sign_method*.
    window : str, optional
        Length of each regression window, a fixed duration such as ``"30s"``
        or ``"5min"``.  Default ``"5min"``.  Windows are the time bars of
        :func:`~ob_analytics.bars.bars`: they count from the Unix epoch, and a
        window in which nothing traded is left out.
    sign_method : str, optional
        How to obtain the buy/sell split when there is no native
        ``direction``.  ``None`` (default) uses an existing ``direction`` if
        present, else falls back to a per-trade classifier (Lee–Ready when
        *quotes* are given, otherwise the tick rule).  ``"tick"`` /
        ``"lee_ready"`` force a per-trade classifier, overriding any native
        ``direction``.  (``"bvc"`` is VPIN-native; use :func:`vpin`.)
    quotes : pandas.DataFrame, optional
        Quote frame for ``sign_method="lee_ready"`` — passed through to
        :func:`~ob_analytics.trade_sign.classify_trade_sign`.
    n_boot : int, optional
        Number of bootstrap resamples for the confidence interval.  Default
        1000; ``0`` skips the interval.  Each resample draws blocks of
        consecutive windows with replacement (a moving block bootstrap, with
        blocks of ``ceil(n_windows ** (1/3))`` windows), so correlation
        between neighbouring windows is kept, and refits the slope.  The
        interval is the percentile range of those slopes.
    ci_level : float, optional
        Coverage of the interval, strictly between 0 and 1.  Default 0.95.
    seed : int or numpy.random.Generator, optional
        Seed or generator for the bootstrap.  Default ``0``, so the same
        trades always give the same interval; pass ``None`` for fresh
        randomness.

    Returns
    -------
    KyleLambdaResult
        Frozen dataclass with ``lambda_``, ``t_stat``, ``r_squared``,
        ``n_windows``, the regression ``table``, the interval ``ci_low`` /
        ``ci_high``, and ``significant`` / ``diagnostics``, which say when λ
        rests on too little data to rely on.

    Raises
    ------
    ConfigError
        If required columns are missing, *window* is not a fixed duration,
        or the prices or sizes are integers and the frame carries no
        ``tick_size`` or ``lot_size``.
        Also if *trades* is empty.
        Also if *ci_level* is not between 0 and 1, or *n_boot* is negative.
    """
    validate_columns(trades, {"timestamp", "price", "volume"}, "kyle_lambda")
    validate_non_empty(trades, "kyle_lambda")
    prices = price_scale(trades, "kyle_lambda")
    sizes = size_scale(trades, "kyle_lambda")
    if not 0.0 < ci_level < 1.0:
        raise ConfigError(f"ci_level must be between 0 and 1, got {ci_level}")
    if n_boot < 0:
        raise ConfigError(f"n_boot must not be negative, got {n_boot}")
    step = fixed_window(window, "kyle_lambda: window")

    trades = resolve_direction(
        trades, sign_method=sign_method, quotes=quotes, context="kyle_lambda"
    )
    # One time bar per window: ΔPrice is the bar's close minus its open.  The
    # bars keep the frame's units, so both columns are converted here.
    windows = bars(trades, rule="time", threshold=step)
    reg_df = pd.DataFrame(
        {
            "timestamp": window_start(windows["timestamp_start"], step),
            "delta_price": (windows["close"] - windows["open"]) / prices,
            "signed_volume": windows["signed_volume"] / sizes,
        }
    )

    def _nan_result(n: int) -> KyleLambdaResult:
        return KyleLambdaResult(
            lambda_=float("nan"),
            t_stat=float("nan"),
            r_squared=float("nan"),
            n_windows=n,
            table=reg_df,
            ci_level=ci_level,
        )

    n = len(reg_df)
    if n < 2:
        return _nan_result(n)

    # OLS fit y = α + λ·x via least squares (numerically safer than the
    # explicit normal-equations inverse it replaces; rank flags singularity).
    x = reg_df["signed_volume"].to_numpy(dtype=np.float64)
    y = reg_df["delta_price"].to_numpy(dtype=np.float64)
    X = np.column_stack([np.ones(n), x])

    beta, _residuals, rank, _sv = np.linalg.lstsq(X, y, rcond=None)
    if rank < 2:  # singular design (e.g. all signed_volume equal)
        return _nan_result(n)
    lambda_ = float(beta[1])

    y_hat = X @ beta
    residuals = y - y_hat
    ss_res = float(residuals @ residuals)
    ss_tot = float((y - y.mean()) @ (y - y.mean()))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else float("nan")

    if n > 2:
        cov = np.linalg.inv(X.T @ X)  # safe: rank == 2 guarantees invertible
        mse = ss_res / (n - 2)
        se_lambda = float(np.sqrt(mse * cov[1, 1]))
        t_stat = lambda_ / se_lambda if se_lambda > 1e-15 else float("nan")
    else:
        t_stat = float("nan")

    ci_low, ci_high = _block_bootstrap_slope_ci(
        x, y, n_boot, ci_level, np.random.default_rng(seed)
    )

    return KyleLambdaResult(
        lambda_=lambda_,
        t_stat=t_stat,
        r_squared=r_squared,
        n_windows=n,
        table=reg_df,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=ci_level,
    )


def _block_bootstrap_slope_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int,
    ci_level: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Percentile interval for the OLS slope of *y* on *x*, by moving blocks.

    Returns ``(nan, nan)`` when there are fewer than three points, no
    resamples were asked for, or fewer than two resamples had any spread in
    *x* to fit a slope to.
    """
    nan = float("nan")
    n = len(x)
    if n_boot == 0 or n < 3:
        return nan, nan
    block = int(np.ceil(n ** (1 / 3)))
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    # Resamples are handled a chunk of rows at a time, so memory stays near
    # _BOOTSTRAP_CHUNK values however many windows there are.
    rows_per_chunk = max(1, _BOOTSTRAP_CHUNK // n)
    chunks = []
    for first in range(0, n_boot, rows_per_chunk):
        part = starts[first : first + rows_per_chunk]
        # Each row is n window indices, built from n_blocks runs of `block`
        # consecutive windows, cut back to n.
        idx = (part[:, :, None] + np.arange(block)).reshape(len(part), -1)[:, :n]
        xs, ys = x[idx], y[idx]
        usable = np.ptp(xs, axis=1) > 0  # one x value in a resample: no slope
        xs, ys = xs[usable], ys[usable]
        xc = xs - xs.mean(axis=1, keepdims=True)
        yc = ys - ys.mean(axis=1, keepdims=True)
        chunks.append((xc * yc).sum(axis=1) / (xc * xc).sum(axis=1))
    slopes = np.concatenate(chunks)
    if len(slopes) < 2:
        return nan, nan
    tail = (1.0 - ci_level) / 2.0
    low, high = np.quantile(slopes, [tail, 1.0 - tail])
    return float(low), float(high)


def trade_imbalance(
    trades: pd.DataFrame,
    *,
    window: str = "1min",
    sign_method: str | None = None,
    quotes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute normalised trade imbalance per time window.

    For each *window*:

    * ``trade_imbalance = (buy_volume − sell_volume) / (buy_volume + sell_volume)``

    Values range from −1 (all sells) to +1 (all buys).  Zero indicates
    balanced flow.

    Works on feeds without a native aggressor side: when the trades frame
    has no ``direction``, it is inferred with a per-trade trade-sign
    classifier (see *sign_method*).

    Each window is one time bar of :func:`~ob_analytics.bars.bars`, so
    ``trade_imbalance`` is that bar's ``signed_volume / volume``.  Windows
    count from the Unix epoch, and a window in which nothing traded is left
    out.  A window whose trades all have zero size is kept, with
    ``trade_imbalance`` set to ``NaN``.

    Parameters
    ----------
    trades : pandas.DataFrame
        Trades with ``timestamp``, ``price`` and ``volume``.  A ``direction``
        column (``"buy"`` / ``"sell"``) is used when present; otherwise it is
        inferred — see *sign_method*.
    window : str, optional
        Length of each window, a fixed duration such as ``"7s"`` or
        ``"1min"``.  Default ``"1min"``.
    sign_method : str, optional
        How to obtain the buy/sell split when there is no native
        ``direction``.  ``None`` (default) uses an existing ``direction`` if
        present, else falls back to a per-trade classifier (Lee–Ready when
        *quotes* are given, otherwise the tick rule).  ``"tick"`` /
        ``"lee_ready"`` force a per-trade classifier, overriding any native
        ``direction``.  (``"bvc"`` is VPIN-native; use
        :func:`vpin`.)
    quotes : pandas.DataFrame, optional
        Quote frame for ``sign_method="lee_ready"`` — passed through to
        :func:`~ob_analytics.trade_sign.classify_trade_sign`.

    Returns
    -------
    pandas.DataFrame
        Columns: ``timestamp`` (the start of the window), ``buy_volume``,
        ``sell_volume``, ``signed_volume`` (in the instrument's own units, BTC,
        shares or contracts, whether the trades hold integer lots or display
        sizes), ``n_trades`` (the number of trades in the window), ``trade_imbalance``.
        When the trades name their taker orders (the ``taker`` column of an
        L3 feed), an ``n_takers`` column follows ``n_trades``: the number of
        distinct taker orders in the window.  One taker order that fills
        several resting orders makes several trades but counts as one taker;
        a trade with no taker id counts as one taker of its own.

    Raises
    ------
    ConfigError
        If required columns are missing, *window* is not a fixed duration,
        or the sizes are integer lots and the frame carries no ``lot_size``.
        Also if *trades* is empty.
    """
    return _trade_imbalance_windows(trades, window, sign_method, quotes)[0]


def cumulative_signed_volume(
    trades: pd.DataFrame,
    *,
    sign_method: str | None = None,
    quotes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute the running sum of buy volume minus sell volume, trade by trade.

    Each trade adds its size when the taker bought and subtracts it when the
    taker sold, so the running sum rises while buyers take liquidity and
    falls while sellers do.  It is the cumulative form of the
    ``signed_volume`` of :func:`trade_imbalance`, without windows.

    Works on feeds without a native aggressor side, as
    :func:`trade_imbalance` does (see *sign_method*).

    Parameters
    ----------
    trades : pandas.DataFrame
        Trades with ``timestamp``, ``price`` and ``volume``.  A ``direction``
        column (``"buy"`` / ``"sell"``) is used when present; otherwise it is
        inferred — see *sign_method*.
    sign_method : str, optional
        How to obtain the buy/sell split, as in :func:`trade_imbalance`.
    quotes : pandas.DataFrame, optional
        Quote frame for ``sign_method="lee_ready"``, as in
        :func:`trade_imbalance`.

    Returns
    -------
    pandas.DataFrame
        One row per trade, in time order: ``timestamp``, ``signed_volume``
        (the trade's size, positive for a buy and negative for a sell) and
        ``cumulative_signed_volume`` (the running sum up to and including the
        trade).  Both sizes are in the instrument's own units (BTC, shares or
        contracts), whether the trades hold integer lots or display sizes.

    Raises
    ------
    ConfigError
        If required columns are missing, or the sizes are integer lots and
        the frame carries no ``lot_size``.  Also if *trades* is empty.
    """
    validate_columns(
        trades, {"timestamp", "price", "volume"}, "cumulative_signed_volume"
    )
    validate_non_empty(trades, "cumulative_signed_volume")
    sizes = size_scale(trades, "cumulative_signed_volume")
    trades = resolve_direction(
        trades,
        sign_method=sign_method,
        quotes=quotes,
        context="cumulative_signed_volume",
    )
    trades = trades.sort_values("timestamp", kind="stable")
    sign = np.where(trades["direction"].to_numpy() == "buy", 1.0, -1.0)
    signed = trades["volume"].to_numpy(dtype=np.float64) * sign / sizes
    return pd.DataFrame(
        {
            "timestamp": trades["timestamp"].to_numpy(),
            "signed_volume": signed,
            "cumulative_signed_volume": np.cumsum(signed),
        }
    )


def _trade_imbalance_windows(
    trades: pd.DataFrame,
    window: str,
    sign_method: str | None,
    quotes: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the :func:`trade_imbalance` table and the time bars it came from.

    The two frames share a row order, so a caller that needs more of each
    window (its closing price, say) reads it from the bars.  The table is in
    the instrument's units; the bars keep the units of *trades*.
    """
    validate_columns(trades, {"timestamp", "price", "volume"}, "trade_imbalance")
    validate_non_empty(trades, "trade_imbalance")
    step = fixed_window(window, "trade_imbalance: window")
    sizes = size_scale(trades, "trade_imbalance")

    trades = resolve_direction(
        trades, sign_method=sign_method, quotes=quotes, context="trade_imbalance"
    )
    windows = bars(trades, rule="time", threshold=step)
    out = pd.DataFrame(
        {
            "timestamp": window_start(windows["timestamp_start"], step),
            "buy_volume": windows["buy_volume"] / sizes,
            "sell_volume": windows["sell_volume"] / sizes,
            "signed_volume": windows["signed_volume"] / sizes,
            "n_trades": windows["n_trades"],
        }
    )
    if has_takers(trades):
        # Each window holds at least one trade, so every window has a count.
        # By value, not by index: a trades frame may repeat index labels.
        starts = pd.Index(window_start(trades["timestamp"], step))
        per_window = pd.Series(taker_codes(trades["taker"])).groupby(starts).nunique()
        out["n_takers"] = per_window.reindex(out["timestamp"]).to_numpy()
    # A ratio of two sizes in the bars' own units, so it needs no conversion.
    out["trade_imbalance"] = windows["signed_volume"] / windows["volume"].replace(
        0, np.nan
    )
    return out, windows


#: Trailing windows :func:`trade_imbalance_by_window` measures by default,
#: shortest first.
TRADE_IMBALANCE_WINDOWS: tuple[str, ...] = ("5s", "15s", "60s", "300s")


def trade_imbalance_by_window(
    trades: pd.DataFrame,
    *,
    windows: tuple[str, ...] = TRADE_IMBALANCE_WINDOWS,
    grid: str = "5s",
    sign_method: str | None = None,
    quotes: pd.DataFrame | None = None,
    min_trades: int = 1,
) -> pd.DataFrame:
    """Compute trade imbalance over several trailing windows on one grid.

    :func:`trade_imbalance` measures one window at a time.  This measures
    each of *windows* at every step of a common time *grid*, so pressure over short
    and long windows can be compared at the same instant.  Each value is a
    *trailing* window ending at the grid step, not a block of the grid, so a
    long window changes slowly and a short one changes quickly.

    Parameters
    ----------
    trades : pandas.DataFrame
        Trades with ``timestamp`` and ``volume``.  A ``direction`` column is
        used when present; otherwise it is inferred — see *sign_method*.
    windows : tuple of str, optional
        Fixed durations, one per window.  Each is rounded to a whole number
        of *grid* steps, with a minimum of one.  Default
        :data:`TRADE_IMBALANCE_WINDOWS`.
    grid : str, optional
        Step of the time grid, a fixed duration.  Default ``"5s"``.  Grid
        steps count from the Unix epoch, as the windows of
        :func:`trade_imbalance` do.
    sign_method, quotes : optional
        How to obtain the buy/sell split, as for :func:`trade_imbalance`.
    min_trades : int, optional
        The fewest trades a window must hold to have a value.  When the
        trades name their taker orders (an L3 feed), the floor counts taker
        orders instead, since one taker order that fills many resting orders
        is many trades but one decision; a taker order counts once in each
        window that holds one of its trades.  Default ``1``: every window in
        which something traded has a value.

    Returns
    -------
    pandas.DataFrame
        One row per grid step, with ``timestamp`` and one column per window,
        named by its offset string.  Each value is trade imbalance in ``[-1, +1]`` (buy
        pressure positive), or ``NaN`` when the window holds fewer than
        *min_trades* trades (or taker orders).  ``frame.attrs["min_trades"]``
        holds the floor and ``frame.attrs["counted"]`` what it counted,
        ``"taker orders"`` or ``"trades"``.

    Raises
    ------
    ConfigError
        If required columns are missing, or *grid* or a window is not a
        fixed duration.
        Also if *trades* is empty, or *min_trades* is below one.
    """
    validate_columns(trades, {"timestamp", "volume"}, "trade_imbalance_by_window")
    validate_non_empty(trades, "trade_imbalance_by_window")
    if int(min_trades) < 1:
        raise ConfigError(
            f"trade_imbalance_by_window: min_trades must be at least 1, not {min_trades}."
        )
    trades = resolve_direction(
        trades,
        sign_method=sign_method,
        quotes=quotes,
        context="trade_imbalance_by_window",
    )

    step = fixed_window(grid, "trade_imbalance_by_window: grid")
    timestamps = trades["timestamp"]
    # Signed volume binned onto the fine grid, then trailing-summed per window.
    floored = window_start(timestamps, step)
    # A trailing window at t includes trades in (t - step, t].
    bucket_end = floored.where(timestamps == floored, floored + step)
    index = pd.date_range(floored.min(), bucket_end.max(), freq=step)
    is_buy = trades["direction"] == "buy"
    volume = trades["volume"]
    buy = (
        volume.where(is_buy, 0.0)
        .groupby(bucket_end)
        .sum()
        .reindex(index, fill_value=0.0)
    )
    sell = (
        volume.where(~is_buy, 0.0)
        .groupby(bucket_end)
        .sum()
        .reindex(index, fill_value=0.0)
    )

    counted = "taker orders" if has_takers(trades) else "trades"
    codes = (
        taker_codes(trades["taker"])
        if counted == "taker orders"
        else np.arange(len(trades))
    )
    step_of = np.searchsorted(
        pd.DatetimeIndex(index).as_unit("ns").asi8,
        pd.DatetimeIndex(bucket_end).as_unit("ns").asi8,
    )
    spans = pd.DataFrame({"code": codes, "step": step_of}).groupby("code")["step"]
    opened = np.cumsum(np.bincount(spans.min(), minlength=len(index)))
    closed = np.cumsum(np.bincount(spans.max(), minlength=len(index)))

    out = pd.DataFrame({"timestamp": index})
    for window in windows:
        length = fixed_window(window, "trade_imbalance_by_window: window")
        k = max(round(length / step), 1)
        b = buy.rolling(k, min_periods=1).sum()
        s = sell.rolling(k, min_periods=1).sum()
        total = (b + s).replace(0.0, np.nan)
        before = np.r_[np.zeros(k, dtype=np.int64), closed][: len(index)]
        enough = (opened - before) >= int(min_trades)
        out[window] = ((b - s) / total).where(enough).to_numpy()
    out.attrs.update(min_trades=int(min_trades), counted=counted)
    return out
