"""Bars: the trade stream resampled into open/high/low/close/volume rows.

A bar summarises a run of consecutive trades.  What differs between bar types
is only **where the boundaries fall**, so that decision is a *rule* — a
registered :class:`~ob_analytics.protocols.BarRule` — and everything else is
shared.  :func:`bars` applies the rule and builds the same columns every time.

Five rules ship with the package:

* ``"time"`` — a new bar every fixed span of the clock (classic OHLCV).
* ``"tick"`` — a new bar every N trades.
* ``"volume"`` — a new bar every N units of traded size.
* ``"dollar"`` — a new bar every N units of price × size.
* ``"imbalance"`` — a new bar every time signed size drifts N units away from
  where the bar opened (López de Prado's imbalance bars).

The last four sample the market by activity rather than by the clock, which is
why the quant literature prefers them: a quiet hour and a busy minute produce
the same number of bars, so bar returns come much closer to being independent
and identically distributed.

A size threshold is in the instrument's own units (BTC, shares, contracts)
and a ``"dollar"`` threshold in the quote currency, whether the trades hold
integer lots and ticks (a pipeline result) or display floats.

Usage::

    from ob_analytics import Pipeline, bars, sample_csv_path

    result = Pipeline().run(sample_csv_path())
    ohlcv = bars(result.trades, rule="time", threshold="1min")
    vol_bars = bars(result.trades, rule="volume", threshold=0.5)  # every 0.5 BTC

A rule of your own registers with :func:`register_bar_rule` and is then usable
by name, with no edit to this module.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import EntryPoint
from typing import Any

import numpy as np
import pandas as pd

from ob_analytics._registry import Registry, load_plugins
from ob_analytics._utils import (
    fixed_window,
    price_scale,
    size_scale,
    validate_non_empty,
    window_start,
)
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import BarRule
from ob_analytics.schemas import BARS, validate_columns
from ob_analytics.trade_sign import resolve_direction

__all__ = [
    "AccumulationRule",
    "TickRule",
    "TimeRule",
    "bars",
    "get_bar_rule",
    "list_bar_rules",
    "load_bar_rule_plugins",
    "register_bar_rule",
    "volume_profile",
]

#: The entry-point group a third-party package advertises a bar rule under,
#: e.g. ``[project.entry-points."ob_analytics.bar_rules"]`` with ``range =
#: my_pkg.range:RangeRule``.
ENTRY_POINT_GROUP = "ob_analytics.bar_rules"

#: Registry of rule name → :class:`~ob_analytics.protocols.BarRule` instance.
#: A rule carries no per-run state, so the object registered is the object
#: called — the same arrangement as :data:`~ob_analytics.metrics.METRICS`.
BAR_RULES: Registry[str, BarRule] = Registry("bar rule")

#: The columns :func:`bars` returns, in order (the contract
#: :data:`ob_analytics.schemas.TABLES` holds under ``"bars"``).
BAR_COLUMNS: tuple[str, ...] = BARS.names


def register_bar_rule(rule: BarRule) -> None:
    """Register *rule* under its own :attr:`~ob_analytics.protocols.BarRule.name`.

    Case-insensitive; overwriting an existing registration is allowed, so a
    rule of your own may deliberately shadow a built-in one.
    """
    BAR_RULES.register(rule.name, rule)


def list_bar_rules() -> list[str]:
    """Return a sorted list of registered bar-rule names."""
    return BAR_RULES.list()


def get_bar_rule(name: str) -> BarRule:
    """Return the bar rule registered under *name* (case-insensitive).

    Raises
    ------
    UnknownNameError
        If no rule is registered under *name*; the message names
        the registered names closest to it.
    """
    return BAR_RULES.get(name)


def _register_entry_point(ep: EntryPoint) -> str:
    rule = ep.load()()
    register_bar_rule(rule)
    return rule.name


def load_bar_rule_plugins(*, force: bool = False) -> list[str]:
    """Discover and register bar rules advertised via entry points.

    Scans the :data:`ENTRY_POINT_GROUP` entry-point group; each entry's value
    is loaded to a :class:`~ob_analytics.protocols.BarRule` class, instantiated
    with no arguments, and registered under its own ``name``.  This is what
    lets a bar rule live in a separate installable package without editing
    ob-analytics.

    The scan runs once per process unless *force* is set.  A plug-in that
    fails to load is skipped with a warning, so one broken package cannot stop
    the rest from loading.

    Returns
    -------
    list of str
        The names newly registered by this call.
    """
    return load_plugins(ENTRY_POINT_GROUP, _register_entry_point, force=force)


# ── The time rule ───────────────────────────────────────────────────


class TimeRule:
    """A new bar every fixed span of the clock — classic OHLCV.

    The threshold is a fixed duration: a string pandas reads as one
    (``"5s"``, ``"1min"``, ``"1h"``) or a :class:`pandas.Timedelta`.  A
    calendar step with no fixed length (a month, a business day) is not a
    duration and is rejected.

    Bars are aligned to the epoch, so ``"1min"`` cuts on the minute whatever
    the first trade's timestamp.  A span in which nothing traded produces no
    bar: every row :func:`bars` returns holds at least one trade.
    """

    name = "time"

    def default_threshold(self, frame: pd.DataFrame, target_bars: int) -> pd.Timedelta:
        """Return the capture's span divided by *target_bars* (at least 1 ms)."""
        span = frame["timestamp"].iloc[-1] - frame["timestamp"].iloc[0]
        return max(span / target_bars, pd.Timedelta("1ms"))

    def normalize(self, threshold: Any) -> pd.Timedelta:
        """Read *threshold* as a fixed duration."""
        return fixed_window(threshold, "bars: the 'time' rule")

    def assign(self, frame: pd.DataFrame, threshold: pd.Timedelta) -> np.ndarray:
        """Return the bar index of each trade: the window its timestamp falls in."""
        floored = window_start(frame["timestamp"], threshold)
        # `frame` is in trade order, so factorising the floored timestamps
        # numbers the occupied spans 0, 1, 2, ... and drops the empty ones.
        return pd.factorize(floored)[0].astype(np.int64)


# ── The counting rule ────────────────────────────────────────────────


class TickRule:
    """A new bar every N trades, whatever their size.

    The threshold is that count.  "Tick" here is the market-data sense of one
    printed trade, not the price increment.
    """

    name = "tick"

    def default_threshold(self, frame: pd.DataFrame, target_bars: int) -> int:
        """Return the trade count divided by *target_bars* (at least 1)."""
        return max(1, -(-len(frame) // target_bars))

    def normalize(self, threshold: Any) -> int:
        """Read *threshold* as a trade count."""
        try:
            count = int(threshold)
        except (ValueError, TypeError) as exc:
            raise ConfigError(
                f"bars: the 'tick' rule needs a whole number of trades, "
                f"got {threshold!r}"
            ) from exc
        if count < 1:
            raise ConfigError(
                f"bars: the 'tick' rule needs a count of 1 or more, got {threshold!r}"
            )
        return count

    def assign(self, frame: pd.DataFrame, threshold: int) -> np.ndarray:
        """Return the bar index of each trade: its position divided by *threshold*."""
        return np.arange(len(frame), dtype=np.int64) // threshold


# ── The accumulation rules ───────────────────────────────────────────


@dataclass
class AccumulationRule:
    """A new bar every N units of some quantity the trades carry.

    One shape covers the three activity rules; they differ only in what they
    accumulate and in whether that quantity is signed:

    * ``"volume"`` — traded size.
    * ``"dollar"`` — price × size.
    * ``"imbalance"`` — signed size, ``+`` for buyer-initiated trades and
      ``-`` for seller-initiated ones.

    An unsigned rule closes a bar when the running total reaches the
    threshold.  A signed rule closes one when the running total reaches the
    threshold **in either direction**, so a bar ends on a burst of one-sided
    flow and a balanced stretch of trading stays inside one bar.

    The threshold is fixed, not the moving estimate of López de Prado's
    original imbalance bars: a fixed threshold gives the same bars every time
    the same trades are read, which is what makes a bar table reproducible.

    Attributes
    ----------
    name : str
        Registered rule name.
    quantity : Callable
        Maps the normalized trade frame to the per-trade amount accumulated.
    signed : bool
        Whether that amount carries the aggressor's sign.
    units : tuple of str
        The trade columns the amount multiplies together, so
        :func:`bars` can read a threshold in the instrument's own units:
        ``("volume",)`` for a size, ``("volume", "price")`` for a turnover.
        Empty (the default) for an amount with no units, such as a count.
    """

    name: str
    quantity: Callable[[pd.DataFrame], np.ndarray] = field(repr=False)
    signed: bool = False
    units: tuple[str, ...] = ()

    def default_threshold(self, frame: pd.DataFrame, target_bars: int) -> float:
        """Return the threshold that cuts *frame* into about *target_bars* bars.

        An unsigned quantity simply splits its total *target_bars* ways.  A
        signed one part-cancels, so its total says nothing about how far it
        drifts: the running sum wanders like a random walk, whose distance
        after a share of the trades is the root of that share's squared
        amounts.
        """
        amount = np.abs(self.quantity(frame))
        if self.signed:
            return float(np.sqrt(np.sum(amount**2) / target_bars))
        return float(np.sum(amount) / target_bars)

    def normalize(self, threshold: Any) -> float:
        """Read *threshold* as a positive amount."""
        try:
            size = float(threshold)
        except (ValueError, TypeError) as exc:
            raise ConfigError(
                f"bars: the {self.name!r} rule needs a number, got {threshold!r}"
            ) from exc
        if not size > 0:
            raise ConfigError(
                f"bars: the {self.name!r} rule needs a positive threshold, "
                f"got {threshold!r}"
            )
        return size

    def assign(self, frame: pd.DataFrame, threshold: float) -> np.ndarray:
        """Return the bar index of each trade by accumulating up to *threshold*."""
        amount = self.quantity(frame)
        return (
            _signed_bar_index(amount, threshold)
            if self.signed
            else _cumulative_bar_index(amount, threshold)
        )


def _cumulative_bar_index(amount: np.ndarray, threshold: float) -> np.ndarray:
    """Bar index per trade, closing a bar when the running total reaches *threshold*.

    *amount* must be non-negative, which makes its cumulative sum
    non-decreasing: each bar's last trade is then the first one at or past the
    next threshold, found by a binary search rather than a walk over trades.
    """
    cumulative = np.cumsum(np.asarray(amount, dtype=np.float64))
    index = np.empty(cumulative.size, dtype=np.int64)
    start = 0
    opened_at = 0.0
    bar = 0
    while start < cumulative.size:
        stop = int(np.searchsorted(cumulative, opened_at + threshold, side="left"))
        if stop >= cumulative.size:
            # The remaining trades never reach the threshold: one part-filled
            # closing bar.
            index[start:] = bar
            break
        index[start : stop + 1] = bar
        opened_at = float(cumulative[stop])
        start = stop + 1
        bar += 1
    return index


def _signed_bar_index(amount: np.ndarray, threshold: float) -> np.ndarray:
    """Bar index per trade, closing a bar when the running total reaches ±*threshold*.

    A signed running total is not monotonic, so there is no ordering to search:
    the first trade that takes the total out of the band has to be found by
    walking them in turn.
    """
    values = np.asarray(amount, dtype=np.float64)
    index = np.empty(values.size, dtype=np.int64)
    running = 0.0
    bar = 0
    for i in range(values.size):
        running += values[i]
        index[i] = bar
        if abs(running) >= threshold:
            bar += 1
            running = 0.0
    return index


def _volume(frame: pd.DataFrame) -> np.ndarray:
    return frame["volume"].to_numpy(dtype=np.float64)


def _turnover(frame: pd.DataFrame) -> np.ndarray:
    return frame["turnover"].to_numpy(dtype=np.float64)


def _signed_volume(frame: pd.DataFrame) -> np.ndarray:
    return frame["volume"].to_numpy(dtype=np.float64) * frame["sign"].to_numpy(
        dtype=np.float64
    )


for _rule in (
    TimeRule(),
    TickRule(),
    AccumulationRule("volume", _volume, units=("volume",)),
    AccumulationRule("dollar", _turnover, units=("volume", "price")),
    AccumulationRule("imbalance", _signed_volume, signed=True, units=("volume",)),
):
    register_bar_rule(_rule)


# ── The entry point ──────────────────────────────────────────────────


def bars(
    trades: pd.DataFrame,
    *,
    rule: str = "time",
    threshold: Any = None,
    target_bars: int = 50,
    sign_method: str | None = None,
    quotes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Resample *trades* into bars.

    Parameters
    ----------
    trades : pandas.DataFrame
        Trades with at least ``timestamp``, ``price`` and ``volume`` — a
        pipeline result's ``trades`` frame, or any frame shaped like it.  A
        ``direction`` column (``"buy"`` / ``"sell"``, the taker's side) is used
        when present; otherwise the aggressor side is classified — see
        *sign_method*.
    rule : str, optional
        Registered rule name: ``"time"`` (the default), ``"tick"``,
        ``"volume"``, ``"dollar"`` or ``"imbalance"``.  See
        :func:`list_bar_rules`.
    threshold : optional
        How much of the rule's own quantity closes a bar: a duration for
        ``"time"``, a trade count for ``"tick"``, an amount for the rest.  A
        size is in the instrument's own units (BTC, shares, contracts) and a
        ``"dollar"`` amount in the quote currency, on integer and display
        frames alike.  ``None`` (the default) asks the rule for a threshold
        that yields about *target_bars* bars.
    target_bars : int, optional
        How many bars the default threshold aims at.  Ignored when
        *threshold* is given.
    sign_method : str or None, optional
        How to classify the aggressor side: ``None`` (the default) keeps a
        ``direction`` column if the frame has one and otherwise classifies,
        ``"tick"`` or ``"lee_ready"`` always classify. See
        :func:`~ob_analytics.trade_sign.resolve_direction`.
    quotes : pandas.DataFrame, optional
        Book snapshots for the Lee–Ready classifier — a frame with
        ``timestamp`` and either a mid or a bid/ask pair, such as a pipeline
        ``depth_summary``.  Only read when the aggressor side has to be
        classified.

    Returns
    -------
    pandas.DataFrame
        One row per bar, in time order, with the columns in
        :data:`BAR_COLUMNS`:

        ``bar``
            0-based bar number.
        ``timestamp_start`` / ``timestamp_end``
            First and last trade of the bar.
        ``open`` / ``high`` / ``low`` / ``close``
            Trade prices, in the units of the input frame.
        ``volume``
            Total size traded.
        ``turnover``
            Total price × size, as a float.  On a pipeline result this is
            ticks × lots, which can be too large for an integer.
        ``n_trades``
            Number of trades.
        ``vwap``
            ``turnover / volume`` — the volume-weighted average price.
        ``buy_volume`` / ``sell_volume`` / ``signed_volume``
            Size split by aggressor side, and buys minus sells.

        Every bar holds at least one trade: a clock span in which nothing
        traded produces no row.  The last bar is whatever trades were left
        over, so it may not have reached the threshold; drop it with
        ``.iloc[:-1]`` where an equal-size bar matters.

        The frame's ``attrs`` carry ``bar_rule`` and ``bar_threshold``, so a
        caller that let the threshold default can still report what cut the
        bars.  ``bar_threshold`` is in the same units as *threshold*, so
        passing it back cuts the same bars.

    Raises
    ------
    ConfigError
        If required columns are missing, the threshold does not suit the
        rule, or a size or price rule runs on integer lots or ticks with no
        ``lot_size`` or ``tick_size`` on the frame's ``attrs``.
        Also if *trades* is empty.
    UnknownNameError
        If *rule* is not registered; the message names the registered names
        closest to it.

    Notes
    -----
    The output columns keep the units the trades arrive in: a pipeline
    result holds prices as whole ticks and sizes as whole lots, and so do its
    bars.  Convert the frame first (see
    :func:`~ob_analytics.display.display_result`) for bars in the
    quote currency and the instrument's units.  The threshold does not
    depend on this: it means the same amount on either frame.

    Examples
    --------
    >>> from ob_analytics import Pipeline, bars, sample_csv_path
    >>> result = Pipeline().run(sample_csv_path())  # doctest: +SKIP
    >>> bars(result.trades, rule="volume", threshold=0.5)[  # doctest: +SKIP
    ...     ["timestamp_end", "open", "close", "vwap", "signed_volume"]
    ... ]
    """
    validate_non_empty(trades, "bars")
    validate_columns(trades, {"timestamp", "price", "volume"}, "bars")
    bar_rule = get_bar_rule(rule)

    frame = _normalize(trades, sign_method, quotes)
    # The rule measures the frame's own units; the caller states the
    # threshold in the instrument's.  A rule with no units (a clock, a count)
    # needs no conversion.
    units = getattr(bar_rule, "units", ())
    scale = _threshold_scale(trades, units)
    if threshold is None:
        cut = bar_rule.normalize(
            bar_rule.default_threshold(frame, max(1, int(target_bars)))
        )
        threshold = cut / scale if units else cut
    else:
        threshold = bar_rule.normalize(threshold)
        cut = threshold * scale if units else threshold
    index = np.asarray(bar_rule.assign(frame, cut), dtype=np.int64)
    if index.shape != (len(frame),):
        raise ConfigError(
            f"bars: rule {rule!r} returned {index.shape} bar indices for "
            f"{len(frame)} trades."
        )
    out = _aggregate(frame, index)
    # The rule and the threshold it ran with, normalized to the rule's own
    # type, so a caller can report exactly what cut the bars.
    out.attrs["bar_rule"] = bar_rule.name
    out.attrs["bar_threshold"] = threshold
    # The bars keep the units of the trades, so they keep the steps too.
    for step in ("tick_size", "lot_size"):
        if step in trades.attrs:
            out.attrs[step] = trades.attrs[step]
    return out


def volume_profile(
    trades: pd.DataFrame,
    *,
    price_bins: int = 50,
    sign_method: str | None = None,
    quotes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Measure the traded volume at each price: the volume profile.

    The traded price range is cut into at most *price_bins* bins of equal
    width, and each bin sums the size traded at its prices, split by
    aggressor side.  The width is a whole number of price steps, so every
    bin holds the same number of prices.  The step is the tick size when the
    frame says it (integer ticks always do; display prices do when
    ``tick_size`` is on the frame's ``attrs``), and otherwise the smallest
    gap between two traded prices.  Every bin from the lowest traded price
    to the highest is returned, so a price range where nothing traded shows
    as zero.

    Parameters
    ----------
    trades : pandas.DataFrame
        Trades with ``timestamp``, ``price`` and ``volume``.  A
        ``direction`` column (``"buy"`` / ``"sell"``) is used when present;
        otherwise it is inferred, as in
        :func:`~ob_analytics.flow_toxicity.trade_imbalance` (see
        *sign_method*).
    price_bins : int, optional
        The most bins to cut the traded price range into.  Default ``50``.
        Fewer are returned when the range holds fewer price steps.
    sign_method : str or None, optional
        How to classify the aggressor side: ``None`` (the default) keeps a
        ``direction`` column if the frame has one and otherwise classifies,
        ``"tick"`` or ``"lee_ready"`` always classify.  See
        :func:`~ob_analytics.trade_sign.resolve_direction`.
    quotes : pandas.DataFrame, optional
        Book snapshots for the Lee–Ready classifier, such as a pipeline
        ``depth_summary``.  Only read when the aggressor side has to be
        classified.

    Returns
    -------
    pandas.DataFrame
        One row per price bin, lowest price first:

        * ``price_low`` / ``price_high`` — the bin's edges, in the quote
          currency.  A bin holds the prices from ``price_low`` up to, but
          not including, ``price_high``.
        * ``buy_volume`` / ``sell_volume`` / ``volume`` — the size traded in
          the bin by buyers, by sellers and in total, in the instrument's
          own units (BTC, shares or contracts).
        * ``n_trades`` — the number of trades in the bin.

        Prices and sizes are in the instrument's units whether the trades
        hold integer ticks and lots or display prices and sizes.

    Raises
    ------
    ConfigError
        If required columns are missing, *trades* is empty, *price_bins* is
        below one, or the trades hold integer ticks or lots and the frame
        carries no ``tick_size`` or ``lot_size``.
    """
    validate_columns(trades, {"timestamp", "price", "volume"}, "volume_profile")
    validate_non_empty(trades, "volume_profile")
    if int(price_bins) < 1:
        raise ConfigError(
            f"volume_profile: price_bins must be at least 1, not {price_bins}."
        )
    prices = price_scale(trades, "volume_profile")
    sizes = size_scale(trades, "volume_profile")
    trades = resolve_direction(
        trades, sign_method=sign_method, quotes=quotes, context="volume_profile"
    )

    price = trades["price"].to_numpy(dtype=np.float64)
    step = _price_step(trades, price)
    # Whole steps from the lowest price: rounding to the step, not dividing
    # by a bin width, so a display price a rounding error off its tick still
    # lands in its own bin.
    low = float(price.min())
    steps = np.rint((price - low) / step).astype(np.int64)
    span = int(steps.max())
    steps_per_bin = max(1, -(-(span + 1) // int(price_bins)))
    count = span // steps_per_bin + 1
    index = steps // steps_per_bin
    edges = low + step * steps_per_bin * np.arange(count + 1)

    volume = trades["volume"].to_numpy(dtype=np.float64) / sizes
    buy = (trades["direction"] == "buy").to_numpy()
    return pd.DataFrame(
        {
            "price_low": edges[:-1] / prices,
            "price_high": edges[1:] / prices,
            "buy_volume": np.bincount(index, weights=volume * buy, minlength=count),
            "sell_volume": np.bincount(index, weights=volume * ~buy, minlength=count),
            "volume": np.bincount(index, weights=volume, minlength=count),
            "n_trades": np.bincount(index, minlength=count),
        }
    )


def _price_step(trades: pd.DataFrame, price: np.ndarray) -> float:
    """The price step of *trades*, in the frame's own units.

    One for integer ticks; the frame's ``tick_size`` for display prices that
    carry one.  Otherwise the smallest gap between two traded prices, or, for
    a single price, a ten-thousandth of its size.
    """
    if pd.api.types.is_integer_dtype(trades["price"]):
        return 1.0
    tick_size = trades.attrs.get("tick_size")
    if tick_size is not None:
        return float(tick_size)
    # Rounded first, so a float-noise gap such as 0.1 + 0.2 against 0.3 is no step.
    distinct = np.unique([float(f"{p:.12g}") for p in price[np.isfinite(price)]])
    gaps = np.diff(distinct)
    if gaps.size:
        return float(gaps.min())
    size = abs(float(price[0]))
    return 10.0 ** (math.floor(math.log10(size)) - 4) if size > 0 else 1.0


def _threshold_scale(trades: pd.DataFrame, units: tuple[str, ...]) -> float:
    """Return how many units of the frame make one unit of the threshold.

    A threshold is stated in the instrument's units and the quote currency.
    The answer is the product of the scale of each column in *units*:
    :func:`~ob_analytics._utils.size_scale` for ``"volume"`` and
    :func:`~ob_analytics._utils.price_scale` for ``"price"``.
    """
    if not units:
        return 1.0
    readers = {"volume": size_scale, "price": price_scale}
    if isinstance(units, str) or any(column not in readers for column in units):
        raise ConfigError(
            f"bars: a rule's units are a tuple of 'volume' and 'price', got {units!r}"
        )
    scale = 1.0
    for column in units:
        scale *= readers[column](trades, "bars", column)
    return scale


def _normalize(
    trades: pd.DataFrame,
    sign_method: str | None,
    quotes: pd.DataFrame | None,
) -> pd.DataFrame:
    """Return the trade-order frame every rule and the aggregation work from.

    Columns: ``timestamp``, ``price``, ``volume``, ``turnover`` (price × size)
    and ``sign`` (``+1`` buyer-initiated / ``-1`` seller-initiated).
    """
    ordered = trades.sort_values("timestamp", kind="stable")
    ordered = resolve_direction(
        ordered, sign_method=sign_method, quotes=quotes, context="bars"
    )
    sign = np.where(np.asarray(ordered["direction"]) == "buy", 1, -1).astype(np.int8)
    price = ordered["price"].to_numpy()
    volume = ordered["volume"].to_numpy()
    # As a float: ticks times lots passes int64 on a busy day (16,000 BTC at
    # 78,000.00 is 1.25e19 cent-satoshis) and an integer product would wrap.
    turnover = price.astype(np.float64) * volume.astype(np.float64)
    return pd.DataFrame(
        {
            "timestamp": ordered["timestamp"].to_numpy(),
            "price": price,
            "volume": volume,
            "turnover": turnover,
            "sign": sign,
        }
    )


def _aggregate(frame: pd.DataFrame, index: np.ndarray) -> pd.DataFrame:
    """Build the bar table from *frame* grouped by *index*."""
    buy = np.where(frame["sign"].to_numpy() > 0, frame["volume"].to_numpy(), 0)
    sell = np.where(frame["sign"].to_numpy() < 0, frame["volume"].to_numpy(), 0)
    frame = frame.assign(buy_volume=buy, sell_volume=sell)

    grouped = frame.groupby(index, sort=True)
    price = grouped["price"]
    out = pd.DataFrame(
        {
            "timestamp_start": grouped["timestamp"].first(),
            "timestamp_end": grouped["timestamp"].last(),
            "open": price.first(),
            "high": price.max(),
            "low": price.min(),
            "close": price.last(),
            "volume": grouped["volume"].sum(),
            "turnover": grouped["turnover"].sum(),
            "n_trades": grouped.size(),
            "buy_volume": grouped["buy_volume"].sum(),
            "sell_volume": grouped["sell_volume"].sum(),
        }
    ).reset_index(drop=True)

    # Renumber from 0: a rule may leave an index unused (an empty clock span),
    # and a bar table reads as 0, 1, 2, ... whichever rule cut it.
    out.insert(0, "bar", np.arange(len(out), dtype=np.int64))
    out["vwap"] = out["turnover"] / out["volume"].replace(0, np.nan)
    out["signed_volume"] = out["buy_volume"] - out["sell_volume"]
    return out[list(BAR_COLUMNS)]
