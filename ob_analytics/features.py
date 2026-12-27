"""The feature table: one row per bar, one column per measurement.

A model or a study wants one tidy table — a point in time on each row and a
microstructure feature in each column.  The library measures all of those
already, but each in its own table on its own clock, so putting them side by
side means a join per measurement.  :func:`features` does that join once.

Two decisions make the table, and they are separate:

* **Where the rows fall** is a bar rule, the same one :func:`bars` uses.  A
  time grid is the ``"time"`` rule; ``"volume"``, ``"dollar"``, ``"tick"`` and
  ``"imbalance"`` sample by activity instead.  :func:`features` takes the same
  sampling arguments as :func:`~ob_analytics.bars.bars`, so the same arguments
  give the same cut in both.
* **What each column measures** is a *feature* — a registered
  :class:`~ob_analytics.protocols.Feature`.  Ten ship with the package, and a
  feature of your own registers with :func:`register_feature` and is then
  usable by name, with no edit to this module.

Each row is stated as of the close of its bar, in the ``timestamp`` column.
The trade columns hold what happened inside the bar, and the book columns hold
the book as it stood at the bar's close.  Nothing from after that instant
reaches the row, so the table carries no look-ahead.  It also carries no
target: a model's target is a forward return or a forward label, and building
one is a deliberate shift the caller makes (see the how-to).

Usage::

    from ob_analytics import Pipeline, features, sample_csv_path

    result = Pipeline().run(sample_csv_path())
    table = features(
        result.trades, result.depth_summary, rule="volume", threshold=0.5
    ).table

Without a depth summary the book features drop out and the table holds the
trade features alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import EntryPoint
from numbers import Integral
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger

from ob_analytics._registry import Registry, load_plugins
from ob_analytics.bars import bars
from ob_analytics.depth import (
    _mid_price,
    book_imbalance,
    imbalance_levels,
    micro_price,
    readable_quotes,
)
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import Feature
from ob_analytics.schemas import depth_bins, validate_columns

__all__ = [
    "DepthFeature",
    "FeaturesResult",
    "FlowFeature",
    "ImbalanceFeature",
    "KyleLambdaFeature",
    "MicroPriceFeature",
    "MidPriceFeature",
    "PriceFeature",
    "ReturnsFeature",
    "SpreadFeature",
    "VpinFeature",
    "features",
    "get_feature",
    "list_features",
    "load_feature_plugins",
    "register_feature",
]

#: The entry-point group a third-party package advertises a feature under,
#: e.g. ``[project.entry-points."ob_analytics.features"]`` with ``amihud =
#: my_pkg.amihud:AmihudFeature``.
ENTRY_POINT_GROUP = "ob_analytics.features"

#: Registry of feature name → :class:`~ob_analytics.protocols.Feature`
#: instance.  A feature carries no per-run state, so the object registered is
#: the object called — the same arrangement as
#: :data:`~ob_analytics.bars.BAR_RULES`.
FEATURES: Registry[str, Feature] = Registry("feature")

#: The columns that identify a row, before any feature's columns.  ``bar``
#: numbers the rows from 0, ``timestamp_start`` is when the bar opened, and
#: ``timestamp`` is when it closed — the instant the whole row is stated as of.
INDEX_COLUMNS: tuple[str, ...] = ("bar", "timestamp_start", "timestamp")

#: The features that ship with the package, in the order their columns are
#: written.  This is what :func:`features` measures when asked for nothing in
#: particular, followed by any further registered feature, sorted by name.
DEFAULT_FEATURES: tuple[str, ...] = (
    "price",
    "returns",
    "flow",
    "spread",
    "mid_price",
    "micro_price",
    "imbalance",
    "depth",
    "vpin",
    "kyle_lambda",
)

DEFAULT_N_BARS: int = 20

_BPS = 10_000.0


def register_feature(feature: Feature) -> None:
    """Register *feature* under its own :attr:`~ob_analytics.protocols.Feature.name`.

    Case-insensitive; overwriting an existing registration is allowed, so a
    feature of your own may deliberately shadow a built-in one.
    """
    FEATURES.register(feature.name, feature)


def list_features() -> list[str]:
    """Return a sorted list of registered feature names."""
    return FEATURES.list()


def get_feature(name: str) -> Feature:
    """Return the feature registered under *name* (case-insensitive).

    Raises
    ------
    UnknownNameError
        If no feature is registered under *name*; the message names
        the registered names closest to it.
    """
    return FEATURES.get(name)


def _register_entry_point(ep: EntryPoint) -> str:
    feature = ep.load()()
    register_feature(feature)
    return feature.name


def load_feature_plugins(*, force: bool = False) -> list[str]:
    """Discover and register features advertised via entry points.

    Scans the :data:`ENTRY_POINT_GROUP` entry-point group; each entry's value
    is loaded to a :class:`~ob_analytics.protocols.Feature` class, instantiated
    with no arguments, and registered under its own ``name``.  This is what
    lets a feature live in a separate installable package without editing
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


def _check_n_bars(feature: str, n_bars: object, least: int) -> None:
    """Raise :class:`ConfigError` unless *n_bars* is a whole number >= *least*.

    Checked when the feature is built, so a bar count the feature cannot use is
    reported against the feature that was given it, not later from inside
    pandas when a table is being built.
    """
    # Integral rather than int: a count worked out from data is often a numpy
    # integer, which pandas takes as readily as a Python one.
    if isinstance(n_bars, bool) or not isinstance(n_bars, Integral) or n_bars < least:
        raise ConfigError(
            f"features: {feature!r} needs n_bars of {least} or more, got {n_bars!r}."
        )


# These read the bar's own columns, which hold what traded between the bar's
# open and its close and nothing else.


class PriceFeature:
    """The bar's four prices and its volume-weighted average price.

    ``open`` / ``high`` / ``low`` / ``close``
        Trade prices within the bar, in the units of the trades frame.
    ``vwap``
        Turnover divided by volume.
    """

    name = "price"
    columns = ("open", "high", "low", "close", "vwap")
    requires = frozenset(columns)

    def compute(self, frame: pd.DataFrame) -> dict[str, npt.ArrayLike]:
        """Return the price columns of *frame* unchanged."""
        return {column: frame[column] for column in self.columns}


@dataclass
class ReturnsFeature:
    """The bar's return, and how much returns have been moving lately.

    ``log_return``
        ``log(close / previous close)``.  The first bar has no previous close,
        so it is ``NaN``; so is a bar whose close is not a positive price.
    ``realized_vol``
        Standard deviation of ``log_return`` over the last :attr:`n_bars`
        bars, the row's own included.  It is per bar and not annualized: only
        time bars span equal amounts of time, so there is no one factor that
        would scale it to a year.

    Attributes
    ----------
    name : str
        Registered feature name.
    n_bars : int
        How many bars ``realized_vol`` looks back over.
    """

    name: str = "returns"
    n_bars: int = DEFAULT_N_BARS
    columns = ("log_return", "realized_vol")
    requires = frozenset({"close"})

    def __post_init__(self) -> None:
        # A standard deviation needs two returns to spread.
        _check_n_bars(self.name, self.n_bars, 2)

    def compute(self, frame: pd.DataFrame) -> dict[str, npt.ArrayLike]:
        """Return the log return per bar of *frame* and its trailing standard deviation."""
        close = frame["close"].to_numpy(dtype=float)
        previous = np.roll(close, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            log_return = np.where(
                (close > 0) & (previous > 0), np.log(close / previous), np.nan
            )
        # The roll wrapped the last close onto row 0, which has no previous
        # bar at all.
        log_return[0] = np.nan
        realized = pd.Series(log_return).rolling(self.n_bars, min_periods=2).std(ddof=1)
        return {"log_return": log_return, "realized_vol": realized}


class FlowFeature:
    """How much traded in the bar, and how one-sided it was.

    ``volume`` / ``turnover`` / ``n_trades``
        Size traded, price × size traded, and the number of trades.
    ``signed_volume``
        Buyer-initiated volume minus seller-initiated volume.
    ``trade_imbalance``
        ``signed_volume / volume`` — the signed share of the bar's volume,
        from ``-1`` (every trade a sell) to ``+1`` (every trade a buy).
    """

    name = "flow"
    columns = (
        "volume",
        "turnover",
        "n_trades",
        "signed_volume",
        "trade_imbalance",
    )
    requires = frozenset({"volume", "turnover", "n_trades", "signed_volume"})

    def compute(self, frame: pd.DataFrame) -> dict[str, npt.ArrayLike]:
        """Return the flow columns of *frame* and the imbalance they imply."""
        volume = frame["volume"].to_numpy(dtype=float)
        signed = frame["signed_volume"].to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            imbalance = np.where(volume > 0, signed / volume, np.nan)
        return {
            "volume": frame["volume"],
            "turnover": frame["turnover"],
            "n_trades": frame["n_trades"],
            "signed_volume": frame["signed_volume"],
            "trade_imbalance": imbalance,
        }


# These read the book as it stood at the bar's close, joined on from the
# depth summary.  Without one they are skipped.


class SpreadFeature:
    """What it cost to cross the book at the bar's close.

    ``spread``
        Best ask price minus best bid price, in the units of the depth summary.
    ``spread_bps``
        The same as a share of the mid-price, in basis points.
    """

    name = "spread"
    columns = ("spread", "spread_bps")
    requires = frozenset({"best_bid_price", "best_ask_price"})

    def compute(self, frame: pd.DataFrame) -> dict[str, npt.ArrayLike]:
        """Return the spread per bar of *frame*, in price units and in basis points."""
        bid = frame["best_bid_price"].to_numpy(dtype=float)
        ask = frame["best_ask_price"].to_numpy(dtype=float)
        spread = ask - bid
        mid = _mid_price(bid, ask)
        with np.errstate(invalid="ignore", divide="ignore"):
            in_bps = np.where(mid > 0, spread / mid * _BPS, np.nan)
        return {"spread": spread, "spread_bps": in_bps}


class MidPriceFeature:
    """The mid-price at the bar's close: the average of the two best prices."""

    name = "mid_price"
    columns = ("mid_price",)
    requires = frozenset({"best_bid_price", "best_ask_price"})

    def compute(self, frame: pd.DataFrame) -> dict[str, npt.ArrayLike]:
        """Return the plain mid-price per bar of *frame*."""
        return {
            "mid_price": _mid_price(frame["best_bid_price"], frame["best_ask_price"])
        }


class MicroPriceFeature:
    """The mid-price weighted by the size resting on the opposite side.

    ``micro_price``
        The size-weighted mid from :func:`~ob_analytics.depth.micro_price`.  It
        leans toward the side carrying the heavier opposite book, which is the
        direction price is more likely to move.
    ``micro_price_offset``
        ``micro_price - mid_price``: how far it leans, in price units.  This
        is the part a model wants — the micro-price itself tracks the mid so
        closely that the two say almost the same thing.
    """

    name = "micro_price"
    columns = ("micro_price", "micro_price_offset")
    requires = frozenset(
        {"best_bid_price", "best_bid_vol", "best_ask_price", "best_ask_vol"}
    )

    def compute(self, frame: pd.DataFrame) -> dict[str, npt.ArrayLike]:
        """Return the micro-price per bar of *frame* and its distance from the mid."""
        micro = micro_price(frame).to_numpy(dtype=float)
        mid = _mid_price(frame["best_bid_price"], frame["best_ask_price"])
        return {"micro_price": micro, "micro_price_offset": micro - mid}


@dataclass
class ImbalanceFeature:
    """The signed share of resting volume on the bid side.

    ``obi``
        Book imbalance at the touch — :func:`~ob_analytics.depth.book_imbalance`
        with ``levels=1``.
    ``obi_depth``
        The same measured over :attr:`levels`, so it reads the pressure
        behind the touch as well as on it.  The level count is clamped to the
        depth bins the depth summary actually carries, so a summary with fewer
        bins gives a shallower reading rather than an error.

    Attributes
    ----------
    name : str
        Registered feature name.
    levels : int
        Depth for ``obi_depth``, counted the way
        :func:`~ob_analytics.depth.book_imbalance` counts it: ``1`` is the
        touch alone and each further level adds one depth bin.
    """

    name: str = "imbalance"
    levels: int = 5
    columns = ("obi", "obi_depth")
    requires = frozenset({"best_bid_vol", "best_ask_vol"})

    def compute(self, frame: pd.DataFrame) -> dict[str, npt.ArrayLike]:
        """Return the touch imbalance per bar of *frame* and the deeper one."""
        levels = imbalance_levels(frame, self.levels)
        return {
            "obi": book_imbalance(frame, levels=1),
            "obi_depth": book_imbalance(frame, levels=levels),
        }


class DepthFeature:
    """How much size was resting at the bar's close.

    ``best_bid_vol`` / ``best_ask_vol``
        Size at the touch on each side.
    ``bid_depth`` / ``ask_depth``
        Size within every depth bin the depth summary carries — the innermost
        bin already includes the touch.  A depth summary with no depth bins
        reports the touch size, which is all the depth it knows about.
    """

    name = "depth"
    columns = (
        "best_bid_vol",
        "best_ask_vol",
        "bid_depth",
        "ask_depth",
    )
    requires = frozenset({"best_bid_vol", "best_ask_vol"})

    def compute(self, frame: pd.DataFrame) -> dict[str, npt.ArrayLike]:
        """Return the touch size and the measured depth on each side, per bar of *frame*."""
        return {
            "best_bid_vol": frame["best_bid_vol"],
            "best_ask_vol": frame["best_ask_vol"],
            "bid_depth": _side_depth(frame, "bid"),
            "ask_depth": _side_depth(frame, "ask"),
        }


def _side_depth(frame: pd.DataFrame, side: str) -> np.ndarray:
    """Total resting size on *side* across the depth bins, or at the touch."""
    bins = [b.column for b in depth_bins(frame.columns, side)]
    if not bins:
        return frame[f"best_{side}_vol"].to_numpy(dtype=float)
    return frame[bins].to_numpy(dtype=float).sum(axis=1)


# Both read a trailing window of bars.  They include the row they are on,
# which is past-only: a bar's own trades all happened before it closed.


@dataclass
class VpinFeature:
    """How one-sided the flow has been over the last :attr:`n_bars` bars.

    ``vpin``
        The mean of the absolute trade imbalance over the window.  It runs
        from ``0`` (every bar balanced) to ``1`` (every bar one-sided), and a
        high reading says the flow has been persistently directional, which is
        what a market maker is exposed to.

    Sampled on volume bars this is VPIN, the volume-synchronized probability
    of informed trading of Easley, López de Prado and O'Hara, whose buckets
    are equal amounts of traded volume.  On another rule it is the same
    measure read on that rule's clock.  Either way the imbalance is divided by
    the bar's own volume, so a bar that traded less is not read as a quieter
    one.

    The reading depends on how many trades a bar holds.  A bar of one or two
    trades is almost always all buying or all selling, so its imbalance is
    close to ``1`` whatever the flow is doing, and a window of such bars reads
    close to ``1`` too.  The original measure uses buckets of about a fiftieth
    of a day's volume, each holding many trades.  Choose bars that each hold
    many trades before reading this column as toxicity; ``n_trades`` in the
    same table shows how many each bar holds.

    :func:`~ob_analytics.flow_toxicity.vpin` computes VPIN without a
    bar table, and cuts its buckets slightly differently: a trade that
    straddles a bucket boundary is split between the two, where a volume bar
    keeps the trade whole and closes a little past its threshold.  The two
    readings agree only when the bars and the buckets are about the same size.

    Attributes
    ----------
    name : str
        Registered feature name.
    n_bars : int
        How many bars the mean covers — the bucket count of the original
        measure, which the paper puts at 50.
    columns : tuple of str
        The one column, named after :attr:`name`, so a second window
        registered under another name writes a column of its own rather than
        overwriting this one.
    """

    name: str = "vpin"
    n_bars: int = DEFAULT_N_BARS
    columns = ("vpin",)
    requires = frozenset({"volume", "signed_volume"})

    def __post_init__(self) -> None:
        _check_n_bars(self.name, self.n_bars, 1)
        self.columns = (self.name,)

    def compute(self, frame: pd.DataFrame) -> dict[str, npt.ArrayLike]:
        """Return the trailing mean absolute trade imbalance per bar of *frame*."""
        volume = frame["volume"].to_numpy(dtype=float)
        signed = frame["signed_volume"].to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            imbalance = np.where(volume > 0, np.abs(signed) / volume, np.nan)
        rolling = pd.Series(imbalance).rolling(self.n_bars, min_periods=1).mean()
        return {self.name: rolling}


@dataclass
class KyleLambdaFeature:
    """How far price moved per unit of net order flow, lately.

    ``kyle_lambda``
        The slope of ``close - open`` on ``signed_volume``, fitted over the
        last :attr:`n_bars` bars.  A high value says a given imbalance pushed
        the price a long way, which is a book that was expensive to trade
        against.  It is in the price units of the trades frame per unit of
        volume: on a pipeline result that is ticks per lot, so multiply by
        ``config.tick_size`` to read it in the quote currency.

    This is Kyle's λ, estimated on a trailing window rather than over a whole
    run.  :func:`~ob_analytics.flow_toxicity.kyle_lambda` fits the
    same regression once across every window of a run, and reports the
    t-statistic and R² that say whether the fit means anything; a rolling
    slope reports neither, so read it as a level that moves, not as a test.

    Attributes
    ----------
    name : str
        Registered feature name.
    n_bars : int
        How many bars each fit covers.
    min_bars : int
        The fewest bars that produce a slope.  Earlier rows are ``NaN``.
    columns : tuple of str
        The one column, named after :attr:`name`, so a second window
        registered under another name writes a column of its own rather than
        overwriting this one.
    """

    name: str = "kyle_lambda"
    n_bars: int = DEFAULT_N_BARS
    min_bars: int = 3
    columns = ("kyle_lambda",)
    requires = frozenset({"open", "close", "signed_volume"})

    def __post_init__(self) -> None:
        # A slope needs two bars to run through.
        _check_n_bars(self.name, self.n_bars, 2)
        self.columns = (self.name,)

    def compute(self, frame: pd.DataFrame) -> dict[str, npt.ArrayLike]:
        """Return the trailing regression slope per bar of *frame*."""
        flow = pd.Series(frame["signed_volume"].to_numpy(dtype=float))
        move = pd.Series(
            frame["close"].to_numpy(dtype=float) - frame["open"].to_numpy(dtype=float)
        )
        periods = min(self.min_bars, self.n_bars)
        window = flow.rolling(self.n_bars, min_periods=periods)
        covariance = window.cov(move)
        variance = window.var(ddof=1)
        # A window in which every bar carried the same net flow has no slope
        # to fit, rather than an infinite one.
        slope = covariance.where(variance > 0) / variance.where(variance > 0)
        return {self.name: slope}


for _feature in (
    PriceFeature(),
    ReturnsFeature(),
    FlowFeature(),
    SpreadFeature(),
    MidPriceFeature(),
    MicroPriceFeature(),
    ImbalanceFeature(),
    DepthFeature(),
    VpinFeature(),
    KyleLambdaFeature(),
):
    register_feature(_feature)


@dataclass(frozen=True)
class FeaturesResult:
    """Result of :func:`features`: the table and which features it holds.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per bar.  :func:`features` lists the columns.  Its ``attrs``
        carry ``bar_rule`` and ``bar_threshold``, the cut the rows were made
        on.
    features : tuple of str
        The names of the features measured, in the order their columns are
        written.
    skipped : tuple of str
        The names of the default features left out because the inputs do not
        carry what they read.

    The table has no contract in :data:`~ob_analytics.schemas.TABLES`, so
    :func:`~ob_analytics.display.display_result` does not convert it.  Its
    prices and sizes are in the units of the input tables: pass the tables of
    :meth:`~ob_analytics.pipeline.PipelineResult.display` to have them in the
    quote currency and the instrument's units.
    """

    table: pd.DataFrame
    features: tuple[str, ...]
    skipped: tuple[str, ...]


def features(
    trades: pd.DataFrame,
    depth_summary: pd.DataFrame | None = None,
    *,
    rule: str = "time",
    threshold: Any = None,
    target_bars: int = 50,
    include: Sequence[str] | None = None,
    sign_method: str | None = None,
) -> FeaturesResult:
    """Build a feature table from *trades* and the book in *depth_summary*.

    The trades are cut into bars by *rule* and *threshold* — the same cut
    :func:`~ob_analytics.bars.bars` makes from the same arguments — and each
    bar becomes one row.  Every registered feature that the inputs support
    then writes its columns onto that row.

    Parameters
    ----------
    trades : pandas.DataFrame
        Trades with at least ``timestamp``, ``price`` and ``volume`` — a
        pipeline result's ``trades`` frame, or any frame shaped like it.  A
        ``direction`` column (``"buy"`` / ``"sell"``, the taker's side) is used
        when present; otherwise the aggressor side is classified — see
        *sign_method*.
    depth_summary : pandas.DataFrame, optional
        The depth summary supplying the book columns: ``timestamp`` plus the
        touch (``best_bid_price``, ``best_bid_vol``, ``best_ask_price``,
        ``best_ask_vol``) and the depth bins, which the ``depth`` and
        ``imbalance`` features read.  A frame with the touch alone works too:
        those two features then measure the touch.  ``None`` (the default)
        leaves the book features out and measures the trades alone.
    rule : str, optional
        Registered bar rule deciding where the rows fall: ``"time"`` (the
        default), ``"tick"``, ``"volume"``, ``"dollar"`` or ``"imbalance"``.
        See :func:`~ob_analytics.bars.list_bar_rules`.
    threshold : optional
        How much of the rule's own quantity closes a bar, in the same units
        as :func:`~ob_analytics.bars.bars` takes it: a size in the
        instrument's own units and a turnover in the quote currency, on
        integer and display frames alike.  ``None`` (the default) asks the
        rule for a threshold that yields about *target_bars* rows.
    target_bars : int, optional
        How many rows the default threshold aims at.  Ignored when *threshold*
        is given.
    include : sequence of str, optional
        The features to measure, in the order their columns are written.
        ``None`` (the default) measures every registered feature the inputs
        support: the ten in :data:`DEFAULT_FEATURES` first, then any further
        registration, sorted by name.  A feature named here whose inputs are
        missing raises; one selected by default is skipped instead.
    sign_method : str or None, optional
        How to classify the aggressor side: ``None`` (the default) keeps a
        ``direction`` column if the trades have one and otherwise classifies,
        ``"tick"`` or ``"lee_ready"`` always classify.  See
        :func:`~ob_analytics.trade_sign.resolve_direction`.

    Returns
    -------
    FeaturesResult
        Its ``table`` has one row per bar, in time order.  The first three
        columns are
        :data:`INDEX_COLUMNS` — ``bar``, ``timestamp_start`` and
        ``timestamp`` — and the rest are the features' own, in the order they
        were measured.

        ``timestamp`` is the close of the bar, and the instant the whole row
        is stated as of: the trade columns hold what happened between
        ``timestamp_start`` and it, and the book columns hold the book as it
        stood at it.  Nothing later reaches the row, whichever rule cut the
        bars, so the table carries no look-ahead.

        A row with no readable quote behind it has no book to read, and a
        trailing window with too little history behind it has nothing to
        measure; both are ``NaN`` rather than a filled-in value.  Two quote
        states are not readable as a book and are skipped rather than taken at
        face value — an empty side, and a crossed one.  See
        :func:`~ob_analytics.depth.readable_quotes`.

        The table's ``attrs`` carry ``bar_rule`` and ``bar_threshold``, the
        cut the rows were made on.  The result's ``features`` names the
        features measured, and ``skipped`` the ones left out for want of
        their inputs.

    Raises
    ------
    ConfigError
        If required columns are missing, if the threshold does not suit the
        rule, if *include* is a bare string or names a feature twice, if a
        feature named in
        *include* cannot read what it needs, or if two features would write
        the same column.
        Also if *trades* is empty.
    UnknownNameError
        If *rule*, or a name in *include*, is not registered; the message
        names the registered names closest to it.

    Notes
    -----
    Prices and sizes pass through in the units they arrive in.  A pipeline
    result holds prices as whole ticks and sizes as whole lots, so ``spread``
    is in ticks and ``vwap`` is a tick count; ``spread_bps``, ``obi`` and
    ``trade_imbalance`` are ratios and do not depend on the unit.

    The table is features only.  A model also needs a target, and a target
    looks forward: build one from the table with a negative shift, which is
    the one place look-ahead belongs.

    No row reads data from after its own close, whatever the threshold.  The
    *choice* of threshold is another matter: left to default it is worked out
    from the whole trades frame, so where the boundaries fall depends on the
    whole capture.  Pass a threshold when the cut itself has to be something
    the rows could have been given at the time.

    Examples
    --------
    >>> from ob_analytics import Pipeline, features, sample_csv_path
    >>> result = Pipeline().run(sample_csv_path())  # doctest: +SKIP
    >>> table = features(  # doctest: +SKIP
    ...     result.trades, result.depth_summary, rule="volume", threshold=0.5
    ... ).table
    >>> table[["timestamp", "close", "spread_bps", "obi", "vpin"]]  # doctest: +SKIP
    """
    # Read the names before building any bars: a mistake in them is cheap to
    # report and should not wait on a pass over the trades.
    names = _selected_names(include)
    bar_table = bars(
        trades,
        rule=rule,
        threshold=threshold,
        target_bars=target_bars,
        sign_method=sign_method,
        quotes=depth_summary,
    )
    frame = bar_table.rename(columns={"timestamp_end": "timestamp"})
    if depth_summary is not None:
        frame = _join_book(frame, depth_summary)

    table = frame[list(INDEX_COLUMNS)].copy()
    measured: list[str] = []
    skipped: list[str] = []
    # Which feature wrote each column, so a clash names both sides.
    written: dict[str, str] = {}
    present = set(frame.columns)

    for name in names:
        feature = get_feature(name)
        missing = frozenset(feature.requires) - present
        if missing:
            if include is not None:
                raise ConfigError(
                    f"features: {name!r} reads {sorted(missing)}, which the "
                    f"inputs do not carry. Pass a depth summary, or leave "
                    f"{name!r} out of include."
                )
            skipped.append(name)
            logger.debug("Feature {!r} skipped: no {}", name, sorted(missing))
            continue
        for column, values in _measure(feature, frame).items():
            if column in table.columns:
                raise ConfigError(
                    f"features: {name!r} writes column {column!r}, which "
                    f"{written[column]!r} already wrote. Two features cannot "
                    f"share a column: register one under the other's name to "
                    f"replace it, or give it a column of its own."
                )
            table[column] = values
            written[column] = name
        measured.append(name)

    table.attrs["bar_rule"] = bar_table.attrs["bar_rule"]
    table.attrs["bar_threshold"] = bar_table.attrs["bar_threshold"]
    return FeaturesResult(table, tuple(measured), tuple(skipped))


def _selected_names(include: Sequence[str] | None) -> list[str]:
    """Return the feature names to measure, or say what is wrong with *include*."""
    if include is None:
        return _default_selection()
    # A string is a sequence of strings too, so without this check
    # include="spread" would be read as six features named by its letters.
    if isinstance(include, str):
        raise ConfigError(
            f"features: include takes a list of feature names, got the string "
            f"{include!r}. Write include=[{include!r}]."
        )
    names = list(include)
    # Names are matched case-insensitively, so "Spread" repeats "spread".
    seen: set[str] = set()
    repeated: list[str] = []
    for name in names:
        if name.lower() in seen:
            repeated.append(name)
        seen.add(name.lower())
    if repeated:
        raise ConfigError(
            f"features: include names {sorted(set(repeated))} more than once. "
            f"Each feature is measured once; list it once."
        )
    return names


def _default_selection() -> list[str]:
    """Return every registered feature: the shipped ones first, then the rest."""
    shipped = [name for name in DEFAULT_FEATURES if name in FEATURES]
    extra = sorted(set(list_features()) - set(shipped))
    return shipped + extra


def _measure(feature: Feature, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Run *feature* over *frame* and check it returned what it declared.

    The check is here rather than in each feature so that a feature of your
    own is held to the same contract as a built-in one, and a mistake in it is
    reported against the feature rather than surfacing later as a column of
    the wrong length.
    """
    produced = feature.compute(frame)
    declared = tuple(feature.columns)
    if set(produced) != set(declared):
        raise ConfigError(
            f"features: {feature.name!r} declares columns {sorted(declared)} "
            f"but returned {sorted(produced)}."
        )
    out: dict[str, np.ndarray] = {}
    for column in declared:
        values = np.asarray(produced[column])
        if values.shape != (len(frame),):
            raise ConfigError(
                f"features: {feature.name!r} returned {values.shape} values "
                f"for column {column!r} on {len(frame)} bars."
            )
        out[column] = values
    return out


def _join_book(frame: pd.DataFrame, depth_summary: pd.DataFrame) -> pd.DataFrame:
    """Attach the book as it stood at each bar's close.

    A backward as-of join: each bar takes the last *readable* quote published
    at or before it closed — see :func:`~ob_analytics.depth.readable_quotes`.
    A quote stamped at exactly that instant counts, because it is part of what
    had already happened when the bar ended.  A trade, by contrast, is read
    against the quote strictly before it
    (:func:`~ob_analytics.trade_sign.mid_before`): a bar's close is an
    instant, not an arrival.  A bar with no readable quote behind it gets
    ``NaN``, so "nothing to read yet" stays distinguishable from a real
    reading.
    """
    validate_columns(depth_summary, {"timestamp"}, "features(depth_summary)")
    # A bar column and a quote column of the same name would collide in the
    # join; the bar's own is the one the features were written against.
    keep = ["timestamp"] + [
        column
        for column in depth_summary.columns
        if column != "timestamp" and column not in frame.columns
    ]
    book = readable_quotes(depth_summary)[keep].sort_values("timestamp", kind="stable")
    # An unmatched row takes NaN, and a whole-number price column is widened
    # to hold it rather than filled with a zero that would read as a price.
    return pd.merge_asof(
        frame,
        book,
        on="timestamp",
        direction="backward",
        allow_exact_matches=True,
    )
