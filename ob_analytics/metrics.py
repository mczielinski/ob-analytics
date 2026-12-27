"""The metric registry and its plug-in discovery.

A metric measures a finished run and draws as a level-less plot.  Every metric
registers itself here under a name, the way sources register with ``SOURCES``
and plot backends with ``RENDERERS``.

Third-party metrics ship in their own package and are found through the
``ob_analytics.metrics`` entry-point group — :func:`load_metric_plugins`
discovers and registers them with no edit to this core.

A registered value is a :class:`~ob_analytics.protocols.Metric` *instance*, not
a class: a metric carries no per-run construction, so the object registered is
the object called.

Nine metrics ship with the package and are registered on import:

* ``"l1_ticker"`` — the Level 1 quote: best bid, best ask and last trade.
* ``"book_signals"`` — mid, micro-price and order-book imbalance
  (:func:`~ob_analytics.depth.book_signals`).
* ``"vpin"`` — VPIN (:func:`~ob_analytics.flow_toxicity.vpin`).
* ``"kyle_lambda"`` — Kyle's λ
  (:func:`~ob_analytics.flow_toxicity.kyle_lambda`).
* ``"trade_imbalance"`` — trade imbalance per window
  (:func:`~ob_analytics.flow_toxicity.trade_imbalance`).
* ``"trade_imbalance_by_window"`` — trade imbalance over several windows
  (:func:`~ob_analytics.flow_toxicity.trade_imbalance_by_window`).
* ``"transaction_costs"`` — effective and realized spread and price impact
  per trade (:func:`~ob_analytics.cost.transaction_costs`).
* ``"amihud"`` — Amihud illiquidity (:func:`~ob_analytics.cost.amihud`).
* ``"roll_spread"`` — Roll's implied spread
  (:func:`~ob_analytics.cost.roll_spread`).

Each uses the defaults of the function it wraps, and the run's own
``depth_summary`` wherever that function takes quotes.  Each returns what that
function returns: a table, or for ``"vpin"`` and ``"kyle_lambda"`` the
function's result object (see :class:`~ob_analytics.protocols.Metric`).  Pass
that function's settings as keyword arguments to change them, for example
``result.metric("vpin", n_buckets=20)`` or
``result.plot("vpin", n_buckets=20, threshold=0.8)``.

Units.  Every metric reports in the instrument's own units — prices in the
quote currency and sizes in BTC, shares or contracts — and so does every
function it wraps, whether it is given a run's integer ticks and lots or
display prices and sizes.  ``result.metric(name)``, ``result.plot(name)`` and
the bare function therefore give the same numbers.  A size setting is in the
instrument's own units too, so ``bucket_volume=0.5`` means 0.5 BTC in all
three.
"""

from __future__ import annotations

from importlib.metadata import EntryPoint
from typing import Any, Literal

import pandas as pd

from ob_analytics._registry import Registry, load_plugins
from ob_analytics._utils import price_scale, size_scale
from ob_analytics.cost import amihud, roll_spread, transaction_costs
from ob_analytics.depth import _quoted, book_signals, get_spread, imbalance_levels
from ob_analytics.flow_toxicity import (
    TRADE_IMBALANCE_WINDOWS,
    KyleLambdaResult,
    VpinResult,
    _trade_imbalance_windows,
    kyle_lambda,
    trade_imbalance_by_window,
    vpin,
)
from ob_analytics.protocols import Metric, Needs
from ob_analytics.schemas import DEPTH_SUMMARY, SIZE

__all__ = [
    "AmihudMetric",
    "BookSignalsMetric",
    "KyleLambdaMetric",
    "L1TickerMetric",
    "RollSpreadMetric",
    "TradeImbalanceByWindowMetric",
    "TradeImbalanceMetric",
    "TransactionCostsMetric",
    "VpinMetric",
    "applicable_metrics",
    "get_metric",
    "list_metrics",
    "load_metric_plugins",
    "register_metric",
]

#: The entry-point group a third-party package advertises a metric under, e.g.
#: ``[project.entry-points."ob_analytics.metrics"]`` with ``amihud =
#: my_pkg.amihud:AmihudMetric``.
ENTRY_POINT_GROUP = "ob_analytics.metrics"

#: The members of the :class:`~ob_analytics.protocols.Metric` protocol, named
#: in the error for a metric that lacks one.
_METRIC_MEMBERS = ("name", "title", "needs", "compute", "prepare")

METRICS: Registry[str, Metric] = Registry("metric")


def register_metric(metric: Metric) -> None:
    """Register *metric* under its own :attr:`~ob_analytics.protocols.Metric.name`.

    Case-insensitive; overwriting an existing registration is allowed (handy
    for tests and for a plug-in that intentionally shadows a built-in).

    Raises
    ------
    TypeError
        If *metric* lacks a member of the
        :class:`~ob_analytics.protocols.Metric` protocol, such as ``needs``,
        or its ``needs`` is not a :class:`~ob_analytics.protocols.Needs`.
        Checked here, so one incomplete plug-in fails when it loads instead
        of breaking every metric a run computes.
    """
    if not isinstance(metric, Metric):
        missing = [m for m in _METRIC_MEMBERS if not hasattr(metric, m)]
        raise TypeError(
            f"{type(metric).__name__} is not a Metric: it lacks "
            f"{', '.join(missing)}. A metric has {', '.join(_METRIC_MEMBERS)}."
        )
    if not isinstance(metric.needs, Needs):
        needs = metric.needs
        if isinstance(needs, str):
            tables: tuple[Any, ...] = (needs,)
        elif isinstance(needs, (tuple, list)):
            tables = tuple(needs)
        elif isinstance(needs, (set, frozenset)):
            tables = tuple(sorted(needs, key=str))
        else:
            tables = ("trades",)
        levels = (
            " A metric has no levels: one that reads per-order events declares "
            'Needs(("events",)) and is skipped on an L2 run.'
            if hasattr(metric, "levels")
            else ""
        )
        raise TypeError(
            f"{type(metric).__name__}.needs is {metric.needs!r}, not a Needs. "
            f"Declare the tables as needs = Needs({tables!r}).{levels}"
        )
    METRICS.register(metric.name, metric)


def list_metrics() -> list[str]:
    """Return a sorted list of registered metric names."""
    return METRICS.list()


def get_metric(name: str) -> Metric:
    """Return the metric registered under *name* (case-insensitive).

    Raises
    ------
    UnknownNameError
        If no metric is registered under *name*; the message names
        the registered names closest to it.
    """
    return METRICS.get(name)


def applicable_metrics(result: Any) -> list[Metric]:
    """Return the registered metrics that apply to *result*, by name.

    A metric applies when *result* has what its
    :attr:`~ob_analytics.protocols.Metric.needs` declares (see
    :meth:`~ob_analytics.protocols.Needs.unmet`).
    """
    found = (METRICS.get(name) for name in METRICS.list())
    return [metric for metric in found if metric.needs.unmet(result) is None]


def _register_entry_point(ep: EntryPoint) -> str:
    metric = ep.load()()
    register_metric(metric)
    return metric.name


def load_metric_plugins(*, force: bool = False) -> list[str]:
    """Discover and register metrics advertised via entry points.

    Scans the :data:`ENTRY_POINT_GROUP` entry-point group; each entry's value
    is loaded to a :class:`~ob_analytics.protocols.Metric` class, instantiated
    with no arguments, and registered under its own ``name``.  This is what
    lets a metric live in a separate installable package without editing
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


# Each one wraps a function a user can also call directly.  compute() takes
# that function's settings as keyword arguments, and prepare() takes the
# display settings, so plot_result can send each override to the right one.
# The payload builders are imported inside prepare(): importing the
# visualization package loads matplotlib, which a run that only computes
# metrics does not need.


def _in_units(
    frame: pd.DataFrame,
    units_of: pd.DataFrame,
    prices: tuple[str, ...],
    sizes: tuple[str, ...],
    context: str,
) -> pd.DataFrame:
    """Return *frame* with its *prices* and *sizes* columns in the instrument's units.

    The scales are read from *units_of*, the frame the columns were taken
    from: its ``best_bid_price`` for prices and ``best_bid_vol`` for sizes,
    so a column derived from them (a mid, a depth bin) is scaled as they are.
    A float frame is already in those units and is returned unchanged in
    value.
    """
    price = price_scale(units_of, context, "best_bid_price")
    size = size_scale(units_of, context, "best_bid_vol")
    columns = {c: price for c in prices if c in frame.columns}
    columns.update({c: size for c in sizes if c in frame.columns})
    return frame.assign(
        **{c: frame[c].to_numpy(dtype=float) / scale for c, scale in columns.items()}
    )


class L1TickerMetric:
    """The Level 1 quote: best bid, best ask and last trade through the run.

    The table has one row each time the touch or the last trade changes.  Its
    face draws the three prices over time, or, given ``at=``, the quote card
    for that instant (see
    :func:`~ob_analytics.visualization._data.prepare_l1_ticker_data`).
    """

    name = "l1_ticker"
    title = "Level 1 Quote (best bid, best ask, last trade)"
    needs = Needs(("depth_summary",))

    def compute(self, result: Any) -> pd.DataFrame:
        """Return ``timestamp``, the touch prices and sizes, and the last trade.

        They are read from the depth summary and the trades of *result*.
        Columns: ``timestamp``, ``best_bid_price``, ``best_bid_vol``,
        ``best_ask_price``, ``best_ask_vol``, ``last_price``, ``last_volume``,
        prices in the quote currency and sizes in the instrument's units.
        Each row carries every value forward from the rows before it, so a
        row is the whole quote at that time.  ``last_price`` is ``NaN`` before
        the first trade, and a side with no orders has a ``NaN`` price and
        size (the depth summary writes ``0`` there), read with the same test
        as :func:`~ob_analytics.depth.readable_quotes`.  The other side is
        still shown.  The last row is at the last time of the depth summary,
        so the table runs to the end of the book and not only to the last
        change of the quote.
        """
        quotes = _in_units(
            get_spread(result.depth_summary),
            result.depth_summary,
            ("best_bid_price", "best_ask_price"),
            ("best_bid_vol", "best_ask_vol"),
            "l1_ticker",
        )
        trades = result.trades
        last = pd.DataFrame(
            {
                "timestamp": trades["timestamp"],
                "last_price": trades["price"].to_numpy(dtype=float)
                / price_scale(trades, "l1_ticker"),
                "last_volume": trades["volume"].to_numpy(dtype=float)
                / size_scale(trades, "l1_ticker"),
            }
        )
        closing = result.depth_summary[["timestamp"]].tail(1)
        if (
            not quotes.empty
            and not (closing["timestamp"] > quotes["timestamp"].max()).all()
        ):
            closing = closing.iloc[:0]
        frame = pd.concat([quotes, last, closing], ignore_index=True)
        frame = frame.sort_values("timestamp", kind="stable").ffill()
        # After the fill, so an empty side is carried forward as empty rather
        # than filled from the quote before it.
        for side in ("bid", "ask"):
            empty = ~_quoted(frame[f"best_{side}_price"])
            frame.loc[empty, [f"best_{side}_price", f"best_{side}_vol"]] = float("nan")
        return frame.reset_index(drop=True)

    def prepare(self, frame: pd.DataFrame, **options: Any) -> dict[str, Any]:
        """Payload for the face, from *frame*, the table :meth:`compute` returned.

        *options* are those of ``prepare_l1_ticker_data``.
        """
        from ob_analytics.visualization._data import prepare_l1_ticker_data

        return prepare_l1_ticker_data(frame, **options)


class VpinMetric:
    """VPIN, from :func:`~ob_analytics.flow_toxicity.vpin`.

    :meth:`compute` returns the :class:`~ob_analytics.flow_toxicity.VpinResult`
    that ``vpin`` returns: the per-bucket table, the bucket size, how the size
    was chosen and the diagnostics.
    """

    name = "vpin"
    title = "VPIN"
    needs = Needs(("trades",))

    def compute(
        self,
        result: Any,
        *,
        bucket_volume: float | Literal["fit"] | None = None,
        n_buckets: int = 50,
        sign_method: str | None = None,
    ) -> VpinResult:
        """Return ``vpin``'s result for *result*; the settings are ``vpin``'s.

        *bucket_volume* is in the instrument's own units, as
        ``vpin`` takes it, or ``"fit"`` to size it to the capture.
        *n_buckets* and *sign_method* are passed on as they are.
        """
        return vpin(
            result.trades,
            bucket_volume=bucket_volume,
            n_buckets=n_buckets,
            sign_method=sign_method,
            quotes=result.depth_summary,
        )

    def prepare(
        self,
        fit: VpinResult,
        *,
        threshold: float = 0.7,
        min_trades: int | None = None,
    ) -> dict[str, Any]:
        """Payload for the face, from *fit*; *threshold* is the alert line.

        *min_trades* is the fewest trades the median bucket must hold for
        the face to draw, counted as taker orders when the table has
        ``n_takers``; ``None`` uses ``prepare_vpin_data``'s default.
        """
        from ob_analytics.visualization._data import prepare_vpin_data

        if min_trades is None:
            return prepare_vpin_data(fit, threshold=threshold)
        return prepare_vpin_data(fit, threshold=threshold, min_trades=min_trades)


class KyleLambdaMetric:
    """Kyle's λ, from :func:`~ob_analytics.flow_toxicity.kyle_lambda`.

    :meth:`compute` returns the
    :class:`~ob_analytics.flow_toxicity.KyleLambdaResult` that ``kyle_lambda``
    returns: the fit, its confidence interval, the diagnostics and the
    per-window regression table.
    """

    name = "kyle_lambda"
    title = "Kyle's Lambda"
    needs = Needs(("trades",))

    def compute(
        self,
        result: Any,
        *,
        window: str = "5min",
        sign_method: str | None = None,
        n_boot: int = 1000,
        ci_level: float = 0.95,
        seed: int | None = 0,
    ) -> KyleLambdaResult:
        """Return ``kyle_lambda``'s result for *result*.

        *window*, *sign_method*, *n_boot*, *ci_level* and *seed* are
        ``kyle_lambda``'s settings, passed on as they are.
        """
        return kyle_lambda(
            result.trades,
            window=window,
            sign_method=sign_method,
            quotes=result.depth_summary,
            n_boot=n_boot,
            ci_level=ci_level,
            seed=seed,
        )

    def prepare(self, fit: KyleLambdaResult) -> dict[str, Any]:
        """Payload for the regression scatter, from *fit*."""
        from ob_analytics.visualization._data import prepare_kyle_lambda_data

        return prepare_kyle_lambda_data(fit)


class TradeImbalanceMetric:
    """Trade imbalance, from :func:`~ob_analytics.flow_toxicity.trade_imbalance`.

    The table adds ``last_price``, the last trade price in each window in the
    quote currency, which the face draws as a price line behind the bars.
    """

    name = "trade_imbalance"
    title = "Trade Imbalance"
    needs = Needs(("trades",))

    def compute(
        self,
        result: Any,
        *,
        window: str = "1min",
        sign_method: str | None = None,
    ) -> pd.DataFrame:
        """Return the per-window table for *result*.

        *window* and *sign_method* are ``trade_imbalance``'s settings.
        """
        # The same time bars that cut the windows give each one's last price;
        # the bars keep the trades' units, so the price is converted here.
        trades = result.trades
        frame, windows = _trade_imbalance_windows(
            trades, window, sign_method, result.depth_summary
        )
        close = windows["close"].to_numpy(dtype=float)
        return frame.assign(last_price=close / price_scale(trades, "trade_imbalance"))

    def prepare(
        self, frame: pd.DataFrame, *, min_trades: int | None = None
    ) -> dict[str, Any]:
        """Payload for the bars of *frame*, with the window prices as the price line.

        *min_trades* is the fewest trades a window must hold to be drawn,
        counted as taker orders when the table has ``n_takers``; ``None``
        uses ``prepare_trade_imbalance_data``'s default.
        """
        from ob_analytics.visualization._data import prepare_trade_imbalance_data

        prices = frame[["timestamp", "last_price"]].rename(
            columns={"last_price": "price"}
        )
        if min_trades is None:
            return prepare_trade_imbalance_data(frame, trades=prices)
        return prepare_trade_imbalance_data(frame, trades=prices, min_trades=min_trades)


class TradeImbalanceByWindowMetric:
    """Trade imbalance over several windows, from :func:`~ob_analytics.flow_toxicity.trade_imbalance_by_window`."""

    name = "trade_imbalance_by_window"
    title = "Trade Imbalance by Window"
    needs = Needs(("trades",))

    def compute(
        self,
        result: Any,
        *,
        windows: tuple[str, ...] = TRADE_IMBALANCE_WINDOWS,
        grid: str = "5s",
        sign_method: str | None = None,
        min_trades: int | None = None,
    ) -> pd.DataFrame:
        """Return the grid table for *result*.

        *windows*, *grid* and *sign_method* are
        ``trade_imbalance_by_window``'s settings.

        *min_trades* is the fewest trades (taker orders when the trades name
        them) a window must hold to have a value; ``None`` uses the floor of
        the other trade cards, ``MIN_TRADES`` (10).
        """
        if min_trades is None:
            from ob_analytics.visualization._data import MIN_TRADES

            min_trades = MIN_TRADES
        return trade_imbalance_by_window(
            result.trades,
            windows=windows,
            grid=grid,
            sign_method=sign_method,
            quotes=result.depth_summary,
            min_trades=min_trades,
        )

    def prepare(
        self,
        frame: pd.DataFrame,
        *,
        start_time: pd.Timestamp | None = None,
        end_time: pd.Timestamp | None = None,
    ) -> dict[str, Any]:
        """Payload for the horizon graph of *frame*, for the steps from *start_time* to *end_time*."""
        from ob_analytics.visualization._data import (
            prepare_trade_imbalance_by_window_grid_data,
        )

        return prepare_trade_imbalance_by_window_grid_data(
            frame, start_time=start_time, end_time=end_time
        )


class BookSignalsMetric:
    """Mid, micro-price and order-book imbalance, from :func:`~ob_analytics.depth.book_signals`.

    The table is the run's ``depth_summary`` with the signal columns added,
    prices in the quote currency and sizes in the instrument's units.  Its
    face draws the micro-price against the mid over an imbalance strip.
    """

    name = "book_signals"
    title = "Book Signals (micro-price & OBI)"
    needs = Needs(("depth_summary",))

    def compute(self, result: Any, *, levels: int = 5) -> pd.DataFrame:
        """Return the summary with ``mid_price``, ``micro_price``, ``obi`` and ``obi_depth``.

        The summary is the ``depth_summary`` of *result*.

        *levels* is ``book_signals``'s: the depth of ``obi_depth``.  The
        level count used, after clamping to the bins present, is in
        ``attrs["levels"]``.
        """
        summary = result.depth_summary
        signals = book_signals(summary, levels=levels)
        frame = _in_units(
            signals,
            summary,
            ("best_bid_price", "best_ask_price", "mid_price", "micro_price"),
            DEPTH_SUMMARY.columns_of(signals.columns, SIZE),
            "book_signals",
        )
        frame.attrs["levels"] = imbalance_levels(summary, levels)
        return frame

    def prepare(
        self,
        frame: pd.DataFrame,
        *,
        start_time: pd.Timestamp | None = None,
        end_time: pd.Timestamp | None = None,
    ) -> dict[str, Any]:
        """Payload for the face, for the rows of *frame* from *start_time* to *end_time*."""
        from ob_analytics.visualization._data import prepare_book_signals_data

        return prepare_book_signals_data(
            frame,
            levels=frame.attrs.get("levels", 5),
            start_time=start_time,
            end_time=end_time,
        )


class TransactionCostsMetric:
    """Per-trade costs, from :func:`~ob_analytics.cost.transaction_costs`.

    Measured against the run's own ``depth_summary``.  The face draws the
    effective and realized spread in basis points, averaged over windows.
    """

    name = "transaction_costs"
    title = "Transaction Costs (effective, realized, impact)"
    needs = Needs(("trades",))

    def compute(
        self,
        result: Any,
        *,
        horizon: str = "1min",
        sign_method: str | None = None,
    ) -> pd.DataFrame:
        """Return the per-trade cost table for *result*.

        *horizon* and *sign_method* are ``transaction_costs``'s settings.
        """
        return transaction_costs(
            result.trades,
            result.depth_summary,
            horizon=horizon,
            sign_method=sign_method,
        )

    def prepare(self, frame: pd.DataFrame, *, window: str = "1min") -> dict[str, Any]:
        """Payload for the face, from *frame*; *window* is the span the lines average over."""
        from ob_analytics.visualization._data import prepare_transaction_costs_data

        return prepare_transaction_costs_data(frame, window=window)


class AmihudMetric:
    """Amihud illiquidity, from :func:`~ob_analytics.cost.amihud`."""

    name = "amihud"
    title = "Amihud Illiquidity"
    needs = Needs(("trades",))

    def compute(self, result: Any, *, window: str | None = None) -> pd.DataFrame:
        """Return the per-window table for *result*; *window* is ``amihud``'s."""
        return amihud(result.trades, window=window)

    def prepare(self, frame: pd.DataFrame) -> dict[str, Any]:
        """Payload for the face, from *frame*: one point per window."""
        from ob_analytics.visualization._data import prepare_amihud_data

        return prepare_amihud_data(frame)


class RollSpreadMetric:
    """Roll's implied spread, from :func:`~ob_analytics.cost.roll_spread`."""

    name = "roll_spread"
    title = "Roll Spread"
    needs = Needs(("trades",))

    def compute(self, result: Any, *, window: str | None = None) -> pd.DataFrame:
        """Return the per-window table for *result*; *window* is ``roll_spread``'s."""
        return roll_spread(result.trades, window=window)

    def prepare(self, frame: pd.DataFrame) -> dict[str, Any]:
        """Payload for the face, from *frame*: one point per window."""
        from ob_analytics.visualization._data import prepare_roll_spread_data

        return prepare_roll_spread_data(frame)


for _metric in (
    L1TickerMetric(),
    BookSignalsMetric(),
    VpinMetric(),
    KyleLambdaMetric(),
    TradeImbalanceMetric(),
    TradeImbalanceByWindowMetric(),
    TransactionCostsMetric(),
    AmihudMetric(),
    RollSpreadMetric(),
):
    register_metric(_metric)
