"""Limit order book analytics and visualization.

Load order events, attach trades (from ``trades.csv`` or embedded
executions), classify order types, compute depth metrics, and visualize
market microstructure.

Quick start::

    from ob_analytics import Pipeline, sample_csv_path

    result = Pipeline().run(sample_csv_path())

The package exposes two layers:

* **High-level**: :class:`Pipeline` runs the full processing
  sequence (load → trades → classify → depth → metrics)
  with sensible defaults.  When called without arguments it defaults
  to the Bitstamp format (orders + companion ``trades.csv``).
* **Low-level**: Individual classes and functions for step-by-step control.

Each data source is one :class:`Source` in the source registry
(:func:`list_sources`, :func:`get_source`).  These ship with the package:

- ``bitstamp``: Bitstamp order and trade CSVs, and live capture from
  Bitstamp (:class:`BitstampSource`).
- ``lobster``: LOBSTER message and order-book files
  (:class:`LobsterSource`).
- ``databento``: Databento DBN market-by-order files
  (:class:`DatabentoSource`).  It needs the ``databento`` extra.
- ``depth_csv``: price-level (L2) depth CSVs, as a live capture writes them
  (:class:`DepthCsvSource`).
- ``ccxt`` and ``cryptofeed``: live capture through the ccxt and cryptofeed
  libraries (:mod:`ob_analytics.live`).  They need the ``ccxt`` and
  ``cryptofeed`` extras.
- ``kraken``: live capture of Kraken's order-level (L3) feed.  It needs the
  ``live`` extra, and a Kraken API key.
- ``kalshi``: live capture of a Kalshi market's price-level (L2) book.  It
  needs the ``kalshi`` extra, and a Kalshi API key.

:mod:`~ob_analytics.synth` generates a synthetic session with no input file,
and :mod:`~ob_analytics.datasets` holds small toy books for examples.

All processing stages are pluggable via :mod:`~ob_analytics.protocols`; a whole
new data source registers via :func:`~ob_analytics.sources.register_source`, and
a measurement of your own via :func:`~ob_analytics.metrics.register_metric`,
which is what makes it run from a result and draw as a plot.  :func:`bars`
resamples the trade stream into OHLCV rows, by the clock or by traded
activity, and takes a rule of your own through
:func:`~ob_analytics.bars.register_bar_rule`.

:mod:`~ob_analytics.cost` measures what trading cost: :func:`transaction_costs`
splits a taker's effective spread into the part the liquidity provider kept and
the part the market moved, and :func:`amihud` / :func:`roll_spread` read
liquidity from the trade prices alone.

:func:`detect_icebergs` and :func:`hidden_trades` find liquidity the visible
book did not show: the refills of an iceberg order, and trades that printed
inside the visible spread.

:func:`features` puts those measurements side by side: one row per bar, one
column per microstructure feature, each row stated as of the bar's close and so
free of look-ahead.  A column of your own registers via
:func:`~ob_analytics.features.register_feature`.
"""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from loguru import logger

from ob_analytics.analytics import mid_response, time_of_day_profile
from ob_analytics.bars import (
    bars,
    get_bar_rule,
    list_bar_rules,
    load_bar_rule_plugins,
    register_bar_rule,
    volume_profile,
)
from ob_analytics.bitstamp import BitstampSource
from ob_analytics.book import (
    BookSnapshot,
    fill_rate_by_distance,
    order_book,
    order_lifecycles,
    outcomes_by_lifetime,
)
from ob_analytics.config import (
    Credential,
    InstrumentGrid,
    PipelineConfig,
    SourceSettings,
)
from ob_analytics.cost import (
    CostSummary,
    amihud,
    cost_summary,
    roll_spread,
    transaction_costs,
)
from ob_analytics.data import (
    OutputTables,
    ParquetWriter,
    list_writers,
    load_data,
    load_result,
    load_writer_plugins,
    register_writer,
    save_data,
)
from ob_analytics.databento import DatabentoSettings, DatabentoSource
from ob_analytics.datasets import (
    ToyOrder,
    match_toy_orders,
    toy_events,
    toy_l2_depth,
    toy_l2_trades,
    toy_orders,
    toy_trades,
)
from ob_analytics.depth_csv import DepthCsvSettings, DepthCsvSource
from ob_analytics.display import display_result
from ob_analytics.exceptions import ConfigError, ObAnalyticsError, UnknownNameError
from ob_analytics.features import (
    FeaturesResult,
    features,
    get_feature,
    list_features,
    load_feature_plugins,
    register_feature,
)
from ob_analytics.flow_toxicity import (
    KyleLambdaResult,
    VpinResult,
    cumulative_signed_volume,
    kyle_lambda,
    trade_imbalance,
    trade_imbalance_by_window,
    vpin,
    vpin_bucket_volume,
)
from ob_analytics.hidden_liquidity import (
    HiddenTradesResult,
    IcebergResult,
    detect_icebergs,
    hidden_trades,
    iceberg_slices,
)
from ob_analytics.interop import (
    HftbacktestWriter,
    NautilusWriter,
    to_hftbacktest_array,
    to_nautilus_deltas,
)
from ob_analytics.live import LiveSource
from ob_analytics.lobster import LobsterSource
from ob_analytics.metrics import (
    get_metric,
    list_metrics,
    load_metric_plugins,
    register_metric,
)
from ob_analytics.pipeline import Pipeline, PipelineResult
from ob_analytics.protocols import (
    BarRule,
    Clocks,
    DataWriter,
    DepthLoader,
    EventLoader,
    Feature,
    FeedDeclarations,
    FeedType,
    Level,
    Metric,
    Needs,
    OfflineSource,
    RunContext,
    SequenceKind,
    Source,
    SupportsComputeDepth,
    SupportsRequiredContext,
    SupportsWriter,
    TradeAttribution,
    TradeOrder,
    TradeReader,
    WriteTarget,
)
from ob_analytics.quality import (
    BookDifference,
    DataQualitySummary,
    QualityCheck,
    Severity,
    data_quality_summary,
    detect_sequence_gaps,
    detect_stale_orders,
)
from ob_analytics.queue import queue_positions, queue_waits
from ob_analytics.schemas import (
    SYMBOL_COLUMN,
    VENUE_COLUMN,
    group_by_instrument,
)
from ob_analytics.sources import (
    get_source,
    list_sources,
    load_source_plugins,
    register_source,
)
from ob_analytics.trade_sign import (
    bulk_volume_classification,
    classify_trade_sign,
    lee_ready,
    tick_rule,
)

load_source_plugins()
load_metric_plugins()
load_bar_rule_plugins()
load_feature_plugins()
load_writer_plugins()

logger.disable("ob_analytics")

try:
    __version__ = version("ob-analytics")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0+unknown"


def sample_data_dir() -> Path:
    """Return the directory holding the bundled Bitstamp sample.

    The directory contains ``orders.csv.gz`` (gzip-compressed; pandas reads it
    transparently), ``trades.csv``, and a ``meta.json`` describing the live
    capture.  :meth:`Pipeline.run` takes the orders file, not this directory:
    pass it :func:`sample_csv_path`, and it finds the companion ``trades.csv``
    beside that file.  :meth:`BitstampTradeReader.load` takes either the
    directory or the orders file as its ``path``.
    """
    return Path(__file__).parent / "_sample_data"


def sample_csv_path() -> Path:
    """Return the path to the bundled Bitstamp sample ``orders.csv.gz``.

    The orders capture ships gzip-compressed (~23 MB -> ~2.9 MB) so it does not
    bloat installs; :func:`pandas.read_csv` decompresses it transparently.  The
    companion ``trades.csv`` in the same directory is required for
    :class:`Pipeline` runs.
    """
    return sample_data_dir() / "orders.csv.gz"


__all__ = [
    "SYMBOL_COLUMN",
    "VENUE_COLUMN",
    "BarRule",
    "BitstampSource",
    "BookDifference",
    "BookSnapshot",
    "Clocks",
    "ConfigError",
    "CostSummary",
    "Credential",
    "DataQualitySummary",
    "DataWriter",
    "DatabentoSettings",
    "DatabentoSource",
    "DepthCsvSettings",
    "DepthCsvSource",
    "DepthLoader",
    "EventLoader",
    "Feature",
    "FeaturesResult",
    "FeedDeclarations",
    "FeedType",
    "HftbacktestWriter",
    "HiddenTradesResult",
    "IcebergResult",
    "InstrumentGrid",
    "KyleLambdaResult",
    "Level",
    "LiveSource",
    "LobsterSource",
    "Metric",
    "NautilusWriter",
    "Needs",
    "ObAnalyticsError",
    "OfflineSource",
    "OutputTables",
    "ParquetWriter",
    "Pipeline",
    "PipelineConfig",
    "PipelineResult",
    "QualityCheck",
    "RunContext",
    "SequenceKind",
    "Severity",
    "Source",
    "SourceSettings",
    "SupportsComputeDepth",
    "SupportsRequiredContext",
    "SupportsWriter",
    "ToyOrder",
    "TradeAttribution",
    "TradeOrder",
    "TradeReader",
    "UnknownNameError",
    "VpinResult",
    "WriteTarget",
    "__version__",
    "amihud",
    "bars",
    "bulk_volume_classification",
    "classify_trade_sign",
    "cost_summary",
    "cumulative_signed_volume",
    "data_quality_summary",
    "detect_icebergs",
    "detect_sequence_gaps",
    "detect_stale_orders",
    "display_result",
    "features",
    "fill_rate_by_distance",
    "get_bar_rule",
    "get_feature",
    "get_metric",
    "get_source",
    "group_by_instrument",
    "hidden_trades",
    "iceberg_slices",
    "kyle_lambda",
    "lee_ready",
    "list_bar_rules",
    "list_features",
    "list_metrics",
    "list_sources",
    "list_writers",
    "load_bar_rule_plugins",
    "load_data",
    "load_feature_plugins",
    "load_metric_plugins",
    "load_result",
    "load_source_plugins",
    "load_writer_plugins",
    "match_toy_orders",
    "mid_response",
    "order_book",
    "order_lifecycles",
    "outcomes_by_lifetime",
    "queue_positions",
    "queue_waits",
    "register_bar_rule",
    "register_feature",
    "register_metric",
    "register_source",
    "register_writer",
    "roll_spread",
    "sample_csv_path",
    "sample_data_dir",
    "save_data",
    "tick_rule",
    "time_of_day_profile",
    "to_hftbacktest_array",
    "to_nautilus_deltas",
    "toy_events",
    "toy_l2_depth",
    "toy_l2_trades",
    "toy_orders",
    "toy_trades",
    "trade_imbalance",
    "trade_imbalance_by_window",
    "transaction_costs",
    "volume_profile",
    "vpin",
    "vpin_bucket_volume",
]
