"""Public data-preparation API for ob-analytics visualizations.

Each function turns analysis frames (a :class:`~ob_analytics.pipeline.PipelineResult`'s
``events`` / ``trades`` / ``depth`` / ``depth_summary``, or an analytic result)
into the payload dict that :func:`ob_analytics.visualization.plot` renders.
Each is named after the plot concept it prepares, and takes ``level=`` by the
same rule as :func:`~ob_analytics.visualization.plot`: leave it out when the
concept is drawn at one level (or is level-less), and pass ``"L2"`` or
``"L3"`` when the concept is drawn at both::

    from ob_analytics.visualization import plot, prepare
    fig = plot("trade_tape", level="L2", **prepare.trade_tape(result.trades, level="L2"))

A concept drawn at both levels reads different tables at each: its function
takes the arguments of the face at the *level* given.  For the common case of
plotting straight from a pipeline result, prefer the one-liner
:func:`ob_analytics.visualization.plot_result`, which wires these up for you;
reach for this namespace when you need to pass custom keyword arguments to a
single face.

:func:`hidden_liquidity_overlay` is the one function here that prepares no
plot of its own: it returns the iceberg and hidden-trade frames that the
depth heatmap and the L3 order activity draw on top.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ob_analytics._utils import _UNSET
from ob_analytics.protocols import Level
from ob_analytics.visualization import _data
from ob_analytics.visualization._data import (
    prepare_amihud_data as amihud,
    prepare_bars_data as bars,
    prepare_book_replay_data as book_replay,
    prepare_book_shape_data as book_shape,
    prepare_book_signals_data as book_signals,
    prepare_book_snapshot_data as book_snapshot,
    prepare_cost_to_trade_data as cost_to_trade,
    prepare_cumulative_signed_volume_data as cumulative_signed_volume,
    prepare_depth_bands_data as depth_bands,
    prepare_depth_chart_data as depth_chart,
    prepare_depth_heatmap_data as depth_heatmap,
    prepare_events_histogram_data as events_histogram,
    prepare_hidden_executions_data as hidden_executions,
    prepare_hidden_liquidity_overlay as hidden_liquidity_overlay,
    prepare_kyle_lambda_data as kyle_lambda,
    prepare_l1_ticker_data as l1_ticker,
    prepare_mid_response_data as mid_response,
    prepare_order_lifetime_data as order_lifetime,
    prepare_order_outcome_data as order_outcome,
    prepare_price_view_data as price_view,
    prepare_queue_position_data as queue_position,
    prepare_roll_spread_data as roll_spread,
    prepare_spread_data as spread,
    prepare_time_of_day_data as time_of_day,
    prepare_time_series_data as time_series,
    prepare_trade_imbalance_by_window_data as trade_imbalance_by_window,
    prepare_trade_imbalance_data as trade_imbalance,
    prepare_trade_size_data as trade_size,
    prepare_trading_halts_data as trading_halts,
    prepare_transaction_costs_data as transaction_costs,
    prepare_volume_profile_data as volume_profile,
    prepare_vpin_data as vpin,
)


def _face(
    concept: str,
    level: Level | str | None,
    faces: dict[Level | None, Callable[..., dict[str, Any]]],
) -> Callable[..., dict[str, Any]]:
    """The prepare function of *concept*'s face at *level*."""
    return faces[_data.resolve_level(concept, level)]


def trade_tape(
    *args: Any, level: Level | str | None = _UNSET, **kwargs: Any
) -> dict[str, Any]:
    """Prepare the trade tape.  ``level`` is required.

    L2: ``trades``, and optionally ``spread``, ``start_time``,
    ``end_time`` and ``time_bins``.  Draws the trade price as a step line.

    L3: ``events`` and ``trades``, and optionally ``spread``,
    ``start_time``, ``end_time``, ``price_from``, ``price_to`` and
    ``time_bins``.  Draws each trade at the end of a
    bar that shows how long the maker order had rested.
    """
    faces = {
        Level.L2: _data.prepare_trade_tape_l2_data,
        Level.L3: _data.prepare_trade_tape_l3_data,
    }
    return _face("trade_tape", level, faces)(*args, **kwargs)


def order_activity(
    *args: Any, level: Level | str | None = _UNSET, **kwargs: Any
) -> dict[str, Any]:
    """Prepare the order activity map.  ``level`` is required.

    L2: ``depth``, and optionally ``start_time``, ``end_time``,
    ``price_from``, ``price_to``, ``volume_from``, ``volume_to``,
    ``time_bins`` and ``price_bins``.  Draws the number of times the price
    levels changed size, counted in each cell of time and price.

    L3: ``events``, and optionally ``start_time``, ``end_time``,
    ``price_from``, ``price_to``, ``time_bins``,
    ``marker_threshold``, ``lifecycles`` (``order_lifecycles(events)``,
    when the caller already has it) and the three frames of
    :func:`hidden_liquidity_overlay`.  Draws each order as one span from
    placement to its end.
    """
    faces = {
        Level.L2: _data.prepare_order_activity_l2_data,
        Level.L3: _data.prepare_order_activity_l3_data,
    }
    return _face("order_activity", level, faces)(*args, **kwargs)


def cancellations(
    *args: Any, level: Level | str | None = _UNSET, **kwargs: Any
) -> dict[str, Any]:
    """Prepare the cancellations plot, an L3 plot.

    ``events``, and optionally ``start_time``, ``end_time``,
    ``age_floor_s``, ``tick_size``, ``distance_cap_bps``, ``bins`` (about
    how many cells lie along each axis) and ``lifecycles``
    (``order_lifecycles(events)``, when the caller already has it).
    Counts the cancelled orders by how long each rested and how far from
    the touch it sat.

    ``level`` may be left out, since the plot is drawn at L3 only; ``"L3"``
    is the one value it takes, and ``None`` or ``"L2"`` raises
    ``ConfigError``.
    """
    faces = {Level.L3: _data.prepare_cancellations_l3_data}
    return _face("cancellations", level, faces)(*args, **kwargs)


def data_quality(
    *args: Any, level: Level | str | None = _UNSET, **kwargs: Any
) -> dict[str, Any]:
    """Prepare the data quality lanes.  ``level`` is required.

    Both levels take ``summary``, a
    :class:`~ob_analytics.quality.DataQualitySummary`, and optionally
    ``start_time`` and ``end_time``.  Pass ``result.audit()`` at L3.  At L2,
    pass the audit of a price-level run, or of the depth table alone.
    Draws when the book was crossed, when orders were stale and where the
    venue's sequence broke, on one time axis.
    """
    faces = {
        Level.L2: _data.prepare_data_quality_data,
        Level.L3: _data.prepare_data_quality_data,
    }
    return _face("data_quality", level, faces)(*args, **kwargs)


def event_rate(
    *args: Any, level: Level | str | None = _UNSET, **kwargs: Any
) -> dict[str, Any]:
    """Prepare the event rate.  ``level`` is required.

    L2: ``depth``, and optionally ``start_time``, ``end_time``,
    ``time_bins`` and ``events`` (the per-order events the depth table was
    built from, so the changes at the capture's opening and closing
    instants are left out).  Draws how many times a second the price levels
    gained or lost size.

    L3: ``events``, and optionally ``start_time``, ``end_time`` and
    ``time_bins``.  Draws how many orders were created, changed and deleted
    each second.
    """
    faces = {
        Level.L2: _data.prepare_event_rate_l2_data,
        Level.L3: _data.prepare_event_rate_l3_data,
    }
    return _face("event_rate", level, faces)(*args, **kwargs)


def liquidity_at_touch(
    *args: Any, level: Level | str | None = _UNSET, **kwargs: Any
) -> dict[str, Any]:
    """Prepare the liquidity at the touch.  ``level`` is required.

    L2: ``depth_summary``, and optionally ``start_time``, ``end_time``,
    ``events`` and ``time_bins``.  Draws the resting size at the best bid
    and ask, with a strip of the events beneath when ``events`` is given.

    L3: ``events``, and optionally ``side``, ``n_time``, ``start_time``,
    ``end_time``, ``max_ranks`` and ``both_sides`` (also prepare the other
    side, for a second panel).  Draws the touch queue, each cell coloured
    by the age of the order at that place in the queue.
    """
    faces = {
        Level.L2: _data.prepare_liquidity_at_touch_l2_data,
        Level.L3: _data.prepare_liquidity_at_touch_l3_data,
    }
    return _face("liquidity_at_touch", level, faces)(*args, **kwargs)


__all__ = [
    "amihud",
    "bars",
    "book_replay",
    "book_shape",
    "book_signals",
    "book_snapshot",
    "cancellations",
    "cost_to_trade",
    "cumulative_signed_volume",
    "data_quality",
    "depth_bands",
    "depth_chart",
    "depth_heatmap",
    "event_rate",
    "events_histogram",
    "hidden_executions",
    "hidden_liquidity_overlay",
    "kyle_lambda",
    "l1_ticker",
    "liquidity_at_touch",
    "mid_response",
    "order_activity",
    "order_lifetime",
    "order_outcome",
    "price_view",
    "queue_position",
    "roll_spread",
    "spread",
    "time_of_day",
    "time_series",
    "trade_imbalance",
    "trade_imbalance_by_window",
    "trade_size",
    "trade_tape",
    "trading_halts",
    "transaction_costs",
    "volume_profile",
    "vpin",
]
