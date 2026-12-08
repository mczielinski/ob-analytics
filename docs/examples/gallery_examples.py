"""Example specs for the docs gallery.

Each entry in :data:`GALLERY` is one figure: a slug, a title, a category,
a one-line caption, and a ``render(result)`` function that returns a
Matplotlib figure. ``scripts/build_gallery.py`` executes each, saves the
image, and shows the function's source as the copy-pasteable recipe — so
every gallery figure is produced by exactly the code displayed beneath it.
The functions deliberately import what they need at the top of their body
so each reads as a standalone snippet.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ob_analytics import flow_toxicity
from ob_analytics.book import order_book
from ob_analytics.cost import transaction_costs
from ob_analytics.depth import get_spread
from ob_analytics.visualization import busiest_window, plot, prepare


@dataclass(frozen=True)
class Example:
    name: str
    title: str
    category: str
    caption: str
    render: Callable[[Any], Any]


# ── Book structure ───────────────────────────────────────────────────


def depth_heatmap(result):
    """Resting volume at each price level over time."""
    start, end = busiest_window(result.trades)
    return plot(
        "depth_heatmap",
        level="L2",
        **prepare.depth_heatmap(
            result.depth,
            spread=get_spread(result.depth_summary),
            trades=result.trades,
            col_bias=0.4,
            start_time=start,
            end_time=end,
        ),
    )


def book_snapshot(result):
    """The bid/ask book at a single timestamp, one bar per resting order (L3)."""
    tp = result.events["timestamp"].iloc[0] + pd.Timedelta(minutes=10)
    snap = order_book(result.events, at=tp)
    return plot("book_snapshot", level="L3", **prepare.book_snapshot(snap, level="L3"))


def depth_chart(result):
    """Cumulative resting volume by price, bids left, asks right."""
    tp = result.events["timestamp"].iloc[0] + pd.Timedelta(minutes=10)
    snap = order_book(result.events, at=tp)
    return plot("depth_chart", level="L2", **prepare.book_snapshot(snap, level="L2"))


# ── Trades ───────────────────────────────────────────────────────────


def trade_tape(result):
    """Executions plotted against the mid price, marked by aggressor side."""
    start, end = busiest_window(result.trades)
    return plot(
        "trade_tape",
        level="L2",
        **prepare.trade_tape(
            result.trades,
            spread=get_spread(result.depth_summary),
            start_time=start,
            end_time=end,
            level="L2",
        ),
    )


def trade_size(result):
    """How many trades fell in each size range, buys above and sells below."""
    return plot("trade_size", level="L2", **prepare.trade_size(result.trades))


def volume_profile(result):
    """The size traded in each price range, buys and sells stacked."""
    return plot("volume_profile", level="L2", **prepare.volume_profile(result.trades))


def cumulative_signed_volume(result):
    """The running sum of buy volume minus sell volume over the session."""
    return plot(
        "cumulative_signed_volume",
        level="L2",
        **prepare.cumulative_signed_volume(result.trades),
    )


def mid_response(result):
    """How far the mid price moved after buys and after sells, on average."""
    return plot(
        "mid_response",
        **prepare.mid_response(result.trades, result.depth_summary),
    )


# ── Liquidity ────────────────────────────────────────────────────────


def spread(result):
    """The quoted spread over the session, with its range in each window."""
    return plot("spread", level="L2", **prepare.spread(result.depth_summary))


def cost_to_trade(result):
    """The cost of buying and of selling one large trade at once, through the session."""
    return plot(
        "cost_to_trade",
        level="L2",
        **prepare.cost_to_trade(result.depth, trades=result.trades),
    )


def depth_bands(result):
    """Cumulative resting volume in basis-point bands from the touch."""
    start, end = busiest_window(result.trades)
    return plot(
        "depth_bands",
        level="L2",
        **prepare.depth_bands(result.depth_summary, start_time=start, end_time=end),
    )


def book_shape(result):
    """The average resting volume at each distance from the touch."""
    return plot("book_shape", level="L2", **prepare.book_shape(result.depth_summary))


def liquidity_at_touch(result):
    """Resting volume at the best bid and ask over time."""
    start, end = busiest_window(result.trades)
    return plot(
        "liquidity_at_touch",
        level="L2",
        **prepare.liquidity_at_touch(
            result.depth_summary, start_time=start, end_time=end, level="L2"
        ),
    )


# ── Order lifecycles (L3) ────────────────────────────────────────────


def order_outcome(result):
    """The share of orders that filled, by how far from the touch they were placed."""
    return plot("order_outcome", level="L3", **prepare.order_outcome(result.events))


def queue_position(result):
    """How long orders at the touch waited, by the rank they joined the queue at."""
    return plot("queue_position", level="L3", **prepare.queue_position(result.events))


def order_lifetime(result):
    """How long orders lived, for those that filled and those cancelled."""
    return plot("order_lifetime", level="L3", **prepare.order_lifetime(result.events))


def event_rate(result):
    """How many order events arrived each second, by kind."""
    return plot(
        "event_rate", level="L3", **prepare.event_rate(result.events, level="L3")
    )


def cancellations(result):
    """Cancellations by age and distance from the touch."""
    return plot(
        "cancellations", level="L3", **prepare.cancellations(result.events, level="L3")
    )


# ── Flow toxicity ────────────────────────────────────────────────────


def vpin(result):
    """Volume-synchronised probability of informed trading over the session."""
    # Twenty buckets over the session, averaged ten at a time: the default
    # 50-bucket window would never fill on a 30-minute sample.
    # The trades store whole lots; lot_size turns their total into BTC.
    total = result.trades["volume"].sum() * result.config.lot_size
    v = flow_toxicity.vpin(result.trades, bucket_volume=total / 20, n_buckets=10)
    return plot("vpin", **prepare.vpin(v, threshold=0.7))


def kyle_lambda(result):
    """Price impact per unit of signed order flow."""
    # A short regression window gives more points, so the scatter reads as a
    # cloud around the fit rather than a bare line.
    return plot(
        "kyle_lambda",
        **prepare.kyle_lambda(flow_toxicity.kyle_lambda(result.trades, window="1min")),
    )


def flow_imbalance(result):
    """Net buy-minus-sell volume per minute, with the trade tape above."""
    # The registered metric draws the last trade price of each window in the
    # quote currency; trade_imbalance(result.trades) is the same table.
    return result.plot("trade_imbalance", window="1min")


# ── Transaction cost ─────────────────────────────────────────────────


def cost_decomposition(result):
    """What the taker paid, split into what the maker kept and what moved."""
    costs = transaction_costs(result.trades, result.depth_summary, horizon="5s")
    return plot("transaction_costs", **prepare.transaction_costs(costs, window="1min"))


# ── Data quality ─────────────────────────────────────────────────────


def data_quality(result):
    """When the book was crossed, orders were stale and the sequence broke."""
    return plot(
        "data_quality", level="L3", **prepare.data_quality(result.audit(), level="L3")
    )


GALLERY: list[Example] = [
    Example(
        "depth_heatmap",
        "Depth heatmap",
        "The book",
        "Resting volume at each price level over time.",
        depth_heatmap,
    ),
    Example(
        "book_snapshot",
        "Book snapshot (L3)",
        "The book",
        "The bid/ask book at a single timestamp, one bar per resting order.",
        book_snapshot,
    ),
    Example(
        "depth_chart",
        "Depth chart",
        "The book",
        "Cumulative resting volume by price, bids left, asks right.",
        depth_chart,
    ),
    Example(
        "trade_tape",
        "Trade tape",
        "Trades",
        "Executions against the mid price, marked by aggressor side.",
        trade_tape,
    ),
    Example(
        "trade_size",
        "Trade size",
        "Trades",
        "How many trades fell in each size range, buys above and sells below.",
        trade_size,
    ),
    Example(
        "volume_profile",
        "Volume profile",
        "Trades",
        "The size traded in each price range, buys and sells stacked.",
        volume_profile,
    ),
    Example(
        "cumulative_signed_volume",
        "Cumulative signed volume",
        "Trades",
        "The running sum of buy volume minus sell volume.",
        cumulative_signed_volume,
    ),
    Example(
        "mid_response",
        "Mid response",
        "Trades",
        "The mean move of the mid price after buys and after sells.",
        mid_response,
    ),
    Example(
        "depth_bands",
        "Depth bands",
        "Liquidity",
        "Cumulative resting volume in basis-point bands from the touch.",
        depth_bands,
    ),
    Example(
        "book_shape",
        "Book shape",
        "Liquidity",
        "The average resting volume at each distance from the touch.",
        book_shape,
    ),
    Example(
        "liquidity_at_touch",
        "Liquidity at touch",
        "Liquidity",
        "Resting volume at the best bid and ask over time.",
        liquidity_at_touch,
    ),
    Example(
        "spread",
        "Spread",
        "Liquidity",
        "The quoted spread over time, with its range in each window.",
        spread,
    ),
    Example(
        "cost_to_trade",
        "Cost to trade",
        "Liquidity",
        "The cost of buying and of selling one large trade at once, over time.",
        cost_to_trade,
    ),
    Example(
        "order_outcome",
        "Order outcomes (L3)",
        "Order lifecycles",
        "The share of orders that filled, by distance from the touch at placement.",
        order_outcome,
    ),
    Example(
        "queue_position",
        "Queue position (L3)",
        "Order lifecycles",
        "How long orders at the touch waited, by the rank they joined at.",
        queue_position,
    ),
    Example(
        "order_lifetime",
        "Order lifetime (L3)",
        "Order lifecycles",
        "How long orders lived, for those that filled and those cancelled.",
        order_lifetime,
    ),
    Example(
        "event_rate",
        "Event rate (L3)",
        "Order lifecycles",
        "How many order events arrived each second, by kind.",
        event_rate,
    ),
    Example(
        "cancellations",
        "Cancellations (L3)",
        "Order lifecycles",
        "Cancellations by age and distance from the touch.",
        cancellations,
    ),
    Example(
        "vpin",
        "VPIN",
        "Flow toxicity",
        "Volume-synchronised probability of informed trading.",
        vpin,
    ),
    Example(
        "kyle_lambda",
        "Kyle's lambda",
        "Flow toxicity",
        "Price impact per unit of signed order flow.",
        kyle_lambda,
    ),
    Example(
        "flow_imbalance",
        "Trade imbalance",
        "Flow toxicity",
        "Net buy-minus-sell volume per minute.",
        flow_imbalance,
    ),
    Example(
        "cost_decomposition",
        "Transaction costs",
        "Transaction cost",
        "The effective spread split into realized spread and price impact.",
        cost_decomposition,
    ),
    Example(
        "data_quality",
        "Data quality (L3)",
        "Data quality",
        "When the book was crossed, orders were stale and the sequence broke.",
        data_quality,
    ),
]
