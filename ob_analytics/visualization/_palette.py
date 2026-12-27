"""The colours every rendering backend draws with.

:class:`Palette` is the single source of truth for plot colours.  A
:class:`~ob_analytics.visualization.PlotTheme` carries one, and the
matplotlib, plotly, and bokeh renderers read every colour from it, so one
concept looks the same in each backend and a theme recolours all of them.

Three categorical vocabularies, each with colours of its own, so a plot that
shows two of them at once can tell them apart:

* **Side** (resting order's side): bid / ask — book snapshot, depth chart,
  cancellations, best-quote lines.
* **Aggressor** (taker side of an execution): buy / sell — trade tape, trade
  markers, and trade imbalance.
* **Fate** (order lifecycle outcome): the competing-risks split filled /
  partial / cancelled.

The rest are neutral marks (price and reference lines, zero rules, labels)
and the accent colours of the analytics faces.

Every colour that draws a mark has a contrast of 3 to 1 or more against a
white background.  The one exception is ``hidden_trade``, a yellow that is
always drawn with a dark edge.

The side and aggressor hues were checked under Machado-matrix simulation of
deuteranopia and protanopia: every pair of bid, ask, buy and sell keeps a
normalized RGB distance of 0.20 or more.  Buy and sell differ in lightness
as well as hue, so they also survive grayscale.  ``adr/0015`` records the
numbers and what was traded off.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Palette:
    """Named plot colours, shared by every rendering backend.

    Every field is a hex colour string.  Override single fields with
    :func:`dataclasses.replace` or by passing them to the constructor::

        Palette(bid="#1f77b4", ask="#d62728")

    Attributes
    ----------
    bid, ask : str
        Side of a resting order (Okabe–Ito blue / vermillion).
    buy, sell : str
        Aggressor side of an execution: buyer-initiated (lifts the ask) and
        seller-initiated (hits the bid).  Bluish green and dark magenta: not
        the side colours, so a sell is not read as an ask.
    filled, partial, cancelled : str
        Order-outcome fate: fully executed / partly executed with the
        remainder removed / removed without any execution.  Indigo, pink
        and brown: not the aggressor colours, so a filled order is not read
        as a buy, and a brown dark enough that a reader with a red-green
        colour deficiency does not read a cancelled order as an ask.
    hidden_trade : str
        A trade that printed inside the visible spread, against an order the
        book did not show.
    price_line : str
        The main price line (trade price, microprice) and dark markers.
    reference_line : str
        Secondary reference marks: the mid line, dotted guides, "created"
        markers, and "no data" messages.
    rule : str
        Zero lines, the book's mid rule, and axis edges.
    label : str
        Annotation text.
    spread_fill : str
        The band between best bid and best ask.
    neutral : str
        Points with no side (for example hidden executions of unknown
        direction).
    series : str
        A single unclassified data series (time series, VPIN buckets,
        Kyle's-lambda scatter).
    emphasis : str
        A summary drawn over a series: rolling average, fitted line, halt
        span.
    threshold : str
        A threshold line.
    secondary_axis : str
        A series on a secondary y-axis, and that axis's labels.
    imbalance : str
        The order book imbalance line.
    effective_spread, realized_spread : str
        The two transaction-cost series.
    """

    # Side (bid / ask) — Okabe–Ito blue / vermillion
    bid: str = "#0072B2"
    ask: str = "#D55E00"

    # Aggressor (taker side) — bluish green / dark magenta
    buy: str = "#009E73"
    sell: str = "#8E0152"

    filled: str = "#332288"
    partial: str = "#CC79A7"
    cancelled: str = "#5C4505"

    # Hidden liquidity overlay (depth heatmap / order activity map). Icebergs
    # take their side colour from bid/ask.
    hidden_trade: str = "#F0E442"  # Okabe–Ito yellow

    price_line: str = "#222222"
    reference_line: str = "#888888"
    rule: str = "#444444"
    label: str = "#555555"
    spread_fill: str = "#80868B"
    neutral: str = "#7f8c8d"

    series: str = "#2E86C1"
    emphasis: str = "#e74c3c"
    threshold: str = "#B9770E"
    secondary_axis: str = "#9A7D0A"
    imbalance: str = "#6d28d9"
    effective_spread: str = "#0072B2"
    realized_spread: str = "#CC79A7"


DEFAULT_PALETTE: Palette = Palette()
"""The palette every built-in theme starts from: a :class:`Palette` with
each role at its default colour.  Pass a changed copy as the ``palette`` of a
:class:`~ob_analytics.visualization.PlotTheme` to recolour a plot."""


#: How opaque a suspected iceberg's chain is drawn, by the detector's
#: confidence in it: the surer the detection, the more solid the line.
ICEBERG_CONFIDENCE_OPACITY: dict[str, float] = {"low": 0.35, "medium": 0.6, "high": 0.9}

SEQUENTIAL_RAMP = (
    "#c6dbef",
    "#9ecae1",
    "#6baed6",
    "#4292c6",
    "#2171b5",
    "#08519c",
    "#08306b",
)
"""The colours of a count or an age on a heat map, lowest value first.

The ramp is the ColorBrewer "Blues" ramp without its two palest steps.  Its
lowest colour is a blue a reader can tell from a white background, so a cell
with the smallest value does not look like a cell with no value.
"""


def sequential_colorscale() -> list[list[float | str]]:
    """:data:`SEQUENTIAL_RAMP` as ``[position, colour]`` pairs from 0 to 1."""
    last = len(SEQUENTIAL_RAMP) - 1
    return [[i / last, colour] for i, colour in enumerate(SEQUENTIAL_RAMP)]


_UNKNOWN_CONFIDENCE_OPACITY = 0.5


def iceberg_opacity(confidence: object) -> float:
    """The opacity every backend draws an iceberg chain at, by *confidence*."""
    return ICEBERG_CONFIDENCE_OPACITY.get(str(confidence), _UNKNOWN_CONFIDENCE_OPACITY)
