"""Plot data for the trade-flow and cost measures.

VPIN, trade imbalance, Kyle's lambda, transaction costs, the cost to trade, the
Amihud measure and the Roll spread.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ob_analytics._utils import (
    _UNSET,
    size_scale,
)
from ob_analytics.cost import transaction_costs_by_window
from ob_analytics.exceptions import ConfigError
from ob_analytics.flow_toxicity import (
    KYLE_MIN_WINDOWS,
    TRADE_IMBALANCE_WINDOWS,
    KyleLambdaResult,
    VpinResult,
    trade_imbalance_by_window,
)
from ob_analytics.protocols import Level
from ob_analytics.schemas import validate_columns
from ob_analytics.visualization._data_common import (
    _SPREAD_WINDOWS,
    MIN_TRADES,
    _default_start_end,
    _duration_text,
    _plain_number,
    _trade_count,
    padded_range,
    resolve_level,
    wide_tick_note,
)
from ob_analytics.visualization._labels import (
    clock_reading,
    format_number,
    price_label,
    time_zone,
)
from ob_analytics.visualization._thinning import (
    SERIES_BINS,
    Thinned,
    break_at_gaps,
    long_gaps,
    thin_points,
)


def prepare_vpin_data(
    vpin_result: VpinResult,
    threshold: float = 0.7,
    *,
    min_trades: int = MIN_TRADES,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare data for a VPIN time-series chart.

    *vpin_result* is what :func:`~ob_analytics.flow_toxicity.vpin` returns.
    Each bucket is drawn as a bar from its ``timestamp_start`` to its
    ``timestamp_end``, so a bar is as wide as the time the bucket took to
    fill and no two bars overlap.  A bucket that filled in a single instant
    has no width, so it is drawn as a thin line.  ``rolling`` is the rolling
    average as a line with a point at each bucket's end, broken where the
    gap between two buckets is much longer than usual
    (:func:`_vpin_rolling_line`).  ``threshold_label`` names
    the *threshold* line in the legend.  The payload's ``note`` says how to
    read the bars and the line, and, when ``bucket_volume="fit"`` sized the
    buckets from the total volume, how big they are.  The gallery shows it
    under the card.

    When the median bucket holds fewer than *min_trades* trades (the
    ``n_trades`` column of :func:`~ob_analytics.flow_toxicity.vpin`), the
    payload's ``too_few`` says so and the face draws that message in place
    of the chart.  Otherwise ``too_few`` is empty.  When the table has an
    ``n_takers`` column, the floor counts taker orders instead of trades,
    and the message says so.

    Parameters
    ----------
    vpin_result : VpinResult
        What :func:`~ob_analytics.flow_toxicity.vpin` returns.
    threshold : float, optional
        Where the alert line is drawn, 0.7 by default.
    min_trades : int, optional
        The fewest trades the median bucket must hold for the chart to be
        drawn, 10 by default.
    level : None, optional
        This plot is level-less: leave it out, or pass ``None``.  ``"L2"`` or
        ``"L3"`` raises ``ConfigError``.
    """
    resolve_level("vpin", level)
    vpin_df = vpin_result.table
    too_few = ""
    count = _trade_count(vpin_df)
    if not vpin_df.empty and count is not None:
        column, one, what = count
        per_bucket = float(vpin_df[column].median())
        if per_bucket < min_trades:
            held = one if per_bucket == 1 else what
            too_few = (
                f"Too few {what} to draw.\nA bucket holds about {per_bucket:g} "
                f"{held}; the chart needs at least {min_trades}."
            )
    reading = (
        f"Each bar spans the time its bucket took to fill. The dashed line at "
        f"{threshold:g} is a rule-of-thumb alert level, not a statistical test."
    )
    if not vpin_df.empty:
        vpin_df, across = _vpin_without_pauses(vpin_df)
        if across:
            held = "bucket spans" if across == 1 else "buckets span"
            reading += (
                f" {across} {held} a long pause in trading, as while a market "
                "is closed, and each is drawn as a thin line at the time it "
                "filled."
            )
        instant = int((vpin_df["timestamp_end"] == vpin_df["timestamp_start"]).sum())
        instant -= across
        if instant:
            held = "bucket" if instant == 1 else "buckets"
            reading += (
                f" {instant} {held} filled in a single instant and are drawn as "
                "thin lines; buckets that end at the same instant are drawn on "
                "top of each other."
            )
    return {
        "vpin_df": vpin_df,
        "rolling": _vpin_rolling_line(vpin_df),
        "threshold": threshold,
        "threshold_label": f"Alert level {threshold:g} (rule of thumb)",
        "note": " ".join(filter(None, (_vpin_note(vpin_result), reading))),
        "too_few": too_few,
    }


def _vpin_without_pauses(vpin_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """*vpin_df* with each bucket that spans a long pause given no width.

    A bucket that was filling when trading stopped ends after it starts
    again, so its bar would cover the whole pause, as if the market had
    traded through it.  Such a bucket takes much longer than usual to fill
    (:func:`long_gaps` on the starts and ends of the buckets).  Its start is
    moved to its end, and the face draws a bucket with no width as a thin
    line.  Returns the table and the number of buckets changed.
    """
    starts, ends = vpin_df["timestamp_start"], vpin_df["timestamp_end"]
    pauses = long_gaps(pd.concat([starts, ends], ignore_index=True))
    across = pd.Series(False, index=vpin_df.index)
    for pause_start, pause_end in pauses:
        across |= (starts <= pause_start) & (ends >= pause_end) & (ends > starts)
    if not across.any():
        return vpin_df, 0
    return vpin_df.assign(timestamp_start=starts.where(~across, ends)), int(
        across.sum()
    )


def _vpin_rolling_line(vpin_df: pd.DataFrame) -> pd.DataFrame | None:
    """The rolling VPIN as a line: ``timestamp`` (a bucket's end) and ``vpin_avg``.

    The line breaks where the gap between the ends of two buckets is much
    longer than usual (:func:`break_at_gaps`).  ``None`` when the table has
    no ``vpin_avg`` column.
    """
    if "vpin_avg" not in vpin_df.columns:
        return None
    line = vpin_df[["timestamp_end", "vpin_avg"]].rename(
        columns={"timestamp_end": "timestamp"}
    )
    return break_at_gaps(line.sort_values("timestamp", kind="stable"))


def _vpin_note(vpin_result: VpinResult) -> str:
    """Say how ``bucket_volume="fit"`` sized the buckets, or return ``""``."""
    rule = vpin_result.bucket_volume_rule
    if not rule.startswith("total/"):
        return ""
    divisor = rule.removeprefix("total/")
    size = vpin_result.bucket_volume
    n_buckets = vpin_result.n_buckets
    return (
        f"Each bucket holds {format_number(size)} of volume: the capture's total ÷ "
        f"{divisor}. The usual size, a day's volume ÷ 50, fills fewer than "
        f"{n_buckets} buckets on this capture."
    )


def prepare_transaction_costs_data(
    costs: pd.DataFrame,
    *,
    window: str = "1min",
    min_trades: int = MIN_TRADES,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Prepare the transaction-cost decomposition for plotting.

    The face shows where a taker's cost went: the effective spread is the
    whole of it, the realized spread is the part the liquidity provider kept,
    and the gap between the two lines is the price impact.  Because they add
    up row by row, drawing them as two lines makes the third readable as the
    band between them, with no third line to follow.

    Per-trade costs are far too noisy to read directly, so they are averaged
    onto *window* by :func:`~ob_analytics.cost.transaction_costs_by_window`,
    weighted by trade size the same way
    :func:`~ob_analytics.cost.cost_summary` weights the session figure.  The
    raw per-trade effective spread is passed through as well, for a faint
    scatter behind the lines that shows the spread of what was averaged.

    Parameters
    ----------
    costs : pandas.DataFrame
        A :func:`~ob_analytics.cost.transaction_costs` frame.
    window : str, optional
        Length of the averaging window, a fixed duration such as ``"1min"``;
        windows count from the Unix epoch.  Default ``"1min"``.
    min_trades : int, optional
        The fewest trades a window must hold for its average to be drawn.
        A window of fewer is a gap in the lines, and ``notice`` says how
        many windows were left out.  When no window holds enough,
        ``too_few`` says so and the face draws that message in place of the
        chart.  Default :data:`MIN_TRADES`.  The cost table names no taker
        orders, so this floor counts trades.
    level : Level or str or None, optional
        The level of the face.  The plot has no level, so leave it out or
        pass ``None``; ``"L2"`` or ``"L3"`` raises ``ConfigError``.
    time_bins : int or None, optional
        The scatter keeps one trade per spot of the screen, in a plot
        *time_bins* columns wide (:func:`thin_points`).  ``None`` keeps every
        trade.

    Returns
    -------
    dict
        ``times`` / ``effective`` / ``realized`` / ``impact`` (the windowed
        series, in basis points, as steps: each window holds its value from
        its start to its end, and a ``NaN`` point breaks the steps where a
        window is missing), ``trade_times`` / ``trade_effective`` (the
        raw per-trade scatter), ``horizon`` (the realized-spread horizon
        the costs were measured at, for the title), ``y_range`` (the two
        averaged series and zero, with a margin) and ``thinned`` (how many
        trades the scatter kept).  ``impact`` is carried for
        a backend that wants to draw it outright; the two shipped faces read
        it off the chart as the band between the other two lines.  ``notice``
        and ``too_few`` are as *min_trades* says; ``notice`` also gives the
        median effective spread in price when it is large in basis points
        (:func:`_cost_in_price`).
    """
    resolve_level("transaction_costs", level)
    binned = transaction_costs_by_window(costs, window=window)
    thin = binned["n_trades"].to_numpy() < min_trades
    notice, too_few = "", ""
    if len(binned) and thin.all():
        too_few = (
            f"Too few trades to draw.\nNo {window} window holds {min_trades} "
            "trades; a longer window holds more."
        )
    elif thin.any():
        notice = (
            f"{int(thin.sum())} of {len(binned)} windows left out: fewer than "
            f"{min_trades} trades each"
        )
    steps = _window_steps(
        binned[~thin],
        pd.Timedelta(window),
        ("effective_spread_bps", "realized_spread_bps", "price_impact_bps"),
    )
    effective = steps["effective_spread_bps"].to_numpy()
    realized = steps["realized_spread_bps"].to_numpy()
    scatter = pd.DataFrame(
        {
            "timestamp": costs["timestamp"].to_numpy(),
            "effective": costs["effective_spread_bps"].to_numpy(dtype=np.float64),
        }
    )
    scatter, thinned = thin_points(
        scatter, y="effective", by=[], size="effective", bins=time_bins, what="trades"
    )
    return {
        "times": steps["timestamp"].to_numpy(),
        "effective": effective,
        "realized": realized,
        "impact": steps["price_impact_bps"].to_numpy(),
        "trade_times": scatter["timestamp"].to_numpy(),
        "trade_effective": scatter["effective"].to_numpy(),
        "horizon": str(costs.attrs.get("horizon", "")),
        "y_range": _band_range(effective, realized, np.zeros(1)),
        "thinned": thinned,
        "notice": ". ".join(part for part in (notice, _cost_in_price(costs)) if part),
        "too_few": too_few,
    }


COST_IN_PRICE_FROM_BPS = 100.0
"""The median effective spread, in basis points, from which the cost face gives it in price too."""


def _cost_in_price(costs: pd.DataFrame) -> str:
    """A sentence giving the median effective spread in price, where basis points mislead.

    A basis point is a share of the price.  On a market priced near zero one
    tick is hundreds of basis points, so a cost of one tick reads as a very
    large number.  When the median effective spread is at least
    :data:`COST_IN_PRICE_FROM_BPS` basis points and *costs* has the
    ``effective_spread`` and ``mid_price`` columns, the sentence gives the
    same cost in price, with the mid-price it is a share of.  Otherwise it
    is empty.
    """
    if not {"effective_spread", "mid_price"} <= set(costs.columns):
        return ""
    bps = costs["effective_spread_bps"].median()
    if not bps >= COST_IN_PRICE_FROM_BPS:
        return ""
    spread = _plain_number(costs["effective_spread"].median(), 3)
    mid = _plain_number(costs["mid_price"].median(), 3)
    return (
        f"The median effective spread is {spread} in price: "
        f"{_plain_number(bps, 3)} bps of a mid-price near {mid}."
    )


def _window_steps(
    frame: pd.DataFrame, step: pd.Timedelta, columns: tuple[str, ...]
) -> pd.DataFrame:
    """*frame*'s windows as steps: each value held from its window's start to its end.

    Each row of *frame* (a window starting at ``timestamp``) becomes two
    points, at its start and its end, so a window between two missing ones
    still draws as a short line.  Where the next window does not start at
    this one's end, a point with ``NaN`` values breaks the line.
    """
    start = pd.DatetimeIndex(frame["timestamp"])
    end = start + step
    values = frame[list(columns)].to_numpy(dtype=np.float64)
    broken = np.r_[start[1:] != end[:-1], True] if len(frame) else np.empty(0, bool)
    times: list[pd.Timestamp] = []
    rows: list[np.ndarray] = []
    gap = np.full(len(columns), np.nan)
    for i in range(len(frame)):
        times += [start[i], end[i]]
        rows += [values[i], values[i]]
        if broken[i] and i < len(frame) - 1:
            times.append(end[i])
            rows.append(gap)
    out = pd.DataFrame(np.array(rows).reshape(-1, len(columns)), columns=list(columns))
    out.insert(0, "timestamp", pd.DatetimeIndex(times, tz=start.tz))
    return out


COST_TO_TRADE_SAMPLES = 500
"""About how many sample times the cost-to-trade face reads the book at.

The time between samples is the shortest round length that keeps the count
near or below this.
"""

COST_TO_TRADE_QUANTILE = 0.99
"""The trade-size quantile the cost-to-trade face trades when no size is given."""


def prepare_cost_to_trade_data(
    depth: pd.DataFrame,
    *,
    size: float | None = None,
    trades: pd.DataFrame | None = None,
    samples: int = COST_TO_TRADE_SAMPLES,
) -> dict[str, Any]:
    """Prepare the cost of buying and of selling one size at once, through the run.

    The costs come from :func:`~ob_analytics.cost.cost_to_trade`, sampled
    at the shortest round length (``1s``, ``2s``, ``5s``, ...) that cuts the
    run into no more than about *samples* samples.  With no *size*, the face trades the
    99th percentile of the trade sizes in *trades*, rounded to two
    significant figures: a size the market did trade, but a large one.

    The payload holds ``timestamp``, ``buy_bps`` and ``sell_bps`` (one value
    per sample, ``NaN`` where the book held less than the size or had an
    empty side), ``size``, ``every`` (the time between samples),
    ``y_range``, ``notice`` and ``too_few``.  With no sample time inside the
    run, or none at which either side could fill the size, ``too_few`` says
    so and the face draws that message in place of the lines.

    Parameters
    ----------
    depth : pandas.DataFrame
        The depth table, as :func:`~ob_analytics.cost.cost_to_trade` takes it.
    size : float, optional
        The size to trade, in the instrument's units.  ``None`` (the default)
        chooses one from *trades*.
    trades : pandas.DataFrame, optional
        The trades a size is chosen from.  Needed only when *size* is ``None``.
    samples : int, optional
        About the most sample times, 500 by default.

    Raises
    ------
    ConfigError
        If *size* is ``None`` and *trades* is missing or empty, or *size* or
        *samples* is not positive.
    """
    from ob_analytics.cost import cost_to_trade

    if samples < 1:
        raise ConfigError(
            f"The cost-to-trade face needs samples of at least 1, got {samples}."
        )
    if size is None:
        if trades is None or trades.empty:
            raise ConfigError(
                "The cost-to-trade face needs a size, or the trades to choose one from."
            )
        validate_columns(trades, {"volume"}, "cost_to_trade")
        sizes = trades["volume"].to_numpy(dtype=np.float64)
        sizes = sizes / size_scale(trades, "cost_to_trade")
        size = float(f"{np.quantile(sizes, COST_TO_TRADE_QUANTILE):.2g}")
    payload: dict[str, Any] = {
        "timestamp": depth["timestamp"].iloc[:0],
        "buy_bps": np.empty(0),
        "sell_bps": np.empty(0),
        "size": size,
        "every": None,
        "y_range": None,
        "notice": "",
        "too_few": "",
    }
    if depth.empty:
        payload["too_few"] = "No book to trade against.\nThe depth table is empty."
        return payload
    span = depth["timestamp"].max() - depth["timestamp"].min()
    step = next(
        (w for w in _SPREAD_WINDOWS if w >= span / samples), _SPREAD_WINDOWS[-1]
    )
    costs = cost_to_trade(depth, size=size, every=step)
    buy = costs["buy_bps"].to_numpy(dtype=np.float64)
    sell = costs["sell_bps"].to_numpy(dtype=np.float64)
    payload.update(timestamp=costs["timestamp"], buy_bps=buy, sell_bps=sell, every=step)
    if costs.empty:
        payload["too_few"] = (
            "No cost to draw.\nThe run is too short to hold a sample time, "
            f"one every {_duration_text(step)}."
        )
        return payload
    filled = ~np.isnan(buy) | ~np.isnan(sell)
    if not filled.any():
        payload["too_few"] = (
            f"No cost to draw.\nNeither side of the book could fill "
            f"{format_number(size)} "
            f"at any sample time, one every {_duration_text(step)}."
        )
        return payload
    top = float(np.nanmax(np.r_[buy, sell]))
    medians = [
        f"{np.nanmedian(values):,.2f} bps to {side}"
        for values, side in ((buy, "buy"), (sell, "sell"))
        if not np.isnan(values).all()
    ]
    notice = (
        f"Buying or selling {format_number(size)} at once, against the book every "
        f"{_duration_text(step)}. Median {', '.join(medians)}."
    )
    thin = int(np.isnan(buy).sum() + np.isnan(sell).sum())
    if thin:
        notice += (
            f" {thin:,} of {2 * len(costs):,} side samples are gaps: that "
            "side held less than the size, or a side was empty."
        )
    if trades is not None and "price" in trades.columns and len(trades):
        tick = trades.attrs.get("tick_size") or depth.attrs.get("tick_size")
        if pd.api.types.is_integer_dtype(trades["price"].dtype):
            tick = 1.0
        usual = float(trades["price"].median())
        notice = " ".join(filter(None, [notice, wide_tick_note(tick, usual)]))
    payload.update(y_range=(0.0, top * 1.08 if top > 0 else 1.0), notice=notice)
    return payload


def prepare_amihud_data(
    amihud_df: pd.DataFrame, *, level: Level | str | None = _UNSET
) -> dict[str, Any]:
    """Prepare an :func:`~ob_analytics.cost.amihud` table for its face.

    The face draws one point per window, joined by a line, or the one value
    as a number when there is a single window.  The payload is the shared
    window-measure shape: ``times``, ``values``, ``title``, ``ylabel``,
    ``notice``, a note for the title (the number of windows, and how many
    have no value), and ``headline``, the single value as text (empty when
    there are several windows).

    Parameters
    ----------
    amihud_df : pandas.DataFrame
        A table from :func:`~ob_analytics.cost.amihud`: ``timestamp`` and
        ``amihud``.
    level : None, optional
        This plot is level-less: leave it out, or pass ``None``.  ``"L2"`` or
        ``"L3"`` raises ``ConfigError``.
    """
    resolve_level("amihud", level)
    validate_columns(amihud_df, {"timestamp", "amihud"}, "prepare_amihud_data")
    return _window_measure(
        amihud_df,
        "amihud",
        title="Amihud Illiquidity",
        ylabel="|return| per unit of turnover (price times size)",
    )


def prepare_roll_spread_data(
    roll_df: pd.DataFrame, *, level: Level | str | None = _UNSET
) -> dict[str, Any]:
    """Prepare a :func:`~ob_analytics.cost.roll_spread` table for its face.

    The face draws the implied spread, in the quote currency, one point per
    window, or the one value as a number when there is a single window.  The
    note says how many windows the model could not measure, and
    the median lag-1 autocorrelation of the price changes, which Roll's
    model puts at ``-0.5``.

    Parameters
    ----------
    roll_df : pandas.DataFrame
        A table from :func:`~ob_analytics.cost.roll_spread`: ``timestamp``,
        ``roll_spread`` and ``autocorrelation``.
    level : None, optional
        This plot is level-less: leave it out, or pass ``None``.  ``"L2"`` or
        ``"L3"`` raises ``ConfigError``.
    """
    resolve_level("roll_spread", level)
    validate_columns(
        roll_df,
        {"timestamp", "roll_spread", "autocorrelation"},
        "prepare_roll_spread_data",
    )
    data = _window_measure(
        roll_df,
        "roll_spread",
        title="Roll Spread",
        ylabel=price_label("Implied spread", "quote currency"),
    )
    autocorrelation = roll_df["autocorrelation"].dropna()
    if not autocorrelation.empty:
        data["notice"] += (
            f"; median autocorrelation {autocorrelation.median():.2f} "
            "(the model expects -0.50)"
        )
    return data


def _window_measure(
    frame: pd.DataFrame, column: str, *, title: str, ylabel: str
) -> dict[str, Any]:
    """The payload of a face that draws one value per window of *frame*.

    A single window has no line to draw, so ``headline`` holds its value as
    text, and the face shows that number in place of a time axis.
    """
    values = frame[column].to_numpy(dtype=np.float64)
    missing = int(np.isnan(values).sum())
    headline = ""
    if len(frame) == 1:
        value = values[0]
        headline = format_number(value) if np.isfinite(value) else "No value"
        notice = "One window holds every trade"
    else:
        notice = f"{len(frame)} windows"
        if missing:
            notice += f", {missing} with no value"
    return {
        "times": frame["timestamp"].to_numpy(),
        "values": values,
        "title": title,
        "ylabel": ylabel,
        "notice": notice,
        "headline": headline,
    }


def _band_range(*series: np.ndarray, floor: float = 3.0) -> tuple[float, float] | None:
    """A y-range around the finite values of *series*, widened by a quarter.

    The per-trade scatter of the cost plot is much wider than its averaged
    lines; framing the averages keeps the lines readable while outlying
    trades run off the edge.  The margin is at least *floor* each side.
    ``None`` when *series* holds no finite value.
    """
    finite = np.concatenate([s[np.isfinite(s)] for s in series])
    if finite.size == 0:
        return None
    low, high = float(finite.min()), float(finite.max())
    margin = max((high - low) * 0.25, floor)
    return low - margin, high + margin


def _trade_price_line(trades: pd.DataFrame | None) -> pd.DataFrame | None:
    """The ``timestamp`` and ``price`` of *trades* as a line with a break at each long gap.

    The line breaks where the gap between two trades is much longer than
    usual, as while a market is closed (:func:`break_at_gaps`).  *trades*
    comes back as it is when it is ``None`` or has no ``price`` column.
    """
    if trades is None or "price" not in trades.columns:
        return trades
    line = trades[["timestamp", "price"]].sort_values("timestamp", kind="stable")
    return break_at_gaps(line)


def prepare_trade_imbalance_data(
    imbalance_df: pd.DataFrame,
    trades: pd.DataFrame | None = None,
    *,
    min_trades: int = MIN_TRADES,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare data for a trade-imbalance bar chart.

    Bar colours (the theme's buy / sell split on the sign of the trade
    imbalance) and bar *width* (which depends on the renderer's x-axis units;
    matplotlib uses date numbers) are chosen by each backend rather than here.

    A window with fewer than *min_trades* trades (the ``n_trades`` column of
    :func:`~ob_analytics.flow_toxicity.trade_imbalance`) is left out of
    ``imbalance_df``, and ``notice`` says how many were.  When the table has an
    ``n_takers`` column, the floor counts taker orders instead of trades,
    and the messages say so.  When no window is left, ``too_few`` says so
    and the face draws that message in place of the bars.  A table with
    neither column is drawn whole.  ``bar_gap``
    is the median time between windows before any are left out, so a bar
    stays as wide as its window; it is ``None`` for fewer than two windows.
    ``buy_label`` and ``sell_label`` name the two bar colours in the legend.
    ``trades`` holds the ``timestamp`` and ``price`` of *trades* for the
    price line, with a break at each long gap (:func:`_trade_price_line`).

    Parameters
    ----------
    imbalance_df : pandas.DataFrame
        A table from :func:`~ob_analytics.flow_toxicity.trade_imbalance`.
    trades : pandas.DataFrame, optional
        The trades, for the price line.  ``None`` (the default) draws no price
        line.
    min_trades : int, optional
        The fewest trades a window must hold to be drawn, 10 by default.
    level : None, optional
        This plot is level-less: leave it out, or pass ``None``.  ``"L2"`` or
        ``"L3"`` raises ``ConfigError``.
    """
    resolve_level("trade_imbalance", level)
    bar_gap = (
        imbalance_df["timestamp"].diff().median() if len(imbalance_df) > 1 else None
    )
    notice = ""
    too_few = ""
    count = _trade_count(imbalance_df)
    if count is not None and not imbalance_df.empty:
        column, _, what = count
        enough = imbalance_df[column] >= min_trades
        left_out = int((~enough).sum())
        if not enough.any():
            too_few = (
                f"Too few {what} to draw.\nNo window holds {min_trades} {what}; "
                "a longer window holds more."
            )
        elif left_out:
            notice = (
                f"{left_out} of {len(imbalance_df)} windows left out: "
                f"fewer than {min_trades} {what} each"
            )
        imbalance_df = imbalance_df[enough]
    return {
        "imbalance_df": imbalance_df,
        "trades": _trade_price_line(trades),
        "notice": notice,
        "too_few": too_few,
        "bar_gap": bar_gap,
        "buy_label": "More buy volume",
        "sell_label": "More sell volume",
    }


def prepare_trade_imbalance_by_window_data(
    trades: pd.DataFrame,
    *,
    windows: tuple[str, ...] = TRADE_IMBALANCE_WINDOWS,
    grid: str = "5s",
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    min_trades: int = MIN_TRADES,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Trade imbalance over several trailing windows, for the horizon graph.

    A single trade imbalance line shows one window; this computes trade
    imbalance over several trailing *windows* on one *grid*
    (:func:`~ob_analytics.flow_toxicity.trade_imbalance_by_window`) from the
    trades between *start_time* and *end_time*, so pressure over short and
    long windows can be compared at a glance.  Each row is a window; the value
    is trade imbalance in ``[-1, +1]`` (buy pressure positive), rendered as a
    stacked horizon-graph band per row.

    Returns ``trade_imbalance`` (a ``len(windows)`` x ``n_grid`` array, longest window
    last so it plots at the top), ``times`` (grid timestamps), ``windows``,
    and the fill of each colour band: ``band_alphas``, ``buy_bands`` and
    ``sell_bands``, the height of each band as a fraction of its row.  A long
    grid is thinned to *time_bins* steps as
    :func:`prepare_trade_imbalance_by_window_grid_data` does; ``thinned``
    says how many steps were kept.

    A trailing window with fewer than *min_trades* trades (taker orders when
    the trades name them) has no value and is left blank; ``notice`` says
    so.  When no window has a value, ``too_few`` says so and the face draws
    that message in place of the chart.

    Parameters
    ----------
    trades : pandas.DataFrame
        The trades.
    windows : tuple of str, optional
        The lengths of the trailing windows, one row of the chart each.  Left
        out, they are
        :data:`~ob_analytics.flow_toxicity.TRADE_IMBALANCE_WINDOWS`.
    grid : str, optional
        The time between two values of a row, ``"5s"`` by default.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *trades*.
    min_trades : int, optional
        The fewest trades a trailing window must hold to have a value, 10 by
        default.
    level : None, optional
        This plot is level-less: leave it out, or pass ``None``.  ``"L2"`` or
        ``"L3"`` raises ``ConfigError``.
    time_bins : int or None, optional
        The most grid steps drawn, 1000 by default.  ``None`` keeps
        every step.
    """
    resolve_level("trade_imbalance_by_window", level)
    start_time, end_time = _default_start_end(trades, start_time, end_time)
    tr = trades[(trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)]
    if tr.empty:
        return {
            "trade_imbalance": np.empty((0, 0)),
            "times": np.array([], dtype="datetime64[ns]"),
            "windows": list(windows),
            "thinned": None,
            "notice": "",
            "too_few": "No trades to draw.\nNo trade in this window.",
            **_horizon_bands(np.empty((0, 0))),
        }
    return prepare_trade_imbalance_by_window_grid_data(
        trade_imbalance_by_window(
            tr, windows=windows, grid=grid, min_trades=min_trades
        ),
        time_bins=time_bins,
    )


def prepare_trade_imbalance_by_window_grid_data(
    grid: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """The trade imbalance horizon graph payload from an already computed grid.

    *grid* is a :func:`~ob_analytics.flow_toxicity.trade_imbalance_by_window` table:
    ``timestamp`` and one column per window.  Returns the same payload as
    :func:`prepare_trade_imbalance_by_window_data`, for the grid steps between
    *start_time* and *end_time*.

    A grid of more than *time_bins* steps is cut into groups of equal
    length, and each group shows the value furthest from zero in it, so
    every spike is still drawn.  ``None`` keeps every step.  The payload's
    ``thinned`` says how many steps were kept.

    When the grid was computed with a floor (its ``attrs["min_trades"]``
    above one), ``notice`` says that a blank stretch is a window with too
    few trades, and ``too_few`` says so when every value is blank; the face
    then draws that message in place of the chart.

    Parameters
    ----------
    grid : pandas.DataFrame
        A table from
        :func:`~ob_analytics.flow_toxicity.trade_imbalance_by_window`.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *grid*.
    time_bins : int or None, optional
        The most grid steps drawn, 1000 by default.  ``None`` keeps
        every step.
    """
    start_time, end_time = _default_start_end(grid, start_time, end_time)
    rows = grid[(grid["timestamp"] >= start_time) & (grid["timestamp"] <= end_time)]
    windows = [c for c in grid.columns if c != "timestamp"]
    imbalance = rows[windows].to_numpy(dtype=float).T.reshape(len(windows), -1)
    times = pd.DatetimeIndex(rows["timestamp"]).to_numpy()
    imbalance, times, thinned = _strongest_per_step(imbalance, times, time_bins)
    floor = int(grid.attrs.get("min_trades", 1))
    counted = grid.attrs.get("counted", "trades")
    notice, too_few = "", ""
    if np.isnan(imbalance).all():
        too_few = "No trades to draw.\nNo trade in this window."
        if floor > 1:
            too_few = f"Too few {counted} to draw.\nNo window holds {floor} {counted}."
    elif floor > 1:
        notice = f"Blank where a window holds fewer than {floor} {counted}"
    return {
        "trade_imbalance": imbalance,
        "times": times,
        "windows": windows,
        "thinned": thinned,
        "notice": notice,
        "too_few": too_few,
        **_horizon_bands(imbalance),
    }


def _strongest_per_step(
    values: np.ndarray, times: np.ndarray, steps: int | None
) -> tuple[np.ndarray, np.ndarray, Thinned | None]:
    """Cut the columns of *values* into at most *steps* groups and keep the strongest.

    Each group of columns becomes one column, at the time of its first
    column, holding in each row the value furthest from zero, or ``NaN``
    when the group has none.
    """
    n = values.shape[1]
    if steps is None or n <= steps:
        return values, times, None
    width = -(-n // steps)
    groups = -(-n // width)
    padded = np.full((values.shape[0], groups * width), np.nan)
    padded[:, :n] = values
    blocks = padded.reshape(values.shape[0], groups, width)
    magnitude = np.where(np.isnan(blocks), -1.0, np.abs(blocks))
    pick = magnitude.argmax(axis=2)[..., None]
    strongest = np.take_along_axis(blocks, pick, axis=2)[..., 0]
    thinned = Thinned(groups, n, groups, kind="steps", what="time steps")
    return strongest, times[::width], thinned


HORIZON_BANDS = 3
"""The horizon graph splits each side of a row into this many colour bands."""


def _horizon_bands(imbalance: np.ndarray) -> dict[str, Any]:
    """The fill of each colour band of the trade imbalance horizon graph.

    A horizon graph folds a row's value into :data:`HORIZON_BANDS` bands of
    equal width that are drawn on top of each other, each darker than the
    one below.  Band *b* holds the part of ``|imbalance|`` between ``b / n`` and
    ``(b + 1) / n``, stretched to the full row height, so the row is filled
    as far as the value reaches and the colour darkens as it grows.

    Returns ``band_key`` (the face's key: for each side and band, the side,
    the opacity the stacked bands show at that depth, and the range of the
    imbalance in words), ``band_alphas`` (the opacity of each band, lightest first), and
    ``buy_bands`` and ``sell_bands``: arrays of shape ``(rows, bands,
    steps)`` with each band's height as a fraction of the row, for net
    buying (positive trade imbalance) and net selling.
    """
    n = HORIZON_BANDS
    value = np.clip(np.nan_to_num(imbalance), -1.0, 1.0)
    lows = np.arange(n) / n

    def fill(signed: np.ndarray) -> np.ndarray:
        stacked = np.clip(signed[:, None, :], lows[:, None], (lows + 1 / n)[:, None])
        return (stacked - lows[:, None]) * n

    alphas = tuple(0.25 + 0.25 * b for b in range(n))
    shown = 1.0 - np.cumprod([1.0 - a for a in alphas])
    edges = [round(100 * b / n) for b in range(n + 1)]
    return {
        "band_key": [
            (side, float(shown[b]), f"{text}, {edges[b]} to {edges[b + 1]}%")
            for side, text in (("buy", "more bought"), ("sell", "more sold"))
            for b in range(n)
        ],
        "band_alphas": alphas,
        "buy_bands": fill(value),
        "sell_bands": fill(np.negative(value)),
    }


def prepare_kyle_lambda_data(
    kyle_result: KyleLambdaResult,
    *,
    min_windows: int = KYLE_MIN_WINDOWS,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Prepare data for Kyle's Lambda regression scatter.

    ``fit_line`` is a frame of the ``x`` and ``y`` of the fitted line across
    the signed order flow, through the mean of the points with slope
    ``lambda_``; it is ``None`` when there is no fit.  The fit is made from
    every window.

    A fit through fewer than *min_windows* windows says little, so the face
    draws the windows with no fit line: ``fit_line`` is ``None`` and
    ``notice`` says why.  When the fit is drawn, ``lambda_label`` gives λ to
    three significant figures with its unit, ``subtitle`` the fit's R², t and
    number of windows, and, when the result has a bootstrap interval,
    ``fit_line`` also holds ``y_low`` and ``y_high``, the lines through the
    same point with the interval's two slopes, and ``interval_label`` names
    them.  ``y_range`` frames the windows and the fit line, not the
    interval, which can be far wider.  ``note`` names the one window whose
    removal would move λ by more than a quarter of itself, and is empty when
    there is none.  The default *min_windows* is
    :data:`~ob_analytics.flow_toxicity.KYLE_MIN_WINDOWS`, the floor below
    which :attr:`~ob_analytics.flow_toxicity.KyleLambdaResult.diagnostics`
    says the fit means little.  ``notice`` is empty when the line is drawn.

    A scatter of more than *time_bins* windows keeps one window per spot of
    the screen, in a plot *time_bins* columns wide: the one with the largest
    order flow either way (:func:`thin_points`).  ``None`` keeps every
    window.  The payload's ``thinned`` says how many windows were kept.

    Parameters
    ----------
    kyle_result : KyleLambdaResult
        What :func:`~ob_analytics.flow_toxicity.kyle_lambda` returns.
    min_windows : int, optional
        The fewest windows a fit must have for its line to be drawn (see
        above).
    level : None, optional
        This plot is level-less: leave it out, or pass ``None``.  ``"L2"`` or
        ``"L3"`` raises ``ConfigError``.
    time_bins : int or None, optional
        The width, in columns, of the screen the scatter is thinned for, 1000
        by default.  ``None`` keeps every window.
    """
    resolve_level("kyle_lambda", level)
    reg_df = kyle_result.table
    lambda_ = kyle_result.lambda_
    fit_line = None
    notice = ""
    if len(reg_df) < min_windows:
        held = "window" if len(reg_df) == 1 else "windows"
        notice = (
            f"No fit line: {len(reg_df)} {held}; a fit needs at least {min_windows}."
        )
    elif not np.isnan(lambda_):
        flow = reg_df["signed_volume"]
        x = np.linspace(flow.min(), flow.max(), 100)
        centre_x, centre_y = flow.mean(), reg_df["delta_price"].mean()
        fit_line = pd.DataFrame({"x": x, "y": centre_y + lambda_ * (x - centre_x)})
        if np.isfinite(kyle_result.ci_low) and np.isfinite(kyle_result.ci_high):
            fit_line["y_low"] = centre_y + kyle_result.ci_low * (x - centre_x)
            fit_line["y_high"] = centre_y + kyle_result.ci_high * (x - centre_x)
    lambda_label = ""
    interval_label = ""
    subtitle = ""
    note = ""
    if fit_line is not None:
        lambda_label = f"λ = {_three_figures(lambda_)} ΔPrice per unit of net volume"
        if "y_low" in fit_line:
            interval_label = (
                f"{kyle_result.ci_level:.0%} interval: λ from "
                f"{_three_figures(kyle_result.ci_low)} to "
                f"{_three_figures(kyle_result.ci_high)}"
            )
        parts = [f"{len(reg_df):,} windows"]
        if not np.isnan(kyle_result.r_squared):
            parts = [
                f"R² = {kyle_result.r_squared:.3f}",
                f"t = {kyle_result.t_stat:.2f}",
                *parts,
            ]
        subtitle = ", ".join(parts)
        note = _kyle_influence_note(reg_df, lambda_)
    y_range = None
    if not reg_df.empty:
        heights = reg_df["delta_price"]
        if fit_line is not None:
            heights = pd.concat([heights, fit_line["y"]])
        y_range = padded_range((float(heights.min()), float(heights.max())), 0.06)
    x_range, beyond = _flow_axis(reg_df["signed_volume"])
    if beyond:
        notice = " ".join(filter(None, [notice, beyond]))
    shown, thinned = thin_points(
        reg_df.assign(_flow=reg_df["signed_volume"].abs()),
        x="signed_volume",
        y="delta_price",
        by=[],
        size="_flow",
        bins=time_bins,
        what="windows",
    )
    return {
        "reg_df": reg_df if thinned is None else shown.drop(columns="_flow"),
        "thinned": thinned,
        "lambda_": lambda_,
        "r_squared": kyle_result.r_squared,
        "t_stat": kyle_result.t_stat,
        "fit_line": fit_line,
        "lambda_label": lambda_label,
        "interval_label": interval_label,
        "subtitle": subtitle,
        "note": note,
        "notice": notice,
        "y_range": y_range,
        "x_range": x_range,
    }


FLOW_AXIS_REACH = 3.0
"""How many times the width of the middle 96% of the windows a window's net
volume may lie outside it before the Kyle's lambda flow axis stops short of
that window."""


def _flow_axis(flow: pd.Series) -> tuple[tuple[float, float] | None, str]:
    """The ends of the net-volume axis, and a sentence on the windows beyond them.

    One window with a net volume far from the others would set the axis, and
    every other window would be a column of points at one end.  When a
    window lies more than :data:`FLOW_AXIS_REACH` times the width of the
    middle 96% of the windows outside that middle, the axis covers the
    middle with room on each side, and the sentence says how many windows
    are beyond it and that the fit still counts them.  Otherwise the axis is
    left to the data: ``(None, "")``.
    """
    values = flow.to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 10:
        return None, ""
    low, high = np.quantile(values, [0.02, 0.98])
    width = high - low
    if not width > 0:
        return None, ""
    far = (values < low - FLOW_AXIS_REACH * width) | (
        values > high + FLOW_AXIS_REACH * width
    )
    if not far.any():
        return None, ""
    kept = values[~far]
    padded = padded_range((float(kept.min()), float(kept.max())), 0.1)
    assert padded is not None
    ends = (float(f"{padded[0]:.2g}"), float(f"{padded[1]:.2g}"))
    ends = (min(ends[0], float(kept.min())), max(ends[1], float(kept.max())))
    count = int(far.sum())
    held = "1 window is" if count == 1 else f"{count} windows are"
    farthest = float(values[far][np.argmax(np.abs(values[far]))])
    return ends, (
        f"The net-volume axis covers {format_number(ends[0], 3)} to "
        f"{format_number(ends[1], 3)}: {held} beyond it (the farthest at "
        f"{format_number(farthest, 3)}) and still in the fit."
    )


def _three_figures(value: float) -> str:
    """*value* to three significant figures, with a power of ten when it is very small or large."""
    mantissa, exponent = f"{value:.2e}".split("e")
    power = int(exponent)
    if -3 <= power <= 3:
        return f"{float(mantissa) * 10.0**power:.{max(2 - power, 0)}f}"
    return f"{mantissa}×10{str(power).translate(_SUPERSCRIPT)}"


_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

_KYLE_ONE_WINDOW_SHIFT = 0.25


def _kyle_influence_note(reg_df: pd.DataFrame, lambda_: float) -> str:
    """Name the window whose removal moves λ most, when it moves λ a lot, or return ``""``."""
    n = len(reg_df)
    if n < 3 or lambda_ == 0:
        return ""
    x = reg_df["signed_volume"].to_numpy(dtype=np.float64)
    y = reg_df["delta_price"].to_numpy(dtype=np.float64)
    m = n - 1
    sx, sy = x.sum() - x, y.sum() - y
    sxx, sxy = (x * x).sum() - x * x, (x * y).sum() - x * y
    denominator = m * sxx - sx * sx
    with np.errstate(divide="ignore", invalid="ignore"):
        without = np.where(denominator > 0, (m * sxy - sx * sy) / denominator, np.nan)
    shift = np.abs(without - lambda_)
    if not np.isfinite(shift).any():
        return ""
    worst = int(np.nanargmax(shift))
    if shift[worst] < _KYLE_ONE_WINDOW_SHIFT * abs(lambda_):
        return ""
    when = pd.Timestamp(reg_df["timestamp"].iloc[worst])
    flow = float(f"{x[worst]:.3g}")
    flow_text = f"{flow:,.0f}" if abs(flow) >= 1000 else _plain_number(flow)
    at = f"{clock_reading(when, '%Y-%m-%d %H:%M')} {time_zone()}"
    return (
        f"One window carries much of the fit: without the window at "
        f"{at} (net volume {flow_text}), "
        f"λ would be {_three_figures(float(without[worst]))}."
    )
