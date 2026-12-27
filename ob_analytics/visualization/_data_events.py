"""Plot data for the event and session faces.

The event rate, the events histogram, the time-of-day profile, data quality,
trading halts and the plain time series.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from ob_analytics._utils import (
    _UNSET,
    epoch_ns,
)
from ob_analytics.depth import price_level_changes
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import Level, SequenceKind
from ob_analytics.quality import DataQualitySummary
from ob_analytics.visualization._data_common import (
    _SPREAD_WINDOWS,
    _default_start_end,
    _duration_text,
    _plain_number,
    _price_tick,
    resolve_level,
)
from ob_analytics.visualization._labels import price_label, size_label
from ob_analytics.visualization._thinning import (
    SERIES_BINS,
    thin_frame,
)


def _share_text(percent: float) -> str:
    """The share of the time something happened: *percent* to one decimal.

    A share that rounds to zero reads ``under 0.1%``, because the caller
    writes it only when the thing happened at least once.
    """
    return "under 0.1%" if percent < 0.05 else f"{percent:.1f}%"


def _rate_text(rate: float) -> str:
    """*rate* as a whole number, or to two figures when it is under 10."""
    return f"{rate:,.0f}" if rate >= 10 or rate == 0 else f"{rate:.2g}"


def events_histogram_title(val: str, detail: str = "") -> str:
    """The title of the events histogram of *val*, ``"price"`` or ``"volume"``."""
    from ob_analytics.visualization._concepts import face_title

    title = face_title("events_histogram").replace("(price)", f"({val})")
    return f"{title}: {detail}" if detail else title


def events_histogram_label(val: str) -> str:
    """The x label of the events histogram of *val*, with the unit of a volume or a price."""
    if val == "volume":
        return size_label("Volume")
    return price_label() if val == "price" else val.capitalize()


def histogram_edges(
    values: np.ndarray, bw: float | None, max_bins: int = 1000
) -> np.ndarray:
    """Bin edges for *values*: of width *bw*, or the Freedman-Diaconis width.

    The number of bins is capped at *max_bins*, so a heavy tail or a tiny
    *bw* cannot make millions of bins.  The last edge lies past the largest
    value, so rounding cannot leave that value out.
    """
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.array([0.0, 1.0])
    lo, hi = float(values.min()), float(values.max())
    if not hi > lo:
        return np.array([lo - 0.5, hi + 0.5])
    if bw is None or not bw > 0:
        q75, q25 = np.percentile(values, [75, 25])
        bw = 2 * (q75 - q25) * values.size ** (-1 / 3)
        sturges = (hi - lo) / (np.log2(values.size) + 1)
        bw = min(bw, sturges) if bw > 0 else sturges
    n_bins = min(max_bins, max(1, math.ceil((hi - lo) / bw)))
    if n_bins == max_bins:
        return np.linspace(lo, hi, n_bins + 1)
    start = math.floor(lo / bw) * bw
    return start + bw * np.arange(math.floor((hi - start) / bw) + 2)


def prepare_time_series_data(
    timestamp: pd.Series,
    series: pd.Series,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    title: str = "time series",
    y_label: str = "series",
    *,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Prepare data for a generic time-series step plot.

    A long series is thinned to *time_bins* time steps by
    :func:`thin_positions`; ``None`` keeps every row.  The payload's
    ``thinned`` says how many rows were kept.

    Parameters
    ----------
    timestamp : pandas.Series
        The time of each value.
    series : pandas.Series
        The values, as many as *timestamp* holds; another length raises
        ``ConfigError``.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *timestamp*.
    title : str, optional
        The plot title.
    y_label : str, optional
        The label of the value axis.
    level : None, optional
        This plot is level-less: leave it out, or pass ``None``.  ``"L2"`` or
        ``"L3"`` raises ``ConfigError``.
    time_bins : int or None, optional
        The most time steps a long series keeps, 1000 by default.
        ``None`` keeps every row.
    """
    resolve_level("time_series", level)
    if len(timestamp) != len(series):
        raise ConfigError("Length of timestamp and series must be the same.")

    df = pd.DataFrame({"ts": timestamp, "val": series})
    start_time, end_time = _default_start_end(df, start_time, end_time, col="ts")
    df = df[(df["ts"] >= start_time) & (df["ts"] <= end_time)]
    df, thinned = thin_frame(df, "ts", ["val"], time_bins)
    return {"df": df, "title": title, "y_label": y_label, "thinned": thinned}


EVENT_RATE_BINS = 300
"""The most windows the event-rate face counts in.

The window is the shortest round length that keeps the count at or below this.
"""

_EVENT_RATE_COLORS = {
    "created": "series",
    "changed": "partial",
    "deleted": "cancelled",
}
"""The colour of each action on the event-rate face, as a palette field."""


PARTIAL_STEP_SHARE = 0.25
"""The least share of a time step the first or last step of the event rate
must cover to be drawn."""


def _event_rate_payload(
    changes: pd.DataFrame,
    labels: Mapping[str, str],
    *,
    start_time: pd.Timestamp | None,
    end_time: pd.Timestamp | None,
    time_bins: int,
    what: str,
    left_out: str = "",
) -> dict[str, Any]:
    """The event-rate payload of *changes*, one stacked layer per action in *labels*.

    *left_out* is a sentence on the rows the caller removed from *changes*;
    it is added to the notice.

    The first and the last time step are cut at the first and the last row
    of the window, and each count is divided by the seconds its step
    covers: a step that holds two seconds of data is not divided by the
    whole step.  The last row counts for the usual time between two times
    with rows after it, so that rows at even times give an even rate.  A first or last step that covers less than
    :data:`PARTIAL_STEP_SHARE` of a step is left out, because a rate read
    from a moment of data is noise.
    """
    from ob_analytics.analytics import event_rate

    start_time, end_time = _default_start_end(changes, start_time, end_time)
    win = changes[
        (changes["timestamp"] >= start_time) & (changes["timestamp"] <= end_time)
    ]
    payload: dict[str, Any] = {
        "times": np.array([], dtype="datetime64[ns]"),
        "layers": [],
        "window": None,
        "y_range": None,
        "notice": "",
        "too_few": "",
    }
    if win.empty:
        payload["too_few"] = f"No {what} to draw.\nNo {what} in this window."
        return payload
    span = win["timestamp"].max() - win["timestamp"].min()
    step = next(
        (w for w in _SPREAD_WINDOWS if w >= span / max(int(time_bins), 1)),
        _SPREAD_WINDOWS[-1],
    )
    rates = event_rate(win, window=step)
    start = pd.DatetimeIndex(rates["timestamp"])
    first, last = win["timestamp"].min(), win["timestamp"].max()
    last = last + span / max(win["timestamp"].nunique() - 1, 1)
    covered_from = start.where(start > first, first)
    covered_to = (start + step).where(start + step < last, last)
    seconds = (covered_to - covered_from).total_seconds().to_numpy()
    whole = seconds >= PARTIAL_STEP_SHARE * step.total_seconds()
    whole[1:-1] = True
    if not whole.any():
        whole[:] = True
        seconds = np.full(len(rates), step.total_seconds())
    rates, start, seconds = rates[whole], start[whole], seconds[whole]
    edges = start.append(start[-1:] + step)
    edges = edges.where(edges > first, first).where(edges < last, last)
    times = np.repeat(edges, 2)[1:-1]
    bottom = np.zeros(len(rates))
    layers = []
    for action, label in labels.items():
        rate = rates[action].to_numpy(dtype=np.float64) / seconds
        if not rate.any():
            continue
        top = bottom + rate
        layers.append(
            {
                "action": action,
                "label": label,
                "color": _EVENT_RATE_COLORS[action],
                "bottom": np.repeat(bottom, 2),
                "top": np.repeat(top, 2),
            }
        )
        bottom = top
    peak = float(bottom.max())
    payload.update(
        times=times,
        layers=layers,
        window=step,
        y_range=(0.0, peak * 1.08 if peak > 0 else 1.0),
        notice=(
            f"{len(win):,} {what}, counted per {_duration_text(step)}. "
            f"Median {_rate_text(float(np.median(bottom)))} a second; busiest "
            f"{_rate_text(peak)}.{left_out}"
        ),
    )
    return payload


def _capture_edge_note(opening: int, closing: int, what: str) -> str:
    """The sentence of the event-rate notice on the rows left out, or ``""``."""
    parts = []
    if opening:
        parts.append(f"{opening:,} opening-book {what}")
    if closing:
        parts.append(f"{closing:,} closing {what}")
    return f" Left out: {', '.join(parts)}." if parts else ""


def prepare_event_rate_l2_data(
    depth: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    time_bins: int = EVENT_RATE_BINS,
    events: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """L2 (MBP) event rate: how many times a second the price levels changed size.

    The changes come from the depth table
    (:func:`~ob_analytics.depth.price_level_changes`) and are counted by
    :func:`~ob_analytics.analytics.event_rate`, split into size added and
    size removed.  The window is the shortest round length (``1s``,
    ``2s``, ``5s``, ...) that cuts the time from the first change to the
    last into about *time_bins* windows; windows count from the Unix epoch.
    Each window's count is divided by its length in seconds.  Only the
    changes from *start_time* to *end_time* are counted.

    The opening book is not a change, so the depth table's first instant is
    never counted.  *events* is the per-order events the depth table was
    built from, when there are any.  The changes at the instants of its
    opening-book rows and of the rows the capture wrote when it stopped
    (see :func:`prepare_event_rate_l3_data`) are then left out too, and the
    notice says how many.

    The payload holds ``times`` (each window's start and end, so the face
    draws steps), ``layers`` (one dict per action that happened: ``action``,
    ``label``, ``color``, the palette field it is drawn in, and ``bottom``
    and ``top``, the stacked edges in changes per second, one value per
    point of ``times``), ``window``, ``y_range`` and ``notice``.  With no
    change in the window, ``too_few`` says so and the face draws that
    message in place of the chart.

    Parameters
    ----------
    depth : pandas.DataFrame
        The depth table, whose changes are counted.
    start_time, end_time : pandas.Timestamp, optional
        Count only the changes from *start_time* to *end_time*.  ``None`` (the
        default) is the first and the last change.
    time_bins : int, optional
        About how many windows the time from the first change to the last is
        cut into, 300 by default.
    events : pandas.DataFrame, optional
        The per-order events the depth table was built from.  With them, the
        changes at the capture's opening and closing instants are left out (see
        above).  ``None`` (the default) leaves out only the opening book.
    """
    from ob_analytics._capture_edges import closing_rows, opening_rows

    changes = price_level_changes(depth)
    left_out = ""
    if events is not None and not events.empty and not changes.empty:
        at_edge = [
            changes["timestamp"].isin(events["timestamp"][rows].unique()).to_numpy()
            for rows in (opening_rows(events), closing_rows(events))
        ]
        left_out = _capture_edge_note(
            int(at_edge[0].sum()), int((at_edge[1] & ~at_edge[0]).sum()), "changes"
        )
        changes = changes[~(at_edge[0] | at_edge[1])]
    return _event_rate_payload(
        changes,
        {"created": "size added", "deleted": "size removed"},
        start_time=start_time,
        end_time=end_time,
        time_bins=time_bins,
        what="price-level changes",
        left_out=left_out,
    )


def prepare_event_rate_l3_data(
    events: pd.DataFrame,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    time_bins: int = EVENT_RATE_BINS,
) -> dict[str, Any]:
    """L3 (MBO) event rate: how many order events arrived each second.

    The events are counted by :func:`~ob_analytics.analytics.event_rate`,
    split by action: orders created, changed and deleted.  The windows and
    the payload are those of :func:`prepare_event_rate_l2_data`.

    Two kinds of rows are not market activity and are left out: the opening
    book (one ``created`` row per order that was already resting when the
    data starts) and the ``deleted`` rows a capture writes for the orders
    still open when it stops.  Both arrive at one instant, thousands at a
    time.  The notice says how many rows of each kind were left out.

    Parameters
    ----------
    events : pandas.DataFrame
        The per-order events: ``timestamp`` and ``action``.
    start_time, end_time : pandas.Timestamp, optional
        Count only the events from *start_time* to *end_time*.  ``None`` (the
        default) is the first and the last event counted.
    time_bins : int, optional
        About how many windows the time from the first event to the last is cut
        into, 300 by default.
    """
    from ob_analytics._capture_edges import closing_rows, opening_rows

    opening, closing = opening_rows(events), closing_rows(events)
    return _event_rate_payload(
        events.loc[~(opening | closing), ["timestamp", "action"]],
        {"created": "created", "changed": "changed", "deleted": "deleted"},
        start_time=start_time,
        end_time=end_time,
        time_bins=time_bins,
        what="order events",
        left_out=_capture_edge_note(int(opening.sum()), int(closing.sum()), "rows"),
    )


TIME_OF_DAY_MIN_DAYS = 2
"""The fewest days the time-of-day face draws a profile from."""

_TIME_OF_DAY_LABELS = {
    "spread": "Spread (quote currency)",
    "volume": "Volume per {window}",
    "event_rate": "Level changes per second",
}
"""The y-axis label of each time-of-day panel."""

_TIME_OF_DAY_TICK_HOURS = (1 / 12, 0.25, 0.5, 1.0, 2.0, 3.0)
"""The tick spacings of the time-of-day axis, in hours; the face takes the
smallest that puts at most nine ticks on the axis."""


def _time_of_day_panel(
    rows: pd.DataFrame, step: pd.Timedelta, label: str
) -> dict[str, Any]:
    """One measure's rows as steps over the hours of the day.

    Windows from the first to the last are all drawn.  A window that no day
    has a value for is a gap (``NaN``) in every series.
    """
    first, last = rows["time_of_day"].min(), rows["time_of_day"].max()
    grid = pd.timedelta_range(first, last, freq=step)
    held = rows.set_index("time_of_day").reindex(grid)
    edges = np.append(
        grid / pd.Timedelta(hours=1), (last + step) / pd.Timedelta(hours=1)
    )
    panel: dict[str, Any] = {
        "measure": rows["measure"].iloc[0],
        "label": label,
        "hours": np.repeat(edges, 2)[1:-1],
        "n_days": held["n_days"].fillna(0).astype(int).to_numpy(),
    }
    for name in ("median", "q25", "q75", "min", "max"):
        panel[name] = np.repeat(held[name].to_numpy(dtype=np.float64), 2)
    return panel


def prepare_time_of_day_data(
    depth_summary: pd.DataFrame,
    *,
    trades: pd.DataFrame | None = None,
    depth: pd.DataFrame | None = None,
    window: str | pd.Timedelta = "30min",
    tz: str = "UTC",
) -> dict[str, Any]:
    """Time-of-day profile: the spread, volume and event rate by time of day.

    The profile comes from
    :func:`~ob_analytics.analytics.time_of_day_profile`: the spread from
    *depth_summary*, the volume from *trades* and the event rate from the
    changes to each price level of *depth*
    (:func:`~ob_analytics.depth.price_level_changes`).  A table left out or
    empty leaves its panel out.

    The time of day is read on the clock of *tz*, and is UTC unless *tz* is
    given.  For an equity run, pass the exchange's zone, for example
    ``"America/New_York"``: on the UTC clock the session is shifted, and it
    moves by an hour at each daylight-saving change.

    The payload holds ``panels``, one dict per measure with rows: ``measure``,
    ``label`` (the y-axis label), ``hours`` (each window's start and end in
    hours from midnight, so the face draws steps), ``median``, ``q25``,
    ``q75``, ``min`` and ``max`` (two values per window, one per point of
    ``hours``, ``NaN`` in a window no day has a value for) and ``n_days``
    (one value per window).  It also holds ``window``, ``tz``, ``n_days``
    (the most days any window has a value for), ``x_range`` (in hours),
    ``hour_ticks`` and ``hour_labels`` (the x-axis ticks, in hours and as
    text such as ``"09:30"``) and ``notice``.  With fewer than
    :data:`TIME_OF_DAY_MIN_DAYS` days, ``too_few`` says so and the face draws
    that message in place of the chart.

    Parameters
    ----------
    depth_summary : pandas.DataFrame
        The depth summary, for the spread panel.
    trades : pandas.DataFrame, optional
        The trades, for the volume panel.  ``None`` (the default) leaves the
        panel out.
    depth : pandas.DataFrame, optional
        The depth table, for the event-rate panel.  ``None`` (the default)
        leaves the panel out.
    window : str or pandas.Timedelta, optional
        The length of each time-of-day window, ``"30min"`` by default.
    tz : str, optional
        The time zone whose clock the time of day is read on, ``"UTC"`` by
        default.
    """
    from ob_analytics.analytics import time_of_day_profile

    changes = None if depth is None or depth.empty else price_level_changes(depth)
    profile = time_of_day_profile(depth_summary, trades, changes, window=window, tz=tz)
    step = pd.Timedelta(window)
    n_days = int(profile["n_days"].max()) if not profile.empty else 0
    payload: dict[str, Any] = {
        "panels": [],
        "window": step,
        "tz": tz,
        "n_days": n_days,
        "x_range": None,
        "hour_ticks": [],
        "hour_labels": [],
        "notice": "",
        "too_few": "",
    }
    if n_days < TIME_OF_DAY_MIN_DAYS:
        covered = "1 day" if n_days == 1 else f"{n_days} days"
        payload["too_few"] = (
            f"A time-of-day profile needs {TIME_OF_DAY_MIN_DAYS} days or more.\n"
            f"No time of day in this run is covered on more than {covered} "
            f"on the {tz} clock."
        )
        return payload
    window_text = _duration_text(step)
    panels = [
        _time_of_day_panel(
            rows,
            step,
            _TIME_OF_DAY_LABELS[str(measure)].format(window=window_text),
        )
        for measure, rows in profile.groupby("measure", sort=False)
    ]
    starts = min(float(p["hours"][0]) for p in panels)
    ends = max(float(p["hours"][-1]) for p in panels)
    clock = (
        "UTC clock; pass tz with the exchange's zone for an equity run"
        if tz == "UTC"
        else f"{tz} clock"
    )
    every = next(
        (h for h in _TIME_OF_DAY_TICK_HOURS if (ends - starts) / h <= 8),
        _TIME_OF_DAY_TICK_HOURS[-1],
    )
    ticks = [
        k * every
        for k in range(
            math.ceil(starts / every - 1e-9), math.floor(ends / every + 1e-9) + 1
        )
    ]
    payload.update(
        panels=panels,
        x_range=(starts, ends),
        hour_ticks=ticks,
        hour_labels=[
            f"{m // 60:02d}:{m % 60:02d}" for m in (round(h * 60) for h in ticks)
        ],
        notice=(
            f"{n_days} days, in windows of {window_text}, on the {clock}. "
            f"Line: median across days; dark band: middle half; light band: "
            f"lowest to highest."
        ),
    )
    return payload


def prepare_events_histogram_data(
    events: pd.DataFrame,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    val: str = "volume",
    bw: float | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
    *,
    tick_size: float | None = None,
    level: Level | str | None = _UNSET,
) -> dict[str, Any]:
    """Prepare data for an events price/volume histogram.

    ``price_from``/``price_to`` clip the events to a price window before
    binning.  Without it the price face collapses to a single 1px spike: even
    the 1st-99th percentile of a heavy-tailed book still spans the far-from-
    touch cancelled orders, so the caller passes a mid-anchored focus window (the
    same one the depth heatmap uses) to keep the near-touch distribution legible.

    The events are binned here, for every backend: ``edges`` are the bin
    edges, and ``bid_counts`` and ``ask_counts`` the events of each side per
    bin, ``None`` for a side with no events.  ``edges`` is ``None`` when no
    event is left.

    Prices come in whole ticks, so a price bin holds a whole number of
    ticks and its edges lie half a tick outside its lowest and highest
    price: a bin of one tick is centred on its price, and no bin lies below
    zero.  The tick is *tick_size*, or with ``None`` one for integer ticks,
    the ``tick_size`` on the ``attrs`` of *events* for display prices, or
    without one the smallest gap between two prices.  A bin is as many ticks
    as come nearest to *bw*, and at least one; with *bw* ``None`` the bins
    are the fewest ticks that keep the face to 100 bins.  Volumes are binned
    at width *bw*, or a width chosen from the data when *bw* is ``None``;
    see :func:`histogram_edges`.

    ``x_range`` is the range of the value axis: the bins with a little room
    on each side, widened to at least ten bin widths so that a single bin is
    drawn as a bar with room around it, and never below zero.

    Parameters
    ----------
    events : pandas.DataFrame
        The events to count: ``timestamp``, ``direction`` and the *val* column.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *events*.
    val : str, optional
        The column to bin: ``"volume"`` (the default) or ``"price"``.  Another
        value raises ``ConfigError``.
    bw : float, optional
        The bin width (see above).  ``None`` (the default) chooses one from the
        data.
    price_from, price_to : float, optional
        Keep only the events priced from *price_from* to *price_to*.  ``None``
        (the default) sets no bound.
    tick_size : float, optional
        The price tick, for price bins (see above).  ``None`` (the default)
        reads it from the data.
    level : Level or str, optional
        This plot is drawn at L2 only: leave it out, or pass ``"L2"``.  ``None``
        or ``"L3"`` raises ``ConfigError``.
    """
    resolve_level("events_histogram", level)
    if val not in ("volume", "price"):
        raise ConfigError(f"val must be 'volume' or 'price', got {val!r}")
    start_time, end_time = _default_start_end(events, start_time, end_time)
    filtered = events[
        (events["timestamp"] >= start_time) & (events["timestamp"] <= end_time)
    ]
    if price_from is not None:
        filtered = filtered[filtered["price"] >= price_from]
    if price_to is not None:
        filtered = filtered[filtered["price"] <= price_to]
    edges = None
    x_range = None
    counts: dict[str, np.ndarray | None] = {"bid": None, "ask": None}
    if not filtered.empty:
        values = filtered[val].to_numpy(dtype=float)
        if val == "price":
            tick = (
                float(tick_size)
                if tick_size is not None
                else _price_tick(events, filtered[val].to_numpy())
            )
            edges, index = _whole_tick_bins(values, tick, bw)
        else:
            edges = histogram_edges(values, bw)
            if values.min() >= 0:
                edges[0] = max(edges[0], 0.0)
            index = np.clip(
                np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2
            )
        for direction in counts:
            side = (filtered["direction"] == direction).to_numpy()
            if side.any():
                counts[direction] = np.bincount(index[side], minlength=len(edges) - 1)
        width = float(np.diff(edges).max())
        reach = float(edges[-1] - edges[0])
        spare = max(0.02 * reach, (10 * width - reach) / 2)
        low = float(edges[0]) - spare
        if values.min() >= 0:
            low = max(low, 0.0)
        x_range = (low, float(edges[-1]) + spare)
    return {
        "events": filtered,
        "val": val,
        "bw": bw,
        "edges": edges,
        "bid_counts": counts["bid"],
        "ask_counts": counts["ask"],
        "x_range": x_range,
    }


def _whole_tick_bins(
    prices: np.ndarray, tick: float, bw: float | None, max_bins: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Bins of whole ticks for *prices*: the bin edges and the bin of each price.

    A bin holds as many ticks as come nearest to *bw*, and at least one; with
    *bw* ``None``, or when that would make more than ten times *max_bins*
    bins, the fewest ticks that keep the bins to *max_bins*.  The first edge
    lies half a tick below the lowest price and the last half a tick above
    the highest price of the last bin, so a bin of one tick is centred on its
    price.  An edge that would lie below zero is drawn at zero.

    Where most prices sit on a coarser grid than the tick, a bin holds a
    whole number of that grid's steps (:func:`_usual_price_step`).  A bin of
    nine ticks over prices ten ticks apart would hold no price at every
    tenth bin, and the histogram would fall to zero there.
    """
    ticks = np.rint(prices / tick).astype(np.int64)
    lowest = int(ticks.min())
    span = int(ticks.max()) - lowest + 1
    fewest = -(-span // max_bins)
    per_bin = fewest
    if bw is not None and bw > 0:
        per_bin = max(1, round(bw / tick), -(-span // (10 * max_bins)))
    step = _usual_price_step(ticks)
    per_bin = -(-per_bin // step) * step
    count = -(-span // per_bin)
    edges = (lowest - 0.5 + per_bin * np.arange(count + 1)) * tick
    if lowest >= 0:
        edges[0] = max(edges[0], 0.0)
    return edges, (ticks - lowest) // per_bin


GRID_MIN_GAPS = 20
"""The fewest gaps between prices that say what a venue's price grid is.  A
run with fewer prices is binned by the tick."""


def _usual_price_step(ticks: np.ndarray) -> int:
    """The gap, in ticks, between neighbouring prices over most of the price range.

    One on a market that uses every tick.  A venue with two price grids,
    such as tenths of a cent near 0 and whole cents elsewhere, gives the
    step of the grid that covers more of the range the prices span.
    """
    gaps = np.diff(np.unique(ticks))
    if gaps.size < GRID_MIN_GAPS:
        return 1
    steps, counts = np.unique(gaps, return_counts=True)
    return int(steps[np.argmax(steps * counts)])


def _halt_periods(
    halts: pd.DataFrame, start_time: pd.Timestamp, end_time: pd.Timestamp
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return the halt periods that overlap ``start_time`` to ``end_time``, cut to it.

    A halts table with a ``halt_code`` column has LOBSTER's codes: ``-1``
    starts a halt, ``0`` is a quoting period that is still part of it, and
    ``1`` ends it.  Each start is paired with the next end.  A start with no
    end runs to ``end_time``, and an end with no start covers the time from
    ``start_time``.  Without the column the rows carry no start or end, so
    each row is drawn as a band of 30 seconds each side.
    """
    ordered = halts.sort_values("timestamp")
    periods: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if "halt_code" not in ordered.columns:
        half = pd.Timedelta(seconds=30)
        periods = [(ts - half, ts + half) for ts in ordered["timestamp"]]
    else:
        opened: pd.Timestamp | None = None
        for ts, code in zip(ordered["timestamp"], ordered["halt_code"], strict=True):
            if code < 0:
                opened = ts if opened is None else opened
            elif code > 0:
                periods.append((start_time if opened is None else opened, ts))
                opened = None
        if opened is not None:
            periods.append((opened, end_time))
    return [
        (max(a, start_time), min(b, end_time))
        for a, b in periods
        if b >= start_time and a <= end_time
    ]


def prepare_trading_halts_data(
    trades: pd.DataFrame,
    halts: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
    *,
    level: Level | str | None = _UNSET,
    time_bins: int | None = SERIES_BINS,
) -> dict[str, Any]:
    """Prepare data for a trading-halts overlay chart.

    Draws vertical shaded bands on the trade price chart for halt
    periods.  Accepts either a halts DataFrame directly or extracts
    halt events (``raw_event_type == 7``) from the events DataFrame.

    A long price line is thinned to *time_bins* time steps by
    :func:`thin_frame`; ``None`` keeps every trade.  The payload's
    ``thinned`` says how many trades were kept.

    Parameters
    ----------
    trades : pandas.DataFrame
        The trades, for the price line: ``timestamp`` and ``price``.
    halts : pandas.DataFrame, optional
        The halts to shade.  ``None`` (the default) reads them from *events*.
    events : pandas.DataFrame, optional
        Events whose rows with ``raw_event_type == 7`` are the halts, read only
        when *halts* is ``None``.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw, both ends included.  ``None`` (the default) is the
        first and the last time of *trades*.
    level : None, optional
        This plot is level-less: leave it out, or pass ``None``.  ``"L2"`` or
        ``"L3"`` raises ``ConfigError``.
    time_bins : int or None, optional
        The most time steps a long series keeps, 1000 by default.
        ``None`` keeps every trade.
    """
    resolve_level("trading_halts", level)
    if (
        halts is None
        and events is not None
        and (
            "raw_event_type" in events.columns
            and events["raw_event_type"].notna().any()
            and (events["raw_event_type"] == 7).any()
        )
    ):
        halts = events[events["raw_event_type"] == 7].copy()

    has_halts = halts is not None and not halts.empty

    start_time, end_time = _default_start_end(trades, start_time, end_time)
    trades_f = trades[
        (trades["timestamp"] >= start_time) & (trades["timestamp"] <= end_time)
    ]

    halt_periods: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if has_halts:
        assert halts is not None
        halt_periods = _halt_periods(halts, start_time, end_time)

    trades_f, thinned = thin_frame(
        trades_f.sort_values("timestamp", kind="stable"),
        "timestamp",
        ["price"],
        time_bins,
        what="trades",
    )
    return {
        "trades": trades_f,
        "halt_periods": halt_periods,
        "has_halts": has_halts,
        "thinned": thinned,
    }


DATA_QUALITY_SLOTS = 1_000


DENSE_LANE = 0.25
"""The share of a lane its merged spans must cover before they are drawn
paler.  A few thin marks stay at full strength, or they cannot be seen."""

FAINTEST_SPAN = 0.25
"""The least strength a lane of merged spans is drawn at, as a share of full."""


def _merged_spans(
    start_ns: np.ndarray, end_ns: np.ndarray, min_width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Spans drawn at least *min_width* wide, with those that then touch merged.

    Returns the start, end, number of spans and summed length (in ns) of
    each merged span, in time order.
    """
    order = np.argsort(start_ns, kind="stable")
    start = start_ns[order]
    length = end_ns[order] - start
    end = np.maximum(start + length, start + min_width)
    reach = np.maximum.accumulate(end)
    first = np.ones(start.size, dtype=bool)
    first[1:] = start[1:] > reach[:-1]
    group = np.cumsum(first) - 1
    heads = np.flatnonzero(first)
    return (
        start[heads],
        np.maximum.reduceat(end, heads),
        np.bincount(group),
        np.bincount(group, weights=length),
    )


def _binned_marks(
    times_ns: np.ndarray, weights: np.ndarray, origin: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Marks at the first time in each slot of *width* ns, with counts and summed *weights*."""
    slot = (times_ns - origin) // width
    order = np.argsort(times_ns, kind="stable")
    slot, times_ns, weights = slot[order], times_ns[order], weights[order]
    first = np.ones(slot.size, dtype=bool)
    first[1:] = slot[1:] != slot[:-1]
    group = np.cumsum(first) - 1
    return (
        times_ns[first],
        np.bincount(group),
        np.bincount(group, weights=weights),
    )


def _plural(n: int, word: str) -> str:
    """*n* and *word*, with an ``s`` unless *n* is 1."""
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _in_window(
    start: pd.Series, end: pd.Series, lo: pd.Timestamp, hi: pd.Timestamp
) -> tuple[np.ndarray, np.ndarray]:
    """The spans that overlap ``[lo, hi]``, clipped to it, in UTC ns."""
    keep = ((end >= lo) & (start <= hi)).to_numpy()
    lo_ns, hi_ns = pd.Timestamp(lo).value, pd.Timestamp(hi).value
    s = np.clip(epoch_ns(start)[keep], lo_ns, hi_ns)
    e = np.clip(epoch_ns(end)[keep], lo_ns, hi_ns)
    return s, e


def prepare_data_quality_data(
    summary: DataQualitySummary,
    *,
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Data quality through time: when the audit found each problem.

    *summary* is a :class:`~ob_analytics.quality.DataQualitySummary`, as
    :meth:`~ob_analytics.pipeline.PipelineResult.audit` returns it.  The face
    draws three lanes on one time axis, each from one field of the summary:

    - Crossed book, from ``crossed_intervals``: each interval in which the
      book was crossed.
    - Stale orders, from ``stale_orders``: each stale order, from the trade
      that showed it was gone to its next event, or to the end of the
      capture (``stale_seconds``).
    - Sequence gaps, from ``sequence_breaks``: a mark at each sequence
      break, one kind for skipped numbers and one for steps back.

    Each lane's label gives the audit's own count, or says the check did
    not run.  A *start_time* or *end_time* with no time zone is read in the
    data's time zone.  When the stale check
    put trades in order by the venue's time, the stale orders are on that
    clock, and their label says so.  The time axis runs from
    *start_time* to *end_time*, by default from the first to the last time
    any lane holds.  Spans are drawn at least one thousandth of the axis
    wide, so a crossing of a millisecond still shows, and spans that then
    touch are drawn as one; marks in the same thousandth are drawn as one.
    The hover text gives what each drawn span or mark holds.

    The payload holds ``lanes`` (top first: each a ``label``, a ``color``
    name of the palette, ``spans`` with ``start``, ``end`` and ``text``, and
    ``marks``, a list of ``label``, ``color``, ``times`` and ``text``),
    ``x_range`` and ``notice``.  When neither a lane nor the arguments give
    a time, ``too_few`` says there is nothing to place, and the face draws
    that message in place of the chart.

    Parameters
    ----------
    summary : DataQualitySummary
        The audit to draw.
    start_time, end_time : pandas.Timestamp, optional
        The ends of the time axis.  ``None`` (the default) is the first and the
        last time any lane holds.
    """
    crossed = summary.crossed_intervals
    stale = summary.stale_orders
    gaps = summary.sequence_breaks
    stale_end = stale["disproved_at"] + pd.to_timedelta(stale["stale_seconds"], "s")
    gap_times = gaps["timestamp"].dropna()
    found = [
        t
        for t in (
            crossed["start"],
            crossed["end"],
            stale["disproved_at"],
            stale_end,
            gap_times,
        )
        if not t.empty
    ]
    tz = getattr(crossed["start"].dtype, "tz", None)
    start_time, end_time = (
        t.tz_localize(tz) if t is not None and t.tzinfo is None and tz else t
        for t in (
            None if start_time is None else pd.Timestamp(start_time),
            None if end_time is None else pd.Timestamp(end_time),
        )
    )
    lo = (
        start_time
        if start_time is not None
        else min((t.min() for t in found), default=None)
    )
    hi = (
        end_time
        if end_time is not None
        else max((t.max() for t in found), default=None)
    )
    payload: dict[str, Any] = {
        "lanes": [],
        "x_range": None,
        "notice": "",
        "too_few": "",
    }
    if lo is None or hi is None:
        payload["too_few"] = (
            "No data quality problem to place in time.\n"
            "The audit found no sequence gap, stale order or crossed book."
        )
        return payload
    lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
    if hi <= lo:
        hi = lo + pd.Timedelta(seconds=1)
    width = max((hi - lo).value // DATA_QUALITY_SLOTS, 1)
    tz = lo.tz
    none = np.array([], dtype=np.int64)
    merged = False

    def stamps(ns: np.ndarray) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime(ns, unit="ns", utc=True)).tz_convert(tz)

    def spans(
        s: np.ndarray, e: np.ndarray, describe: Callable[[int, float], str]
    ) -> dict[str, Any]:
        nonlocal merged
        if s.size == 0:
            return {"start": stamps(s), "end": stamps(e), "text": [], "strength": 1.0}
        start, end, count, length = _merged_spans(s, e, width)
        end = np.maximum(end, start + width)
        joined = bool((count > 1).any())
        merged = merged or joined
        drawn = float((end - start).sum())
        share = float(length.sum()) / drawn
        dense = drawn > DENSE_LANE * float((hi - lo).value)
        return {
            "start": stamps(start),
            "end": stamps(end),
            "text": [describe(int(n), ns / 1e9) for n, ns in zip(count, length)],
            "strength": min(1.0, max(share, FAINTEST_SPAN))
            if joined and dense
            else 1.0,
        }

    s, e = _in_window(crossed["start"], crossed["end"], lo, hi)
    crossed_detail = (
        f"{_share_text(summary.crossed_pct)} of the time, "
        f"{_plural(summary.crossed_episodes, 'episode')}"
        if summary.crossed_episodes
        else "never crossed"
    )
    crossed_lane = {
        "label": f"Crossed book\n{crossed_detail}",
        "color": "emphasis",
        "spans": spans(
            s,
            e,
            lambda n, sec: (
                f"{_plural(n, 'crossed interval')}, crossed for "
                f"{_plain_number(sec, 3)} s"
            ),
        ),
        "marks": [],
    }

    s, e = _in_window(stale["disproved_at"], stale_end, lo, hi)
    if summary.n_events == 0:
        stale_detail = "not checked: no per-order events"
    elif summary.n_trades == 0:
        stale_detail = "not checked: no trades"
    elif "clock" not in stale.attrs:
        stale_detail = "not checked"
    elif stale.empty:
        stale_detail = "none"
    else:
        stale_detail = _plural(len(stale), "order")
        if stale.attrs.get("clock") == "exchange_timestamp":
            stale_detail += ", on the venue's clock"
    stale_lane = {
        "label": f"Stale orders\n{stale_detail}",
        "color": "cancelled",
        "spans": spans(
            s,
            e,
            lambda n, sec: (
                f"{_plural(n, 'stale order')}, stale for "
                f"{_plain_number(sec, 3)} s in all"
            ),
        ),
        "marks": [],
    }

    gap_lane: dict[str, Any] = {
        "label": "Sequence gaps\nnot checked: no venue sequence",
        "color": "imbalance",
        "spans": spans(none, none, lambda n, sec: ""),
        "marks": [],
    }
    if summary.events_with_sequence:
        missing = (
            f"{summary.sequence_gaps:,} missing"
            if summary.sequence_kind is SequenceKind.CONTIGUOUS
            else "gaps not checked (sequence only rises)"
        )
        detail = f"{missing}, {summary.sequence_out_of_order:,} out of order"
        if summary.sequence_restarts:
            detail += f", {summary.sequence_restarts:,} restarts"
        gap_lane["label"] = f"Sequence gaps\n{detail}"
        rows = gaps[gaps["timestamp"].notna()]
        rows = rows[(rows["timestamp"] >= lo) & (rows["timestamp"] <= hi)]
        for label, color, part, describe in (
            (
                "skipped numbers",
                "imbalance",
                rows[~rows["out_of_order"]],
                lambda n, w: (
                    f"{_plural(int(w), 'message')} missing in {_plural(n, 'gap')}"
                ),
            ),
            (
                "steps back",
                "threshold",
                rows[rows["out_of_order"]],
                lambda n, w: f"{_plural(n, 'step')} back",
            ),
        ):
            if part.empty:
                continue
            times, count, weight = _binned_marks(
                epoch_ns(part["timestamp"]),
                part["missing"].to_numpy(dtype=np.float64),
                lo.value,
                width,
            )
            merged = merged or bool((count > 1).any())
            gap_lane["marks"].append(
                {
                    "label": label,
                    "color": color,
                    "times": stamps(times),
                    "text": [describe(int(n), w) for n, w in zip(count, weight)],
                }
            )

    lanes = [crossed_lane, stale_lane, gap_lane]
    notice = ""
    if merged:
        notice = (
            f"Problems less than {_duration_text_fine(pd.Timedelta(width))} apart "
            "are drawn as one, and paler where they hold a small share of that time."
        )
    payload.update(lanes=lanes, x_range=(lo, hi), notice=notice)
    return payload


def _duration_text_fine(step: pd.Timedelta) -> str:
    """*step* in words, to the millisecond below a second."""
    seconds = step.total_seconds()
    if seconds >= 1:
        return f"{_plain_number(seconds, 2)} s"
    return f"{_plain_number(seconds * 1e3, 2)} ms"
