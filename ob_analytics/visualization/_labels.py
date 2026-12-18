"""The words and numbers every backend writes on a plot.

One rule each for the text that more than one face shows, so a face reads the
same in Matplotlib, Plotly and Bokeh:

* **Time.**  Every time axis names its zone: its label is
  :func:`time_axis_label`, and an instant is written by :func:`instant_text`.
  The zone is UTC unless the plot is drawn for a run with a session time
  zone.
  A text that a prepare step writes reads its times with
  :func:`clock_reading` and names the same zone.
* **Time with no data.**  A run can hold a stretch of time with no data: a
  night the market was closed, or a capture that stopped.  A time axis leaves
  those spans out (:func:`time_cuts`) and says so (:func:`time_cuts_text`).
* **Sizes.**  A size or volume axis names its unit with :func:`size_label`.
  The unit is :data:`SIZE_UNIT` unless the plot is drawn with the name of the
  instrument's unit (BTC, shares, contracts).
* **Numbers.**  A number is written in full with a comma between thousands:
  :func:`format_number` for one value, :func:`format_tick` for the ticks of
  an axis.  Only a value too small or too large to read in full takes a power
  of ten.

The zone, the unit and the time cuts of the plot being drawn are set with :func:`plot_words`
and read by the functions above, so a renderer does not pass them on.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ob_analytics.visualization._clock import on_clock

TIME_ZONE = "UTC"

TIME_AXIS_LABEL = f"Time ({TIME_ZONE})"

SIZE_UNIT = "instrument units"

_SMALL = 1e-4
_LARGE = 1e15

_SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

_MAX_TICK_DECIMALS = 10


@dataclass(frozen=True)
class PlotWords:
    """The zone and the unit the plot being drawn writes.

    Attributes
    ----------
    time_zone : str
        The zone of the time axis: ``"UTC"``, or the IANA name of the run's
        session time zone, such as ``"America/New_York"``.
    size_unit : str
        The name of the instrument's unit, such as ``"BTC"``, or
        :data:`SIZE_UNIT` when it is not known.
    time_cuts : tuple of (pandas.Timestamp, pandas.Timestamp)
        The spans of time the run has no data in, as UTC instants: the last
        time before each span and the first one after it.  A time axis
        leaves them out.  Empty when the run has none, or they are not
        known.
    price_unit : str
        What a price is on this market, such as ``"0 to 1; pays 1 if the
        outcome happens"`` on a prediction market.  Empty when it is not
        known: a price axis then reads ``Price``.
    """

    time_zone: str = TIME_ZONE
    size_unit: str = SIZE_UNIT
    time_cuts: tuple[tuple[pd.Timestamp, pd.Timestamp], ...] = ()
    price_unit: str = ""


_DEFAULT_WORDS = PlotWords()

_WORDS: ContextVar[PlotWords] = ContextVar("plot_words", default=_DEFAULT_WORDS)


@contextmanager
def plot_words(
    session_tz: str | None = None,
    size_unit: str | None = None,
    time_cuts: Iterable[tuple[Any, Any]] | None = None,
    price_unit: str | None = None,
) -> Generator[PlotWords]:
    """Set the zone, the units and the time cuts of the plots drawn inside the block.

    A value left as ``None`` keeps what an enclosing block set, or the
    default (UTC, :data:`SIZE_UNIT`, no cuts, no price unit) when there is
    none.  An empty
    *time_cuts* takes the cuts away.  The words go back to what they were
    when the block ends.
    """
    current = _WORDS.get()
    cuts = (
        current.time_cuts
        if time_cuts is None
        else tuple((pd.Timestamp(a), pd.Timestamp(b)) for a, b in time_cuts)
    )
    words = PlotWords(
        session_tz or current.time_zone,
        size_unit or current.size_unit,
        cuts,
        price_unit or current.price_unit,
    )
    token = _WORDS.set(words)
    try:
        yield words
    finally:
        _WORDS.reset(token)


def time_zone() -> str:
    """The zone of the time axis of the plot being drawn."""
    return _WORDS.get().time_zone


def size_unit() -> str:
    """The name of the size unit of the plot being drawn."""
    return _WORDS.get().size_unit


def time_cuts() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The spans a time axis leaves out, on the clock of the plot being drawn.

    Each span is the last time before a stretch with no data and the first
    time after it.  The times are moved to the plot's zone as a renderer's
    payload is (:func:`~ob_analytics.visualization._clock.on_clock`), so
    they compare with the times the renderer draws.
    """
    words = _WORDS.get()
    return [
        (on_clock(start, words.time_zone), on_clock(end, words.time_zone))
        for start, end in words.time_cuts
    ]


def time_cuts_text() -> str:
    """What a time axis says about the spans it leaves out, or ``""`` with none.

    One span is named by its clock times, ``no data from 20:00 to 04:00,
    left out (grey band)``, with the day when it is a day long or more.
    More spans are counted.  The words name the band each backend shades
    where the time was left out.
    """
    cuts = time_cuts()
    if not cuts:
        return ""
    if len(cuts) > 1:
        return f"{len(cuts)} spans with no data, left out (grey bands)"
    start, end = cuts[0]
    fmt = "%H:%M" if end - start < pd.Timedelta(days=1) else "%b %d %H:%M"
    return f"no data from {start:{fmt}} to {end:{fmt}}, left out (grey band)"


def price_label(what: str = "Price", unit: str = "") -> str:
    """The label of a price axis: *what* it shows, then what a price is.

    ``Price`` on most markets.  Inside ``plot_words(price_unit="0 to 1; pays
    1 if the outcome happens")`` it reads ``Price (0 to 1; pays 1 if the
    outcome happens)``.  *unit* is what a price is when the plot words name
    none: ``price_label("Spread", "quote currency")`` reads ``Spread (quote
    currency)`` on most markets.
    """
    unit = _WORDS.get().price_unit or unit
    return f"{what} ({unit})" if unit else what


def time_axis_label() -> str:
    """The label of a time axis: ``Time (UTC)`` or ``Time (America/New_York)``."""
    return f"Time ({time_zone()})"


def size_label(what: str, detail: str = "") -> str:
    """The label of a size axis: *what* it measures, then the unit.

    *detail* says more about the axis and goes after the unit::

        size_label("Volume traded")
        # 'Volume traded (instrument units)'
        size_label("Resting volume", "asks above zero, bids below")
        # 'Resting volume (instrument units; asks above zero, bids below)'

    Inside ``plot_words(size_unit="BTC")`` the first reads
    ``'Volume traded (BTC)'``.
    """
    unit = size_unit()
    inside = f"{unit}; {detail}" if detail else unit
    return f"{what} ({inside})"


def instant_text(timestamp: Any) -> str:
    """One instant as every face writes it: ``2026-11-10 14:59:59 UTC``.

    *timestamp* is read as it is and the zone of the plot being drawn is
    written after it.  A renderer's times are on that zone's clock already
    (see :func:`~ob_analytics.visualization._clock.on_clock`).
    """
    return f"{timestamp:%Y-%m-%d %H:%M:%S} {time_zone()}"


def clock_reading(timestamp: Any, fmt: str) -> str:
    """A UTC time from a run's table, read on the clock of the plot being drawn.

    For a text that a prepare step writes, such as a notice line or a tick
    label: the step holds times that
    :func:`~ob_analytics.visualization._clock.on_clock` has not moved yet.
    *fmt* is a ``strftime`` format.  A time with no zone is read as UTC, and
    a time in another zone is the same instant.  The reading holds no zone
    name: the caller writes :func:`time_zone` next to it, as a time axis
    does.
    """
    instant = pd.Timestamp(timestamp)
    if instant.tz is not None:
        instant = instant.tz_convert(TIME_ZONE)
    return on_clock(instant, time_zone()).strftime(fmt)


def format_number(value: float, digits: int = 4) -> str:
    """*value* as a plot writes one number.

    Written in full, rounded to *digits* significant figures and never to
    fewer than its whole part, with a comma between thousands: ``2,000``,
    ``160,000``, ``0.01232``.  A value under 0.0001 or of 16 digits or more
    takes a power of ten: ``3.359 × 10⁻¹⁰``.  Zero is ``0``, and a value that
    is not a number is an empty string.
    """
    value = float(value)
    if not math.isfinite(value):
        return ""
    if value == 0:
        return "0"
    size = abs(value)
    if size < _SMALL or size >= _LARGE:
        mantissa, exponent = f"{value:.{max(digits - 1, 0)}e}".split("e")
        power = str(int(exponent)).translate(_SUPERSCRIPTS)
        return f"{mantissa} × 10{power}"
    whole_digits = math.floor(math.log10(size)) + 1
    decimals = max(digits - whole_digits, 0)
    text = f"{round(value, decimals):,.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def tick_decimals(ticks: Iterable[float]) -> int:
    """The fewest decimals that write each of *ticks* in full."""
    values = [float(t) for t in ticks if math.isfinite(float(t))]
    if not values:
        return 0
    span = max(abs(v) for v in values) or 1.0
    for decimals in range(_MAX_TICK_DECIMALS + 1):
        if all(abs(round(v, decimals) - v) <= span * 1e-9 for v in values):
            return decimals
    return _MAX_TICK_DECIMALS


def format_tick(value: float, decimals: int = 0) -> str:
    """One tick label: *value* with *decimals* decimals and a comma between thousands.

    A value too small to show at 10 decimals, or of 16 digits or more, is
    written by :func:`format_number`.
    """
    value = float(value)
    if not math.isfinite(value):
        return ""
    size = abs(value)
    if size >= _LARGE or (0 < size < 10.0**-_MAX_TICK_DECIMALS):
        return format_number(value, 3)
    text = f"{value:,.{decimals}f}"
    return text[1:] if float(text.replace(",", "")) == 0 and text[0] == "-" else text


NOTICE_LINE_CHARS = 130
"""The most characters on one line of a plot's note in Plotly and Bokeh.  A
longer note runs past the edge of a gallery panel, where it is cut."""


def notice_lines(notice: str) -> list[str]:
    """The lines of *notice*, each at most :data:`NOTICE_LINE_CHARS` long.

    A line break the note has already is kept.  Plotly and Bokeh do not wrap
    a title, so a renderer writes these lines one under the other.
    """
    return [
        line
        for part in notice.splitlines()
        for line in (textwrap.wrap(part, NOTICE_LINE_CHARS) or [""])
    ]
