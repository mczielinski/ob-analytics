"""The words and numbers every backend writes on a plot.

One rule each for the text that more than one face shows, so a face reads the
same in Matplotlib, Plotly and Bokeh:

* **Time.**  Every time axis is in UTC and says so: its label is
  :data:`TIME_AXIS_LABEL`, and an instant is written by :func:`instant_text`.
* **Sizes.**  A size or volume axis names its unit with :func:`size_label`.
  A run does not know the name of its instrument's unit (BTC, shares,
  contracts), so the unit is written as :data:`SIZE_UNIT`.
* **Numbers.**  A number is written in full with a comma between thousands:
  :func:`format_number` for one value, :func:`format_tick` for the ticks of
  an axis.  Only a value too small or too large to read in full takes a power
  of ten.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

TIME_ZONE = "UTC"

TIME_AXIS_LABEL = f"Time ({TIME_ZONE})"

SIZE_UNIT = "instrument units"

_SMALL = 1e-4
_LARGE = 1e15

_SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

_MAX_TICK_DECIMALS = 10


def size_label(what: str, detail: str = "") -> str:
    """The label of a size axis: *what* it measures, then the unit.

    *detail* says more about the axis and goes after the unit::

        size_label("Volume traded")
        # 'Volume traded (instrument units)'
        size_label("Resting volume", "asks above zero, bids below")
        # 'Resting volume (instrument units; asks above zero, bids below)'
    """
    inside = f"{SIZE_UNIT}; {detail}" if detail else SIZE_UNIT
    return f"{what} ({inside})"


def instant_text(timestamp: Any) -> str:
    """One instant as every face writes it: ``2026-11-10 14:59:59 UTC``."""
    return f"{timestamp:%Y-%m-%d %H:%M:%S} {TIME_ZONE}"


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
