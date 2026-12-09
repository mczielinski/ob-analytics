"""The colours of the plots can be told apart and read on a white page.

A book side (bid, ask), a trade side (buy, sell) and an order outcome (filled,
cancelled) each have their own colour, and each colour a mark is drawn in has
a contrast of 3:1 or more with white.  See
``adr/0015-side-trade-and-outcome-colours.md``.
"""

from __future__ import annotations

import pytest

from ob_analytics.visualization._palette import Palette


def _luminance(colour: str) -> float:
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_on_white(colour: str) -> float:
    return 1.05 / (_luminance(colour) + 0.05)


class TestColours:
    @pytest.mark.parametrize(
        "token",
        [
            "bid",
            "ask",
            "buy",
            "sell",
            "filled",
            "cancelled",
            "threshold",
            "series",
            "spread_fill",
            "secondary_axis",
        ],
    )
    def test_a_mark_colour_has_three_to_one_contrast_on_white(self, token: str) -> None:
        assert _contrast_on_white(getattr(Palette(), token)) >= 3.0

    def test_book_side_trade_side_and_outcome_have_their_own_colours(self) -> None:
        pal = Palette()
        colours = [pal.bid, pal.ask, pal.buy, pal.sell, pal.filled, pal.cancelled]
        assert len(set(colours)) == len(colours)
