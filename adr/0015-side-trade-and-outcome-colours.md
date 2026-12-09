---
status: accepted
date: 2026-12-08
decided: "2026-12-08 (#645)"
---

# Book sides, trade sides and order outcomes each have colours of their own

A plot colours three different things: the side of a resting order (bid,
ask), the side that took liquidity in a trade (buy, sell), and what became
of an order (filled, partly filled, cancelled). Each of the three has its
own colours in `ob_analytics/visualization/_palette.py`. Every colour that
draws a mark has a contrast of 3 to 1 or more against white.

## Context

Before this record, ask and sell were the same vermillion (`#D55E00`), and
buy and filled were the same green (`#009E73`). On the Price View a sell dot
lay on the best-ask line in the same colour. A reader could not tell a book
side from a trade side by colour.

Five colours were also too pale on a white background. WCAG asks for 3 to 1
for a mark that carries meaning. Measured: cancelled 2.25, threshold 2.19,
series 2.46, spread fill 2.64, secondary axis 1.66.

Two limits shape the choice:

- Bid blue (`#0072B2`) and ask vermillion (`#D55E00`) stay. The depth-band
  ramps are matched to them (ADR 0010, issue #628), and they are the look of
  every book face.
- About one man in twelve does not tell red from green. A colour pair has to
  stay apart under simulated deuteranopia and protanopia (Machado matrices),
  not only for full colour vision.

## Options for sell

Distances are between two colours in sRGB, divided by the longest distance
possible, for full colour vision, deuteranopia and protanopia. The lowest of
a colour's distances to bid, ask and buy is what counts.

| Sell colour | Contrast on white | Lowest distance to bid, ask, buy |
| --- | --- | --- |
| `#D55E00`, as before | 3.87 | 0.00 (it is the ask colour) |
| `#AA4499` purple | 5.26 | 0.08 (bid, protanopia) |
| `#882255` wine | 8.73 | 0.19 |
| `#8E0152` dark magenta | 9.23 | 0.20 |
| `#551133`, the best a search found | 13.87 | 0.31 |

A mid purple is far from green for full colour vision and close to bid blue
for a reader who is colour-blind. The darkest colours score best but read as
black on a thin stem. Dark magenta keeps a hue a reader can name and stays
0.20 or more from the other three.

## Decision

| Field | Before | Now | Contrast now |
| --- | --- | --- | --- |
| `bid` | `#0072B2` | no change | 5.19 |
| `ask` | `#D55E00` | no change | 3.87 |
| `buy` | `#009E73` | no change | 3.42 |
| `sell` | `#D55E00` | `#8E0152` dark magenta | 9.23 |
| `filled` | `#009E73` | `#332288` indigo | 12.17 |
| `partial` | `#CC79A7` | no change | 3.06 |
| `cancelled` | `#E69F00` | `#5C4505` brown | 9.10 |
| `threshold` | `#f39c12` | `#B9770E` | 3.68 |
| `series` | `#5dade2` | `#2E86C1` | 3.97 |
| `spread_fill` | `#9aa0a6` | `#80868B` | 3.68 |
| `secondary_axis` | `#f1c40f` | `#9A7D0A` | 3.95 |

Pairs of the side and trade colours, lowest of the three distances:
bid and ask 0.42, bid and buy 0.17 (full colour vision; 0.23 colour-blind),
bid and sell 0.23, ask and buy 0.27, ask and sell 0.29, buy and sell 0.20.
Buy and sell also differ in lightness (0.26 and 0.06), so they stay apart in
grayscale.

The outcome colours among themselves: filled and partial 0.35, filled and
cancelled 0.32, partial and cancelled 0.42. Filled and buy: 0.31.

Cancelled against the colours of the other two sets, lowest of the three
distances: ask 0.15, sell 0.16, buy 0.31, bid 0.39. Against the dark price
line (`#222222`): 0.15.

A test checks the 3 to 1 contrast of the ten colours a mark is drawn in
(bid, ask, buy, sell, filled, cancelled, threshold, series, spread fill and
secondary axis), and checks that the side, trade and outcome colours all
differ.

## Consequences

- Sells are dark magenta on every face, not vermillion. Filled orders are
  indigo, not green. Card notes and tutorial text that name a colour say the
  new one.
- `hidden_trade` stays yellow (`#F0E442`, contrast 1.32). It is always drawn
  with a dark edge, and the test leaves it out.
- `spread_fill` meets 3 to 1 as a solid colour. Faces draw the spread band
  at 20% to 35% opacity, so the band itself is paler; the lines at its edges
  carry the reading.
- Cancelled is brown, the amber it was made darker. The first choice of this
  record was a dark amber (`#A67C00`, contrast 3.82). For a reader with a
  red-green colour deficiency it was 0.03 from ask, where the amber before
  this record (`#E69F00`) was 0.14. The two meet on the per-order Order
  Activity map and in the event strip of Liquidity at the Touch. The brown is
  0.15 from ask. A brown that is farther from ask is nearer to the dark price
  line: 0.15 from each is the most this hue gives. A hue with more room
  (a blue or a green) is the hue of bid, filled or buy.
- Bid and buy are 0.17 apart for full colour vision, as before. No face in
  the gallery draws a bid mark and a buy mark of the same shape.
- A theme with its own `Palette` is not checked. The rule holds for the
  default.
- Issue #628 (depth-band ramps should take their hue from the theme) is not
  changed by this record: bid and ask keep their colours.
