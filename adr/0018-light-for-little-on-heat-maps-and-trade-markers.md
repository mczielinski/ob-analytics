---
status: accepted
date: 2026-12-10
decided: "2026-12-10 (plot review)"
supersedes: "0011 (the colour order of decision 1, and decision 5 for a level on a coarser grid)"
---

# Heat maps are light for a small value, and a trade tape sizes its markers for the tape it draws

A review of every gallery plot on AAPL, Bitstamp, three Polymarket markets
and five Kalshi markets found four places where the colour or the size of a
mark told the reader something the data did not say. This record holds the
rules that replaced them.

## Context

- **The depth heatmap drew the smallest sizes darkest.** Its map ran from
  dark purple for a small size to yellow for a large one. On a white page
  the dark cells stand out, so thin levels looked like the most important
  ones, and the black midprice could not be seen where it crossed them.
- **A level on a coarse price grid was a thin stripe.** Kalshi quotes in
  0.001 below 0.10 and above 0.90, and in 0.01 between. Every row of the
  heatmap was 0.001 tall, so the book between 0.10 and 0.90 was drawn as
  stripes with nine blank rows between each two, as if nothing rested there.
- **Three count maps started at white.** Order Activity, Cancellations and
  the queue composition panel used a white-to-blue map from the lowest
  value. A cell with one change, or an order placed a moment ago, looked
  like a cell with nothing in it.
- **Trade markers hid each other and stopped growing.** A tape of 12,000
  trades drew every marker at full size, so the markers made one band and
  the side drawn last was the only colour to see: the same AAPL trades
  looked all green on one tape and all magenta on another. The size scale
  ended at the 95th percentile, so a trade of 140,000 shares was drawn the
  same as one of 120.

## The decision

1. **The depth heatmap runs from light yellow for the smallest size to dark
   purple for the largest** (`DEPTH_COLORMAP`, the reversed viridis map, in
   all three backends). A cell with size is still solid and a cell with no
   size is still blank, as ADR 0011 decided; only the order of the colours
   changes. The scale, its limits and its ticks are those of ADR 0011.
2. **A level on a coarser price grid is drawn as tall as its grid step.**
   `_reach_of_a_coarse_level` reads the grid from the levels: a level whose
   neighbours on both sides are the same number of ticks away, at a price
   that is a whole multiple of that distance, is on that grid, and so is a
   level that far from one. It fills the rows of its step and never more
   than half the way to the next level. Every other level is one price step
   tall, as before.
3. **Counts and ages use one blue ramp whose lowest colour shows on white**
   (`SEQUENTIAL_RAMP` in `_palette.py`: the ColorBrewer Blues ramp without
   its two palest steps).
4. **A trade tape sizes its markers with `trade_marker_scale`.**
   - The diameter grows as the cube root of the volume up to the 95th
     percentile, and by the log of the volume above it, so the largest trade
     is the largest marker. The size key names the largest trade.
   - Above 600 markers on a tape (`CROWDED_TAPE`) every area is made
     smaller in proportion, down to a sixteenth.
   - Every tape, and the trade dots of Price View, draw the two sides in
     the alternating layers of `trade_tape_layers`.

## Considered and rejected

- **Keep the dark-for-small heatmap and draw the midprice in white.** The
  line would then be lost on blank rows, which ADR 0011 already found.
- **Read the price grid of a venue from its rules.** A run does not record
  a tick schedule, only one tick size.
- **Make every heatmap row as tall as the gap to the next level.** A sparse
  book on a fine grid would then show levels many ticks tall.
- **Draw trades with transparency in place of smaller markers.** Where two
  sides overlap the colours mix into a third colour that is on no legend.
- **End the marker scale at the largest trade.** One trade of a thousand
  times the usual size would make every other marker a dot.

## What would reopen this

- A dark theme: light-for-small then puts the smallest sizes nearest to
  the background's opposite, and the order may need to follow the theme.
- A venue whose coarse grid is not a whole multiple of its fine one, or a
  sparse book that happens to be evenly spaced: the grid is a guess from
  the levels, and it is capped at 100 ticks (`COARSE_LEVEL_MAX_STEPS`).
- A run that records its tick schedule makes the guess unnecessary.

## Consequences

- A heatmap made before this change has the opposite colour order. The
  colour bar says which is which.
- `lollipop_marker_areas` no longer ends at its `hi` area: the trades above
  the reference quantile go up to 200.
- The L3 tape's payload gains `size_key` and `mid_label`, and its legend
  names the mid line, the resting spans and the sizes.
