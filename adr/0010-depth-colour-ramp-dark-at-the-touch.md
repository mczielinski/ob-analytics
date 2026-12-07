---
status: accepted
date: 2026-12-07
decided: "2026-06-14 (commit 51c8dfdc)"
---

# Depth colour ramps are dark at the touch, with one hue per side

The depth-bands face stacks the volume of each side of the book in bands of
distance from the touch. Each band gets a colour from `_depth_band_palette` in
`ob_analytics/visualization/_data.py`. This record says how those colours are
chosen. It was written later, from code comments and the commit that made the
change.

## Context

The first version of the face was hard to read:

- The band nearest the touch was the palest and the far bands were the
  darkest. The liquidity a trader can act on was the least visible, and the
  chart looked like one dark block.
- Both sides used the same ramp. Only the sign of the y axis told bids from
  asks.
- The legend had one entry per band and side: 40 entries for 20 bands.

## The decision

1. **Dark at the touch.** On each side, the band nearest the touch is the
   darkest. Each band out from the touch is lighter than the one before,
   so the ramp reads as an order, not as a set of unrelated colours.
2. **Hue tells the side.** Bids are blue and asks are orange, the same
   pairing as the package's colour-blind-safe side colours. The ramp holds
   its own dark and pale end colours for each hue in `_VP_HUE_ANCHORS`, close
   to the ColorBrewer Blues and Oranges ramps. It does not read the theme's
   `Palette.bid` and `Palette.ask`.
3. **Both sides share one luminance ramp.** The dark and pale ends of the two
   hues are matched in luminance. With the weights
   `0.2126, 0.7152, 0.0722` on the RGB values, the two sides differ by no more
   than 0.02 at any step (0.013 measured). So both sides read dark to light
   from the touch in grayscale print, and hue alone tells them apart in
   colour.
4. **The near-touch band sits against the zero line.** The prepare function
   orders the band columns touch first before it stacks them, so the darkest
   band is next to the axis.
5. **The legend shows three depths per side.** `legend_entries` holds the
   touch band, the middle band and the far band of each side: six swatches
   that show both the hue and the fade. With fewer than three bands, it holds
   each band once.

## Considered and rejected

- **Pale at the touch.** This was the first ramp. It hid the near-touch
  liquidity, which is the most important part of the chart.
- **One ramp for both sides.** It left the y sign as the only cue for the
  side.
- **One legend entry per band.** At 20 bands per side it gave 40 entries,
  most of them shades that cannot be told apart.

## What would reopen this

A face where the far bands matter more than the near-touch ones, such as a
study of deep liquidity, could want the ramp the other way round. A change to
the anchors in `_VP_HUE_ANCHORS` must keep the two hues matched in
luminance, or decision 3 no longer holds. Making the ramp follow the theme's
side colours would need the same check on every pair of colours a user can
choose. A larger number of bands does not reopen this: the ramp is linear
between the two ends at any count.

## Consequences

- `tests/test_chart_data.py` checks that the ramp is monotonic and dark at
  the touch. Its check that the two hues share luminance allows a difference
  of 0.08, looser than the 0.02 the anchors meet.
- A custom theme changes the side colours of every other face, but not of
  this one. #628 tracks building the ramps from the theme's hues.
- The Matplotlib and Plotly renderers draw the six `legend_entries` and do not
  build their own legend from the bands.

## Related

- `adr/0009-depth-heatmap-drawn-from-one-payload.md`: the colours of the depth
  heatmap, which is a different face.
