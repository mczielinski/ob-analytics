---
status: accepted
date: 2026-12-07
decided: "2026-06-14 (commit 51c8dfdc)"
---

# Depth colour ramps are dark at the touch, with one hue per side

The depth-bands face stacks the volume of each side of the book in bands of
distance from the touch. Each band gets a colour from `_depth_band_palette` in
`ob_analytics/visualization/_data_depth.py`. This record says how those colours are
chosen. It was written later, from code comments and the commit that made the
change. It was changed on 2026-12-08, when the ramps began to take their hues
from the theme.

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
2. **Hue tells the side, and the theme sets the hue.** The bid ramp has the
   hue of the theme's `Palette.bid` and the ask ramp the hue of
   `Palette.ask`: blue and vermillion by default, as on every other face. Only
   the hue is taken. A gray, black or white side colour has no hue and gives a
   gray ramp.
3. **Both sides share one luminance ramp.** The face sets the luminance of
   both ends itself: 0.285 at the touch and 0.915 at the farthest band, with
   the weights `0.2126, 0.7152, 0.0722` on the RGB values. Each end is the
   strongest colour of the hue at that luminance, and the steps between are
   linear. So the two sides have the same luminance at every step for any two
   side colours. Both read dark to light from the touch in grayscale print,
   and hue alone tells them apart in colour. The weights are applied to the
   sRGB values as they are. A grayscale conversion that first undoes the sRGB
   gamma shows almost no difference between the sides for the default colours
   (0.2 in CIE L*), but can for others (13 for green and purple).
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
- **Fixed end colours for each side.** The first form of this decision wrote
  them into the code, close to the ColorBrewer Blues and Oranges ramps. This
  face then had a blue and an orange of its own, and a custom theme changed
  every face but this one.
- **The theme's colours as the dark ends.** The two defaults differ in
  luminance, and so can any pair a user picks, so the sides would not match
  in grayscale.
- **One ramp for both sides.** It left the y sign as the only cue for the
  side.
- **One legend entry per band.** At 20 bands per side it gave 40 entries,
  most of them shades that cannot be told apart.

## What would reopen this

A face where the far bands matter more than the near-touch ones, such as a
study of deep liquidity, could want the ramp the other way round. A larger
number of bands does not reopen this: the ramp is linear between the two ends
at any count.

## Consequences

- `tests/test_chart_data.py` checks that the ramp is monotonic and dark at
  the touch. `tests/test_depth_band_colours.py` checks that the ramps follow
  the theme's side colours and keep the same luminance on both sides.
- Two side colours with the same hue give two ramps that look the same. The
  sign of the y axis then tells bids from asks.
- The theme reaches the renderers, not the prepare function. The Matplotlib
  and Plotly renderers build the band colours with `depth_band_colors` and
  draw the bands that `legend_entries` names. The colours in the payload's
  `colors_dict` and `legend_entries` are those of the default palette.

## Related

- `adr/0009-depth-heatmap-drawn-from-one-payload.md`: the colours of the depth
  heatmap, which is a different face.
