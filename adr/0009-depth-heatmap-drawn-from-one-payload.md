---
status: accepted
date: 2026-11-30
decided: "2026-11-30 (#581)"
---

# Every backend draws the depth heatmap from one payload

`prepare_depth_heatmap_data` in `ob_analytics/visualization/_data_depth.py` makes
every value the heatmap's colours and opacity depend on. The three renderers
read these values and compute none of their own.

`adr/0011-depth-heatmap-colour-scale.md` replaces decision 3 below (no size
is drawn faint any more) and changes the colour range of decision 2. The rest
of this record stands.

## Context

Before this change the heatmap was three different pictures:

- Plotly binned the depth rows into an image inside the renderer. Bokeh drew
  one dot per depth row. Matplotlib drew one line per price level.
- Matplotlib mapped volume to colour with its own norm. Plotly and Bokeh used
  `biased_color_norm`.
- Each renderer drew a level faint when its size was under 1. Sizes are in the
  instrument's units, so 1 is one BTC or one share. On the bundled BTC sample
  95% of the level rows were faint; on a share book none were.

## The decision

1. **The payload holds the image.** `image` is `depth_raster` of the levels:
   price rows by time columns, each cell the largest volume that covers it.
   All three backends draw this image, so they show the same picture.
   Matplotlib used to draw one line per level.
2. **One colour rule.** Every renderer maps volume to colour with
   `biased_color_norm` between the payload's `color_limits`, and labels the
   colour bar with the ticks that function returns.
3. **The faint limit comes from the data.** `faint_below` is the 0.1 quantile
   (`FAINT_QUANTILE`) of the positive level sizes. `level_alpha` turns it into
   the opacity of each level or cell. No renderer holds a size constant.

The 0.1 quantile was chosen by looking at the heatmap on the bundled BTC
sample and on a synthetic share book with sizes in the hundreds. At 0.1, 10%
of the level rows are faint on both, and 17% and 21% of the image cells.
At 0.25 the BTC picture is cleaner, but most of the share book's deep levels
fade out.

Making the image costs 0.15 s on the bundled sample (310,000 depth rows) and
about 3 s and 550 MiB more memory on 5 million rows. Matplotlib no longer
draws one line segment per depth row, which cost more than that.

## What would reopen this

A user who needs a different faint share would need a setting for the
quantile; today it is a module constant. The image has at most 1,000
columns and 600 price rows, so a very wide figure, or a book of more than 600
price steps, shows less detail than one line per level did.
