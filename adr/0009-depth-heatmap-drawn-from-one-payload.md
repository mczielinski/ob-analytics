---
status: accepted
date: 2026-11-30
decided: "2026-11-30 (#581)"
---

# Every backend draws the depth heatmap from one payload

`prepare_depth_heatmap_data` in `ob_analytics/visualization/_data.py` makes
every value the heatmap's colours and opacity depend on. The three renderers
read these values and compute none of their own.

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
   Plotly and Bokeh draw this image. Matplotlib draws the levels as lines,
   because a saved figure is drawn once at full size and a line per level is
   sharper there; it uses the same colours and opacity.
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

The image is made for every backend, Matplotlib included, so the payload is
the same whichever backend draws it. It costs 0.15 s on the bundled sample
(310,000 depth rows) and about 3 s and 550 MiB more memory on 5 million rows.
Drawing that many rows as lines costs more than that.

## What would reopen this

A user who needs a different faint share would need a setting for the
quantile; today it is a module constant. A Matplotlib figure of a book with
very many levels might draw faster from the image than from the lines.
