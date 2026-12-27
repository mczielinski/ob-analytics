---
status: accepted
date: 2026-12-07
decided: "2026-12-07 (#638)"
supersedes: "0009 (decision 3, the faint limit, and the colour range of decision 2)"
---

# The depth heatmap draws every size solid, on a log scale between round limits

This record replaces decision 3 of
`adr/0009-depth-heatmap-drawn-from-one-payload.md` (the faint limit) and
changes the colour range of its decision 2. The rest of that record stands:
one payload, one image, one colour function for all three backends.

*Changed by [0018](0018-light-for-little-on-heat-maps-and-trade-markers.md)
on 2026-12-10: the colours now run from light for a small size to dark for a
large one, and a level on a coarser price grid is as tall as its grid step.*

## Context

A review of the heatmap on a Kalshi market, a Polymarket market, live
Bitstamp and a day of AAPL found three faults in the colour rule.

- **Small size looked like no size.** The smallest tenth of the sizes was
  drawn at opacity 0.1. On the Kalshi market one level was in view. It held
  3.50 to 3.52 million contracts for two minutes, and the plot showed a grey
  block there that read as missing data. On Bitstamp and Polymarket most of
  the plot was grey.
- **The scale ran from the smallest to the largest size on screen.** With one
  level in view the scale was that level's own range, so a change of 21% went
  from the darkest colour to the brightest.
- **The scale was linear.** Sizes in a book differ by factors of a thousand
  or more. A few large levels took the whole range and nearly every other
  cell was dark purple.

The colour bar also had ticks on values such as 3,336 and 1.0e-08, and a
single level was drawn as tall as the whole plot, because one level alone has
no gap to measure a price step from.

## The decision

1. **A cell with size is solid. A cell with no size is blank.** No size is
   drawn faint. A small size takes the dark end of the scale, and only a cell
   with no resting size shows the plot's background. The legend names the
   blank cell with the payload's `blank_label`. When unchanged levels are left
   out of the plot, their rows are blank too, and the label gives their
   number.
2. **The default scale is logarithmic.** `col_bias` now defaults to `0`. Equal
   ratios of size are equal distances on the colour bar. `col_bias=1.0` is
   still linear and a value between 0 and 1 is still a power law.
3. **The limits are round and do not follow one level.** `color_limits`
   returns values that are 1, 2 or 5 times a power of ten.
   - The top is the largest size in the image, rounded up.
   - On the log scale the bottom is the 0.05 quantile
     (`SCALE_LOW_QUANTILE`) of the sizes in the image, rounded down. It is
     never more than a tenth of the top (`SCALE_MIN_RATIO`). A smaller size
     takes the darkest colour, and the bottom tick reads `≤` for that reason.
   - On a linear or power scale the bottom is zero.
4. **Ticks sit on round values.** `biased_color_norm` places a tick at each
   limit and at round values between them, powers of ten first, no closer
   than an eighth of the bar. A linear scale has five or six evenly spaced
   ticks. Labels are short: `500k`, `2M`, `0.001`.
5. **A level is one price step tall.** `prepare_depth_heatmap_data` takes
   `tick_size`. When it is not given, the step is the smallest gap between
   any two price levels of the whole depth table, read before the price range
   and the unchanged levels are taken out. `y_range` takes in each row whole.
6. **The same frame on every backend.** The plot uses the theme's background
   and has no grid; Matplotlib no longer draws its own grey. A grid line
   across a blank row would read as a thin level. The midprice is one thin line in
   the theme's `price_line` colour, drawn under the trade markers. A white
   line would not show on a blank row. The legend sits under the time axis. The title is "Depth Heatmap", the name on the gallery card.

## What the rule gives

Measured on the review's data, from the cells of each image:

| Book | Levels in view | Limits | Decades |
|---|---|---|---|
| Kalshi NFL market | 1 | 500k to 5M | 1 |
| Polymarket, 0.001 tick | 47 | 10 to 20k | 3.3 |
| Bitstamp BTC/USD sample | 265 | 0.001 to 10 | 4 |
| AAPL, one day | 879 | 1 to 200k | 5.3 |

On the Kalshi level the change from 3.5 to 4.25 million moves the colour from
0.85 to 0.93 of the bar: a visible step, and no more than a 21% change
should get.

## Considered and rejected

- **Keep the faint cells but make them less faint.** Any opacity under 1
  mixes the background into the colour, so the cell's colour is no longer on
  the colour bar.
- **A linear scale from zero as the default.** It is the most direct reading
  of one level, but on a book of many levels it leaves almost every cell at
  the dark end.
- **The smallest size as the bottom of the log scale.** One order of a few
  units of dust (1e-8 BTC on Bitstamp) would stretch the scale over ten
  decades and push every real size into the top third.
- **A quantile as the top.** The largest level would then share a colour with
  smaller ones. On a log scale the largest level costs little range, so the
  top keeps it.
- **A minimum range of 100.** On the one-level Kalshi book the step from 3.5
  to 4.25 million would then move the colour by 0.04 of the bar, which is
  hard to see.

- **A white edge around the midprice**, so that it also shows on the darkest
  cells. Plotly and Bokeh can only draw it as a second line, which doubles
  the points of the midprice against the face's point budget.

## What would reopen this

- A user who needs the same scale on two plots, to compare two markets or two
  days, needs a way to pass the limits. Today they come from the data.
- The gallery does not pass `tick_size`, because its scene does not hold the
  run's configuration. A book whose levels all sit many ticks apart is drawn
  with rows as tall as the smallest gap between levels, not one tick.
- An image has at most 600 price rows. A book with more price steps than that
  in view has rows several steps tall.
- A dark theme whose background is close to the dark end of the scale would
  make a small size hard to tell from a blank cell again.

## Consequences

- `faint_limit`, `FAINT_QUANTILE`, `FAINT_ALPHA` and the payload's
  `faint_below` are removed. `level_alpha` takes the volumes alone.
- The payload gains `size_label` (the colour bar's title) and `blank_label`.
- A call that relied on the linear default now gets the log scale; pass
  `col_bias=1.0` for the old mapping. The limits differ from before on every
  scale.
- `tests/test_depth_heatmap_colour.py` holds the limits, the ticks, the
  one-level book and the agreement of the three backends.
