---
status: accepted
date: 2026-12-10
decided: "2026-12-10 (plot review); Plotly and Bokeh 2026-12-11"
---

# A time axis leaves out the time a run has no data in

A run of AAPL from 19:00 to 10:30 the next morning has no data from 20:00
to 04:00. ADR 0014 broke the lines there, but the axis still gave the night
its eight hours, so the trading hours had half the width of every plot and
the rest was white.

## Decision

1. **The spans come from the run and not from a table of trading hours.**
   `time_cuts_of(result)` returns the long gaps (`long_gaps`, ADR 0014)
   between the times of the run's events, or of its depth when it has no
   events. A venue that changes its hours needs no change: a night with
   data in it is not a gap, and a new closed hour is one. Nasdaq has said
   it will trade for more hours of the day; a list of hours here would then
   be wrong.
2. **The spans go to every plot with the session zone and the size unit.**
   `plot_result` and the gallery set them with `plot_words`, and `plot`
   takes them as `time_cuts=`. An empty list draws the axis whole.
3. **Matplotlib draws each span as a grey gutter 2% of the shown time
   wide** (`CUT_GUTTER`). The data keeps its true times: the axis has a
   scale that maps time to place (`CutTime`), so the ticks, the limits and
   the cursor readout are real clock times. The ticks take the step that
   fits the time shown, and no tick falls inside a span.
4. **The axis label says what was left out**: "no data from 20:00 to 04:00,
   left out", or the number of spans when there are several.
   *Note 2026-12-25: Matplotlib writes this on a line of its own under the
   label, where it cannot run into the date at the end of the axis. A cut
   Matplotlib axis also ends where the data ends: its margin is a share of
   the time shown, not of the whole span.*
5. **The depth heatmap draws one image per stretch between two spans**
   on every backend, because an image is drawn straight between its two
   ends.
6. **Plotly gives each span a range break** (`rangebreaks`). The break
   starts and ends one millisecond inside the span, so the last time before
   it and the first time after it stay on the axis. Plotly gives a break no
   width, so a dashed line marks its place. Plotly draws no WebGL trace on
   an axis with a break, so a trace over time on such a plot is drawn with
   SVG at any size.
7. **Bokeh has no axis with a break, so the figure is given one.** Each
   time of a glyph is moved to its place on the cut axis (`CutTime`, the
   map Matplotlib uses, with the same gutter). The ticks are put at round
   clock times by code that runs in the browser, so they follow a zoom,
   and their labels are the true times. A hover that shows a time reads
   the true one: a column of times is copied before it is moved, and the
   place of the pointer is turned back into a time. This needs
   `CustomJSTicker`; on a Bokeh without it the axis is drawn whole.

## Considered and rejected

- **A table of session hours for each venue.** It goes out of date, and a
  crypto venue or a prediction market has none.
- **Move the times in the payload, as `on_clock` does.** The ticks, the
  hover text and the cursor would then read times that are not the data's.
  Bokeh leaves no other way, so there the renderer moves the times after
  the figure is built and sets the ticks and the hover to read true times.
- **Plotly with the times moved, as on Bokeh.** Plotly cannot place its
  date ticks from code, so the ticks would not follow a zoom.
- **Keep WebGL on a cut Plotly axis.** It draws nothing.
- **Show only the longest session.** The reader would not see that the run
  holds more.
- **Spans read from each plot's own data.** A quote that stands for an hour
  leaves no row in a line's table, and that is not time with no data.

## Consequences

- A Plotly face with a very large trace is slower to draw and to zoom on a
  run with a span left out than on a run with none.
- On Bokeh the data in the browser holds places on the axis, not times.
  Code that reads a figure's data source after the plot is made must use
  the `<name>_true_time` column where there is one.

## What would reopen this

- A run whose quiet times are not gaps to its reader: the rule is ADR
  0014's, so a quiet stretch that breaks a line is also left out.
- A cut Plotly plot too slow to use: then thin the trace further, or move
  the times as on Bokeh.
