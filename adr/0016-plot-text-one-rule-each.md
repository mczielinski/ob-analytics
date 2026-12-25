---
status: accepted
date: 2026-12-08
decided: "2026-12-08 (#645)"
---

# Titles, time axes, size units and numbers follow one rule each, in every backend

The text on a plot comes from shared functions, not from strings written in
each renderer. `face_title` in `ob_analytics/visualization/_concepts.py`
gives the title. `ob_analytics/visualization/_labels.py` gives the time
axis label, the size unit and the number format.

## Context

A review of every gallery plot (#645) found that the same face had
different text in different places:

- The trade tape was "Trade Prices" in Bokeh and had no title in Matplotlib.
  The book snapshot showed only a timestamp. VPIN had two different titles.
- Most time axes said "Time", one said "time", and none said which zone.
  LOBSTER's 09:30 New York open is drawn at 13:30.
- No size or volume axis named a unit.
- One plot wrote "2,000", others "160000", "1e6" beside the axis,
  "1e-06 s" on a tick and "3.359e-10" for a single value.

## Decision

1. **Title.** The title of a face is the title of its gallery card: the
   concept's title in the concept table, or the title of the metric. What
   one figure adds (the instant of a book, the side of a queue, "no data")
   follows after a colon: `Book Snapshot: 2026-11-10 14:59:59 UTC`. A
   longer explanation goes in the notice line under the title.
   *Note 2026-12-25: Plotly and Bokeh do not wrap a title, so a notice
   longer than 130 characters is written as several lines (`notice_lines`).*

2. **Time is UTC, and the axis says so.** *Superseded by
   [0017](0017-plots-on-the-session-clock-in-the-run-unit.md) on
   2026-12-09: a run with a session time zone is drawn on that clock.* Every time axis is labelled
   `Time (UTC)`. An instant is written `2026-11-10 14:59:59 UTC`. On
   Matplotlib a tick at midnight reads `00:00` with the day under it, and
   the date is written once at the end of the axis as `2026-11-10`.

   The other option was to draw a run in the time zone of its trading
   session when the source knows one (`session_tz`). It was not taken.
   The tables are in UTC (ADR 0005), Plotly and Bokeh have no time zone
   for an axis, so every trace, shape and hover text would have to be
   moved by hand, and a gallery of a crypto run and a stock run would then
   show two clocks. The Time of Day face is the one face about the session
   clock; it keeps its own axis and names its zone.

3. **A size axis names its unit as "instrument units".** *Superseded by
   [0017](0017-plots-on-the-session-clock-in-the-run-unit.md) on
   2026-12-09: a run that records its unit names it.* A run does not
   record the name of its instrument's unit (BTC, shares, contracts). The
   glossary's term for a size that is not in lots is "instrument units",
   so `size_label` writes `Volume traded (instrument units)`.

4. **Numbers are written in full.** A tick or a value has a comma between
   thousands and no power of ten beside the axis: `160,000`, `2,000`,
   `0.0025`. A log axis reads `1`, `10`, `1,000`. A duration takes a unit:
   `1 µs`, not `1e-06 s`. Only a value under 0.0001 or of 16 digits or more
   takes a power of ten, written `3.359 × 10⁻¹⁰`. Each backend applies the
   rule to every figure in one place: `_format_axes` in the Matplotlib,
   Plotly and Bokeh modules, which every renderer returns through.

   The colour bar of the depth heatmap keeps its short labels (`200k`,
   `5M`; ADR 0011): a colour bar has room for four characters.

5. **Axis labels start with a capital and are not in title case**:
   `Limit price`, not `Limit Price`.

A test draws every face in every backend and checks rules 1 to 5 on the
figure.

## Consequences

- The title of a face is no longer a short description of the picture
  ("Queue waits at the touch, by starting rank"); that text is now the
  detail after the card title.
- A reader of a stock run sees UTC hours. The card of a face that shows a
  window says which window, in UTC.
- "instrument units" is not the name a trader would use. When a run
  records its unit, `SIZE_UNIT` is the one place to change.

  *Note 2026-12-25: [0017](0017-plots-on-the-session-clock-in-the-run-unit.md)
  changed both of these on 2026-12-09. A run that records its session time
  zone is drawn on that clock, and a run that records its unit names it.
  `SIZE_UNIT` is now only the text for a run that does not.*
- A caller's own Matplotlib axes get the number format on the axes the
  face drew, and no others.
- A plug-in backend is not checked; it can import the same functions.
