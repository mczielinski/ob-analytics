---
status: accepted
date: 2026-12-09
decided: "2026-12-09 (#645)"
supersedes: "0016 (decisions 2 and 3)"
---

# A plot is drawn on the run's session clock and names the run's unit

A plot of a run with a session time zone shows the venue's wall clock, and
its time axis names the zone. A plot of a run that records its unit names
the unit on every size axis. Without them a plot is in UTC and in
"instrument units", as [0016](0016-plot-text-one-rule-each.md) decided.
This supersedes decisions 2 and 3 of that record.

## Context

ADR 0016 drew every time axis in UTC, because Plotly and Bokeh have no
time zone for an axis. A stock run then shows the New York open at 13:30 or
14:30, by the season, and a reader has to do the sum. Since then a result
records the zone of its trading session
(`PipelineResult.session_tz`): the LOBSTER and Databento loaders set it, and
a source that runs on the UTC clock all day leaves it `None`.

ADR 0016 also wrote "instrument units" on every size axis, because a run
did not say what its unit is called. A run whose rows are tagged with a
symbol such as `BTC/USD` does say.

## Decision

1. **One place moves the times.** `plot()` takes `session_tz`. When it is
   set, `on_clock` in `ob_analytics/visualization/_clock.py` moves every
   time in the renderer's payload to the wall clock of that zone before the
   renderer runs. The three backends then draw the payload as they draw any
   other, so no renderer has code for a zone, and a plug-in backend gets
   the same times.

   A moved time keeps its UTC mark: only its clock reading changes. The
   frames keep their dtype, and a renderer that reads a time as UTC still
   works. The cost is that a payload inside a renderer does not hold true
   instants. On the night the zone's clocks change, an hour of readings is
   missing or drawn twice, as on a wall clock.

   The other option was to give each backend's axis a zone. Matplotlib has
   one. Plotly and Bokeh do not, so every trace, shape, annotation, hover
   text and axis limit would be moved in each renderer, and one that was
   missed would sit some hours from the rest.

2. **The label names the zone.** The time axis reads
   `Time (America/New_York)`, and an instant reads
   `2026-11-10 09:30:00 America/New_York`. The name is the IANA name, not
   `EST` or `EDT`: it is what the result holds, and it is the same in both
   seasons. Without a session time zone the label is `Time (UTC)`.

3. **The unit comes from the run or from the caller.** `plot()` takes
   `size_unit`, and `size_label` writes it in place of "instrument units".
   `plot_result` and the gallery read it from the run with `size_unit_of`:
   a run with one symbol written as a pair with a slash (`BTC/USD`) trades
   its base asset, so the unit is `BTC`. A symbol such as `AAPL`,
   `BTC-PERPETUAL` or `BRK-B` does not say whether a size is a share, a coin
   or a contract, so such a run keeps "instrument units" unless the caller
   passes `size_unit="shares"`. A wrong unit on an axis is worse than no
   unit.

   *Note 2026-12-25: two later changes, both of 2026-12-11, read the unit
   from more runs. A run with one `venue` of `kalshi` or `polymarket` has
   the unit "contracts" or "shares"
   ([0020](0020-a-prediction-market-names-its-price-and-a-stub-quote-has-no-mid.md),
   decision 1). A Bitstamp run whose symbol is written the venue's way,
   such as `btcusd`, has the unit `BTC` (`_BITSTAMP_PAIR` in
   `visualization/gallery.py`).*

4. **The zone and the unit reach the text through a context, not through
   each renderer.** `plot_words` in `_labels.py` sets them for the plots
   drawn inside it. `time_axis_label`, `instant_text` and `size_label` read
   them. `plot()` sets the context around the renderer; `plot_result` and
   the gallery set it around the prepare step too, because two labels are
   written there (the title of the depth heatmap's colour bar and the
   volume axis of the events histogram).

   The other option was a keyword on every renderer, as `theme` is. There
   are about 110 renderers, and the label functions are called from helper
   functions several calls below them.
   *Corrected 2026-12-25: this read "about 150". The three backend modules
   registered 110 renderers when this record was written, and still do.*

5. **The gallery says its times on the same clock.** A card's note of the
   window its faces show, and the time in the title of the book cards, are
   on the run's clock and name the zone.

6. **A text written at the prepare step reads the same clock.** Four
   texts hold a clock reading that no axis draws: the notice line of Depth
   Bands, the window in the Kyle's lambda note, the tick labels of bars
   that are not cut by time, and the time on the Level 1 quote card. The
   first three are written by a prepare step, from times that `on_clock`
   has not moved yet. They read each time with `clock_reading` in
   `_labels.py`, which moves it to the zone that `plot_words` holds, and
   they write that zone next to the reading. The bars payload carries its
   x label (`x_label`) for the same reason: the label names the zone that
   the tick labels were read in. The quote card is laid out when it is
   drawn, from a time that is moved already, and writes it with
   `instant_text`.

The colour bar of the depth heatmap keeps its short labels (`200k`, `5M`),
as ADR 0011 and ADR 0016 decided: its ticks are placed by position, not by
value, and the bar is drawn in a margin a few characters wide.

A test draws every face in every backend twice from one payload, in UTC and
on a session clock with a unit name, and checks that every time in the
second figure is the first one moved by the zone's offset, that every time
axis names the zone, and that every size label names the unit.

## Consequences

- A gallery of a stock run and a gallery of a crypto run show different
  clocks. Each axis says which.
- A caller who prepares a payload and calls `plot()` gets UTC unless the
  call passes `session_tz`. A payload prepared outside `plot_words` keeps
  "instrument units" in the two labels written at the prepare step, and
  its prepare-step texts (decision 6) read UTC and say so, also when
  `plot()` then draws the axes on a session clock.
- A caller's own Matplotlib axes, passed as `ax`, get the face's times on
  the session clock. Other data the caller draws on those axes must be on
  the same clock.
- A renderer must not pass its payload on to `plot()`: the times in it are
  moved already, and the second call would move them again.
- The Time of Day face bins by the clock of its own `tz` setting, as
  before; the gallery passes it the run's session time zone.
