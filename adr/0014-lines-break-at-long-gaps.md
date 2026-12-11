---
status: accepted
date: 2026-12-08
decided: "2026-12-08 (#640)"
---

# A plot line breaks where the data has a gap 10 times the usual one

Every face that draws a line through time breaks it where its data has no
sample for much longer than usual. One function finds those gaps for all of
them: `long_gaps` in `ob_analytics/visualization/_thinning.py`. A face
breaks its line with `break_at_gaps`, which calls it.

## Context

A run can hold a stretch of time with no data. AAPL on Nasdaq has no book
between 01:00 and 09:00 UTC. A capture that stopped and started again has
one too. The faces drew through it: a trade price line sloped across the
night, and a held quote or a last trade ran level for eight hours. A reader
could not tell these from prices the market had (#640).

The faces need one rule for "a gap", and it must hold on very different
data:

- a stock with 470,000 book changes in a day and one closed night;
- a run of several days, or of a month, with a night between each two days;
- a prediction market with 13 trades in 20 minutes, where four minutes
  without a trade is normal and is not a break.

## Options

1. **A fixed time**, such as "more than one hour". It is easy to say, and
   wrong for a capture of 20 minutes and for a run of a year.
2. **A multiple of the median gap between samples.** One taker order that
   fills ten resting orders gives ten trades in the same microsecond, so the
   median gap of a trade table is close to zero and every quiet minute is
   a "long gap". On the Kalshi sample this rule broke the trade line at
   every pause.
3. **A multiple of a high quantile of the gaps**, such as the 99th
   percentile. A series of 20 hourly windows over three days has two
   nights, and its 99th percentile is a night, so no night is a break.
4. **A share of the span**, such as "more than 5% of the time axis". A
   night is 3% of a month, and four minutes are 20% of the Kalshi sample.
5. **A multiple of the usual gap between time steps that hold a sample**,
   with the span split into 1,000 steps. Samples in one step count once, so
   bursts do not pull the usual gap to zero, and a step is about one pixel
   column, so the rule measures what the plot can show.

## Decision

Option 5:

1. Split the span from the first to the last sample into 1,000 equal time
   steps (`GAP_STEPS`).
2. Take the gaps from one step that holds a sample to the next one that
   does. The usual gap is the one that three of every four of them are no
   longer than (`GAP_QUANTILE`, 0.75). It is at least one step.
3. A gap between two samples is long when it is more than 10 times the
   usual gap (`GAP_FACTOR`) and more than 2% of the span (`GAP_MIN_SHARE`).
4. *Added 2026-12-10.* A gap of five minutes or less (`GAP_MIN_TIME`) is
   never long. The table of a thin book holds one row per change, so a
   quote that stands for a minute leaves a minute with no row. On three
   live Polymarket captures of 20 minutes the rule above broke the mid line
   at 11 pauses of 32 to 57 seconds while the quote stood. No market closes
   for so short a time, and a capture that stops and starts again begins a
   new segment, which is drawn on its own.

The usual gap is the 75th percentile and not the median because of thin
books. The Polymarket "Fed" sample changes every few seconds, with pauses of
30 to 56 seconds. By the median its usual gap is 0.2% of the span, and a
factor of 10 broke the mid line at six of those pauses; a factor of 20
stopped that but no longer found the nights between days of hourly windows
(17 times the window). By the 75th percentile its usual gap is 0.6%, the
pauses are under the limit, and the nights are still found. A higher
percentile would fail a short series with many nights: with four samples a
day, one gap in four is a night.

A face hands the rule the fullest table it draws from, not always the line's
own points. A line with one point per change of a quote has no point while
the quote stands, and that is not a gap in the data. So the mid line of the
depth heatmap takes the times of the depth table, and the L1 lines take
every row of the L1 table.

Measured on the sample runs, as shares of the span:

| Series | Usual gap | Longest gap | Long gaps found |
| --- | --- | --- | --- |
| AAPL depth changes, 15 hours | 0.1% | 53.3% | 1, the night |
| AAPL trades | 0.1% | 53.7% | 1, the night |
| LOBSTER trades, one hour | 0.1% | 0.6% | none |
| Kalshi BTC trades, 83 in 19 minutes | 15.7% | 19.7% | none |
| Kalshi NFL depth changes, 25 minutes | 0.2% | 0.8% | none |
| Polymarket BTC trades, 13 in 17 minutes | 10.6% | 23.1% | none |
| Polymarket Fed depth changes, 24 minutes | 0.6% | 3.9% | none |
| Five trading days, a trade each 2 s | 0.1% | 17.6% | 4, the nights |
| Five days of 7 hourly windows | 1.0% | 17.6% | 4, the nights |
| A month of trading days | 0.1% | 10.9% | 19, each night and weekend |

## Consequences

- The three numbers are a judgement, checked on the series above. A market
  whose pauses are more than 10 times its usual gap and more than 2% of the
  span has its lines broken at them, though it was open.
- A night shorter than 2% of the span is not a break. On a run of two
  months or more the lines join across nights again, and at that scale the
  join is a few pixels wide.
- A series whose windows are longer than a tenth of the closed time is not
  broken: with one window each four hours, a night of 17 hours is under 10
  times the usual gap.
- A series that is silent for most of its span (two bursts of samples and
  nothing between them) has a usual gap as long as the silence, so it gets
  no break.
- A feed that drops for under five minutes inside one run is drawn
  through, as a level line for a held quote.
- The rule reads only times. It cannot tell a closed market from a feed
  that dropped, and it breaks the line in both cases.
- A cumulative line, such as cumulative signed volume, is not broken: with
  no trade its value does not change, so the level line is true.
