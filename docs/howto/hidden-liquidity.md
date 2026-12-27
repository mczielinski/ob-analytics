---
title: Find hidden liquidity
---

# Find iceberg orders and trades against hidden orders

Some of the size a venue will trade does not show in the visible book. An L3
stream still records two footprints of it:

- **An iceberg order** shows a small displayed peak and keeps the rest in
  reserve. When the peak is filled, the venue shows the next slice as a new
  order at the same price, a moment later. `detect_icebergs` finds these
  refills and chains them into one suspected iceberg.
- **A hidden order** does not show at all. When a trade prints strictly
  inside the visible spread, no visible order rested at that price, so the
  maker was a hidden order. `hidden_trades` finds these trades.

Both read the tables of a finished L3 run.

## Find icebergs

<!-- docs-test
# A LOBSTER folder written from a synthetic session stands in for the AAPL day.
from ob_analytics import RunContext, save_data
from ob_analytics.synth import generate_session

session = generate_session(seed=3, duration=600, iceberg_fraction=0.1)
save_data(
    {"events": session.events, "trades": session.trades}, "AAPL_2012-06-21_10",
    fmt="lobster", config=session.config, ctx=RunContext(trading_date="2012-06-21"),
)
-->

```python
from ob_analytics import (
    LobsterSource,
    Pipeline,
    RunContext,
    detect_icebergs,
    iceberg_slices,
)

result = Pipeline(
    source=LobsterSource(),
    ctx=RunContext(trading_date="2012-06-21"),
).run("AAPL_2012-06-21_10")

icebergs = detect_icebergs(result.events, result.trades)
found = icebergs.table  # one row per iceberg
slices = iceberg_slices(result.events, result.trades)  # one row per slice
```

A slice is *filled out* when a trade fills it as the maker and leaves nothing
outstanding. A *refill* is the first new order at the same side and price, at
most `max_delay` later. Refills chain: a refilled slice that is filled out and
refilled again stays in the same iceberg.

Each row of `found` gives the side and price, the start and end, the
number of `slices` and `refills`, the displayed `peak`, the size `executed`
across all slices, and the median delay from a filled-out slice to its refill.
The `confidence` column is `high` when there are at least two refills and every
one has the same displayed size as the slice it replaced, `medium` when at least
one does, and `low` otherwise. `found.attrs` holds the delay used, and
`icebergs.n_filled_out` says how many visible orders were filled out, so how
many could have been refilled.

```python
found[found["confidence"] == "high"]
```

### Choose `max_delay`

The default is one millisecond. On one day of AAPL on Nasdaq (LOBSTER,
2012-06-21), the delay from a filled-out peak to a new order at the same price
has a sharp peak between 0.2 and 0.3 ms. After a cancellation, a new order at
the same price follows within 0.4 ms only about 1% of the time. So one
millisecond keeps nearly all refills and lets few unrelated orders in.

Use a longer delay when the venue refills more slowly, or when the timestamps
are taken on receipt far from the venue:

```python
detect_icebergs(result.events, result.trades, max_delay="50ms")
```

A longer delay finds more refills, and more of them are orders that only
happened to arrive at the same price. Watch the share of `low` confidence rows
grow as you raise it.

### What it cannot see

- An iceberg whose first peak is cancelled before it fills. It never refills.
- The last part of the reserve when a single trade takes the peak and the rest
  of the reserve together. The venue has nothing left to show.
- The difference between a venue iceberg and a trader who re-sends the same
  order by hand within `max_delay`. Both look the same in the stream.

## Find trades against hidden orders

```python
from ob_analytics import hidden_trades

inside = hidden_trades(result.events, result.trades, result.depth_summary)
```

Its `table` holds the trades that printed strictly inside the visible spread,
with that spread's `best_bid_price` and `best_ask_price` added. `inside.n_trades`
says how many trades were read and `inside.n_readable` how many had a readable
spread, so `len(inside.table) / inside.n_readable` is the share that printed
inside it.

The spread is the one standing just before the maker's fill, not the one at
the trade's own timestamp. Some feeds send order messages and trade prints
separately, and the fill can reach the order stream before the print. On the
bundled Bitstamp sample it does in 88 of the 284 trades, by a median of 29 ms,
and by the print that maker has already left the book. "Just before" is in event
order: the book after the event that came before the fill, even when both
events share one timestamp. The book after the fill is not used. If it were, a
trade that empties a price level would read the level as already empty and
look like a trade inside the spread. If that spread has an empty side or is
crossed, the trade is not flagged: an older spread no longer stood.

A hidden order that rests at the touch, or behind it, prints at a visible price.
`hidden_trades` does not flag it.

## How well it works

**On synthetic data.** The [synthetic generator](synthetic-data.md) labels every
slice of every iceberg it places, in `session.icebergs`:

```python
from ob_analytics.synth import generate_session

session = generate_session(seed=3, duration=600, iceberg_fraction=0.1)
found = detect_icebergs(session.events, session.trades).table
```

Over five seeds with Poisson arrivals, the detector finds every refill, and
99.4–100% of the refills it reports are real. With Hawkes arrivals, which
cluster orders in time, it still finds every refill, and 98.5–99.3% are real.
The false refills are unrelated orders placed at the same price within the
delay, and they get `low` confidence because their size differs.

**On LOBSTER data.** LOBSTER does not label icebergs, but it does label every
execution against a hidden order: event type 5. On the AAPL day (10 levels)
there are 11,332 of them. `hidden_trades` flags 11,304 (99.8%) and nothing
else, so its precision is 100% and its recall 99.8%.

Reading the spread at the event before the fill matters here. Read before the
fill's whole instant instead, the spread misses what happened earlier in that
instant, and `hidden_trades` would flag only 9,645 (85.1%). Of the 1,659 more
it flags, 1,397 follow a visible order filled out at the same price and
instant. That is an iceberg's reserve: the trade took the visible peak, then
continued into the hidden size behind it. Before the instant, the peak was
visible at that price, so the print looked like a trade at the touch. Just
before the type-5 execution, the peak was gone and the print was inside the
spread.

- Of 1,399 type-5 executions at a visible peak filled out at the same price and
  instant, 408 (29%) belong to an iceberg that `detect_icebergs` found. For the
  rest, no new order at that price followed within one millisecond.
- A filled-out peak that was refilled has a type-5 execution at the same price
  and instant 24% of the time. A peak that was not refilled has one 9% of the
  time.

## Diff feeds need care

Both functions trust the book rebuilt from the events. That holds for a
matched book such as LOBSTER or Databento. A diff feed such as Bitstamp can
cross. The depth summary keeps every price level, as the depth table does, and
leaves a crossed level out of its touch only while a more recently updated
quote on the other side crosses it. On the bundled Bitstamp sample, every
maker order is visible, and `hidden_trades` flags none of the 284 trades.

A stale order can still put a wrong price at the touch. On a diff feed, run the
[data-quality audit](audit.md) first.

## See it on a plot

The gallery's depth heatmap and L3 order-activity map draw both detectors
directly, on an L3 result, with no extra call:

```python
from ob_analytics.visualization import plot_result

plot_result(result, "depth_heatmap")
plot_result(result, "order_activity", level="L3")
```

Diamonds mark iceberg refills, joined by a line per iceberg (opacity =
`confidence`); stars mark `hidden_trades` rows, with a thin line to the
standing best bid and best ask so a print reads as *inside* that spread. Both
overlays cover the whole time axis of the plot. A full day can carry hundreds
of icebergs and thousands of hidden trades, so where several marks fall on
the same spot of the screen only the largest is drawn, and the gallery card
says how many are shown.

The gallery's Hidden Executions card draws the same `hidden_trades` rows over
the trade price line.

To draw the same overlay elsewhere, build it with
`prepare.hidden_liquidity_overlay` and pass the three frames it returns
(`iceberg_lines`, `iceberg_refills`, `hidden_trades`) into
`prepare.depth_heatmap`, or `prepare.order_activity` at L3:

```python
from ob_analytics.visualization import prepare

overlay = prepare.hidden_liquidity_overlay(slices, inside)
```

## Related

- [Generate synthetic L3 data](synthetic-data.md) — icebergs with known labels
- [Process LOBSTER files](lobster.md) — the event types, type 5 included
- [Check data quality](audit.md) — stale orders and crossed books on a diff feed
- [API: hidden liquidity](../api/hidden_liquidity.md)
