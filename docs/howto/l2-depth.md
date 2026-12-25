---
title: Process L2 (price-level) feeds
---

# Process L2 (price-level) depth feeds

ob-analytics was built around an **L3 per-order** stream — every event is a
`created` / `changed` / `deleted` action keyed by an order `id`, and the
reconstruction stages (order classification, aggressiveness, queue position)
all depend on that identity. Many venues — **Binance, Kalshi, Polymarket**, and
most CCXT sources — publish only **L2 aggregated** data: price-level
`[price, quantity]` snapshots and diffs with **no order IDs**.

!!! info "What this feed shows"

    | Property | Value |
    |---|---|
    | Level | L2 |
    | Depth shown | what the file holds |
    | Update form | as recorded |
    | What can be missed | as recorded |
    | After a lost message | — |
    | Sequence | if present |
    | Clocks | as recorded |
    | Crossing | price levels |
    | Taker side | the `direction` column, or Lee–Ready |
    | Trade tape gaps | as recorded |
    | Price grid | you supply it |
    | What the book means | as recorded |
    | Access | — |

    Use it for any price-level data you already have. Don't use it for anything
    about single orders: an L2 file has none. [What each feed
    shows](../feeds.md) explains each property and compares every source.

This guide covers the **L2 depth-native ingestion path**: those feeds produce
valid depth / spread / trade analytics without faking per-order state. It is
the counterpart to the L3 [Bitstamp](your-own-data.md) / [LOBSTER](lobster.md)
paths.

## L2 vs L3, in one line

A [`Source`](../api/protocols.md) declares its
[`level`](../api/protocols.md) — a `Level`:

| `Level` | Feed | What each row is | Per-order stages |
|---------|------|------------------|------------------|
| `L3` | Market-by-order (Bitstamp, LOBSTER, Databento) | one primitive per resting order | run |
| `L2` | Market-by-price (Binance, Kalshi, Polymarket, CCXT) | one price level's aggregate size | **skipped** |

On the L2 path the loader yields the depth frame **directly** — a price-level
feed *is* a depth stream, so there is nothing to reconstruct — and the pipeline
skips the per-order stages (`set_order_types`, `order_aggressiveness`, queue
reconstruction) because there is no order identity to key on.

## The L2 CSV schema

One row per price-level update, each carrying the level's **new absolute**
resting size (`0` removes the level) — *not* a signed delta. A book snapshot is
simply the opening block of rows.

```text
timestamp,direction,price,volume
1700000000000,bid,99.0,5.0     # ─┐ opening snapshot
1700000000000,bid,98.0,8.0     #  │
1700000000000,ask,101.0,4.0    #  │
1700000000000,ask,102.0,7.0    # ─┘
1700000005000,ask,101.0,2.0    # level 101 now holds 2 (was 4)
1700000015000,ask,101.0,0.0    # level 101 removed
```

| column | meaning |
|--------|---------|
| `timestamp` | receive time — integer epoch (milliseconds by default) or any string pandas can parse |
| `direction` | `bid` / `ask` (`buy` / `sell` and `b` / `a` are also accepted) |
| `price` | the price level, in the quote currency by default (stored as a whole number of `tick_size` ticks; a price between two ticks raises `ConfigError` instead of being rounded) |
| `volume` | the level's **new absolute** resting size (`0` = removed) |

Column names are flexible: `direction` / `side` and `volume` / `size` /
`amount` / `quantity` are all accepted.

A live capture's folder says how its times are written: its `meta.json`
records the format version (`capture_format`). Version 2 writes nanoseconds,
and the reader uses them when the settings do not name a unit. A folder with no
version (an older capture, or a file you wrote) is read in milliseconds.
`DepthCsvWriter` writes nanoseconds and records the version, unless the
settings name a unit.

A file with another timestamp unit, or prices in a smaller unit than the quote
currency, says so in the source's settings:

<!-- docs-test
from ob_analytics import DepthCsvSettings
from ob_analytics.datasets import toy_l2_depth, toy_l2_trades
from ob_analytics.depth_csv import DepthCsvWriter

toy = {"depth": toy_l2_depth(), "trades": toy_l2_trades()}
encoding = DepthCsvSettings(timestamp_unit="us", price_divisor=10_000)
DepthCsvWriter(settings=encoding).write(toy, "my_l2_run/")
-->

```python
from ob_analytics import DepthCsvSettings, DepthCsvSource, Pipeline

# Microsecond epochs, and prices in hundredths of a cent.
settings = DepthCsvSettings(timestamp_unit="us", price_divisor=10_000)
result = Pipeline(source=DepthCsvSource(settings=settings)).run("my_l2_run/")
```

Point the pipeline at the file (or a directory containing `depth.csv`); a
companion `trades.csv` next to it is picked up automatically.

<!-- docs-test
DepthCsvWriter().write(toy, "my_l2_run/")
-->

```python
from ob_analytics import Pipeline

result = Pipeline.from_source("depth_csv").run("my_l2_run/")

result.level             # Level.L2
result.depth             # the price-level book (timestamp, price, volume, direction)
result.depth_summary     # best bid/ask + BPS-bin depth over time
result.events            # empty — the per-order stages did not run
```

## What you get — and what's skipped

The depth analytics run exactly as they do for L3, because
`DepthSummaryEngine` already consumes an absolute price-level book:

```python
from ob_analytics.depth import get_spread

get_spread(result.depth_summary)      # best bid/ask through time
```

The per-order stages are **skipped with a clear reason** — `result.events` is
an empty (but schema-valid) frame, and `result.level is Level.L2` records
why. Anything that needs order identity — order-type classification, order
aggressiveness, order lifecycles, queue position — has nothing to work with on
an aggregated feed and is not attempted.

## Trade signs

L3 crypto ships the taker side for free; price-level feeds usually don't. When
`trades.csv` has no `direction` column, the pipeline classifies the aggressor with
**Lee–Ready** against the reconstructed touch: the last quote strictly before
each trade, falling back to the tick rule at the mid — see
[trade signs](../api/trade_sign.md). A native `direction` column (`side` in
older files) is honored as-is.

```python
result.trades["direction"]    # buy / sell taker side, native or classified
```

Because there are no order IDs, the `maker` / `taker` (and event-id) columns are
`<NA>` — that is expected for L2, not a data-quality failure.

## Visualizing an L2 result

The gallery adapts to the resolution. An L2 face reads only the depth table,
the depth summary and the trades, so an L2 result draws every L2 face: the
trade tape, depth heatmap, order activity, book snapshot, depth chart, book
replay, event rate, time of day, liquidity at the touch, depth bands, book
shape, spread, cost to trade, price view, events histogram, trade size, volume
profile, cumulative signed volume, mid response and data quality. The
[Visualization API](../api/visualization.md) names the concept of each. An L2
result cannot draw an L3 face, because an L3
face needs per-order events. The gallery shows that face's card with a note
that says what the face needs, and it draws no plot on the card.

```python
from ob_analytics.visualization import available_concepts

result.plot("depth_heatmap")          # the hero L2 face
sorted(available_concepts(result))    # only the L2-supported concepts
```

## Checking data quality

`ob-analytics audit <capture>` (add `--source depth_csv` for a price-level
CSV that is not a capture) and `data_quality_summary` work on an L2 result: the crossed-book % is read from
the price-level book, and the per-order metrics report zero. Every L2 source
declares `FeedType.PRICE_LEVELS`, so a crossed book fails the run: the venue's
own book does not cross.

## Try it on the synthetic fixture

The bundled `toy_l2_depth()` / `toy_l2_trades()` are a tiny, hand-verifiable
snapshot + delta stream — the L2 counterpart to `toy_events` / `toy_trades`:

```python
from ob_analytics.datasets import toy_l2_depth, toy_l2_trades
from ob_analytics.depth import summarize_depth, get_spread

summary = summarize_depth(toy_l2_depth())
get_spread(summary)
```

## Related

- [Trade signs](../api/trade_sign.md) — Lee–Ready / tick / BVC for unlabelled feeds
- [Custom components](custom-components.md) — write a loader for any other format
- [What each feed shows](../feeds.md) — depth, gaps, clocks and trade sides, source by source
- [Data quality](../data-quality.md) — matched book, diff feed and price levels
- [L2 API reference](../api/depth_csv.md) — `DepthCsvLoader`, `DepthCsvSource`, …

!!! note "Live L2 capture"
    A live L2 capture writes this schema directly: the [ccxt source](ccxt.md)
    records `depth.csv` and `trades.csv` for any CCXT venue, including
    [Kalshi](kalshi.md). The [`kalshi` source](kalshi.md) and the
    [cryptofeed source](cryptofeed.md) at L2 write the same files, and all
    three replay as `depth_csv`. Each also records the market's tick size and
    size step in `meta.json`, and the pipeline uses them, in Python and in
    `ob-analytics process`.
