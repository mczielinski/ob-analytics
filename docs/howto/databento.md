---
title: Process Databento MBO files
---

# Process Databento MBO files

[Databento](https://databento.com/) publishes normalized market data for many
venues in its own binary format, DBN. Its **market-by-order (MBO)** schema is a
per-order feed: every record carries an `order_id`, a `price`, a `size` and a
`side`, which is what ob-analytics reconstructs from. A DBN MBO file therefore
replays through the standard pipeline with order lifetimes, queue position and
order classification all available.

!!! info "What this feed shows"

    | Property | Value |
    |---|---|
    | Level | L3 |
    | Depth shown | whole displayed book |
    | Orders shown | resting only |
    | Update form | every change |
    | What can be missed | nothing (a file) |
    | After a lost message | — |
    | Sequence | venue's where sent; only rises |
    | Clocks | venue + Databento receive |
    | Crossing | matched book |
    | Trade sides named | maker only |
    | Taker side | venue |
    | Fills | fill records |
    | Trade tape gaps | — |
    | Price grid | from the file |
    | What the book means | normal |
    | Access | paid, API key |

    Use it for order lifetimes, queue position, depth and trade signs. Don't use
    it for anything that depends on the taker's order: the venue does not name
    it. [What each feed shows](../feeds.md) explains each property and compares
    every source.

`databento` is an optional dependency:

```bash
pip install "ob-analytics[databento]"
```

Databento data needs your own API key and subscription, so none of it ships
with the package.

## Run a file

<!-- docs-test: skip needs a Databento file -->

```python
from ob_analytics import Pipeline
from ob_analytics.databento import DatabentoSource

result = Pipeline(source=DatabentoSource()).run("aapl-20240212.mbo.dbn.zst")

print(result.events.shape, result.trades.shape)
```

Or by name, through the source registry:

<!-- docs-test: skip needs a Databento file -->

```python
from ob_analytics import Pipeline

result = Pipeline.from_source("databento").run("aapl-20240212.mbo.dbn.zst")
```

From the command line:

```bash
ob-analytics process aapl-20240212.mbo.dbn.zst --source databento --output out/
```

There is no trading date to supply: DBN records carry absolute UTC timestamps.

## Set the instrument's tick and lot

The defaults suit a US equity — a one-cent tick and whole shares. Another
instrument needs its own, or prices are quantised onto the wrong grid:

<!-- docs-test: skip needs a Databento file -->

```python
from ob_analytics import Pipeline, PipelineConfig
from ob_analytics.databento import DatabentoSource

# E-mini S&P 500 future: a quarter-point tick.
config = PipelineConfig(tick_size=0.25)
result = Pipeline(config, source=DatabentoSource()).run("es-20240212.mbo.dbn.zst")
```

The fixed-point scale of the raw prices (one raw unit is 10⁻⁹ of the quote
currency) is a property of DBN, not of the instrument, so the loader knows it
and there is nothing to set.

A book price that is not a whole number of ticks raises `ConfigError`, and
the message names the tick size. Set the instrument's real tick size and run
again.

### Prices under $1

A US equity may quote under $1.00 in steps of $0.0001 (Reg NMS Rule 612), so
a book on the default cent tick can hold a few orders it cannot place. On a
stock that trades above $1, these are usually placeholder bids far from the
market. On 10 November 2026, AAPL on Nasdaq held six bids of 40 shares at
$0.0001 from before the open to the close.

- **An order that enters the book under $1.00 at a price off the tick grid
  is set aside.** The loader leaves out every record of the order until the
  next clear and warns once with the number of orders and records it left
  out. `DatabentoLoader.set_aside_orders` holds the count, and so does
  `events.attrs["set_aside_orders"]`, which a saved run keeps. The
  [audit](audit.md) reports it as the `set_aside_orders` warning.
- **An order already on the book that moves to such a price raises
  `ConfigError`.** Leaving out its later records would leave it resting at
  its old price.
- **A price under $1.00 on the cent grid is kept**, for example $0.50.

To keep these orders, load the file on a $0.0001 tick:

<!-- docs-test: skip needs a Databento file -->

```python
from ob_analytics import Pipeline, PipelineConfig
from ob_analytics.databento import DatabentoSource

config = PipelineConfig(tick_size=0.0001, price_decimals=4)
result = Pipeline(config, source=DatabentoSource()).run("aapl.mbo.dbn.zst")
```

Every price is then 100 times larger in ticks, and prices show four decimal
places. A stock that trades under $1 needs this setting, or the loader sets
aside most of its book.

## Pick one instrument out of a file

A DBN file can hold several instruments, and a consolidated dataset such as
`DBEQ.BASIC` can hold several venues quoting the same one. Each
(instrument, publisher) pair is a separate book, so a run covers exactly one.
Name it, or the loader raises and lists what the file holds:

```python
from ob_analytics.databento import DatabentoSettings, DatabentoSource

source = DatabentoSource(settings=DatabentoSettings(raw_symbol="GOOGL"))

# by numeric id instead, for a file with no symbol mapping:
source = DatabentoSource(
    settings=DatabentoSettings(instrument_id=1108, publisher_id=41)
)
```

From the command line, each setting is a flag:

```bash
ob-analytics process file.dbn.zst --source databento --raw-symbol GOOGL -o out/
ob-analytics process file.dbn.zst --source databento --instrument-id 1108 --publisher-id 41 -o out/
```

## How the records map

Databento's `action` field says what a record does. Only the first four change
the book.

| `action` | meaning | canonical event |
|---|---|---|
| `A` add | insert a new order | `created`, `volume` = the new size |
| `M` modify | change price and/or size | `changed`, `volume` = the new size |
| `C` cancel | remove some or all of an order | `changed` while size is left, `deleted` when it empties |
| `R` clear | remove every resting order | a `deleted` row for each order still resting |
| `T` trade | an aggressing order traded | a trade row (see below) |
| `F` fill | a resting order was filled | the `fill` on the next book event, and a trade row |
| `N` none | flags only | nothing |

`size` means a different thing per action, which is what makes the mapping
work. On `A` and `M` it is the order's new total size, which is the canonical
`volume` directly. On `C` it is the amount removed, so the loader carries the
outstanding size per order and subtracts from it. On `F` it is the amount
executed.

A venue reports an execution as a fill and then a separate cancel or modify
that takes the size off the book. The loader charges each `F` to the next
`A`/`M`/`C` record for the same order, which is what tells a cancel that was
really an execution apart from a cancel the trader asked for. When that cancel
ends the order, its `deleted` row carries the executed part as `fill` and only
the rest as `volume`, as the [schema](../schema.md#volume-and-fill) says. An
order filled in full, `F 5` then `C 5`, ends in a `deleted` row with `fill` 5
and `volume` 0, so its 5 leave the price level once.

A cancel that leaves part of the order resting can also take off more than the
fill. The schema says a `changed` row is either an execution or a reduction,
never both, so the loader writes two rows for that one record. Take an order of
8 with `F 3` then `C 5`: the first row carries `fill` 3 and `volume` 5, and the
second carries `fill` 0 and `volume` 3. Both rows have the cancel's
`original_number`. If a cancel takes off less than the fill charged to it, the
records disagree; the loader warns and keeps the size the cancel leaves. It
also warns when a fill is larger than the order had resting, and the execution
row then carries only what was resting as `fill`, while the trade keeps the
size the fill record states.

A modify for an order this window never saw added is treated as an add, the
same way Databento's own reference book builder treats it.

## Trades and the aggressor

Databento sends two records for a trade: a print (`T`) for the execution and
a fill (`F`) for each resting order it hit. `DatabentoSettings(trades_from=...)`
chooses which one the trades frame is built from.

- **`"fills"`, the default.** Each fill becomes a trade row with a `maker` and
  a `maker_event_id` — one row per resting order a sweep took out. That is what
  order classification and queue analysis read. A file with no fills at all
  falls back to its prints.
- **`"prints"`.** The venue's whole tape, one row per print, but no maker on
  any row.

The difference matters for trades the publisher sent no fill for: an opening
or closing auction, a trade against a non-displayed order, an off-exchange
print. With fills they are not in the frame, and the loader warns with the
volume left out. The events frame keeps both volumes, in
`events.attrs["filled_trade_volume"]` and `events.attrs["printed_trade_volume"]`
(a saved run keeps them too), and the gallery page says what share of the
printed volume its trade plots show. On a US equity day the auctions alone can be a large share of
the volume, so for a question about the tape — VWAP, bars, flow toxicity,
transaction costs — use prints:

```python
from ob_analytics.databento import DatabentoSettings, DatabentoSource

source = DatabentoSource(settings=DatabentoSettings(trades_from="prints"))
```

The two are not mixed. A print and the fills behind it describe one execution,
and nothing in a DBN record ties them together reliably — a fill and the modify
it causes can carry different receive times — so joining them would risk
counting the same volume twice.

Where the venue states the aggressor, `direction` is its answer rather than an
estimate.

Databento states no side at all for some trades — an opening or closing
auction, a trade against a non-displayed order, an implied order, an
off-exchange print. Those reach the pipeline unlabelled and are then classified
with Lee-Ready against the reconstructed quotes, so they end up with a
direction like any other trade. A side the venue did state is never overwritten:
a classifier is an estimate and the venue's answer is not.

The taker's own order is **not** identified: a DBN trade record does not
reliably carry the aggressing order's id, so `taker` and `taker_event_id` are
NA. `set_order_types` reads those, so on a Databento run it labels executed
resting orders `resting-limit` and never `market` or `market-limit`. Everything
that reads the maker side — order lifetimes, queue position, depth, effective
spread — is unaffected.

The source declares this as `trade_attribution = maker_only`, so
[`audit`](audit.md) counts a trade as unmatched only when its maker is missing,
not because it has no taker.

## Orders that move or grow

Databento's `M` can move an order to another price or make it bigger. Both lose
queue priority, so both are really a new queue entry. The shared schema has no
event for that: it has `created`, `changed` and `deleted`. The loader records
the new price and size on a `changed` event.

The price-level rebuild follows it. A `changed` row that reports no execution
and carries a new price moves the order: its volume leaves the old level and
joins the new one. A `changed` row that reports no execution and a larger size
adds the difference at the level where the order rests. The queue priority the
order loses is not modelled.

A row that reports an execution never moves the order, because some venues
report an execution at the price it traded at, not the price the order rests
at. So a modify that follows a fill and also moves the order or changes its
size is written as two rows, as for a cancel above: an execution row at the
price where the order rests, with the fill and the size left after it, then a
row with no fill and the modify's own price and size. The depth then follows
both.

## What the loader refuses, and what it drops

A feed the loader does not understand is **refused**:

- A publisher that only sends top-of-book or price-level data. Databento
  normalizes that into MBO records with `F_TOB` or `F_MBP` set and an
  `order_id` that means nothing, so reconstructing per-order state would invent
  identity the feed never had. Read those publishers through the
  [L2 path](l2-depth.md) instead.
- A file holding a price-level schema (`mbp-1`, `mbp-10`, `bbo`, `tbbo`).
- A file covering more than one instrument or publisher with no filter saying
  which book to read.
- An `action` outside DBN's own alphabet (`A M C R T F N`). A record whose
  meaning is unknown has no safe reading, and dropping it would take its
  liquidity out of the book unannounced.
- An `order_id` above 2⁶³−1. DBN order ids are unsigned 64-bit and the shared
  schema's is signed, so a cast would wrap to a negative id and could merge two
  distinct orders into one.

A malformed record inside a feed it does understand is **dropped and counted**
in a warning:

- A book action, trade or fill with no price (`UNDEF_PRICE`, which is
  `INT64_MAX`). Kept, it would sit at about nine billion: read back as the
  best bid or ask, or as a trade at that price. A clear is exempt, because its
  price is never read.
- A book action with no side. There is no side of the book to put it on, and
  keeping it would leave the events frame and the depth frame disagreeing.

Refusing a whole session over a handful of malformed records would be worse
than saying how many went, which is why these two are a count rather than an
error.

The loader also warns when records carry `F_MAYBE_BAD_BOOK`, which means the
feed reported a gap it could not recover from. It keeps those records and
counts them, and [`audit`](audit.md) reports the count as the `maybe_bad_book`
warning.

## Size a query before you download it

MBO volumes are large. One instrument over a session-length window sits inside
the in-memory envelope; a whole feed for a whole day does not. Databento bills
by record, so it will tell you the size and the cost of a query before anything
is downloaded:

<!-- docs-test: skip needs a Databento API key and the network -->

```python
import databento as db

client = db.Historical()  # reads DATABENTO_API_KEY from the environment

n = client.metadata.get_record_count(
    dataset="XNAS.ITCH",
    symbols=["AAPL"],
    schema="mbo",
    start="2024-02-12T14:30",
    end="2024-02-12T16:00",
)
print(n)  # compare against the ~5M-event envelope
```

`scripts/databento_window.py` is this as a runnable tool: it sizes each window,
downloads the ones you ask for, runs them one at a time and concatenates the
results.

```bash
export DATABENTO_API_KEY=db-...
uv run --extra databento python scripts/databento_window.py \
    --dataset XNAS.ITCH --symbol AAPL \
    --window 2024-02-12T14:30 2024-02-12T16:00
```

Windows are run separately so peak memory is bounded by the largest one.
[Scale and chunking](../scale-and-chunking.md) sets out what concatenates
cleanly across a cut and what does not.

A file you already hold can be cut the same way without the script. Use
`run_windows`, which carries the book across each cut, so the output matches a
single run:

<!-- docs-test: skip needs a Databento file -->

```python
from ob_analytics import Pipeline
from ob_analytics.databento import DatabentoSource

cuts = ["2024-02-12T16:00", "2024-02-12T18:00"]  # UTC
Pipeline(source=DatabentoSource()).run_windows("aapl.mbo.dbn.zst", cuts, "out/")
```

## Write a file back out

`DatabentoWriter` inverts the loader row for row, so a window you have worked
on can be handed to another DBN reader. The file reads back to the same events,
though not always to the same records: a cancel the loader wrote as two rows
comes back as two `M` records.

<!-- docs-test: skip needs a Databento run -->

```python
from ob_analytics.databento import DatabentoWriter

DatabentoWriter(result.config).write(
    {"events": result.events, "trades": result.trades}, "out/window.dbn"
)
```

The writer also takes events that did not come from DBN, such as a synthetic
session in whole units, and the file reads back with the same trades and the
same book. A DBN file shows an order only while it rests, so:

- a fill is written as an `F` record only when the order took it while
  resting. A fill it took as the aggressor is left out, and the record keeps
  the order's own price;
- an order that took liquidity when it arrived appears from the moment it
  rests, as an `A` for the size it had left. If nothing was left, it does not
  appear at all.

The `"trades"` table says which fills an aggressor took (`taker_event_id`).
Without it, only the fills of the orders classed `market` are known to be the
aggressor's.

DBN sizes are whole shares or contracts. A size that is not a whole number of
units at the config's `lot_size`, such as 0.5 BTC, raises a `ConfigError`
rather than being rounded.

The metadata says `OB.ANALYTICS` rather than claiming to be Databento's own
data, and the fills are written back at the timestamp of the event they were
charged to, so the file is a faithful reconstruction rather than a byte copy of
the original.
