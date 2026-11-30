---
status: accepted
date: 2026-11-30
decided: "2026-08-28 (ticks, #155) and 2026-09-06 (lots, #226)"
---

# Prices are integer ticks and sizes are integer lots

Every table the package returns stores a price as a whole number of ticks and a
size as a whole number of lots, both `int64`. The tick size and the lot size
that turn them back into the quote currency and the base asset travel with the
data. The two choices were made in #155 and #226. This record was written
later, from those issues and from code comments.

## Context

Prices were floats in the quote currency until #155, and sizes were floats in
the base asset until #226. Both failed the same way.

- **Prices.** Float rounding made instruments with a small tick, and
  instruments priced between 0 and 1, show crossed price levels that were not
  real.
- **Sizes.** The volume at a price level is a running sum of adds, cancels and
  fills. When the last order leaves a level, a float sum does not return to
  exactly zero: `0.1 + 0.02 - 0.1 - 0.02` is `3.5e-18`, even in pandas'
  compensated `cumsum`. The level stays live with dust such as `5.55e-17` on
  it, and it is reported as the best bid or ask ahead of the real one. On the
  bundled Bitstamp sample this corrupted the best bid on 8.2% of rows and the
  best ask on 9.6%.

The conventions the schema already follows do the same thing. Databento carries
`size` as an integer and rejects a fractional one. A Nautilus `Quantity` is
fixed-point with an integer `raw`.

## The decision

1. **A canonical price is a whole number of ticks.** `PipelineConfig.tick_size`
   states the tick per instrument.
2. **A canonical size is a whole number of lots.** `PipelineConfig.lot_size`
   states the lot per instrument.
3. **Loaders convert on the way in.** A loader turns the raw price and size of
   its feed into ticks and lots. Writers and the display layer convert back.
   In a pipeline run, nothing between them handles a float price or size.
4. **The steps travel with the data.** A Parquet file holds the tick size and
   the lot size in its key-value metadata. Each is a JSON map from an
   instrument key to its step, so a file with several `(venue, symbol)` pairs
   (#147) extends the single-instrument case and does not replace it.
5. **The engine compares and sums exact integers.** The depth engine bins and
   compares price levels on tick counts, with no multiply-and-round. The queue
   engine keeps sizes in the dtype they arrived in, so the size ahead of an
   order, a running sum down a level, is exact on a canonical stream. The
   depth replay is the one exception in form: its row buffer is `float64`,
   because it also holds basis-point columns. A whole number of lots is exact
   there up to 2**53, and the size columns are cast back to `int64` on the
   way out.
6. **A source that already holds integers passes them through.** The simulator
   carries ticks and lots, so it emits both directly and never scales through
   a float.

## Float frames that still arrive

A frame built by hand, or one already converted for display, can hold floats.

- A float price column is read as tick-valued and rounded to the nearest tick.
- Float sizes on a decimal grid are summed as whole multiples of the grid, as
  integer lots are, and converted back at the end. This keeps a level from
  holding dust when the last order leaves it.

## Considered and rejected

- **Keep floats.** hftbacktest, Tardis and CCXT do. Rejected: this is the
  design that gave the false crossed levels and the dust.
- **Keep float sizes and clip the level total at zero.** The depth code did
  this before #226. Rejected: the clip catches a level that empties to
  `-5e-17` and misses one that empties to `+5.55e-17`, and the sign is about
  even.
- **One global price scale for every instrument**, as Databento uses (`1e-9`).
  Rejected: crypto, prediction markets and equities have different ticks, and
  the real tick of an instrument is more useful to a reader than a hidden
  scale.
- **Arrow `DECIMAL128` columns.** The scale would live in the column type,
  which suits storage and generic Arrow tools. Rejected: it is a worse fit for
  the numpy code the engine runs, and the backtest formats the package exports
  to take integer ticks.
- **Keep floats and store the tick size beside them.** #155 named this as a
  step that would break nothing. Not taken: it leaves the float sums in place.

## What would reopen this

The integers stay unless one of these is shown on real data.

- **An instrument whose tick or lot changes inside one file.** A file holds
  one step per instrument. A venue with a price-dependent tick table, or one
  that changes a market's tick during a session, cannot be stored exactly
  with one step unless it is the finest one. If a source is added where the
  finest step makes prices or sizes pass the limit below, the step has to
  move from the file's metadata to a column or a list of dated steps.
- **A size too large to stay exact.** There are two limits. `int64` holds
  about 9.2e18 lots. The depth replay's `float64` buffer holds every whole
  number only up to 2**53, about 9.0e15 lots, and nothing checks for a total
  above that: it would be rounded without a warning. With the default lot of
  1e-8, 9.0e15 lots is 9.0e7 units of the base asset in one level or one
  depth bin. A token that trades in the hundreds of millions of units passes
  it at that lot. The first answer is a coarser `lot_size` for that
  instrument, which needs no change here. If one instrument needs both the
  fine lot and the large totals, the first step is an integer buffer for the
  size columns of the depth replay, which lifts the limit to `int64`. Past
  `int64` the direction is `DECIMAL128` or 128-bit integers, as Nautilus
  has.
- **Arrow-native readers become the main users of the files.** If most
  readers are DuckDB or Polars users who never call the package, a decimal
  column that carries its own scale is easier for them than an integer and a
  metadata key. Evidence would be repeated reports of the tick size being
  missed on read. The engine would still convert to integers on the way in.

A request to show prices as floats does not reopen this. The display layer
already converts a result for a reader.

## Consequences

- A user states a size setting in the instrument's units. Code that compares a
  setting with a column must scale it first.
- Ticks times lots can pass `int64` on a busy day, so turnover is a float.
- A file written before either change loads with a tick or lot of 1, which
  shows its floats as they are.
- Each change raised the schema version and re-baselined the golden outputs on
  purpose.

## Related

- #155 (ticks), #226 (lots), #500 (a price off the tick grid is refused).
- `docs/schema.md` is the written specification.
- [ADR 0001](0001-layered-architecture-with-a-shared-schema.md) places both
  choices inside the shared schema.
