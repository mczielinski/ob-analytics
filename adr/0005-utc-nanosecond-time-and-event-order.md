---
status: accepted
date: 2026-11-30
decided: "2026-08-25 (#154), with the sequence column from 2026-08-23 (#146)"
---

# Times are UTC nanoseconds, and events at one instant have a fixed order

Every timestamp in a table the package returns is `datetime64[ns, UTC]` (Arrow
`timestamp[ns, tz=UTC]`). Events that share a timestamp are put in order by a
fixed list of tie-break keys. The choice was made in #154. This record was
written later, from that issue and from code comments.

## Context

Sources state time in different ways. Bitstamp sends an integer count from the
epoch. LOBSTER sends seconds after local midnight, with no time zone. Before
#154 each frame kept its venue's own clock with no zone, and frames from two
venues were declared not comparable.

A timestamp alone does not order a feed. One venue message can change several
price levels at the same instant, and a busy feed stamps many events with the
same nanosecond. Before #154 the only tie-break was the order the rows arrived
in, so a rebuild could differ between two runs or two engines.

Databento, Nautilus Trader and hftbacktest all store nanoseconds since the
epoch in UTC.

## The decision

1. **One clock.** The canonical time is tz-aware UTC with nanosecond
   resolution.
2. **Every loader builds its clocks through the shared helpers in
   `_utils.py`.** They take the source's own form (an integer epoch, or
   seconds after midnight in a session time zone) and return the canonical
   clock. The inverse helpers serve the writers that write a source's format
   back.
3. **The engine works in `int64` nanoseconds since the epoch.** A time zone is
   a matter of presentation. The frame adapter removes it on the way into the
   engine and puts it back on the way out, from the column the caller passed.
4. **Events at one instant are ordered by these keys, in this order:**
   1. `sequence`, the venue's own number, when the source publishes one. It is
      the authority.
   2. `event_id`, the dense key that every per-order (L3) run has.
   3. `ingest_seq`, the local arrival counter, which serves a price-level (L2)
      run when tracking is on.
5. **Code that sorts an events frame sorts by `schemas.time_order_keys`.** It
   returns the keys a frame has. No other code writes its own list of
   tie-break columns. A table the pipeline has already put in this order
   (trades, the depth table, the depth summary) may be sorted by `timestamp`
   alone with a stable sort, which keeps the order.

## Considered and rejected

- **Keep each venue's own clock, with no zone.** This was the state before
  #154. Rejected: latency work, cross-venue analysis and VPIN all need one
  clock.
- **Keep the source's own time form.** LOBSTER's seconds after midnight and
  cryptofeed's float seconds either lose precision or cannot be joined across
  days and venues.
- **Order ties by arrival, with a stable sort.** Rejected: the order then
  depends on how the input happened to be laid out.
- **Make the venue `sequence` a required column.** Rejected: many L2 feeds and
  some venues publish none, so it is nullable. It is also per channel and not
  comparable across venues, which is why the local `ingest_seq` exists beside
  it.
- **An end-of-group flag on L3 events**, as Databento's `F_LAST`. #154 named
  it as something to look at. Not added.

## What would reopen this

- **A venue that stamps finer than a nanosecond**, or data outside the years
  1677 to 2262. Two events the venue tells apart would get one timestamp.
  The tie-break keys still order them, so this reopens the unit only if a
  metric needs the gap between them.
- **A source whose `sequence` is not one order for the whole feed.** Some
  venues count per channel. If sorting by `sequence` at one instant gives a
  rebuilt book that disagrees with the venue's own snapshot, and sorting by
  `ingest_seq` agrees, then `sequence` cannot stay first for that source.
  The direction is a per-source choice of the first key, not a new global
  order.
- **Book states inside one venue message that are reported as real.** One
  message can move several levels, and the book between its first and last
  row may be crossed for no time at all. If the audit or a plot counts those
  states on a per-order feed, add the end-of-group flag turned down above.
- **Decision 5 broken more than once.** One sort with its own tie-break
  columns was found and fixed on the day this record was written. A second
  is the evidence that a test should check it, as
  `tests/test_layer_imports.py` checks ADR 0001.

## Consequences

- LOBSTER needs a session time zone to place its times. The default is
  `America/New_York`, and the run context can override it.
- A tz-aware pandas column turns into an object array of `Timestamp` values
  when read as numpy, which is slow. Code that needs raw integers reads them
  through the helper in `_utils.py`.
- A file written before times carried a zone is read as UTC.
- Nanosecond `int64` covers the years 1677 to 2262 and needs Parquet 2.6.
- Nothing checks decision 5. A sort with its own tie-break columns passes the
  tests as long as `event_id` follows the venue's order.

## Related

- #154 (the time model), #146 (sequence numbers).
- [ADR 0001](0001-layered-architecture-with-a-shared-schema.md) places both
  choices inside the shared schema.
