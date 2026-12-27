# Canonical Parquet / Arrow schema

The pipeline reads and writes a small set of tables. This page is the written
contract for those tables: for every column it gives the Arrow type, the unit,
whether the column can be null, and what the value means. Other tools can read
the Parquet files directly against this spec, without going through
ob-analytics or pandas.

The spec is **versioned**. Each Parquet file carries a schema version in its
metadata, so the on-disk format is a fixed contract, not a detail that can
change without notice.

## Schema version

The current version is **`4.0`** (the constant
[`ob_analytics.schemas.SCHEMA_VERSION`](api/schemas.md)). Version `4.0`
(issue #226) stores every `volume` and `fill` column as `int64` lots (see
[Size policy](#size-policy)); `3.0` and earlier stored them as a `double` in the
base asset. Version `3.0` (issue #155) stores every `price` column as `int64`
ticks (see [Price policy](#price-policy)); `2.0` and `1.0` stored `price` as a
`double` in the quote currency. Version `2.0` (issue #154) makes both timestamp
clocks tz-aware UTC nanoseconds; `1.0` wrote them tz-naive in each venue's
native clock. All four still read. Parquet is self-describing, so an older file
loads as the frame it stored: float prices and sizes from a `1.0` / `2.0` file,
float sizes from a `3.0` file. Those are not directly comparable to a `4.0`
file's ticks and lots. Re-save an older file with this build to move it onto the
current model.

`save_data(..., fmt="parquet")` writes the version into each file's Arrow
key-value metadata under the key `ob_analytics_schema_version` (bytes, because
Arrow metadata keys and values are raw bytes), alongside the tick size under
`ob_analytics_tick_size` (see [Price policy](#price-policy)). `load_data` reads
the version back and checks it before returning the frame:

- A supported version loads normally.
- An unsupported version raises `ConfigError`.
- A file with **no** version key is treated as legacy data. It loads, with a
  warning. This keeps files written before the version existed — and the
  bundled sample — working.

Bump the version when a change would make an older reader misread a newer file:
a renamed or removed column, a changed unit or dtype, or a new required column.

Read the version from another tool through pyarrow:

<!-- docs-test
from ob_analytics import Pipeline, sample_csv_path, save_data

save_data(Pipeline().run(sample_csv_path()), "out/")
-->

```python
import pyarrow.parquet as pq

metadata = pq.read_schema("out/events.parquet").metadata
version = metadata[b"ob_analytics_schema_version"].decode()  # "4.0"
```

<!-- docs-test
assert version == "4.0", version
-->

## The tables

Two groups of tables exist.

**Persisted tables** — the four core outputs a pipeline run produces and
`save_data` writes to disk:

| File | Produced by | Rows are |
|---|---|---|
| `events.parquet` | the loader + `set_order_types` | one order event (add / change / delete) |
| `trades.parquet` | the trade reader | one execution (a trade print) |
| `depth.parquet` | `price_level_volume` | one price level's size after a change |
| `depth_summary.parquet` | `summarize_depth` | the reconstructed book state at one event |

**Derived records** — tables computed on demand from the core outputs. They are
not written by default, but they follow a fixed shape and you can save them with
`save_data` like any frame:

| Record | Produced by | Rows are |
|---|---|---|
| order lifecycles | `order_lifecycles` | one order, from placement to outcome |
| queue positions | `queue_positions` | one order event that keeps a place in a queue |
| book snapshot | `order_book` | one resting order in the book at a point in time |
| bars | `bars` | one bar of trades |
| transaction costs | `transaction_costs` | one trade, with what it cost |

The features table (`features`) has no fixed shape: its columns follow the
features you ask for.

Other public functions also return tables, and these have no contract in
`schemas.TABLES`. Their columns are given only in each function's docstring,
and they can change between releases. They are the features table; the VPIN
table (`vpin(...).table`), the Kyle lambda table (`kyle_lambda(...).table`),
`trade_imbalance`, `trade_imbalance_by_window`, `cumulative_signed_volume`
and `volume_buckets`; the hidden-liquidity tables `detect_icebergs`,
`iceberg_slices` and `hidden_trades`; the quality tables
`detect_stale_orders` and `detect_sequence_gaps`; the order analytics
`cancelled_orders`, `maker_resting_times`, `order_aggressiveness`,
`trade_impacts`, `mid_response`, `event_rate`, `time_of_day_profile`, `fill_rate_by_distance`,
`outcomes_by_lifetime` and `queue_waits`; the quote tables `get_spread`,
`quoted_spread`, `book_signals`, `depth_bands`, `book_shape` and
`price_level_changes`;
the cost tables `amihud`, `roll_spread` and `transaction_costs_by_window`;
`volume_profile`, `bulk_volume_classification`, `queue_age_grid` and
`aggregate_by_time`.

The code holds the same contracts in
[`ob_analytics.schemas.TABLES`](api/schemas.md): for each table, its columns in
order, the pandas dtype of each, and whether the column is a price, a size or
neither. A test checks this page against them.
[`display_result`](api/schemas.md#ob_analytics.display.display_result) reads
the price and size tags to convert a result's tables from ticks and lots to the
quote currency and the instrument's units.

For a Level-2 (price-level) feed there is no per-order identity, so `events` is
an empty but schema-valid frame and the derived records do not apply. Read
`depth`, `depth_summary`, and `trades` instead.

## Timestamp policy

All timestamps are `timestamp[ns, tz=UTC]` — **tz-aware UTC nanoseconds** (int64
nanoseconds since the Unix epoch, with the UTC zone attached). Both clocks use
this one type, so frames from different venues sit on the same clock and **are**
comparable: you can join or concatenate them directly. A source in a
venue-local clock (LOBSTER, `America/New_York`) is converted to UTC on load, using the
session date and the venue time zone; a source already in epoch-UTC (Bitstamp,
CCXT) keeps its wall-clock instants and only gains the zone and the nanosecond
unit.

`timestamp` is the local receive time. `exchange_timestamp` is the venue's
matching-engine time. For LOBSTER the two are equal, because only exchange time
exists there.

### Same-instant order

A timestamp alone cannot order two events that share an instant, so the schema
defines a **total order**: `timestamp`, then — as tie-breaks, when the frame
carries them — the venue `sequence`, then `event_id` (the dense per-order key on
the L3 path), then the local `ingest_seq`.
[`ob_analytics.schemas.time_order_keys`](api/schemas.md) returns this key list
for a frame. The per-order reconstructions (`queue_positions`, `order_book`)
and the price-level depth engine (`price_level_volume`, `summarize_depth`) all
replay events in this order, and every loader builds its frame with fixed,
stable sorts, so a rebuild is deterministic run-to-run. On a price-level (L2)
feed there is no `event_id`; ties there fall to `sequence` / `ingest_seq` when
tracked, otherwise to the loader's stable arrival order.

## Price policy

Every `price` column is a whole number of ticks (`int64`), not a float in the
quote currency. The quote-currency price is `ticks * tick_size`, where
`tick_size` is the instrument's minimum price increment
([`PipelineConfig.tick_size`](api/config.md), default `0.01`). Storing the exact
integer removes the float rounding that made small-tick and 0-1 instruments show
crossed levels that were not real, and lets the depth engine bin and compare
levels on exact integers. A loader converts a raw price to ticks on the way in;
the plots and the round-trip writers convert back for display.

`tick_size` is a property of the instrument, not of any one row, so it is stored
**once per file** in Arrow key-value metadata under the key
`ob_analytics_tick_size` — a JSON object mapping an instrument key to its tick
size. The single-instrument pipeline writes one entry, `{"default": 0.01}`; a
multi-instrument file (issue #147) adds entries keyed by `"venue|symbol"`. Read
it back from another tool through pyarrow:

```python
import json
import pyarrow.parquet as pq

metadata = pq.read_schema("out/events.parquet").metadata
tick_sizes = json.loads(metadata[b"ob_analytics_tick_size"])  # {"default": 0.01}
tick_size = tick_sizes["default"]
# quote-currency price = price_column * tick_size
```

<!-- docs-test
assert tick_sizes == {"default": 0.01}, tick_sizes
-->

`load_data` surfaces it on each returned frame's `attrs`:
`df.attrs["tick_size"]` is the resolved default and `df.attrs["tick_sizes"]` the
full map. A legacy (pre-`3.0`) file carries neither and stores float prices
already in the quote currency.

## Volume and fill

Per-order size follows one convention across every loader:

- `fill` is the **executed size at this event**, on any row (`0` when nothing
  traded).
- `volume` is the order's **outstanding size after the event** for `created` and
  `changed` rows. On a `deleted` row it is the **size removed without
  trading**, so `volume + fill` is what the order had resting just before the
  delete.
- A `changed` row is either an execution (`fill > 0`, outstanding drops by
  exactly `fill`) or a non-executed reduction (`fill == 0`), never both.

Two `deleted` rows show the rule. An order of 5 lots filled in full ends with
`fill` 5 and `volume` 0. The same order cancelled with nothing executed ends
with `fill` 0 and `volume` 5.

The depth table is built on this rule: each `deleted` row takes its `volume`
off the order's price level, each row with a fill takes its `fill` off, and a
`changed` row with no fill takes off the drop in outstanding size, so every lot
leaves its level once. If a loader breaks the rule, the events can
take more off a level than they put on. `price_level_volume` then holds the
level at zero, so it never shows a negative size and the next order there
starts from zero. It raises a warning that names the level and the first event,
and [`audit`](howto/audit.md) counts the rows as `negative_level`.

An order rests at the price of its `created` row (its latest one, if the
venue places the same id again). After that, only a `changed` row with no fill
moves it to a new price (a modify). A row that reports a fill, or a
`deleted` row, never moves it, whatever price the row carries: a venue can
report a fill at the price it traded at, which need not be the order's own.
The depth table, the per-order book (`order_book`) and the queue tables
(`queue_positions`, `queue_age_grid`) all place an order at this price.

Sizes are integer lots and prices integer ticks — multiply by `lot_size` and
`tick_size` respectively (see [Size policy](#size-policy) and
[Price policy](#price-policy)).

## Size policy

Every `volume` and `fill` column is a whole number of lots (`int64`), not a
float in the base asset. The base-asset size is `lots * lot_size`, where
`lot_size` is the instrument's minimum size increment
([`PipelineConfig.lot_size`](api/config.md), default `1e-8`, a satoshi grid;
LOBSTER sets `1`, whole shares). A loader converts a raw size to lots on the
way in; the plots and the round-trip writers convert back for display.

This is the size half of the [Price policy](#price-policy), and it exists for
the same reason. A price level is a running sum of adds, cancels and fills, and
a float sum does not return to exactly zero when the last order leaves it. It
lands on residue such as `5.55e-17`, the level stays live, and it is reported as
the best bid or ask ahead of the real one. On the bundled Bitstamp sample that
corrupted the reported best bid on 8.2% of rows and the best ask on 9.6%, and so
the reported spread on about one row in eleven. Integer lots cancel exactly, so
a level empties or it does not.

`lot_size` is stored the same way `tick_size` is: **once per file** in Arrow
key-value metadata under `ob_analytics_lot_size`, a JSON object mapping an
instrument key to its lot size.

```python
import json
import pyarrow.parquet as pq

metadata = pq.read_schema("out/events.parquet").metadata
lot_sizes = json.loads(metadata[b"ob_analytics_lot_size"])  # {"default": 1e-08}
lot_size = lot_sizes["default"]
# base-asset size = volume_column * lot_size
```

<!-- docs-test
assert lot_sizes == {"default": 1e-08}, lot_sizes
-->

`load_data` surfaces it on each returned frame's `attrs`: `df.attrs["lot_size"]`
is the resolved default and `df.attrs["lot_sizes"]` the full map. A pre-`4.0`
file carries neither and stores float sizes already in the base asset.

### The run's config

When `save_data` is given the run's config (pass it the result itself, or
`config=`), each file also records the whole
[`PipelineConfig`](api/config.md) as a JSON object under `ob_analytics_config`.
[`load_result`](api/data.md#ob_analytics.data.load_result) reads it, so a saved
run comes back with the same tick size, lot size and display precision
(`price_decimals`, `volume_decimals`) it had. A file without the key (a
windowed run's folder, or one written by an older version) still records the
tick and lot size; `load_result` then takes the display precision from the
decimal places of each step (a tick of 0.001 gives `price_decimals=3`). The key is optional, so it does not
change the schema version, and an older reader ignores it.

### The run's declarations

When `save_data` is given a result, each file also records the run's
declarations (`FeedDeclarations`: feed type, trade attribution, trade order,
sequence kind, clocks, and a capture's sequence restarts) as a JSON object under
`ob_analytics_declarations`. `load_result` reads it, so `result.audit()` and
`ob-analytics audit --from-parquet` check a saved run against what its data
was declared to show. A folder without the key gets the declarations of the
capture record beside it, then those of the source passed to `load_result`.
Like the config key, it is optional and does not change the schema version.

### The run's level

When `save_data` is given a result, each file also records the run's level,
`"L2"` or `"L3"`, under `ob_analytics_level`. `load_result` reads it, so a
per-order (L3) run that loaded no events still comes back as L3. A folder
without the key (written by an older version) gets L2 when its `events` table
is empty and L3 otherwise. The key is optional and does not change the schema
version.

### The run's session time zone

When `save_data` is given a result whose source knows the venue's time zone,
each file also records it under `ob_analytics_session_tz`, as an IANA zone
name such as `"America/New_York"`. `load_result` reads it, so a saved run
comes back with the `session_tz` it had and its plots are on the same clock.
A run whose source knows no zone writes no key, and a file without it (also
one written by an older version) loads with no zone. The key is optional and
does not change the schema version.

### The loader's counts

Some loaders count things while they read the input, and put the counts on the
frame's `attrs`. The Databento loader counts the records the venue flagged as
coming after a gap it could not repair (`F_MAYBE_BAD_BOOK`), under
`attrs["maybe_bad_book_records"]`, and the orders it left out of the book
because they entered it under $1.00 at a price off the tick grid, under
`attrs["set_aside_orders"]`. Each file records the counts on its frame as a
JSON object under `ob_analytics_loader_counts`, for example
`{"maybe_bad_book_records": 2, "set_aside_orders": 0}`. `load_data` and `load_result` put them back
on the frame's `attrs`, so `result.audit()` and
`ob-analytics audit --from-parquet` make the same check on a saved run as on
the run itself. A windowed run records the sum over its windows in its
`events` file. A file without the key has no counts, so the audit reports the
check as skipped. The exception is a file written by an older version, which
kept the counts in pandas' own metadata; they still load from there. Like the config key, it is optional and does
not change the schema version.

A size too large to count in `int64` lots of the run's `lot_size` (about
9.2e10 units at the default `1e-8`) is refused with `ConfigError` when a
loader reads it, rather than wrapped to a negative number. Set the instrument's
real size step as `lot_size`.

## Nullable integer columns

pandas has no null for a plain `int64` column, so the four trade columns that
point at this package's own integers (`maker_event_id`, `taker_event_id`,
`maker_og`, `taker_og`) use the nullable `Int64` dtype. A value is null when the
feed does not name that order (every id on an L2 feed, and the taker on LOBSTER
and Databento) or when the reader cannot match the order to an event. On write
they become Arrow `int64` with a null mask, and `load_data` reads them back as
`Int64`.

The order ids `maker` and `taker` are the venue's own, like the events `id`
column, so they are `object` columns: Python ints on most feeds, text on a
Bitstamp-format capture from a venue with text ids (UUIDs), and `NA` when the
feed does not name the order. pyarrow infers their Arrow type from the values,
and `load_data` turns them back into `object` columns when it reads a trades
file of the current schema version.

Every trade reader casts its output to these dtypes (`TRADE_DTYPES`), so a
column has the same type whether or not it holds a null.

## events

Required columns (the [`EVENT_COLUMNS`](api/schemas.md) contract) plus the
provenance columns every loader carries. The pandas dtype of each column is in
[`EVENT_DTYPES`](api/schemas.md). The empty events table an L2 run returns has
the same dtypes, so it can be concatenated with an L3 run's events.

<!-- contract: events -->

| Column | Arrow type | Unit | Null? | Meaning |
|---|---|---|---|---|
| `event_id` | `int64` | — | no | Unique id for this event (1-based). Join key for a trade's `maker_event_id` / `taker_event_id`. |
| `id` | `int64` | — | no | Order id. Groups the events of one order over its life. On a capture from a venue with text ids (UUIDs) the column holds text instead (`object` in pandas, `string` in Arrow). |
| `timestamp` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Local receive time. |
| `exchange_timestamp` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Venue matching-engine time (equals `timestamp` for LOBSTER). |
| `price` | `int64` | ticks | no | Limit price as a whole number of ticks (× `tick_size` for the quote currency — see [Price policy](#price-policy)). |
| `volume` | `int64` | lots | no | Outstanding size after the event, or on a delete the size removed without trading (× `lot_size` for the base asset — see [Size policy](#size-policy)). |
| `direction` | `dictionary<string>` | — | no | Order side: `bid` or `ask` (ordered categorical). |
| `action` | `dictionary<string>` | — | no | Event kind: `created`, `changed`, or `deleted` (ordered categorical). |
| `fill` | `int64` | lots | no | Executed size at this event (`0` when none). |
| `type` | `dictionary<string>` | — | no | Order class from `set_order_types` (see [Categorical values](#categorical-value-domains)). |
| `original_number` | `int64` | — | no | 1-based source row number. Provenance for round-trip writers. |
| `raw_event_type` | `int64` / `string` / `null` | — | yes | Venue's native event-type code (LOBSTER `1`–`5`); null for Bitstamp. |
| `raw_size` | `int64` | lots | yes | LOBSTER only. Venue's raw per-event quantity, kept for orders with no `created` row and for round-trip writers. |
| `aggressiveness_bps` | `double` | basis points | yes | Placement distance from the best price, added by `order_aggressiveness`. Null where it does not apply. |

`raw_event_type` is present but all-null on a Bitstamp frame; pyarrow writes an
all-null column as the `null` type. `raw_size` and `aggressiveness_bps` are
present only after the stages that add them.

## trades

Required columns (the [`TRADE_COLUMNS`](api/schemas.md) contract) plus maker /
taker provenance. The pandas dtype of each column is in
[`TRADE_DTYPES`](api/schemas.md); a reader that finds no trades returns an empty
table with those dtypes.

<!-- contract: trades -->

| Column | Arrow type | Unit | Null? | Meaning |
|---|---|---|---|---|
| `timestamp` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Trade print time (receive clock). |
| `exchange_timestamp` | `timestamp[ns, tz=UTC]` | ns, UTC | yes | The venue's time of the trade. Only the reader of Bitstamp-format captures adds it. |
| `price` | `int64` | ticks | no | Execution price in ticks (× `tick_size` for the quote currency). |
| `volume` | `int64` | lots | no | Executed size. |
| `direction` | `dictionary<string>` | — | yes | Taker's aggressor side: `buy` or `sell`. Null on an L2 feed until Lee–Ready fills it, then set. |
| `maker_event_id` | `int64` | — | yes | `event_id` of the maker (resting) order's event. Null when the trade is not attributed (L2 feeds have no order identity). |
| `taker_event_id` | `int64` | — | yes | `event_id` of the taker (aggressing) order's event. Null when not attributed. |
| `maker` | `int64` / `string` | — | yes | Order id of the maker. |
| `taker` | `int64` / `string` | — | yes | Order id of the taker. |
| `maker_og` | `int64` | — | yes | `original_number` of the maker order. |
| `taker_og` | `int64` | — | yes | `original_number` of the taker order. |

`exchange_timestamp` is present only on trades read from a capture's
`trades.csv`. The stale-order check uses it when the source declares that its
trades come on a different connection from its order events (see
[`TradeOrder`](api/protocols.md)).

See [Nullable integer columns](#nullable-integer-columns) for how the id columns
materialize on disk.

## depth

Output of `price_level_volume`. Required columns are the
[`DEPTH_COLUMNS`](api/schemas.md) contract; the L3 path adds `event_id`. Rows
are in the [same-instant order](#same-instant-order), and the optional
`sequence` and `ingest_seq` columns are carried over from the events when they
are present.

<!-- contract: depth -->

| Column | Arrow type | Unit | Null? | Meaning |
|---|---|---|---|---|
| `event_id` | `int64` | — | no | The event that produced this level change. Present on the L3 path; absent on an L2 feed. |
| `timestamp` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Time of the level change. |
| `price` | `int64` | ticks | no | Price level in ticks (× `tick_size` for the quote currency). |
| `volume` | `int64` | lots | no | Resting size at this price level after the change (`0` empties the level). Never negative. |
| `direction` | `dictionary<string>` | — | no | Side of the level: `bid` or `ask` (ordered categorical). |

`volume` here is the level's absolute resting size, not a signed delta. An L2
loader yields this frame directly with the same four required columns.

## depth_summary (book states)

Output of `summarize_depth`. One row per depth event, holding the reconstructed
best bid and offer plus cumulative resting volume in basis-point bins on each
side. This is the reconstructed book state over time. Rows are in the
[same-instant order](#same-instant-order), and each row is the book after the
event it names.

<!-- contract: depth_summary -->

| Column | Arrow type | Unit | Null? | Meaning |
|---|---|---|---|---|
| `timestamp` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Time of this book state. |
| `event_id` | `int64` | — | no* | The event this state follows. Present when the input `depth` carried `event_id` (L3). |
| `best_bid_price` | `int64` | ticks | no | Best bid price in ticks (`0` when the bid side is empty). |
| `best_bid_vol` | `int64` | lots | no | Resting size at the best bid. |
| `bid_vol{N}bps` | `int64` | lots | no | Resting bid volume within `N` bps of the best bid. |
| `best_ask_price` | `int64` | ticks | no | Best ask price in ticks (`0` when the ask side is empty). |
| `best_ask_vol` | `int64` | lots | no | Resting size at the best ask. |
| `ask_vol{N}bps` | `int64` | lots | no | Resting ask volume within `N` bps of the best ask. |

The bin columns depend on configuration. With the defaults (`depth_bps = 25`,
`depth_bins = 20`) there are 20 bins per side at `N` = 25, 50, …, 500:
`bid_vol25bps` … `bid_vol500bps` and `ask_vol25bps` … `ask_vol500bps`. Each bin
holds the volume in that bps slice of the book.

\* `event_id` is always present on a standard pipeline run, which feeds L3 depth
carrying it. It is omitted only if you call `summarize_depth` on a depth frame
without an `event_id` column.

## Order lifecycles

Output of `order_lifecycles`. One row per order, collapsing its events into a
placement and an outcome. Orders with no `created` row (a pre-existing opening
book, hidden executions) are excluded.

<!-- contract: lifecycles -->

| Column | Arrow type | Unit | Null? | Meaning |
|---|---|---|---|---|
| `id` | `int64` | — | no | Order id. |
| `placed_ts` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Time of the `created` event. |
| `placed_vol` | `int64` | lots | no | Size at placement. |
| `price` | `int64` | ticks | no | Placement price in ticks (× `tick_size` for the quote currency). |
| `direction` | `dictionary<string>` | — | no | Order side: `bid` or `ask`. |
| `type` | `dictionary<string>` | — | yes | Classifier label. Present when `events` carried a `type` column. |
| `aggressiveness_bps` | `double` | basis points | yes | Placement distance. Present when `events` carried it. |
| `filled_vol` | `int64` | lots | no | Total executed size (sum of `fill`). |
| `end_ts` | `timestamp[ns, tz=UTC]` | ns, UTC | yes | Termination time. Null (`NaT`) while the order still rests. |
| `outcome` | `string` | — | no | `filled`, `partial`, `cancelled`, or `resting` (see [Categorical values](#categorical-value-domains)). |

An order is `resting` when the venue had not removed it by the end of the
data. A capture that stops writes a `deleted` row for every order still open,
so that the book it leaves is empty. Those rows do not end an order: the order
is `resting`, with a null `end_ts`, and is not counted as `cancelled`. The
rows are the `deleted` rows whose `origin` is `shutdown`. In a table with no
`origin` column (a capture made before the column existed) they are the rows
at the last timestamp, when those rows are two or more removals with no fill
that leave no placed order open.

## Book snapshot

Output of `order_book`. A snapshot of the resting book at one point in time,
returned as two frames (`bids` and `asks`), each with these columns.

<!-- contract: book -->

| Column | Arrow type | Unit | Null? | Meaning |
|---|---|---|---|---|
| `id` | `int64` | — | no | Order id of the resting order. |
| `timestamp` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Receive time of the order's last event. |
| `exchange_timestamp` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Exchange time of the order's last event. |
| `price` | `int64` | ticks | no | Resting price in ticks (× `tick_size` for the quote currency). |
| `volume` | `int64` | lots | no | Outstanding resting size. |
| `liquidity` | `int64` | lots | no | Cumulative size from the best price down to this order. |
| `bps` | `double` | basis points | no | Distance from the best price on this side, in bps. |

## Queue positions

Output of `queue_positions`. One row for each order event that leaves the order
with a place in a queue. A move to a new price has two rows: leaving the old
level and joining the new one. Hidden orders and market orders have no rows.

<!-- contract: queue -->

| Column | Arrow type | Unit | Null? | Meaning |
|---|---|---|---|---|
| `timestamp` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Time of the event. |
| `id` | `int64` | — | no | Order id. |
| `direction` | `string` | — | no | Order side: `bid` or `ask`. |
| `price` | `int64` | ticks | no | The price level the order is queued at. |
| `action` | `string` | — | no | `created`, `changed`, or `deleted`. A move reports `deleted` at the old level, then `created` at the new one. |
| `rank` | `int64` | — | no | Place in the queue, 1 at the front. |
| `queue_len` | `int64` | — | no | Number of orders in the queue at this level. |
| `ahead_volume` | `int64` | lots | no | Remaining size of the orders ahead of this one. |
| `remaining` | `int64` | lots | no | This order's remaining size. |
| `age_s` | `double` | seconds | no | Time since the order was placed. |

## Bars

Output of `bars`. One row per bar, in time order. Every bar holds at least one
trade. Prices and sizes keep the units of the trades the bars were cut from:
ticks and lots on a pipeline result.

<!-- contract: bars -->

| Column | Arrow type | Unit | Null? | Meaning |
|---|---|---|---|---|
| `bar` | `int64` | — | no | Bar number, from 0. |
| `timestamp_start` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Time of the bar's first trade. |
| `timestamp_end` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Time of the bar's last trade. |
| `open` | `int64` | ticks | no | Price of the first trade. |
| `high` | `int64` | ticks | no | Highest trade price. |
| `low` | `int64` | ticks | no | Lowest trade price. |
| `close` | `int64` | ticks | no | Price of the last trade. |
| `volume` | `int64` | lots | no | Total size traded. |
| `turnover` | `double` | ticks × lots | no | Total price × size. |
| `n_trades` | `int64` | — | no | Number of trades. |
| `vwap` | `double` | ticks | no | Volume-weighted average price, `turnover / volume`. |
| `buy_volume` | `int64` | lots | no | Size bought by takers. |
| `sell_volume` | `int64` | lots | no | Size sold by takers. |
| `signed_volume` | `int64` | lots | no | `buy_volume` minus `sell_volume`. |

## Transaction costs

Output of `transaction_costs`. One row per trade, in time order. Prices, mids
and spreads are in the quote currency and `volume` in the instrument's units,
as floats, whatever units the trades arrive in.

<!-- contract: costs -->

| Column | Arrow type | Unit | Null? | Meaning |
|---|---|---|---|---|
| `timestamp` | `timestamp[ns, tz=UTC]` | ns, UTC | no | Trade time. |
| `price` | `double` | quote currency | no | Trade price. |
| `volume` | `double` | instrument units | no | Trade size. |
| `direction` | `dictionary<string>` | — | no | Taker's side: `buy` or `sell`. |
| `mid_price` | `double` | quote currency | yes | Mid just before the trade. |
| `future_mid_price` | `double` | quote currency | yes | Mid one horizon after the trade. Null near the end of the capture. |
| `effective_spread` | `double` | quote currency | yes | Twice the signed distance from the mid to the trade price. |
| `realized_spread` | `double` | quote currency | yes | Twice the signed distance from the future mid to the trade price. |
| `price_impact` | `double` | quote currency | yes | Twice the signed move of the mid over the horizon. |
| `effective_spread_bps` | `double` | basis points | yes | `effective_spread` over the mid. |
| `realized_spread_bps` | `double` | basis points | yes | `realized_spread` over the mid. |
| `price_impact_bps` | `double` | basis points | yes | `price_impact` over the mid. |

## Categorical value domains

Three categorical columns are **ordered**; the order is the category order, not
alphabetical.

| Column | Table | Values (in order) |
|---|---|---|
| `direction` | events, depth, lifecycles | `bid`, `ask` |
| `direction` | trades, transaction costs | `buy`, `sell` |
| `action` | events | `created`, `changed`, `deleted` |
| `type` | events, lifecycles | `unknown`, `pre-existing`, `cancelled-limit`, `resting-limit`, `market-limit`, `market` |
| `outcome` | lifecycles | `filled`, `partial`, `cancelled`, `resting` (plain string, not categorical) |

The queue table's `direction` and `action` hold the same values as plain
strings, not categoricals.

An ordered categorical is stored as an Arrow `dictionary<string>` (the categories
plus small integer indices). A reader that does not want dictionary encoding can
cast the column to plain strings.

## Frame types: pandas in, pandas out

The frame type is part of the contract, so it is written down here:

- **Every public function takes and returns pandas.** `Pipeline.run`, the
  metrics, the plot helpers, `load_data` and `save_data` all speak
  `pandas.DataFrame`.
- **Plug-ins are handed pandas.** The protocols you implement to add a source or
  an export format — `EventLoader`, `TradeReader`, `DepthLoader`,
  `SupportsComputeDepth.compute_depth`, `DataWriter` — take and return
  `pandas.DataFrame`. See [Extending](extending.md).
- **The file format is how other tools read the output.** The versioned Parquet
  described on this page is the interop surface, not the Python type. Polars,
  DuckDB and anything else Arrow-aware read the files directly, as shown below.

ob-analytics does not depend on Narwhals, Polars or DuckDB, and its public
functions never return one of their types. The reasoning is recorded in
[ADR 0002](https://github.com/mczielinski/ob-analytics/blob/main/adr/0002-dataframe-library.md).

### From a result in memory

You do not have to write files first. A `PipelineResult` converts itself:

```python
from ob_analytics import Pipeline

result = Pipeline().run("orders.csv")

tables = result.to_arrow()    # dict[str, pyarrow.Table]
frames = result.to_polars()   # dict[str, polars.DataFrame]

tables["depth_summary"].num_rows
```

Both return the same four keys — `events`, `trades`, `depth` and
`depth_summary` — for every run. On a price-level (L2) run `events` is an empty
table rather than a missing key, so the keys do not change with the level of the
data.

The Arrow tables carry the key-value metadata the Parquet files carry, except
the level: the schema version under `ob_analytics_schema_version`, the tick
size under `ob_analytics_tick_size`, the lot size under
`ob_analytics_lot_size`, the run's config under `ob_analytics_config`, the
source's declarations under `ob_analytics_declarations`, the session time zone
under `ob_analytics_session_tz` and the loader's counts under
`ob_analytics_loader_counts`. `ob_analytics_level`
is written only to the files; in memory, read `result.level`.

`to_polars()` needs polars, which ob-analytics does not install. Without it the
call raises `ImportError` telling you to `pip install polars`. Polars keeps no
schema-level metadata, so the schema version and tick size do not survive that
conversion — read the tick size from `result.config.tick_size`, or use
`to_arrow()` when the metadata has to travel with the tables.

## Zero-copy reads in Polars and DuckDB

The files are plain Parquet, so any Arrow-aware tool reads them directly, with no
pandas step. To read them in parts with pandas and no other library, see
[Reading saved runs in parts](api/scan.md). The examples below are illustrative. **Polars and DuckDB are not
dependencies of ob-analytics and are not installed by default**; install them
yourself to run these.

### Polars

```python
import polars as pl

# Eager read — one file, Arrow-native, no pandas.
events = pl.read_parquet("out/events.parquet")

# Lazy scan — push filters and column selection into the Parquet reader,
# so only the needed row groups and columns are read.
touch = (
    pl.scan_parquet("out/depth_summary.parquet")
    .select(["timestamp", "best_bid_price", "best_ask_price"])
    .filter(pl.col("best_bid_price") > 0)
    .collect()
)

# The ordered categoricals arrive as Polars Categorical / Enum columns.
```

### DuckDB

<!-- docs-test: skip needs duckdb, which ob-analytics does not install -->

```python
import duckdb

# Query the Parquet files in place; DuckDB reads them through Arrow.
# Prices are integer ticks, so the spread here is in ticks; read the file's
# `ob_analytics_tick_size` metadata and multiply for the quote currency.
spread = duckdb.sql(
    """
    SELECT timestamp,
           best_ask_price - best_bid_price AS spread_ticks
    FROM 'out/depth_summary.parquet'
    WHERE best_bid_price > 0
    """
).arrow()  # hand back an Arrow table, zero-copy

# Filter by an ordered categorical value using its string form.
bids = duckdb.sql(
    "SELECT price, volume FROM 'out/depth.parquet' WHERE direction = 'bid'"
).df()
```

## Data-model decisions

The four cross-cutting choices the schema left open now have a decided direction
(2026-08-23): **follow the Databento / Nautilus conventions where they are the
standard, expressed in Arrow / Parquet, not the DBN binary format.** All four are
implemented: sequence numbers (#146), instrument identity (#147), the time model
(#154), and integer-tick prices (#155). See the roadmap (#124).

### 1. Time model: tz-aware UTC nanoseconds and event order — implemented (#154)

- **Decision, built here.** Both clocks — `timestamp` (receive) and
  `exchange_timestamp` (matching engine) — are `timestamp[ns, tz=UTC]`: int64
  nanoseconds since the Unix epoch, with the UTC zone attached (see
  [Timestamp policy](#timestamp-policy)). A venue-local source (LOBSTER,
  `America/New_York`) is converted to UTC on load from the session date and venue time
  zone; an epoch-UTC source (Bitstamp, CCXT) keeps its wall-clock instants and
  only gains the zone and the nanosecond unit. The same-instant total order is
  `timestamp`, then the venue `sequence`, then `event_id`, then `ingest_seq`
  (`ob_analytics.schemas.time_order_keys`).
- **Comparable across venues.** Because every frame is on one UTC clock, frames
  from different venues can be joined or concatenated directly — the earlier
  "not comparable across venues" rule is gone.
- **One order for every rebuild.** The per-order reconstructions and the
  price-level depth engine both replay events in this total order, so a
  `depth_summary` row is the book after the event it names, and the row before
  it is the book before that event. (Until 2026-10 the depth engine sorted on
  `timestamp` alone and replayed one instant's bid rows before its ask rows.)

### 2. Source sequence numbers — implemented (#146)

- **Decision, built here.** Two optional columns: **`sequence`** (nullable
  `Int64`, the venue's per-event sequence number, populated where a source
  provides one — the CCXT `nonce`, Kalshi's `seq`, the sequence number of a
  Databento record, or an optional column in a Bitstamp / L2 capture CSV) and **`ingest_seq`** (`int64`, a local monotonic counter in arrival
  order, the stable replay key). `detect_sequence_gaps()` reports dropped and
  out-of-order messages, surfaced in `DataQualitySummary` and the `audit`
  command (which loads with `track_sequence` on for exactly this reason).
- **Two kinds of sequence** (#101). A `SequenceKind` says what the number
  promises. `contiguous` (the default) adds one per message, so a skip is a
  dropped message. `monotonic` only rises, so only a step back is a fault. The
  CCXT `nonce` is monotonic: on Binance it is the last update ID of a diff
  that covers a range of IDs. So is cryptofeed's number (#309), which skips
  messages the book rows do not carry. A capture records the kind in `meta.json`, and
  `audit` reads it from there.
- **Non-breaking.** The loader-attached columns are gated behind a default-off
  `PipelineConfig.track_sequence` flag, so existing frames are byte-for-byte
  unchanged.
- **Live re-sync.** A live source that can take a new opening book does so
  after a lost message, and `meta.json` counts it; see
  [After a lost message](feeds.md#after-a-lost-message).

### 3. Integer-tick prices instead of floats — implemented (#155)

- **Decision, built here.** Every `price` column is an integer tick count
  (`int64`) plus a **per-instrument `tick_size`** — not float, and not one global
  scale (see [Price policy](#price-policy)). The quote-currency price is
  `ticks * tick_size`; the plots and the round-trip writers convert back for
  display only. `tick_size` lives on
  [`PipelineConfig`](api/config.md) at run time and in each Parquet file's
  `ob_analytics_tick_size` metadata on disk. This matches the depth engine's
  internal integer binning and the backtester-export targets (#113).
- **Simpler engine, exact comparisons.** LOBSTER's price divisor is now just the
  raw-feed encoding scale, which its loader knows; the loaders quantise to ticks once, so the depth engine
  bins and compares levels on exact integers instead of multiplying and rounding
  each event. Crossed-level detection is exact, removing false crosses from float
  rounding.
- **Breaking, by design.** This is the deepest of the four changes — the `price`
  column in every table, all price arithmetic, every loader, and the plots. It
  changes numbers on purpose (prices are re-expressed as ticks, and price-valued
  analytics such as VWAP and Kyle's λ are now in tick units), so the golden
  outputs were re-baselined behind the correctness gate (#143).

### 4. Instrument identity — implemented, first stage (#147)

- **Decision, built here.** Readable per-row **`symbol`** and **`venue`** columns
  (nullable `string`, dictionary-encoded) — not Databento's numeric id plus a
  definitions join, which is built for a far larger feed than this project has.
  Each loader tags its frame when identity is supplied; `venue` defaults to the
  source name (`bitstamp`, `lobster`, the CCXT exchange id).
  `group_by_instrument()` splits a frame by whichever of `(venue, symbol)` are
  present.
- **Non-breaking.** Identity is opt-in, so a default single-instrument run adds no
  columns and existing output is unchanged.
- **Later.** The full multi-symbol, cross-venue pipeline (one run over several
  instruments) is the larger part of #147 and is not built yet.
