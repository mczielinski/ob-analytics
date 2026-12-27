# ob-analytics

ob-analytics rebuilds a limit order book from a venue's raw event stream and
measures it. This file is the glossary of the words the code already uses, so
that new code, tests, issues and documents name things the same way.

This file decides identifiers: the name of each concept, and the name the code
gives it. The published glossary at `docs/glossary.md` explains the same terms
for users, and may name a synonym once. The two files hold the same terms.
Where they disagree, this file wins: correct the glossary, or the code, to
match it.

## Venue and instrument

**Venue**:
The exchange or market a feed comes from. Named `venue`.
_Avoid_: exchange, bourse, market, provider

**Instrument**:
The traded thing a run covers, written the readable way, for example `BTC/USD`.
Named `symbol`, except in `CaptureConfig.pair`, which holds whatever form the
venue itself uses (`btcusd` on Bitstamp, `BTC/USDT` on CCXT).
_Avoid_: asset, market, product, ticker

**Price**:
A whole number of ticks, never a float in the quote currency. Named `price` on
every table.
_Avoid_: raw price, float price

**Tick size**:
The instrument's smallest price increment, in the quote currency. Named
`tick_size`, and what a price is multiplied by to get the quote currency.

**Lot size**:
The instrument's smallest size increment, in the instrument's own units. Named
`lot_size`; a stored size (`volume`) is a whole number of lots, multiplied by
`lot_size` to get the instrument's units.

**Instrument grid**:
The tick size and lot size a source's data is usually on. Typed
`InstrumentGrid`, and declared by a source as `grid`. A run's config starts
from it, and a field the caller sets wins. A bare "grid" may also mean the
tick grid alone: the prices that are whole ticks.
_Avoid_: grid for a plot's layout, or for the time steps of the queue age map

**Instrument units**:
The units a user states a setting in: BTC, shares or contracts for a size, the
quote currency for a price. Every size or price setting is in these units,
whether the frame it applies to holds whole lots and ticks (a run, a saved
file) or display floats. A frame's `attrs["lot_size"]` and `attrs["tick_size"]`
say how to convert.
_Avoid_: lots or ticks for a setting; base units

**Basis point (BPS)**:
One hundredth of a percent, the unit for a distance between two prices.
Aggressiveness and the depth bins measure it from the best price on a side,
and the effective spread from the mid-price. Named `bps` in identifiers.

**Session**:
The venue's own trading period, in the venue's local time zone. Named
`session_tz` where that zone matters.

**Run**:
One pass of the pipeline over one source, covering one instrument at one venue.
_Avoid_: session, job, execution

## Resolution

**Resolution**:
The detail a feed or a plot works at: L2 or L3. Called resolution in prose;
the value is always named `level` and typed `Level`.
_Avoid_: granularity, depth, `resolution` as an identifier

**L1**:
The top of the book only: best bid, best ask and last trade. No source is
ingested at L1; `Level` has no such value.

**L3 / market-by-order (MBO)**:
One record per individual order, with a stable order identity. Bitstamp,
LOBSTER, Databento and Kraken's `level3` channel are L3, and so is cryptofeed
on a venue that publishes its orders.

**L2 / market-by-price (MBP)**:
Aggregate resting size per price, with no order identity. Most CCXT venues,
Binance, Kalshi and Polymarket are L2.

**Price–time priority**:
The matching rule that gives the queue its order: better prices execute first,
and at one price, earlier arrivals execute first.

**Matching engine**:
The venue's component that pairs compatible buy and sell orders under fixed,
published rules and reports the trades.

**Continuous double auction**:
The market design most venues run: both sides post orders, and the matching
engine matches them the moment they become compatible, all session long.

**Last trade**:
The price of the most recent trade. Part of L1; it can stay the same while
the book changes.

**Feed type**:
Whether a feed's resting book can be crossed. Named `feed_type` and typed
`FeedType`, with the values below; it is a property of the source, not of the
rebuild.

**Matched book**:
An L3 feed emitted by the venue's own matching engine. Its book is never
crossed. `FeedType.MATCHED_BOOK`.

**Diff feed**:
An L3 feed rebuilt from a public placement and cancellation stream. It can hold
genuinely crossed resting orders. `FeedType.DIFF_FEED`.

**Price levels**:
An L2 feed: the venue's total size at each price. The venue does not publish a
crossed book, so a crossed one means the capture's copy is wrong: most often,
the capture kept a level the venue removed. `FeedType.PRICE_LEVELS`.

**Unknown feed type**:
A source that does not declare a feed type. `FeedType.UNKNOWN`, the default.

**Bitstamp CSV**:
Bitstamp's stored format: one row per order event, with a sibling
`trades.csv` of live trades, as `ob-analytics capture bitstamp` writes it.

**LOBSTER**:
An academic equity data set of paired message and orderbook files, with
integer prices and timestamps in seconds after midnight. The orderbook file is
its venue book.

**Trade attribution**:
Which orders of a trade a feed's order events can name: the maker, the order
that was resting, and the taker, the order that arrived and traded against it.
Named `trade_attribution` and typed `TradeAttribution`; a property of the
source. `BOTH` when the feed reports every order, takers included (Bitstamp's
`live_orders`). `MAKER_ONLY` when it shows resting orders only, so a taker never
appears (LOBSTER, Databento, Kraken, cryptofeed at L3). `NONE` for L2, which has no order
identity. The unmatched-trades check counts only the orders the feed can name.

**Trade order**:
Which clock puts a feed's trades in order with its order events. Named
`trade_order` and typed `TradeOrder`; a property of the source. `RECEIVE`,
the default, when both come in one stream, so receive time orders them.
`VENUE` when trades come on another connection, so only exchange time
orders them. No source in the package declares `VENUE`: Kraken sends trades
on another connection and is still read at `RECEIVE`. The stale-order check
reads it.
_Avoid_: trade ordering, trade sequence

**Faithful**:
Replayed exactly as the feed states it, crossed resting orders included.
_Avoid_: raw, unmodified, as-is

**Uncross**:
Remove crossed resting orders so a book reads `best_bid < best_ask`. A display
choice, never the default, with two exceptions: the L3 face of a book replay,
and the L3 book snapshot and depth chart drawn by the gallery and
`plot_result`, uncross by default. So they show the same market as the L2
faces, which the depth table already uncrosses.

## The book

**Order book** (**book**):
All orders resting at a venue for one instrument at one instant.

**Side**:
Bid or ask. Named `direction` on the events, depth and book snapshot tables.
_Avoid_: `side` as a column name

**Limit order**:
An instruction to buy or sell at a given price or better. It rests in the book
until it is matched, changed or cancelled.

**Market order**:
An instruction to trade at once against the best price on the other side.
Modeled as a limit order whose price crosses the spread on arrival.

**Price level**:
One price on one side of the book, and the size resting there. Always
written in full, because a bare "level" means resolution.
_Avoid_: rung, bucket, tier, bare "level"

**Resting price**:
The price an order rests at: the price of its latest `created` row, moved only
by a `changed` row with no fill. A row that reports a fill never moves it, because a
venue can report a fill at the price it traded at. The depth table, the
per-order book and the queues all place an order at its resting price.
Computed once, by `_engine_frames.resting_price`.

**Touch**:
The best bid and the best ask — the innermost price level on each side.
_Avoid_: top of book, BBO, inside market

**Best bid** / **best ask**:
The highest resting buy price and the lowest resting sell price. Named
`best_bid_price` / `best_ask_price`, with `best_bid_vol` / `best_ask_vol` for
the size resting there.

**Spread**:
The best ask price minus the best bid price. Named `get_spread` where it is
extracted.
Its width through time, in the quote currency and in basis points, is
measured by `quoted_spread`.

**Stub quote**:
A quote more than 30 times as wide as the run's usual spread, the median
spread of its readable quotes (`STUB_QUOTE_SPREADS`), such as the quote a
stock has before the open. The trade tape and the depth heatmap take no mid
from one (`without_stub_quotes`, `adr/0020`). The measures still read it.
_Avoid_: placeholder quote, bad quote

**Mid-price**:
The average of the best bid and the best ask, and the reference price of the
spread measures. Aggressiveness and the depth bins are measured from the best
price on a side, not from the mid-price.
_Avoid_: mid market, fair value

**Crossed book**:
A state where the best bid is at or above the best ask. Expected in a diff
feed; a fault in a matched book. `audit` keeps the start and end of each
interval the book stays crossed in `crossed_intervals`, and the `data_quality`
plot draws them.

**Stale order**:
A resting order that a trade printed through, and that the venue did not report
again within a grace period (one second by default). The trade shows the order
has gone, but the faithful book still holds it. Reported by `audit`, never
removed. Found by `detect_stale_orders`.
_Avoid_: ghost order, zombie order

**Venue book**:
The book as the venue itself states it, beside the order events: for LOBSTER,
the orderbook file, which holds the best N price levels after every message.
`audit` compares the book rebuilt from the events with it (the `venue_book`
check). Most sources have none.
_Avoid_: ground truth (it covers only N price levels)

**Book snapshot**:
The resting book at one point in time, as separate bid and ask tables. Named
`BookSnapshot`, which `order_book` and `result.book()` return. The engine's
array form of the same thing is `BookSides`.
_Avoid_: state, image, frame

**Book replay**:
Book snapshots at one instant per interval across part of a run, shown one
after another beside the trades. Named `book_replay`. Each step on screen is a
frame, which holds one book snapshot. The L3 frames come from one pass over the
events, not one rebuild per frame.
_Avoid_: animation, movie, playback (for the plot)

## Order events

**Event**:
One change to one order, and the unit of the L3 model.

**Order id**:
The venue's identity for an order, stable across its whole life. Named `id`.

**Event id**:
The identity of a single event, unique across the run. Named `event_id`, and
the key a trade's `maker_event_id` and `taker_event_id` point at.
_Avoid_: `id` when you mean `event_id`

**Receive time**:
When ob-analytics saw the event, on the local clock. Named `timestamp`, and
always tz-aware UTC.

**Exchange time**:
When the venue's matching engine saw the event. Named `exchange_timestamp`,
and always tz-aware UTC.
_Avoid_: venue time, server time, event time

**Action**:
What an event did to the order: `created`, `changed` or `deleted`. Named
`action`; a venue's own code is `raw_event_type`.
_Avoid_: kind, op, message type

**Volume**:
Size, stored as a whole number of lots (see lot size). Its meaning is per
table: outstanding size after the event, the size removed without trading on a
delete, the price level's new resting size on the depth table, and the executed size on trades.
_Avoid_: size, quantity, amount

**Fill**:
The size executed at one event, and `0` when nothing traded. Named `fill`.
On a delete, `volume` plus `fill` is what the order had resting just before.

**Outstanding**:
The size of an order still resting, after everything executed or cancelled so
far.
_Avoid_: open, live

**Pre-existing order**:
An order first seen part-way through the stream, with no `created` event. It
cannot be classified, which is not a failure.

**Aggressiveness**:
How far an order was placed from the best price on its own side, in basis
points. Named `aggressiveness_bps`; a positive value improved the touch.

**Lifecycle**:
One row per order, from placement to end.

**Outcome**:
How an order's life ended: `filled`, `partial`, `cancelled` or `resting`.
Named `outcome`.
_Avoid_: status, state, result

**Lifetime**:
How long an order lived, from its placement to the end of its life, when it
filled or was cancelled, in seconds. A resting order has no lifetime yet.

**Event rate**:
How many events arrived in a time window, divided by the window's length in
seconds. At L2 an event is a price level gaining or losing size.

**Time-of-day profile**:
A measure (spread, volume, event rate) taken in each window of the day and
compared across the days of a run: the median day, the middle half of the
days and the range. Read on one clock, UTC unless a zone is given.

## Hidden liquidity

**Hidden order**:
An order the venue will match but does not show in the visible book. LOBSTER
gives every execution against one the order id `0` (`HIDDEN_ORDER_ID`).
_Avoid_: dark order, invisible order

**Iceberg order** (**iceberg**):
An order that shows a displayed **peak** and keeps the rest in reserve. Each
visible order it shows is a **slice**.
_Avoid_: reserve order, hidden-size order

**Filled out**:
A slice whose last fill as a maker left nothing outstanding.

**Refill**:
A new slice at the same side and price, within `max_delay` of a slice being
filled out. Found by `detect_icebergs`.
_Avoid_: replenishment, reload

**Trade against a hidden order**:
A trade that printed strictly inside the visible spread standing before its
maker's fill. Found by `hidden_trades`.

## Order classification

**Order type**:
The class the classifier gives an order from how it behaved over its whole
life. Named `type`, with values `unknown`, `pre-existing`, `cancelled-limit`,
`resting-limit`, `market-limit` and `market`.
_Avoid_: category, class, label

**Cancelled-limit**:
The order type of an order created and then deleted with its full size, with
no fill, at any age. Its lifecycle outcome is `cancelled`, unless the only
delete is the one a capture wrote when it stopped: that order was still open,
and its outcome is `resting`. Some are short-lived
(papers call those fleeting orders), but the type does not look at the clock.
_Avoid_: fleeting

**Maker** / **taker**:
The maker is the resting side of a trade; the taker is the side that crossed
the spread to take it. Named `maker` / `taker` for the order ids and
`maker_event_id` / `taker_event_id` for the events.

**Trade direction**:
The taker's side of a trade: `buy` or `sell`. Named `direction` on the trades
table — the same column name as the book side, but different values. Because
one name carries both meanings, prose may call it the **aggressor side** where
a bare "direction" would be read as the book side; the identifier stays
`direction`.
_Avoid_: `aggressor` as an identifier, sign, initiator

**Trade imbalance**:
Signed traded volume divided by total traded volume, per time window, from
`-1` (all sells) to `+1` (all buys). Computed by `trade_imbalance`, or by
`trade_imbalance_by_window` for several trailing windows at once.
`trade_imbalance` names its column `trade_imbalance`;
`trade_imbalance_by_window` writes one column per window. The feature table's
column `trade_imbalance` is the per-bar form: `signed_volume / volume` for
each bar. It is not the same as book imbalance, which measures resting size.
It is not the measure of Cont, Kukanov and Stoikov (2014), which is built from
changes of the best bid and ask queues. The package keeps that measure's name
free for it.

**VPIN**:
Volume-synchronized probability of informed trading: trades put in buckets of
equal volume, and the rolling absolute buy-sell imbalance across them.
Computed by `vpin`, which returns a `VpinResult`, with `vpin_bucket_volume`
for the usual bucket size.

**Kyle's lambda**:
The slope of price change against signed volume over a rolling window: the
price move a unit of signed volume buys. Computed by `kyle_lambda`, which
returns a `KyleLambdaResult`.

**Trade sign**:
A direction worked out after the fact for a feed that does not label the taker
side, by the tick rule, Lee-Ready or bulk volume classification.
_Avoid_: inferred direction, classified side

## Depth

**Depth**:
The record of price level size changing over time. The `depth` table holds one
row per change to one price level.
_Avoid_: liquidity, book state, ladder

**Depth summary**:
One row per event holding the touch and the size resting in each depth bin
out from the best price on each side. Named `depth_summary`, and made by
`summarize_depth`. A parameter is named `depth_summary` when the function
reads the depth bins as well as the touch (`book_imbalance`, `book_shape`,
`book_signals`, `depth_bands`, `features`).
_Avoid_: metrics, stats, aggregates

**Quotes**:
The best bid and the best ask over time: a frame with `timestamp`,
`best_bid_price` and `best_ask_price`, and `best_bid_vol` and `best_ask_vol`
where the sizes are needed, or a mid-price column where the function takes
`mid_column`. A depth summary is always valid quotes. A parameter is named
`quotes` when the function reads only the touch, and `depth_summary` when it
reads the depth bins too. So `vpin`, `bars`,
`transaction_costs`, `get_spread`, `micro_price`, `hidden_trades` and
`order_aggressiveness` take `quotes`.
_Avoid_: book, bbo, top of book

**Depth bin**:
One range of distances from the best price on its side of the book, in the
depth summary. The first bin holds the best price. Its width in basis points
is `depth_bps` and their count is `depth_bins`.
_Avoid_: bucket, ring; say band only for a depth bin as `depth_bands` draws it

**Depth bands**:
The size resting in each depth bin over time, one column per bin and side.
Computed by `depth_bands`, and drawn by the `depth_bands` plot concept, which
stacks one band per depth bin. Where every depth bin is narrower than a tick,
it draws one band per tick. Where a bin is a tick or more but under four ticks
wide (`DEPTH_BAND_MIN_TICKS`), it adds neighbouring bins up until a band is at
least that wide (`adr/0013`).

**Book shape**:
The size resting in each depth bin, averaged over the run and weighted by
how long each state of the book held. Computed by `book_shape`, and drawn by
the `book_shape` plot concept, bids to the left and asks to the right.

**Micro-price**:
The mid-price weighted by the size resting on the opposite side. Named
`micro_price`.

**Book imbalance**:
The signed share of resting volume on the bid side. Computed by
`book_imbalance` and carried in the `obi` and `obi_depth` columns.

## Queue

**Queue**:
The orders resting at one price level, in the arrival order that decides which
executes first.

**Rank**:
An order's position in its price level queue, counted from the front, starting
at 1. Named `rank`.
_Avoid_: position, index, slot

**Ahead volume**:
The total size of the orders in front of an order in its queue. Named
`ahead_volume`.

**Queue length**:
The number of orders resting at a price level. Named `queue_len`.

**Age**:
How long an order has rested, in seconds. Named `age_s`.

**Starting rank**:
An order's rank when it joined a queue. Named `start_rank`.

**Wait**:
How long an order stayed after it joined a queue, until it filled or was
cancelled, in seconds. Named `wait_s`.

## Sources and the pipeline

**Source**:
A venue ob-analytics can read, declaring its name, resolution, feed type and
settings. It replays stored files (`OfflineSource`), captures a running venue
(`LiveSource`), or both. Anything more a source can do is a small optional
protocol it may implement, such as `SupportsWriter` or `SupportsDiagnostics`.
_Avoid_: format, connector, adapter, driver, backend

**Declarations**:
What a run's data is declared to show: feed type, trade attribution, sequence
kind, clocks and trade order. They come from the source, and a capture record
replaces any it holds. A result carries them (`FeedDeclarations`), saves them
with its tables, and `audit` holds the run to them. `FeedDeclarations` also
holds `sequence_restarts`, which is a count a capture records and not a
declaration: how many times its venue sequence started again at a new opening
book.
_Avoid_: profile, metadata

**Credential**:
A key a source needs to read a venue's data, such as an API key or a private
key file. Declared on the source's settings with `Credential`, read from an
environment variable, and never written to a capture's files.
_Avoid_: secret, token, auth

**Loader**:
The component that turns one source's stored files into a canonical table —
`EventLoader` at L3, `DepthLoader` at L2.

**Trade reader**:
The component that builds the trades table for a run. Typed `TradeReader`: a
loader role, not a venue.

**Canonical**:
Matching the shared schema every stage reads and writes, so no downstream code
can tell which venue the data came from.
_Avoid_: normalized, standard, internal

**Shared schema**:
The one column contract every layer reads and writes, and the versioned
Parquet format that carries it between runs.

**Pipeline**:
The run that takes a source to its four output tables: `events`, `trades`,
`depth` and `depth_summary`.

**Run context**:
The parameters that change per run rather than per source — trading date,
session time zone, symbol and venue. Typed `RunContext`, named `ctx`.
_Avoid_: options, params

**Window**:
One stretch of time a windowed run (`Pipeline.run_windows`) cuts its input
into, from one boundary up to, but not including, the next. The windows cover
the whole input. Not a segment, which is a part of a capture.
_Avoid_: chunk, slice, batch

**Carry**:
Starting a window from the book the previous window ended with, so that the
cut does not show in the output. Named `carry`.
_Avoid_: warm start, state transfer

**Capture**:
Recording a live venue to files the pipeline can later replay.
_Avoid_: stream, ingest, collect, record

**Segment**:
One part of a capture, from a snapshot to its close-out, in its own folder
(`seg-0001`, ...). A disconnect, a roll or a restart ends one segment and
starts the next, so every segment replays alone.
_Avoid_: chunk, part, file, shard

**Capture gap**:
A stretch of a capture that no segment covers, recorded in `manifest.json`
with its cause. Not a sequence gap, which is a message missing inside a
segment.

**Capture record**:
The `meta.json` a capture writes beside each segment's files. Most of it is
counters; the part that says how to read the data back is the source that made
the capture, what that source declares, the capture's level, the reading
source, and the instrument's tick and lot size. Typed `CaptureRecord`, read
with `read_record`. The pipeline uses its tick and lot size when the caller
sets none, and its declarations in place of the reading source's.
_Avoid_: meta, metadata (that is the Parquet key-value metadata)

**Reading source**:
The offline source that reads a capture's files back: `depth_csv` for an L2
capture (ccxt, Kalshi, cryptofeed L2), `bitstamp` for an L3 one (Bitstamp,
Kraken, cryptofeed L3). A live source declares it as
`replay_source`, and the capture record keeps it, so `process` and `audit`
need no `--source` for a capture.
_Avoid_: replay format, reader (that is a loader or trade reader)

**Origin**:
Which part of a capture wrote a row: `snapshot` (the opening book), `stream`
(a live message) or `shutdown` (a synthetic close-out at the end). Named
`origin`.
_Avoid_: provenance, phase, source (a source is a venue)

## Ordering and data quality

**Sequence**:
The venue's own per-event number, carried only by sources that publish one.
Named `sequence`.

**Ingest sequence**:
A local counter recording the order rows arrived in. Named `ingest_seq`.
_Avoid_: row number, index

**Source row number**:
Which row of the source file an event came from. Named `original_number`, and
not the same thing as an ingest sequence.

**Sequence gap**:
A skipped venue sequence number, meaning a dropped message. A step that does
not advance means a reordered or repeated message.

**Unmatched trade**:
A trade that could not be tied back to a resting order.

**Set-aside order**:
An order a loader left out of the book because its price is off the tick
grid, with every later record of it. The Databento loader sets aside an order
priced under a dollar in steps finer than a cent. The count is
`set_aside_orders`, and `audit` reports it.
_Avoid_: dropped order, skipped order, filtered order

**Data quality summary**:
The per-run health report on a feed, covering crossing (the depth table, the per-order book and the venue
book), trades (unmatched trades, stale orders), order ids (duplicate ids,
orphan orders, pre-existing orders), values no book can hold (a negative
size, a price of zero or less, set-aside orders), sequence faults and the
two clocks, among others.
Typed `DataQualitySummary`; `audit` returns it.

## Plots

**Metric**:
A measurement taken from a finished run, registered under a name so it runs
from a result and draws as a level-less plot. Its name is also its concept.
_Avoid_: signal, indicator, statistic, analytic

**Concept**:
What a plot shows, independent of resolution — for example `depth_heatmap` or
`trade_tape`. A concept holds up to one variant per resolution.
_Avoid_: chart type, plot kind, view

**Face**:
A concept at one resolution, or at none for a level-less plot, with the
backends that draw it. Typed `Face`. One face drawn by one backend is one
rendered plot.
_Avoid_: variant as an identifier, face for one backend's figure alone

**Payload**:
The dict a prepare function returns and a renderer draws. It holds every
value the plot shows, so the backends draw the same picture and compute
nothing of their own (`adr/0009`).
_Avoid_: plot data as an identifier, spec, model

**Scene**:
What every gallery face of one run is drawn from: the run's tables in display
units, with the windows and the price band the faces share. Typed `Scene`;
the gallery builds one per run.
_Avoid_: context (that is the run context), state

**Time cut**:
A span of time a run has no data in, which a time axis leaves out. The cuts
are the long gaps between the times of the run's events, or of its depth when
it has no events, and not a table of trading hours. Named `time_cuts`, and
read with `time_cuts_of` (`adr/0019`).
_Avoid_: session break, range break (that is Plotly's own word), gap (a
capture gap or a sequence gap)

**Card**:
One entry in a gallery: a title, a note on how to read it, and one panel per
column. A concept gets one card; so does each level-less plot, such as a
metric or the cards built with the gallery's `*_card` helpers.
_Avoid_: panel for a whole card

**Panel**:
One column within a gallery card, holding a face and how to display it.
_Avoid_: panel for a face, or for a level-less analytic plot

**Comparable**:
A concept with both an L2 and an L3 variant, so the two can sit side by side.

**Backend**:
The drawing library a face is rendered with: matplotlib, plotly, or bokeh. A
renderer is the registered function, not the library.
_Avoid_: engine, renderer library

**View**:
Which faces a gallery shows: `l2`, `l3`, `both` or `comparison`.

**Gallery**:
The generated HTML page holding a run's faces.

## Bars

**Bar**:
One row summarising a run of consecutive trades. Produced by `bars()`.
_Avoid_: candle, OHLC row, sample

**Bar rule**:
What decides where the bar boundaries fall — `time`, `tick`, `volume`,
`dollar` or `imbalance`. Named `rule`, typed `BarRule`, and a coordinate in
the `BAR_RULES` registry, never a name suffix.
_Avoid_: bar type, sampling scheme

**Time bar** / **tick bar** / **volume bar** / **dollar bar** / **imbalance bar**:
A bar made by the `time`, `tick`, `volume`, `dollar` or `imbalance` bar rule.
"Tick" here means one printed trade, not the price increment.

**Threshold**:
How much of the rule's own quantity closes a bar. Named `threshold`; the unit
is the rule's (a duration, a trade count, or an amount in instrument units).
_Avoid_: bucket size, window, step

**Turnover**:
Price multiplied by size, summed. Named `turnover`.
_Avoid_: notional, dollar volume, value

**VWAP**:
Turnover divided by volume. Named `vwap`.

**Signed volume**:
Buyer-initiated volume minus seller-initiated volume. Named `signed_volume`,
with `buy_volume` / `sell_volume` for the two halves.
_Avoid_: net volume, order flow

## Transaction cost

**Effective spread**:
What a taker paid to cross, measured from the mid the trade crossed. Named
`effective_spread`, with `effective_spread_bps` for the same in basis points.
_Avoid_: realised cost, slippage, execution cost

**Realized spread**:
The part of the effective spread the liquidity provider kept, read one horizon
later. Named `realized_spread`. Spelled the American way throughout, matching
the literature.

**Price impact**:
The rest of the effective spread — how far the trade moved the market. Named
`price_impact`.
_Avoid_: adverse selection, permanent impact, market impact

**Horizon**:
The wait between a trade and the mid the realized spread is read against.
Named `horizon`. A setting takes a pandas offset string; a table holds a
timedelta.
_Avoid_: lag, delay, window (a window is a span, a horizon is a single wait)

**Mid response**:
The mean move of the mid price one horizon after a trade, from the mid the
trade arrived into, for buys and for sells apart. Not signed by side, so it is
usually up after buys and down after sells. Named `mid_move`, with
`mid_move_bps` for the same in basis points.
_Avoid_: markout, price impact (that is signed and doubled)

**Amihud illiquidity**:
The price move a unit of turnover buys. Named `amihud`.
_Avoid_: ILLIQ, price impact (that is the measure above)

**Roll's implied spread**:
The spread implied by bid-ask bounce in the trade prices. Named `roll_spread`,
computed from `autocovariance`.
_Avoid_: implied spread on its own, serial covariance estimator

**Cost to trade**:
What it would cost to buy or to sell a given size at once against the resting
book: the average fill price from walking the book from the touch, measured
from the mid, in basis points. Named `cost_to_trade`, with `buy_bps` and
`sell_bps`. Read from the book, not from trades, unlike the effective spread.
_Avoid_: slippage, market impact, price impact (that is a trade's measure)

## Feature table

**Feature table**:
One row per bar and one column per measurement, for a model or a study.
Produced by `features()`.
_Avoid_: design matrix, dataset, panel (a panel is a gallery column)

**Feature**:
One measured column set of that table. Named `name`, typed `Feature`, and a
key in the `FEATURES` registry. It declares the columns it writes and the
columns it reads.
_Avoid_: signal, predictor, variable, factor

**Look-ahead**:
Reading data from after a row's instant to compute that row. The feature table
has none: the word names the fault, not a setting.
_Avoid_: leakage, peeking, future bias

**As-of join**:
Matching each row to the last observation at or before its instant. How the
book reaches a row whose instant falls between two snapshots.
_Avoid_: backward merge, point-in-time join

**Target**:
What a model predicts. It looks forward, so the feature table does not hold
one.
_Avoid_: label, response, y

**Realized volatility**:
The standard deviation of returns over a trailing window, per bar rather than
annualized. Named `realized_vol`.

**Close location**:
Where a bar's close fell within its own high-low range. Not a built-in
feature; the worked example of writing one.

**Trailing window**:
The stretch a value looks back over, ending at its own row. A feature counts
it in bars, named `n_bars`, the row's own included; `trade_imbalance_by_window`
measures it as a span of time, one per entry of `windows`. A `window` argument
is always a span of time, given as a pandas offset string.
_Avoid_: lookback, span, period, horizon (a horizon looks forward)
