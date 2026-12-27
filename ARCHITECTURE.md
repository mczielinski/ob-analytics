# Architecture

## Pipeline stages

ob-analytics turns **order event streams** and **authoritative trade records**
into structured analytics. The four middle rows are `pipeline.STAGES`, in
order; an L2 run skips the two marked *(L3)*.

| Stage | What happens |
|-------|-------------|
| **Load & normalize** | A source's loader reads its files into one event table (L3) or one depth table (L2). Built-in offline sources: Bitstamp CSV, LOBSTER message and orderbook files, Databento DBN market-by-order, and the L2 depth CSV. The ccxt, cryptofeed, kalshi and kraken captures write files that these sources read |
| **Build trades** | Each source supplies its trades: Bitstamp and the captures read the companion `trades.csv`, LOBSTER takes the execution rows (types 4/5) from the message file, and Databento pairs each fill with the book event that took the size off |
| **Classify orders** *(L3)* | `set_order_types`: label each order as *market*, *resting-limit*, *cancelled-limit*, *market-limit*, *pre-existing* (first seen mid-stream), or *unknown* |
| **Price-level depth** | `price_level_volume`: track the volume at each price level. At L2 the loader reads this table directly. LOBSTER can take its depth from the official orderbook file, its venue book |
| **Depth metrics** | `summarize_depth` (stage `depth_metrics`): best bid/ask, spread, and liquidity in configurable BPS bins; trades the venue left unlabelled are signed here |
| **Aggressiveness** *(L3)* | `order_aggressiveness`: how far each new limit order sits from the best price on its own side when it arrives, in BPS |
| **Analytics** *(after the run)* | Registered metrics (VPIN, Kyle's lambda, trade imbalance, transaction costs, …), bars, the feature table, hidden liquidity, order lifecycles and queue positions *(L3)*, and the data-quality audit, all computed from the run's tables. The result keeps the lifecycles, queue, book snapshots, bars and feature table it builds (`result.lifecycles()`, `result.queue()`, …) |
| **Visualize / export** | Depth heatmaps, order activity maps, trade charts, flow-toxicity plots, HTML galleries. Matplotlib (default) or Plotly backend; Bokeh draws 17 of the concepts, listed under [Visualization](https://mczielinski.github.io/ob-analytics/api/visualization/). Parquet, the source formats, hftbacktest and Nautilus Trader output |

---

## Design decisions

- **DataFrames end to end.** Pandas for speed; `schemas.TABLES` holds one
  contract per table the package returns, and the `validate_*` functions in
  `schemas.py` check frames against them.
- **The rebuild engine is separate, and holds no pandas.** `engine/` takes order
  events as numpy columns and returns book snapshots, order lifecycles, and queue
  positions -- nothing else -- and keeps the L2 book (`PriceLevelBook`) that the
  depth summary is built on. It knows nothing about analytics, plots, sources,
  or files, and its results carry a *row index* back into the caller's event
  table instead of copying columns out, so adding a column to the schema never
  widens the interface. `_engine_frames.py` is the one place that converts
  between pandas frames and the engine's arrays. Modules outside `engine/` call
  the engine only through it and through `engine/__init__.py`; `depth.py`
  hands `PriceLevelBook` the depth table's columns as arrays. There is one
  exception: `depth.py` also imports `engine/_depth_replay.py` and calls its
  `fill_breaks`, so that the depth bands plot shares ticks among the depth
  bins by the engine's own rule.
  This is what lets the inside be replaced with a faster implementation, or
  fed one event at a time, without anything above it moving.
- **Two API levels** — `Pipeline` for one-line runs; individual classes
  (`BitstampLoader`, `BitstampTradeReader`, etc.) for step-by-step control.
- **Pluggable everything** — any object with the right method signature works;
  no inheritance required (structural typing via `Protocol`). Another package
  adds a plug-in through an entry-point group, with no edit here:
  `ob_analytics.sources`, `ob_analytics.metrics`, `ob_analytics.bar_rules`,
  `ob_analytics.features`, `ob_analytics.writers` and
  `ob_analytics.plot_backends`. The built-ins register on import
  ([ADR 0006](https://github.com/mczielinski/ob-analytics/blob/main/adr/0006-registration-on-import.md)).
- **One `Source` shape, file or live.** Every data source states its `level`
  (L2/L3) and `feed_type`, carries typed `settings`, and implements one or both
  capabilities — `OfflineSource` (replay stored files) and `LiveSource`
  (capture a venue). Both register in the one `SOURCES` registry
  (`register_source`), and third-party sources load through the
  `ob_analytics.sources` entry-point group. The built-in sources stay in this
  package, each behind an optional extra (`live`, `kalshi`, `ccxt`, `cryptofeed`,
  `databento`), so a core install pulls in no venue client. A source for
  another venue can ship as its own package and register through that group,
  with no change here.
- **Optional methods are separate protocols.** An offline source must have
  only `create_loader` and `create_trade_reader`. Writing its own format
  (`SupportsWriter`), supplying its own depth (`SupportsComputeDepth`) and
  naming the `RunContext` fields it needs (`SupportsRequiredContext`) are each
  a protocol of their own, found with `isinstance`. A live source works the
  same way with `SupportsDiagnostics` and `SupportsPreflight`.
- **Per-run parameters live on `RunContext`, not `Source`.** Construction-time
  parameters (typed `settings`, fixed venue config) belong on the source;
  per-session parameters (trading date, time zone, symbol, venue) live on
  `RunContext`. Give one to `Pipeline(source=..., ctx=...)` as the default for
  every run, or to `Pipeline.run(path, ctx=...)` for that run alone. The
  pipeline builds each run's loader and trade reader from that run's config
  and context, and a source keeps nothing from a run, so one source serves
  many runs, and many pipelines, at once.
- **A loader knows its own feed format.** How a file encodes prices and
  timestamps (LOBSTER's ten-thousandths of a dollar, Databento's fixed-point
  nanodollars, Bitstamp's millisecond epochs) is a constant of its loader, or
  a field of the source's typed settings where the format leaves it open
  (`DepthCsvSettings`). `PipelineConfig` holds the instrument and pipeline
  settings only. A source states the grid its data is usually on as `grid`
  (`InstrumentGrid`), and the run's config starts from it.
- **A run carries what its data is declared to show.** A source declares its
  feed type, trade attribution, sequence kind, clocks and trade order. The
  run keeps them as `FeedDeclarations` on the result, and `audit` holds the
  run to them. For a capture, the capture record (`meta.json`) replaces the
  reading source's declarations, because the reading source did not make
  the data (`capture_record.run_declarations`).
- **Every plot is declared once.** `visualization/_concepts.py` lists each
  plot concept, the levels it has and the backends that draw it. The backend
  modules only draw, and the gallery, `plot_result` and `plot` all read the
  same table.
- **Plots are on the session clock.** A run with a session time zone is drawn
  on that zone's wall clock, and its size axes name the run's unit. One
  function, `on_clock`, moves the times before any renderer runs
  ([ADR 0017](https://github.com/mczielinski/ob-analytics/blob/main/adr/0017-plots-on-the-session-clock-in-the-run-unit.md)).
- **A time axis leaves out time with no data.** The long gaps of a run are
  its time cuts (`time_cuts_of`), and every backend draws its time axes
  without them
  ([ADR 0019](https://github.com/mczielinski/ob-analytics/blob/main/adr/0019-a-time-axis-leaves-out-time-with-no-data.md)).
- **A plot shows the usual state of the run.** One outlier does not set a
  plot's scale: the book faces are drawn at the last usual moment of the
  busiest window, and the size axis of a book replay ends at three times the
  longest bar of its median frame. The note under the title names what was
  left out
  ([ADR 0021](https://github.com/mczielinski/ob-analytics/blob/main/adr/0021-a-plot-shows-the-usual-state-of-the-run.md)).

---

## Layers

The package is five layers, bottom to top: sources, the engine, analytics,
plots and export, and the public API. The shared schema and the small helpers
every layer uses (`schemas`, `config`, `protocols`, `exceptions` and a few
others) sit under all five. A layer imports only from the layers below it.
[ADR 0001](https://github.com/mczielinski/ob-analytics/blob/main/adr/0001-layered-architecture-with-a-shared-schema.md)
states the rule and lists the few upward imports that are allowed.
`tests/test_layer_imports.py` puts every module in a layer and checks every
import against the rule, and `tests/test_engine_boundary.py` checks the
engine more closely.

---

## Scale envelope

ob-analytics keeps the full event, depth, and trade tables in memory (pandas), so
the working set scales with the event count. Peak RSS grows roughly **linearly,
by a little under 1 GiB per 1M events**, with the depth stages
(`price_level_volume` → `summarize_depth`) holding most of the memory:

| events  | peak RSS  | depth stages |
|---------|----------:|-------------:|
| 314 k   | ~0.53 GiB | ~0.5 s |
| 628 k   | ~0.78 GiB | ~1.0 s |
| 942 k   | ~1.03 GiB | ~1.5 s |
| 1.26 M  | ~1.26 GiB | ~2.1 s |

*(Measured on 2026-11-23 with [`scripts/bench_scale.py --envelope`](https://github.com/mczielinski/ob-analytics/blob/main/scripts/bench_scale.py)
on one Linux x86_64 desktop: the bundled ~314k-event sample tiled to each size,
each size run in its own process, peak RSS via `getrusage`. The slope is about
0.8 GiB per 1M events, and a linear extrapolation gives about 4.2 GiB at 5M
events. Slightly conservative — tiling adds some transient overhead. About
110 MiB of each figure is numba and the compiled loops, a fixed cost that
does not grow with the event count. Compiling the queue engine as well did not
raise the peak. That figure is with numba's disk cache already written. A
process that compiles the loops itself, as the first one in a new environment
does, peaks about 60 MiB higher. The seconds depend on the machine;
the memory does much less.)*

### Where the time goes

`Pipeline.run` reads the input and then runs four stages. The sample column
was measured on one desktop on 2026-12-06 with `scripts/bench_scale.py --runs
sample` (the fastest of three passes), on the bundled 314k-event sample, under
an 8 GB address-space limit. The AAPL column is one pass of
`bench_scale.measure_run` on 2026-11-23, for a full day of Databento AAPL MBO
data (XNAS.ITCH, 2026-11-10, 3.7M events). That day was not measured again:
its run peaks at about 3.8 GiB of memory, but numba reserves much more
address space than it uses, and the run does not fit under the limit. Both
columns have the depth replay and the queue engine compiled with numba
([ADR 0003](https://github.com/mczielinski/ob-analytics/blob/main/adr/0003-numba-for-the-rebuild-loops.md)).
The shape holds on other machines; the seconds do not.

| stage | sample (s) | share of sample | AAPL day (s) | share of AAPL day |
|-------|-----------:|----------------:|-------------:|------------------:|
| `load` | 0.29 | 28% | 15.02 | 53% |
| `set_order_types` | 0.13 | 13% | 2.85 | 10% |
| `price_level_volume` | 0.15 | 15% | 2.71 | 10% |
| `depth_metrics` | 0.35 | 34% | 6.60 | 23% |
| `order_aggressiveness` | 0.10 | 10% | 1.30 | 5% |
| total | 1.02 | 100% | 28.48 | 100% |

A whole `Pipeline.run` of the sample, timed again in the same process, takes
about the same as the stage total. The first run in a process takes about
0.3 s longer, to import the package and load the compiled loops.

`queue_positions` is not part of `Pipeline.run`. It is the public call in
`ob_analytics.queue`, and the benchmark times it after the run because it
holds one of the two compiled loops. It takes 0.12 s on the sample and took
1.14 s on the AAPL day. Compiling the queue engine made it about 6 times
faster (from 0.70 s and 7.02 s), with the same output, bit for bit.

Before either loop was compiled, the depth replay took 7.15 s of the sample
and 61.9 s of the AAPL day, and a whole run took 8.6 s and 90 s. The depth
replay (`depth_metrics`) is now the largest stateful stage, at 34% of the
sample and 23% of the AAPL day. On the AAPL day, reading the DBN file is the
largest stage, at 53%.

Reading and the frame stages (`load`, `set_order_types`, `price_level_volume`
and `order_aggressiveness`) are 77% of the AAPL day. [ADR 0002](https://github.com/mczielinski/ob-analytics/blob/main/adr/0002-dataframe-library.md)
names 30% of a run at 5M events or more as one of its two conditions for
looking at a second dataframe library again. This day has 3.7M events, so it
does not settle that test.

`bench-baseline.json`, which CI compares against on every pull request, was
recorded on the ubuntu-24.04 GitHub runner. Read it for CI's own numbers. A
fresh runner has no numba cache, so every CI run compiles the loops. The
baseline of 2026-11-23, with both loops compiled, had peaks 155 to 270 MiB
above the baseline of 2026-11-17, recorded before numba. Compiling both loops
in one process costs about 30 MiB more at its peak than compiling one.

**Comfortable ceiling ≈ 5M events (about 4–5 GiB)** on a typical 16 GB machine — i.e.
session-scale data, a few hours of a single liquid instrument. For larger inputs
(a full NASDAQ MBO day is **10–100M events**, well past this), use
`Pipeline.run_windows`: it cuts one input into time windows, runs the depth
stages on one window at a time, and writes each window's rows to Parquet as it
finishes, so peak memory is set by the largest window. With one-hour windows,
ten days of Databento AAPL MBO data (38.7M records) peaked at 1.43 GiB, and one
day at 1.25 GiB; a single run of one day peaks at about 3.8 GiB. Files that are
already split by time window can each go through `Pipeline.run`.
[Scale and chunking](https://mczielinski.github.io/ob-analytics/scale-and-chunking/)
gives the measurements and the limits of a windowed run.

**Reading a saved run is not bound by its size.** `ob_analytics.scan` reads
one table of a saved folder one batch at a time, so its memory does not grow
with the file; only the result it returns has to fit.
On a second desktop (30 GiB of memory), `aggregate_by_time` reduced a 50M-row
`depth_summary` (17.2 GiB as a pandas frame) to one-minute buckets in about
4 seconds with a peak of about 1.2 GiB, no more than on 20M rows.
`summarize_depth_file` rebuilt the summary from a 5M-row `depth` table in
about 0.6 GiB, about 150 MiB more than from 314k rows.
*(Measured on 2026-12-25 with `scripts/bench_scale.py --out-of-core`; see
[Reading a saved run in parts](https://mczielinski.github.io/ob-analytics/scale-and-chunking/#reading-a-saved-run-in-parts).)*

---

## Known limitations

These are known and not yet fixed. Each one is a decision still to make, not a
wrong number.

- **The depth heatmap merges price levels on a dense book.** The image has
  at most 600 price rows (`depth_raster(max_rows=600)`). On a book with
  thousands of one-cent price levels (an L2 capture can have about 17,000),
  many levels share one row, and the row shows only the largest size among
  them. Zoom in to a narrow price range (`price_from`, `price_to`) to see
  each level.
- **The feature table does not carry the metric diagnostics.**
  `vpin` and `kyle_lambda` each return a result with `significant` and
  `diagnostics` beside the table.
  The `vpin` and `kyle_lambda` columns of `features()` do not carry these
  checks. To check a thin tape, call the two functions directly.
- **Colour scales do not follow the theme.** `PlotTheme` and its `Palette`
  set the side, aggressor, outcome and neutral colours on every backend. The
  continuous colour scales are fixed: reversed Viridis on the depth heatmap
  (`DEPTH_COLORMAP`), and one blue ramp (`SEQUENTIAL_RAMP`) on Order
  Activity, Cancellations and the queue composition panel
  ([ADR 0018](https://github.com/mczielinski/ob-analytics/blob/main/adr/0018-light-for-little-on-heat-maps-and-trade-markers.md)).
- **Databento: a lost queue priority is not modelled.** Databento's modify
  (`M`) can move an order to another price or make it bigger. At the venue
  both lose queue priority. The shared schema has no event for that, so the
  loader writes a `changed` event, and the queue rebuild keeps the order's
  old place. See
  [Orders that move or grow](https://mczielinski.github.io/ob-analytics/howto/databento/#orders-that-move-or-grow).

---

## Class diagram

The package combines **protocol-based** components with **sources** that bundle
venue-specific defaults and capabilities.

```mermaid
classDiagram
    class Pipeline {
        +config: PipelineConfig
        +run(path, ctx) PipelineResult
        +run_windows(path, boundaries, output, carry, ctx) Path
        +from_source(name, **kwargs)$ Pipeline
    }

    class PipelineConfig {
        +tick_size: float
        +price_decimals: int
        +lot_size: float
        +volume_decimals: int
        +track_sequence: bool
        +depth_bps: int
        +depth_bins: int
    }

    class Source {
        <<Protocol>>
        +name: str
        +settings_class: type
        +settings: SourceSettings
        +level: Level
        +feed_type: FeedType
    }
    class OfflineSource {
        <<Protocol>>
        +create_loader(config, ctx) EventLoader | DepthLoader
        +create_trade_reader(config, ctx, loader) TradeReader
    }
    class SupportsWriter {
        <<Protocol>>
        +create_writer(config, ctx) DataWriter
    }
    class SupportsComputeDepth {
        <<Protocol>>
        +compute_depth(events, config, path, ctx, loader) tuple | None
    }
    class SupportsRequiredContext {
        <<Protocol>>
        +required_context() list
    }
    class LiveSource {
        <<Protocol>>
        +snapshot(config) AsyncIterator
        +stream(config) AsyncIterator
        +shutdown_synthetic_events() AsyncIterator
    }

    class RunContext {
        +trading_date: object | None
        +session_tz: str | None
        +symbol: str | None
        +venue: str | None
    }

    class BitstampSource
    class LobsterSource
    class DatabentoSource
    class DepthCsvSource
    class CcxtSource
    class CryptofeedSource
    class KalshiSource
    class KrakenSource

    class EventLoader {
        <<Protocol>>
        +load(path) DataFrame
    }
    class DepthLoader {
        <<Protocol>>
        +load(path) DataFrame
    }
    class TradeReader {
        <<Protocol>>
        +load(events, path) DataFrame
    }
    class DataWriter {
        <<Protocol>>
        +target: WriteTarget
        +write(data, dest, **kwargs)
    }

    class PipelineResult {
        +events: DataFrame
        +trades: DataFrame
        +depth: DataFrame
        +depth_summary: DataFrame
        +config: PipelineConfig
        +level: Level
        +declarations: FeedDeclarations
        +metric(name, **settings)
        +plot(concept, level, **kwargs)
        +audit() DataQualitySummary
    }

    Pipeline --> PipelineConfig
    Pipeline ..> EventLoader : one per run (L3)
    Pipeline ..> DepthLoader : one per run (L2)
    Pipeline ..> TradeReader : one per run
    Pipeline --> PipelineResult
    Pipeline ..> OfflineSource : source=
    Pipeline ..> RunContext : per-run params
    SupportsWriter ..> DataWriter : create_writer
    Source <|-- OfflineSource
    Source <|-- LiveSource
    OfflineSource <|.. BitstampSource
    LiveSource <|.. BitstampSource
    OfflineSource <|.. LobsterSource
    OfflineSource <|.. DatabentoSource
    OfflineSource <|.. DepthCsvSource
    LiveSource <|.. CcxtSource
    LiveSource <|.. CryptofeedSource
    LiveSource <|.. KalshiSource
    LiveSource <|.. KrakenSource
```

`BitstampSource`, `LobsterSource`, `DatabentoSource` and `DepthCsvSource` also
implement `SupportsWriter`; `LobsterSource` implements `SupportsComputeDepth`
and `SupportsRequiredContext` too. A source may also declare a `grid`
(`InstrumentGrid`) and a `trade_attribution`; both are optional, and
`grid_of` and `trade_attribution_of` read them with a default.

---

## Data formats

| Source | Level | Entry point | Trades |
|--------|-------|-------------|--------|
| **Bitstamp** (CSV replay + live capture) | L3 | `Pipeline()` (default) · `capture bitstamp` | Companion `trades.csv` next to `orders.csv` (e.g. from `capture bitstamp`) |
| **LOBSTER** | L3 | `Pipeline(source=LobsterSource(), ctx=RunContext(trading_date=...))` | Embedded execution rows (types 4/5) in the message file |
| **Databento** (DBN market-by-order) | L3 | `Pipeline(source=DatabentoSource())` · `process --source databento` | Fill records, paired with the book event that took the size off |
| **L2 depth CSV** | L2 | `Pipeline.from_source("depth_csv").run(...)` | Optional companion `trades.csv` (signed via trade-sign classification) |
| **CCXT** (live L2 capture) | L2 | `capture ccxt --venue <venue>` | Public trade tape (taker side) |
| **cryptofeed** (live capture) | L2 or L3, discovered from the venue | `capture cryptofeed --venue <venue>` | Public trade tape (taker side) |
| **Kalshi** (live L2 capture, `[kalshi]` extra) | L2, replays as `depth_csv` | `capture kalshi --pair <market ticker>` | Public trade channel, at the Yes price (taker side) |
| **Kraken** (live L3 capture, `[live]` extra) | L3, replays as `bitstamp` | `capture kraken --pair <pair>` | Public trade channel (taker side, no order ids) |

The bundled sample under `ob_analytics/_sample_data/` is a modern BTC/USD
capture (`orders.csv.gz` + `trades.csv`).

### L2 vs L3: the resolution axis

A source declares a **`level`** (`Level.L2` / `Level.L3`), orthogonal to
its `FeedType` crossing invariant:

- **L3 (market-by-order)** — the per-order model above. Events carry order IDs,
  so `set_order_types`, `order_aggressiveness`, and queue reconstruction run.
- **L2 (market-by-price)** — price-level feeds (Binance, Kalshi, Polymarket,
  most CCXT sources) publish `[price, quantity]` levels and diffs with **no
  order IDs**. The loader (a `DepthLoader`) yields the depth frame directly and
  the pipeline **skips the per-order stages**: `PipelineResult.events` comes
  back empty (schema-valid) and `PipelineResult.level is Level.L2`.
  `DepthSummaryEngine` already consumes an absolute price-level book, so depth /
  spread / trade analytics run unchanged. See the
  [Process L2 feeds](https://github.com/mczielinski/ob-analytics/blob/main/docs/howto/l2-depth.md)
  how-to.

---

## Module map

Every file in the package is listed here; `tests/test_module_map.py` fails
when one is missing or when an entry names a file that is gone.

```
ob_analytics/
├── __init__.py           # Public API surface + source registration + sample_csv_path()
├── __main__.py           # `python -m ob_analytics` runs the CLI
├── py.typed              # marks the package as typed (PEP 561)
├── _sample_data/         # Bundled Bitstamp sample
│   ├── README.md         # what the capture is, its known faults, and its source and terms
│   ├── meta.json         # the capture record
│   ├── orders.csv.gz     # order events (gzip)
│   └── trades.csv        # trades
├── pipeline.py           # Pipeline (run, run_windows), PipelineResult
├── _windows.py           # windowed runs: window bounds, the carry of resting orders, ParquetAppender
├── sources.py            # SOURCES registry: register_source, list_sources, get_source, entry-point discovery
├── _registry.py          # Registry and load_plugins: the one lookup and plug-in loader every registry uses
├── config.py             # PipelineConfig and SourceSettings (frozen Pydantic models), InstrumentGrid and Credential (frozen dataclasses)
├── protocols.py          # EventLoader, DepthLoader, TradeReader, DataWriter, Source, OfflineSource, RunContext, WindowedLoader
├── schemas.py            # TABLES (one contract per table: columns, dtypes, price/size tags), unit metadata, validators
├── display.py            # display_result: ticks and lots to display units, read from the contracts
├── exceptions.py         # ObAnalyticsError hierarchy
├── _secrets.py           # removes loaded credentials from files and logs
├── _quality_checks.py    # QualityCheck, Severity: the record of one data-quality check (quality re-exports them)
├── cli.py                # CLI entry point (process, audit, gallery, bitstamp-demo, lobster-demo, capture, sources)
├── _demos.py             # the runs behind bitstamp-demo and lobster-demo
│
├── bitstamp.py           # BitstampLoader, BitstampTradeReader, BitstampWriter, BitstampSource (offline + live)
├── lobster.py            # LobsterLoader, LobsterTradeReader, LobsterWriter, LobsterSource
├── databento.py          # DatabentoLoader, DatabentoTradeReader, DatabentoWriter, DatabentoSource (DBN MBO)
├── depth_csv.py           # DepthCsvLoader, DepthCsvTradeReader, DepthCsvWriter, DepthCsvSource (price-level)
├── capture_files.py      # a capture folder's file names and columns, FileCaptureSink, repair_files
├── capture_record.py     # a capture's meta.json: read_record, write_record, CaptureRecord
├── synth.py              # synthetic L3 sessions: generate_session, SynthLoader, SynthTradeReader
├── datasets.py           # tiny hand-checkable toy datasets for teaching and tests
├── engine/               # Order-book engine: events in, book snapshots + lifecycles out
│   ├── __init__.py       # the interface: order_book, order_books, order_lifecycles, queue_positions, queue_age_grid, PriceLevelBook, crossed_prefix_counts
│   ├── _events.py        # OrderEvents -- the shared schema as numpy columns
│   ├── _book.py          # point-in-time rebuild + crossed-book eviction
│   ├── _lifecycles.py    # placement -> outcome, one row per order
│   ├── _queue.py         # FIFO queue position and touch composition
│   ├── _queue_replay.py  # Compiled (numba) loop of the FIFO queue reconstruction
│   ├── _price_levels.py  # PriceLevelBook: the L2 book, one depth row at a time
│   ├── _depth_replay.py  # Compiled (numba) loops of the depth replay, and the crossed-touch rule (crossed_prefix_counts)
│   └── _compiled.py      # the one numba helper both replays compile through
├── _engine_frames.py     # pandas <-> engine arrays (the only place the two are converted)
├── book.py               # frame faces of the engine: order_book, order_lifecycles
├── analytics.py          # order_aggressiveness, trade_impacts, maker_resting_times, cancelled_orders, set_order_types
├── quality.py            # data_quality_summary, detect_sequence_gaps, detect_stale_orders
├── queue.py              # frame faces for the engine's queue reconstruction
├── depth.py              # DepthSummaryEngine, price_level_volume, summarize_depth, get_spread, micro_price
├── trade_sign.py         # trade-sign classification: tick rule, Lee-Ready, bulk volume classification
├── hidden_liquidity.py   # detect_icebergs, hidden_trades
├── data.py               # save_data, load_data, load_result, writer registry
├── scan.py               # read and aggregate a saved run in parts: scan_table, read_table, aggregate_by_time, summarize_depth_file
├── interop.py            # export to hftbacktest and Nautilus Trader
├── flow_toxicity.py      # vpin, kyle_lambda, trade_imbalance, VpinResult, KyleLambdaResult
├── metrics.py            # METRICS registry: register_metric and the built-in metrics
├── bars.py               # bars, BAR_RULES registry, register_bar_rule
├── cost.py               # transaction_costs, cost_summary, amihud, roll_spread, CostSummary
├── features.py           # features, FEATURES registry, register_feature
├── _utils.py             # Validation, numerics, timestamp conversion helpers
├── _capture_edges.py     # which event rows are a capture's opening book and its closing deletes
├── _warnings.py          # warn_at_caller: a warning that names the first frame outside the package
│
├── live/                 # Optional live-capture machinery ([live] / [kalshi] / [ccxt] / [cryptofeed] extras)
│   ├── __init__.py       # live-source registration (ccxt, cryptofeed, kalshi, kraken) + re-exports
│   ├── _base.py          # LiveSource protocol, CaptureConfig, CaptureResult, CaptureSink
│   ├── _runner.py        # run_capturer: the asyncio driver for one segment
│   ├── _supervisor.py    # run_capture: a capture of many segments, with reconnects, rolls and restarts
│   ├── _manifest.py      # manifest.json: the segments of a capture and the gaps between them
│   ├── bitstamp.py       # Bitstamp WebSocket engine (driven by BitstampSource)
│   ├── ccxt_source.py    # CcxtSource, CcxtSettings (any CCXT venue, L2)
│   ├── cryptofeed_source.py  # CryptofeedSource, CryptofeedSettings (L2 or native L3)
│   ├── kalshi.py         # KalshiSource, KalshiSettings (Kalshi WebSocket, L2, needs an API key)
│   ├── kraken.py         # KrakenSource, KrakenSettings (Kraken level3 WebSocket, L3, needs an API key)
│   └── _cryptofeed_venues.py # corrected cryptofeed venue feeds (Independent Reserve)
│
└── visualization/        # Plotting subsystem
    ├── __init__.py       # plot() dispatcher, PlotTheme, save_figure, public re-exports
    ├── _concepts.py      # every plot concept, declared once: its levels and the backends that draw it
    ├── _levels.py        # where each plot is drawn, and the level a call means
    ├── _renderers.py     # RENDERERS registry and loading of backend modules
    ├── gallery.py        # plot_result, available_concepts, HTML gallery generation
    ├── prepare.py        # public data-preparation functions
    ├── _data.py          # plot data under one name: gives every name of the _data_* modules
    ├── _data_common.py   # helpers the plot-data modules share: windows, axis ranges, tick steps, number text
    ├── _data_depth.py    # plot data: depth heatmap and its colour scale, hidden-liquidity overlay, depth bands
    ├── _data_book.py     # plot data: book snapshot, depth chart, book replay, book shape
    ├── _data_quotes.py   # plot data: liquidity at the touch, spread, L1 ticker, book signals, price view
    ├── _data_trades.py   # plot data: trade tape, trade sizes, volume profile, cumulative signed volume, mid response, hidden executions, bars
    ├── _data_measures.py # plot data: VPIN, trade imbalance, Kyle's lambda, transaction costs, cost to trade, Amihud, Roll
    ├── _data_orders.py   # plot data: order activity, queue position, order lifetime, order outcome, cancellations
    ├── _data_events.py   # plot data: time series, event rate, events histogram, time of day, data quality, trading halts
    ├── _thinning.py      # keeps only the rows a plot needs to draw a long series; breaks a line at a long gap
    ├── _theme.py         # PlotTheme
    ├── _labels.py        # the words and numbers every backend writes: time axis label, size unit, number format
    ├── _clock.py         # on_clock: moves a payload's times to the wall clock of the run's session time zone
    ├── _cuts.py          # CutTime: the place of a time on an axis that leaves out the spans with no data
    ├── _palette.py       # Palette: the colours every backend draws with
    ├── _matplotlib.py    # Matplotlib renderers
    ├── _plotly.py        # Plotly renderers
    └── _bokeh.py         # Bokeh renderers (17 of the concepts)
```

**Live capture** is optional (install with `pip install "ob-analytics[live]"`,
`[kalshi]`, `[ccxt]`, or `[cryptofeed]`), is supported on Linux and macOS only, and writes into the same
CSV schema the pipeline reads. Give your
`Source` the live capability -- the three `LiveSource` async-iterator methods
(`snapshot`, `stream`, `shutdown_synthetic_events`) -- and `register_source`
it; a source can add the offline factories too and do both. The runner
(`run_capturer`) handles persistence, raw-frame archival, signal handling, and
`meta.json` finalisation so source authors only write the per-venue parser.
`run_capture` runs it once per **segment** of a long capture: a disconnect, a
time or size roll, or a restart closes the current segment and starts the next
from a fresh snapshot, and `manifest.json` records the segments and the gaps
between them.
