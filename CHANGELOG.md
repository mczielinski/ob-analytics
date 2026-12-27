# Changelog

All notable changes to ob-analytics are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Moving from 0.1

The package keeps no aliases for old names before 1.0. Each table below maps a
name that 0.1.0 shipped to its name now. A name that 0.1.0 did not have is not
listed here: the sections after this one describe it.

**Sources and the pipeline**

| 0.1 | Now |
|---|---|
| `Format` | `OfflineSource` |
| `BitstampFormat`, `LobsterFormat` | `BitstampSource`, `LobsterSource` |
| `register_format(name, fmt)`, `list_formats()` | `register_source(name, source_cls)`, `list_sources()` |
| `Pipeline(format=...)` | `Pipeline(source=...)` |
| `Pipeline.from_format(name)` | `Pipeline.from_source(name)` |
| `Pipeline(trade_source=...)` | `Pipeline(trade_reader=...)` |
| `TradeSource` | `TradeReader` |
| `Pipeline.run(source=...)`, `EventLoader.load(source)`, `TradeSource.load(events, source)` | the argument is `path`; positional calls are unchanged |
| `PipelineConfig(timestamp_unit=..., price_divisor=...)` | removed; each loader knows its feed's units. `PipelineConfig` now refuses a field it does not know |
| `PipelineConfig.price_multiplier`, `PipelineConfig.bps_labels` | removed |
| `LobsterWriter(price_divisor=...)` | removed |
| `ob_analytics.live.LiveCapturer` | `ob_analytics.live.LiveSource` |
| `ob_analytics.live.register_capturer`, `get_capturer`, `list_capturers` | `ob_analytics.sources.register_source`, `get_source`, `list_sources`, also at the package root. `ob_analytics.live` does not have them |

**Measures**

| 0.1 | Now |
|---|---|
| `compute_vpin(trades, bucket_volume, n_buckets)`, a DataFrame | `vpin(trades, *, bucket_volume, n_buckets)`, a `VpinResult`; the table is `fit.table` |
| `compute_kyle_lambda(trades, window)` | `kyle_lambda(trades, *, window)` |
| `KyleLambdaResult.regression_df` | `KyleLambdaResult.table` |
| `order_flow_imbalance(trades, window)`, columns `net_volume` and `ofi` | `trade_imbalance(trades, *, window)`, columns `signed_volume` and `trade_imbalance` |
| `depth_metrics(depth, bps, bins)` | `summarize_depth(depth, *, depth_bps, depth_bins)` |
| `DepthMetricsEngine` | `DepthSummaryEngine` |
| `get_spread(depth_summary)` | `get_spread(quotes)` |
| `filter_depth(d, from_timestamp, to_timestamp)` | `filter_depth(depth, *, start_time, end_time)` |
| `order_aggressiveness(events, depth_summary)` | `order_aggressiveness(events, quotes)` |
| `analytics.order_book(events, tp, max_levels, bps_range, min_bid, max_ask)`, a dict | `book.order_book(events, *, at, max_levels, bps_range, uncross)`, a `BookSnapshot`: `book["bids"]` is `book.bids`, and the same for `asks` and `timestamp`. `min_bid` and `max_ask` are removed |
| `analytics.order_lifecycles` | `book.order_lifecycles` |
| `ages, times, max_rank = queue_age_grid(events)` | `grid = queue_age_grid(events)`, one row per queue rank and one column per sample time: `ages` is `grid.to_numpy()`, `times` is `grid.columns`, `max_rank` is `len(grid)` |

`order_book`, `order_lifecycles`, `vpin`, `kyle_lambda` and `trade_imbalance`
are also at the package root.

**Saving and loading**

| 0.1 | Now |
|---|---|
| `save_data(lob_data, path)` | `save_data(data, path)` |
| `save_data(data, "run.pkl", fmt="pickle")`, `load_data("run.pkl")` | removed, since a pickle runs code when it is loaded. Save a Parquet folder: `save_data(data, "run")`. To move an old pickle you wrote yourself, read it with `pandas.read_pickle` and save it with `save_data` |
| `save_data(data, "run.parquet")` made a folder of that name | refused: the Parquet format takes a folder name with no file extension |
| `save_data(data, "out/orders.csv", fmt="bitstamp")` | `save_data(data, "out", fmt="bitstamp")`, which writes `out/orders.csv` and `out/trades.csv` |
| `load_data(file)` raised `ValueError` | raises `ConfigError`, which is also a `ValueError` |
| the order type `flashed-limit` | `cancelled-limit`. `load_data` and `load_result` convert it in a saved run, with a warning |

**Plots and the gallery**

| 0.1 | Now |
|---|---|
| `plot("order_flow_imbalance", ...)` | `plot("trade_imbalance", ...)` |
| `plot("ofi_horizon", ...)` | `plot("trade_imbalance_by_window", ...)` |
| `plot("volume_percentiles", ...)` | `plot("depth_bands", ...)` |
| `plot("cancellations", "L2", ...)` | removed: a price level cannot tell a cancel from a fill, so `cancellations` is an L3 plot only |
| `plot("hidden_executions", "L2", ...)` | `plot("hidden_executions", "L3", ...)` |
| `plot("time_series", "L2", ...)` | `plot("time_series", ...)`: it has no level |
| `plot_result(result, concept)` for a concept drawn at L2 and L3 drew the L2 plot | raises `ConfigError`: pass `level="L2"` or `level="L3"` |
| `plot_result(..., level=None)` picked the level | leave `level` out. `None` now means a plot with no level, such as a metric |
| `volume_scale=` of `plot_result`, `PipelineResult.plot`, `build_gallery_model` and `generate_gallery` | removed: sizes are drawn in the instrument's units |
| `infer_volume_scale` | removed |
| `vpin_panel`, `ofi_panel` | removed: every gallery has the VPIN and trade imbalance cards |
| `ofi_horizon_panel` | `trade_imbalance_by_window_card` |
| `kyle_panel` | `kyle_lambda_card` |
| `trading_halts_panel` | `trading_halts_card` |

**`prepare` functions**

Each `prepare` function now has the name of its plot concept and takes
`level=` by the rule of `plot()`. Every `volume_scale` argument is removed, and
the arguments after it move up one place. The payloads no longer hold a
`volume_scale` key.

| 0.1 | Now |
|---|---|
| `prepare.trades(...)` | `prepare.trade_tape(..., level="L2")` |
| `prepare.trade_tape_l3(...)` | `prepare.trade_tape(..., level="L3")` |
| `prepare.price_levels(...)` | `prepare.depth_heatmap(...)` |
| `prepare.event_map(events, ...)` | `prepare.order_activity(depth, ..., level="L2")`, which reads the depth table |
| `prepare.order_activity_l3(...)` | `prepare.order_activity(..., level="L3")` |
| `prepare.volume_map(...)` | removed, with the L2 cancellations plot |
| `prepare.cancellations_l3(...)` | `prepare.cancellations(...)` |
| `prepare.liquidity_at_touch(...)` | `prepare.liquidity_at_touch(..., level="L2")` |
| `prepare.liquidity_at_touch_l3(...)` | `prepare.liquidity_at_touch(..., level="L3")` |
| `prepare.order_outcome_l3(...)` | `prepare.order_outcome(...)` |
| `prepare.queue_position_l3(...)` | `prepare.queue_position(...)` |
| `prepare.ofi(ofi_df, trades)` | `prepare.trade_imbalance(imbalance_df, trades)` |
| `prepare.ofi_horizon(trades, horizons=...)` | `prepare.trade_imbalance_by_window(trades, windows=...)` |
| `prepare.volume_percentiles(...)` | `prepare.depth_bands(...)` |
| `prepare.book_snapshot(book)`, `prepare.book_snapshot(book, per_order=True)` | `prepare.book_snapshot(book, level="L2")`, `prepare.book_snapshot(book, level="L3")`, with a `BookSnapshot` |
| `prepare.vpin(vpin_df)` | `prepare.vpin(vpin_result)`, with a `VpinResult` |

**Command line**

| 0.1 | Now |
|---|---|
| `ob-analytics process PATH -f bitstamp` (`--format`) | `ob-analytics process PATH -s bitstamp` (`--source`). `--format` now names the output format |
| `ob-analytics formats` | `ob-analytics sources` |
| `ob-analytics capture VENUE --out DIR` | `ob-analytics capture SOURCE -o DIR` (or `--output DIR`) |
| `ob-analytics capture bitstamp` read `btcusd` | `--pair` has no default: `ob-analytics capture bitstamp --pair btcusd -o DIR` |
| `ob-analytics gallery --volume-scale` | removed |
| `ob-analytics bitstamp-demo --input PATH` | `ob-analytics bitstamp-demo PATH` |

**Other changes a 0.1 user meets**

- Prices are whole numbers of ticks and sizes whole numbers of lots. The price
  in the quote currency is `price * tick_size`, and `display_result(result)`
  (or `result.display()`) gives every table in the instrument's units.
- Every timestamp is tz-aware UTC, in nanoseconds.
- A Parquet folder saved by 0.1 has no schema version. `load_data` reads it
  with a warning, and leaves its float prices and sizes as they are.
- A capture writes its CSV files in format version 2: times in nanoseconds,
  and `direction` and `volume` in place of `side` and `amount`. The package's
  readers read both versions.
- An unknown name, such as a format, plot backend or source, raises
  `UnknownNameError`, which is also a `KeyError`. 0.1 raised `ValueError`, so
  `except ValueError` around `save_data(fmt=...)` or `plot(backend=...)` ->
  `except UnknownNameError`. Every other mistake the package reports raises
  `ConfigError`, which is also a `ValueError`.

### Breaking

These change what 0.1.0 did not have yet, so they matter only to code written
against an earlier commit of this release.

- **A source declares its settings class and takes its settings as a
  keyword** (#593). The `Source` protocol has three new members:
  `settings_class`, a constructor `__init__(*, settings=None)`, and a
  read-only `settings`. So a source holds settings of its own class and never
  checks them again. `register_source`, and so a plug-in's entry point,
  refuses a class with no `settings_class`, or whose constructor takes no
  `settings` keyword with a default. The `TypeError` names the fix, and a
  plug-in that fails it is skipped with a warning. `Pipeline(source=...)` raises
  the same `TypeError` for a source object with no `settings_class`. Before and
  after:

  ```python
  # before
  class VenueSource:
      def __init__(self, settings: SourceSettings | None = None) -> None:
          self.settings: SourceSettings = settings or VenueSettings()

  # after
  class VenueSource:
      settings_class: ClassVar[type[SourceSettings]] = VenueSettings

      def __init__(self, *, settings: VenueSettings | None = None) -> None:
          self.settings = VenueSettings.resolve(settings, source=self.name)
  ```

  `SourceSettings.resolve(settings, *, source)` is new. It returns the
  defaults for `None` and raises `ConfigError` for settings of another class.
  Each built-in source now refuses another source's settings when it is
  built, not when it is first used: `DepthCsvSource(settings=SourceSettings())`
  used to give the defaults and now raises. `DatabentoSource.dbn_settings()` is
  removed: read `source.settings`. `DepthCsvSource`, `LobsterSource` and
  `DatabentoSource` take `settings` as their only argument. `DepthCsvSource`
  used to take `name`, `level`, `feed_type`, `trade_attribution` and `grid` as
  well.

### Added

- **`cast_columns` and `time_order_keys` are public names of
  `ob_analytics.schemas`.** The guides already told a loader's author to build
  the trades with `cast_columns(trades, TRADE_DTYPES)` and named
  `time_order_keys` as the event order's key list, but neither was exported or
  on the API page.
- **Eight more names the pages already used are public**, each with an entry
  on its API page: `empty_frame`, `SCHEMA_VERSION`, `EVENT_COLUMNS`,
  `TRADE_COLUMNS` and `DEPTH_COLUMNS` in `ob_analytics.schemas`,
  `ob_analytics.lobster.LOBSTER_PRICE_DIVISOR`,
  `ob_analytics.databento.DBN_PRICE_DIVISOR`, and
  `ob_analytics.visualization.gallery.time_cuts_of`.
- **`metrics.applicable_metrics(result)`** returns the registered metrics
  that apply to a run, in order of name: those whose `needs` the run meets.
  `result.metrics()`, the gallery and `available_concepts` use it.
- **Three how-to guides**: choosing a plot, building the plot gallery, and
  following orders through the queue. The other guides, the architecture page
  and the glossaries are brought up to date with the Kraken and Kalshi
  sources, the seventeen Bokeh plots and the compiled engine's timings.
- **Plots of the event rate and the order lifetime** (#607). `event_rate`
  draws how many times a second the book changed, stacked by kind: at L2 the
  times a price level gained or lost size, at L3 the orders created, changed
  and deleted. `order_lifetime` is an L3 face: how long orders lived, from
  placement to fill or cancel, on a log scale, with filled and cancelled
  orders each drawn as a share of their own total. Both are drawn on
  Matplotlib, Plotly and Bokeh.
- **New functions for those plots and the queue plot** (#607).
  `analytics.event_rate` counts events per time window by action, from
  per-order events or from `depth.price_level_changes`.
  `book.outcomes_by_lifetime` counts how orders ended, per lifetime bin on a
  log scale. `queue.queue_waits` gives, for each order that joined a queue
  and then filled or was cancelled, the rank it joined at and how long it
  waited. Both are also at the package root.
- **`trade_imbalance_by_window(..., min_trades=1)`** (#607). A trailing
  window with fewer trades has no value. The count is of taker orders when
  the trades name them. The table's `attrs` record the floor and what it
  counted.
- **`transaction_costs_by_window` has an `n_trades` column** (#607): the
  trades in each window.
- **A point budget for every plot face** (#582). Each face in the concept
  table declares the most data points its figure may hold. A new test,
  marked `long_day`, draws every face on a generated day of about 500,000
  trades and checks each Plotly figure against its budget and its page size.
- **`engine.order_books`** (#582) rebuilds the book at many instants from
  one pass over the events. It gives the same books as one `order_book` call
  per instant.
- **`cost.transaction_costs_by_window`** (#581) averages a transaction-cost
  table over fixed time windows, weighted by trade size, in basis points. One
  window over the whole session gives the `cost_summary` figures.
- **`depth.price_level_changes`** (#581) gives the size added to and removed
  from each price level. It was part of the plot code before.
- **Plots of the spread, the volume profile and the cumulative signed
  volume** (#583). The new concepts `spread`, `volume_profile` and
  `cumulative_signed_volume` are L2 faces, drawn on Matplotlib, Plotly and
  Bokeh, on L2 and L3 runs.
- **New functions for those plots** (#583). `depth.quoted_spread` gives the
  spread's width through time, in the quote currency and in basis points,
  optionally as time-weighted means per window. `bars.volume_profile` gives
  the traded volume per price bin, by aggressor side.
  `flow_toxicity.cumulative_signed_volume` gives the running sum of signed
  trade volume. `book.fill_rate_by_distance` gives how orders ended, per
  placement-distance bin.
- **Bokeh draws `order_outcome` and `trade_size`** (#583).
- **Display units from the package root** (#577). `from ob_analytics import
  BookSnapshot, display_result` works. `PipelineResult.display()` returns the
  result in display units, and is kept after the first call; the gallery
  shares it. `display_result(frame, table=..., config=...)` converts any table
  with a contract in `schemas.TABLES` (lifecycles, queue, bars, costs, book),
  and `display_result(book, config=...)` converts a `BookSnapshot`.
  `PipelineResult.plot` takes `theme=`.
- **`schemas.TURNOVER`** (#577), a column kind for a price times a size. The
  bars' `turnover` carries it, and `display_result` scales it by both steps,
  so `turnover / volume` stays the `vwap`. `bars()` copies `tick_size` and
  `lot_size` from the trades' `attrs` onto the bars.
- **A capture records whether the venue stated its tick and lot** (#578).
  `meta.json` holds `tick_size_stated` and `lot_size_stated`, and
  `ob-analytics audit` reports them. `CaptureRecord` reads both; a capture
  without them reads as fitted. The Kraken capture reads the pair's tick and
  lot from Kraken's `instrument` channel, so a BTC/USD capture records a tick
  of 0.1, not 0.01. The cryptofeed capture states the tick when cryptofeed
  knows it for the venue. `RecordedGrid.state()` lets a live source state the
  steps its venue gives.
- **`scripts/render_face_images.py`** (#585) writes one image per Plotly and
  Bokeh face of the sample gallery.
- **A page that says what is stable** (#584). The new docs page "Stability"
  lists what 0.2.0 promises to keep, what may still change, and what is
  internal.
- **Read and aggregate a saved run in parts** (#206). The new module
  `ob_analytics.scan` reads one table of a saved Parquet folder one batch at a
  time, through `pyarrow.dataset`, so a run larger than memory can be used.
  `scan_table` gives the batches as pandas frames, and `read_table` gives the
  selected rows as one frame; the columns and time range you give go to the
  Parquet reader. `aggregate_by_time` reduces a table to one row per fixed time
  bucket (first, last, min, max, sum, count or mean), and
  `summarize_depth_file` builds a new `depth_summary` from a saved `depth`
  table, for example with other `depth_bps` and `depth_bins`. Both give the
  same numbers as the in-memory computation. Parquet files are now written in
  row groups of at most 131,072 rows, so a time range skips the rest of a file.
  A `run_windows` folder now records the run's config in each file, as
  `save_data` does, so `load_result` gives it back.
  `scripts/bench_scale.py --out-of-core` measures the memory.
- **A source can say its trades come on another connection** (#555).
  `TradeOrder.VENUE` tells the stale-order check to put trades and order
  events in order by the venue's time (`exchange_timestamp`), not by the time
  the capture received them. A live capture records it in `meta.json` as
  `trade_order`. `detect_stale_orders` and `data_quality_summary` take a
  `trade_order` argument, and the summary reports the clock it used as
  `stale_orders_clock`. The trades table has an optional `exchange_timestamp`
  column, which the reader of Bitstamp-format captures now fills from
  `trades.csv`. Bitstamp, LOBSTER and Databento keep the receive time.
- **A test draws every face in the concept table** (#504).
  `tests/test_every_face.py` draws each face on the bundled sample, with
  each backend that has it. A face must draw marks, or show the reason its
  data gives for drawing none, such as "Too few trades". Its time and price
  axes must stay near the run's times and traded prices. Its size axes must
  not draw sizes larger than the sizes the plot was given. A new face in the
  table is tested without a new test.
  `tests/test_golden_sources.py` pins the output of a small LOBSTER day and
  the toy price-level session, beside the synthetic and Bitstamp baselines.
- **`process` and `audit` read a capture without `--source`** (#502). A live
  capture writes `level` and `replay_source`, the offline source that reads
  it back, to `meta.json` and `manifest.json`, so
  `ob-analytics process <ccxt capture> -o out` works. A live source can set
  `replay_source`; one that does not is read by itself when it also replays
  files, and otherwise by `bitstamp` (L3) or `depth_csv` (L2). A capture made
  before this is read by the source for its level, or by `bitstamp` when it
  records no level. `--source` that reads another level than the capture
  records stops the command with both named.
- **`process` and `audit` take the settings of the source that reads the
  data** (#502), one flag per field, as `capture` does: for example
  `--instrument-id`, `--publisher-id`, `--raw-symbol` and `--trades-from` for
  `databento`, and `--price-divisor` and `--timestamp-unit` for `depth_csv`.
  `ob-analytics process <path> --source <name> --help` lists them. New
  `--symbol` and `--venue` set the `RunContext` fields of the same name.

- **Kalshi capture from its WebSocket feed** (#240). `ob-analytics capture
  kalshi --pair <ticker>` records every change to a Kalshi market's book, not
  one poll a second. It needs a Kalshi API key, read from `KALSHI_API_KEY_ID`
  and the private key file `KALSHI_PRIVATE_KEY_PATH` names; an Ed25519 or RSA
  key works. Each book row carries Kalshi's `seq`, so `audit` finds a lost
  change, and a lost change starts a new segment from a new opening book.
  Book rows carry Kalshi's time. The book is the Yes book, as in the ccxt
  capture. The source needs the new `kalshi` extra
  (`pip install "ob-analytics[kalshi]"`). `KalshiSource` and `KalshiSettings`
  are in `ob_analytics.live`.
- **Kraken capture, order by order** (#555). `ob-analytics capture kraken
  --pair BTC/USD` records Kraken's per-order (`level3`) book: each order with
  its Kraken id, written as `created`, `changed` and `deleted`, plus the
  public trades. It needs a Kraken API key with "WebSocket interface" on,
  read from `KRAKEN_API_KEY` and `KRAKEN_API_SECRET`; a normal account can
  make one. The capture checks Kraken's checksum after every message, and a
  mismatch starts a new segment (`--on-checksum-failure count` only counts
  it). An order that leaves the `--depth` window (1000 levels by default) is
  kept open rather than written as a cancel. An amend (a `delete` and an
  `add` of the same id) is written as one `changed` row, or as a cancel and
  a new order under `<id>#1` when it shrinks the order. Checked live on
  BTC/USD. `KrakenSource` and `KrakenSettings` are in `ob_analytics.live`.
- **Every exported name has an API page entry** (#421). New Reference pages
  cover synthetic data (`ob_analytics.synth`), the sample and toy data
  (`ob_analytics.datasets`, `sample_csv_path`), queue positions
  (`ob_analytics.queue`) and the backtester writers (`ob_analytics.interop`).
  The existing pages gained the `prepare` functions, the ccxt and cryptofeed
  sources and their settings, the capture-file helpers, the engine's code
  constants, `BarRule`, `Feature`, `OutputTables`, `ParquetWriter` and the
  instrument columns. A new test, `tests/test_api_pages.py`, fails when a name
  in a public module's `__all__` has no `:::` entry on a docs page.
- **A CLI flag reference** (#421). The "CLI flag reference" page lists every
  flag of every subcommand, and of `capture` for each built-in live source.
  `scripts/cli_reference.py` makes it from the command's own parser, and
  `tests/test_cli_reference.py` fails when the page is out of date.
- **The gallery commands take the same options, and CLI errors are one
  line** (#510). `process --gallery`, `gallery`, `bitstamp-demo` and
  `lobster-demo` all take `--view`, `--backend` and `--title`; the demos had
  only `--view`, and only `gallery` had `--title`. `process` refuses each of
  them without `--gallery`, as it did `--backend`. An `ObAnalyticsError` or a
  missing input file from any subcommand prints one line on stderr and exits
  1. `ob-analytics process /nonexistent/orders.csv -o out` ended in a pandas
  traceback.
- **An "Export to a backtester" how-to** (#421). The hftbacktest and Nautilus
  Trader exports moved there from "Extending ob-analytics".
- **A security policy, issue forms and a list of known limitations** (#422).
  `SECURITY.md` says how to report a security problem privately. New bug and
  feature forms under `.github/ISSUE_TEMPLATE/` ask for what a report needs.
  The Architecture page has a "Known limitations" section: the depth heatmap
  on a dense book, the feature table without the metric diagnostics, colour
  scales that do not follow the theme, and Databento's lost queue priority.
  The bundled sample's README names the data's source and terms.
- **The Architecture page lists every package file** (#422). A new test,
  `tests/test_module_map.py`, fails when a file is missing from the module map
  or the map names a file that is gone. The class diagram, the stage table
  and the stage timings (from the speed baseline) are brought up to date, the
  scale envelope is measured again (about 0.8 GiB per 1M events), and for
  larger inputs the page points to `Pipeline.run_windows`.
- **The command line sets what the Python API sets** (#411).
  - `process` and `audit` take `--tick-size`, `--lot-size`, `--depth-bins`,
    `--depth-bps` and `--session-tz`. Without `--tick-size` and `--lot-size`
    a capture's own still come from its `meta.json`.
  - `process --format` saves in any format `save_data` writes, such as
    `--format bitstamp` or `--format hftbacktest -o run.npz`.
  - `process --cut TIME` runs one time window at a time, as
    `Pipeline.run_windows` does; give it once for each cut, and
    `--no-carry` to start each window from an empty book.
  - `gallery --backend` and `process --gallery --backend` pick the plot
    backends; give it once for each.
  - `capture <source>` has one flag for each field of the source's settings
    class, so a plug-in source can be set up from the command line. A field
    marked with the new `ob_analytics.sources.CliOption` gets its help text,
    flag name or value type from the marker; a `Credential` field never gets
    a flag.

- **The docs code runs in CI** (#420). `scripts/check_doc_examples.py` runs
  the Python blocks of every docs page outside the tutorial, page by page
  and in order, and a new `examples` job in the docs workflow runs it. A
  block that cannot run as written, such as one that needs an API key, the
  network or the reader's own file, carries a `docs-test: skip` comment with
  the reason. Quoted outputs, such as the `audit` report and the bar and
  feature tables, are compared with what the code prints, so a change that
  moves a figure fails the job. The examples that did not run are fixed: the `uncross=` example on Data quality, the
  custom metric that called a `Resampler.skew` pandas does not have, the
  custom source that took no settings, and blocks with missing imports or
  undefined names. The quoted `audit` report, episode counts, the bar and
  feature tables, and the quickstart's table shapes are brought up to date.
- **CI tests what a user installs, and a release waits for CI** (#416). A new
  `wheel` job installs the built wheel with no extras and runs
  `scripts/smoke_wheel.py`: the sample pipeline, a Matplotlib plot, and a
  `ConfigError` naming the extra for a Plotly or Bokeh plot. The release
  workflow runs the same script on the wheel it publishes, and refuses a
  commit whose CI run did not pass. New jobs also run the tests on Python
  3.14 (now in the classifiers), on Windows (core and offline tests only), with
  each direct dependency at its lowest allowed version, and with the
  `backtest-engines` group, so the hftbacktest and Nautilus Trader parity tests
  run. The lowest versions found floors that were wrong. The `bokeh` extra
  no longer allows Bokeh 3.0, which does not import with NumPy 2; it now needs
  3.2 (#597). The `ccxt` extra needs ccxt 4.5.90 and the `cryptofeed` extra
  cryptofeed 2.4.1, the oldest versions CI tests: ccxt 4.0 has no Coinbase in
  `ccxt.pro`, and cryptofeed 2.0 has no Independent Reserve. The dev group needs nbmake
  1.5.1, the first that loads under pytest 9. Coverage now counts the CLI
  tests' subprocess runs. CONTRIBUTING lists the checks to mark as required
  on `main`; the speed check still only reports. CI on `main` no longer
  cancels or replaces a commit's run when a newer commit lands, and the docs
  build runs on every pull request, skipping itself when no site input
  changed, so it can be a required check.

- **Every registry loads plug-ins from entry points** (#403). Bar rules,
  features, writers and plot backends now load from the entry-point groups
  `ob_analytics.bar_rules`, `ob_analytics.features`, `ob_analytics.writers`
  and `ob_analytics.plot_backends`, as sources and metrics already did. One
  loader serves all six groups, and `load_bar_rule_plugins`,
  `load_feature_plugins`, `load_writer_plugins` and
  `load_plot_backend_plugins` re-scan a group. A plug-in that fails to load
  is now skipped with a `UserWarning`, not a log message that is off by
  default. The renderer registry moved to `visualization._renderers`, which
  removes an import cycle that depended on line order.

- **`InstrumentGrid` and `DepthCsvSettings`** (#348). A source states the tick
  and lot size its data is usually on as `grid`, an `InstrumentGrid`, read
  with `protocols.grid_of`; a run's config starts from it, and a field the
  caller sets wins. `DepthCsvSource(settings=DepthCsvSettings(...))` sets the
  `timestamp_unit` and `price_divisor` of a price-level CSV, which were
  `PipelineConfig` fields. `Pipeline.run_windows` takes `ctx=`, as `run`
  does.

- **`audit` compares the rebuilt book with the venue's own book.**
  The new `venue_book` check rebuilds the book from the LOBSTER messages and
  compares it with the orderbook file, row by row, on every price and size of
  the levels the file states. Each event is matched with the row of its own
  message, by `original_number`. The report gives the number of rows that
  differ and the first difference (a `BookDifference`); the summary has the
  fields `venue_book_price_levels`, `venue_book_rows`, `venue_book_differing_rows`
  and `venue_book_first_difference`. `data_quality_summary` takes the venue's
  book as `venue_book`, read by `LobsterSource.venue_book` or
  `lobster_venue_book`. A source with no book of its own shows the check as
  skipped. `QualityCheck` has a new `skipped` field: a skipped check is info,
  never fails a run, and is not counted as passed, as the clock checks on
  data with one clock now are too. On the AAPL samples the two books differ
  in 99.81% (50 price levels) to 100% (10 price levels) of rows, because the message file
  does not cover the orders resting before it starts or outside the
  requested levels; see the LOBSTER how-to (#392).

- **`audit` reports how long the per-order book is crossed.** A LOBSTER run
  with an orderbook file reads its depth table from that file, so the
  `crossed_book` check passed even when the book rebuilt from the messages
  was crossed: 99.2% of the time on the 10-level AAPL sample. The summary has
  two new fields, `per_order_crossed_pct` and `per_order_crossed_episodes`,
  a **per-order book crossed** line, and a `per_order_book_crossed` warning
  when that book is crossed for longer than the depth table.

- **One dtype map for the events and trades tables** (#351).
  `ob_analytics.schemas` now holds `EVENT_DTYPES` and `TRADE_DTYPES`, the
  pandas dtype of every column, next to the column names, with the four
  ordered categoricals they use, `UTC_NS_DTYPE`, and two helpers,
  `cast_columns` and `empty_frame`. The empty frames, the toy datasets and
  the synthetic session are built from the maps, and every trade reader
  (Bitstamp, LOBSTER, L2, Databento) casts its output through
  `TRADE_DTYPES`. `load_data` casts a current-version `trades` file back
  through it. `_utils._EMPTY_EVENT_DTYPES` and `EMPTY_TRADES_COLUMNS` are
  removed; `UTC_NS_DTYPE` is still importable from `_utils`.

- **`load_result(path)` reads a saved run back as a `PipelineResult`** (#346).
  It is the inverse of `save_data(result, path)`: the four tables come back,
  and so does the run's `PipelineConfig`. `save_data` now takes the result
  itself, and each Parquet file records the run's whole config under the new
  key `ob_analytics_config`. A folder that records only the tick and lot size
  (a windowed run, or one saved by an older version) gets those two, with the
  display precision that shows one step of each; a folder of whole-number
  prices or sizes that records neither is warned about. `load_result` reads
  Parquet folders only, and refuses a pickle, which keeps no config. The key is
  optional, so the schema version stays `4.0` and older readers ignore it.
- **A saved run records its level** (#510). `save_data(result, path)` writes
  the run's level, `"L2"` or `"L3"`, under the new key `ob_analytics_level`,
  and `load_result` reads it back. Before, `load_result` took L2 from an empty
  events table, so a per-order run with no events came back as L2. A folder
  without the key, written by an older version, still gets its level from the
  events table. The key is optional, so the schema version stays `4.0`.
- **`ob_analytics.capture_record` owns a capture's `meta.json`** (#346).
  `read_record(path)` returns a typed `CaptureRecord`: the source that made the
  capture, its feed type, trade attribution, sequence kind and clocks, the
  sequence restarts, and the instrument's tick size and lot size.
  `read_instrument(path)` returns only the tick and lot size, as config fields.
  `write_record` and `source_declarations` are what the capture runner and the
  segment supervisor write it with. The module is outside `ob_analytics.live`,
  so code that only replays files does not import the live package.
- **A replayed capture keeps the venue's time and names its instrument**
  (#494). A capture writes times in nanoseconds, so Bitstamp's microseconds
  are kept, and cryptofeed's times are kept to the microsecond. `meta.json`
  records the format version (`capture_format`) and the instrument (`venue`,
  `symbol`), and the loaders put the venue and symbol on every row, so a
  replay needs no `RunContext`. `read_format(path)` returns them. A capture
  made earlier records no version and still loads, in milliseconds; one made
  by a later version is refused with a message to upgrade.
- **A ccxt capture records the venue's size step as `lot_size`** (#346), from
  ccxt's market data, beside the tick size. If a size arrives between two
  steps, the capture makes the step finer until the size fits, as it does for
  the tick, and counts the changes in `lot_size_changes`. The recorded lot is
  never finer than 1e-8, the default grid.

- **`audit` counts trades matched by order id** (#352). A new summary field,
  `trades_matched_by_order`, counts the trades whose taker is an order created
  with size 0. Bitstamp sends an instant order bought by quote amount that way
  and never reports what it bought, so its trades are matched to it by its
  order id, not by size. `audit` prints the count as `matched by order` and
  reports it as information; it never fails a run. A feed that does not show
  takers prints `not checked`. The bundled Bitstamp sample has 2.
  `schemas.unsized_order_ids(events)` returns the ids of orders created with
  size 0; the trade reader and `audit` both use it.

- **A source can take an API key** (#239). A source declares each key it
  needs as a `SecretStr | None` field of its settings, marked with
  `Credential(env=..., issued_at=...)`. The settings read an unset key from
  that environment variable; with `from_file=True` the variable holds the path
  of a key file. A key is never a command-line option. `run_capture` stops
  before it writes anything when a key is missing, and names the variable and
  where the venue issues keys; a key shorter than eight characters is
  refused. No file a capture writes holds a key, and
  neither does the CLI log: a key that reaches one, in a venue's message or an
  error, is replaced with `**********`. `ob-analytics sources` lists the
  variables each source needs. No built-in source needs a key yet. See "Use an
  API key".
- **Exercises and an editable toy book in the tutorial** (#121). Chapters 2,
  4 and 6 end with exercises: where a new order queues and which order keeps
  the Bitstamp book crossed (chapter 2), what happens if Eve does not cancel
  (chapter 4), and how the VPIN bucket size changes the result (chapter 6).
  Each solution is collapsed until the reader opens it, and runs when the
  documentation is built, so a wrong answer fails the build. The toy session
  page now has a book replay to step through, and shows how to rewrite the
  session: `toy_orders()` returns its twelve orders as `ToyOrder`s keyed by
  actor, and `match_toy_orders(orders)` matches an edited script by
  price–time priority and returns its events and trades in the layout of
  `toy_events()` and `toy_trades()`.
- **Run a large input one time window at a time** (#116).
  `Pipeline.run_windows(source, boundaries, output)` cuts one input at the
  given times and runs the depth stages on one window at a time, so their peak
  memory is set by the largest window. Each window is written to `output` as it
  finishes, as one Parquet file per table, the same folder `save_data` writes;
  `load_data` reads it back. With `carry=True`, the default, each window starts
  from the book the previous one ended with, and the output matches a single
  run row for row. The one exception is depth where the Databento loader
  already warns that it is off. A run that fails part-way leaves the output
  folder as it was. On 1.26M events, eight windows peak at 771 MiB against
  1,507 MiB for a single run. The loader still reads the whole input. See "Scale and
  chunking".
- **The flow-toxicity faces and the L1 quote are built-in metrics** (#118).
  `vpin`, `kyle_lambda`, `order_flow_imbalance` and `ofi_horizon` are now
  registered metrics, so `available_concepts` lists them and
  `result.plot("vpin")` computes and draws VPIN with the defaults of
  `compute_vpin`. A keyword goes to the calculation or to the picture,
  whichever names it: `result.plot("vpin", n_buckets=20, threshold=0.8)`.
  `result.metric(name, **settings)` takes the calculation's settings too. The
  new `l1_ticker` metric is the Level 1 quote — best bid, best ask and last
  trade. It draws the three prices over time, or the quote card for one
  instant with `at=`; `plot("l1_ticker", bid=99, ask=101, last=100)` draws a
  card from plain numbers. Each built-in metric gets a gallery card.
  `ofi_by_horizon` is the multi-horizon order flow imbalance that the
  `ofi_horizon` face draws, now a function in `flow_toxicity`.
  *(Later renamed: the function and the metric are both
  `trade_imbalance_by_window`.)*
- **Three measurements that only the plots made are now functions** (#493).
  Each returns a DataFrame in the instrument's units, and its plot data
  function calls it. `analytics.cancelled_orders(events)` gives the age and
  distance from the touch of each cancelled order, read from
  `order_lifecycles`. `analytics.maker_resting_times(events, trades)` gives
  how long the maker of each trade had rested. `depth.depth_bands(depth_summary,
  interval=)` gives the volume in each distance band over time, which the
  `volume_percentiles` face stacks. Who is in the queue at the touch was
  already `queue.queue_age_grid`. The pictures do not change.
- **A book replay** (#117). The `book_replay` concept steps through the book
  over part of a run, on Plotly: the ladder at one instant per second beside
  the trades and the mid, with a slider and play buttons at 1×, 5× and 20×
  real time. Click a trade to move to it: the price level it took is marked
  in the trade's colour. The L2 face replays the depth table, so its touch
  equals the depth summary's at every frame; the L3 face shows each order,
  with stale crossed orders removed so both faces show the same market. The
  gallery shows it for the zoom window, and `prepare.book_replay` builds it
  directly. The price-level book the depth summary is built on is now its
  own class, `ob_analytics.depth.PriceLevelBook`, and
  `price_level_snapshots` returns that book at many instants in one pass.

- **A page on what each feed shows** (#288). "What each feed shows" describes
  16 properties that decide what a capture can tell you, such as depth shown,
  what can be missed, sequence, clocks and taker side. It gives each property's
  value for every source and venue, checked with live captures. Every source's
  how-to page now opens with its values and when to use it.
- **`FeedType.PRICE_LEVELS`, the crossing value for L2 feeds** (#288). The ccxt
  source, cryptofeed at L2 and `depth_csv` declare it instead of
  `MATCHED_BOOK`. The venue does not publish a crossed price-level book, so
  `audit` scores a crossed one as an error, as for a matched book: most often,
  the capture kept a level the venue removed. Captures made before this record
  `matched_book` and are scored the same way. In the `Source` protocol, `level`
  and `feed_type` are now read-only, so a source can work either one out, as
  the cryptofeed source does from its venue.
- **A live capture can run for days** (#150). `ob-analytics capture` now
  writes a directory of segments with a `manifest.json`. A lost connection ends
  the segment; the capture waits (1 s, doubling to 60 s) and starts a new one
  from a fresh snapshot. `--roll-minutes` and `--roll-mb` start a new segment
  by time or size, and the new segment is streaming before the old one stops,
  so a roll loses nothing. Running the same command again continues the
  capture, and closes a segment a crashed process left open; a lock on the
  directory stops a second process from writing to it at once. The manifest
  records every segment, why it ended, and every gap with its cause.
  `process` and `audit` read the whole capture, and `audit` adds the checks
  `capture_gaps`, `unfinished_segments` and `dropped_messages`. From Python:
  `ob_analytics.live.run_capture` and `read_manifest`.

- **Each source declares which orders of a trade it can name** (#284). The
  new `Source.trade_attribution` (`TradeAttribution.BOTH`, `MAKER_ONLY` or
  `NONE`) says whether a feed's order events show the trade's maker, its taker,
  or neither. `bitstamp` names both. `lobster`, `databento` and `cryptofeed` at
  L3 name the maker only: their feeds show resting orders, and a taker trades on
  arrival. The L2 sources name neither. The `unmatched_trades` check now counts
  only the orders the feed can name, and says which. Before, a Databento run
  could only report every trade as unmatched, and LOBSTER's guessed takers
  counted as matches. A source that does not declare it is read as `BOTH`, the
  old check.
- **A capture records what its source declares, and `audit` holds it to that**
  (#284). `meta.json` now records `source`, `feed_type` and `trade_attribution`.
  `ob-analytics process` copies `meta.json` into its output. `audit` checks a
  capture against the declarations of the source that made it, even when
  `--source` names another: a cryptofeed L3 capture is read with
  `--source bitstamp`, whose feed shows more. Read the record with
  `recorded_source`, `recorded_feed_type` and `recorded_trade_attribution`.
  *(Later removed: read the record with `ob_analytics.capture_record.read_record(path)` and its fields.)*
- **A cryptofeed reconnect is counted** (#309). cryptofeed reconnects by
  itself when it loses a message and starts again from a new opening book. The
  capture counts each new opening book as `book_resyncs` in `meta.json`, as the
  ccxt source already did. On Bitfinex and Blockchain.com the venue's count
  starts again too; the capture counts that step back as `sequence_restarts`,
  and `audit` leaves it out of `sequence_out_of_order`, so a reconnect is
  scored the same on every venue. Read it with `recorded_sequence_restarts`
  and pass it to `data_quality_summary(sequence_restarts=...)`.
  *(Later removed: read `read_record(path).sequence_restarts`.)*

- **A Bokeh plot backend** (#123). `result.plot(concept, backend="bokeh")`
  renders the core concepts — `trade_tape`, `depth_heatmap`, `book_snapshot`,
  `depth_chart` — as interactive Bokeh figures, alongside the static
  Matplotlib default and the Plotly backend. Suited to Bokeh / Panel server
  dashboards and streaming views. Ships in the new `bokeh` extra:
  `pip install "ob-analytics[bokeh]"`.

- **Binance venue notes and a market-data mirror** (#101). A new how-to page
  covers capturing Binance spot through ccxt: the location block, the
  `binanceus` alternative, the depth a 100-level book reaches, and trade
  sides. `capture ccxt --market-data-mirror` (`CcxtSettings.market_data_mirror`)
  reads Binance spot from Binance's market-data-only endpoints. New
  `SequenceKind` and `recorded_sequence_kind()`, a `kind` argument on
  `detect_sequence_gaps()`, and a `sequence_kind` argument on
  `data_quality_summary()`.
  *(`recorded_sequence_kind()` was later removed: read
  `read_record(path).sequence_kind`.)*

- **Find hidden liquidity** (#111). `detect_icebergs(events, trades)` finds
  iceberg orders from their refills: a resting order filled out, then a new
  order at the same side and price within one millisecond. It chains refills
  into one suspected iceberg and gives each a `confidence`.
  `hidden_trades(events, trades, depth_summary)` returns the trades that
  printed strictly inside the visible spread. On one day of LOBSTER AAPL it
  finds 85% of the type-5 hidden executions, with no false ones. The
  synthetic generator now labels its iceberg slices in
  `SynthSession.icebergs`, so the detector can be scored exactly. See the
  [hidden liquidity
  how-to](https://mczielinski.github.io/ob-analytics/howto/hidden-liquidity/).

- **Iceberg refills and hidden trades drawn on the depth heatmap and order
  activity map** (#272). Both L3 faces now overlay `detect_icebergs` and
  `hidden_trades`: a diamond marks each refill, joined by a line per iceberg
  (opacity = `confidence`); a star marks a hidden trade, with a thin line to
  the standing best bid and best ask so the print reads as inside that
  spread. A filled star is a confirmed hidden order; an open star is a trade
  to check, where the maker order was actually visible or its maker
  identity did not resolve at all — the diff-feed case the how-to guide
  describes. Both overlays clip to the gallery's zoom window, and are absent
  without error when a run has neither. New `prepare.hidden_liquidity_overlay`
  builds the same overlay for a custom plot. `hidden_trades` now returns
  `best_bid_price`/`best_ask_price` in `depth_summary`'s own dtype instead of
  always casting to `int64`, so a caller already holding display-unit floats
  gets floats back rather than a silently truncated value.

- **A feature table for models** (#149). `features(trades, quotes)` returns one
  tidy table: a point in time on each row and a microstructure feature in each
  column — the shape a model or a study wants. It replaces a join per
  measurement.

  Two decisions make the table, and they are separate. Where the rows fall is
  a bar rule, so `features()` takes the same sampling arguments `bars()` does
  and the same arguments give the same cut in both; a time grid is the `time`
  rule. What each column measures is a `Feature`, and ten ship: `price`,
  `returns`, `flow`, `spread`, `mid_price`, `micro_price`, `imbalance`,
  `depth`, `vpin` and `kyle_lambda`, writing 20 columns between them.
  `register_feature` adds one of your own, usable by name with no edit to the
  package.

  Every row is stated as of the close of its bar. The trade columns hold what
  happened inside the bar, and the book columns hold the book as it stood at
  the close, a backward as-of join. Nothing from after that instant reaches
  the row, so the table carries no look-ahead — which is tested by truncating
  the inputs and checking that the rows that survive are unchanged, for every
  rule and every feature. The table holds no target either: a target looks
  forward, and building one is a shift the caller makes deliberately.

  Two quote states are not books anything could have traded against, and both
  would otherwise arrive as ordinary numbers: a side with nothing resting on
  it, which the depth engine marks with a price of `0`, and a crossed book,
  which a diff feed can genuinely hold. `readable_quotes()` drops them from
  the reference series, so a row reaches back to the last quote it could read
  — the same test `transaction_costs` already applied before measuring against
  a mid. A locked book, bid equal to ask, is a real state at a spread of zero
  and is kept.

  Without a quotes frame the five book features are skipped and the table
  holds the trade features alone; naming one explicitly raises instead. Two
  features that would write the same column are an error rather than a silent
  overwrite, and so is a name listed twice in `include`; a trailing window a
  feature cannot use is refused when the feature is built. See the ["Build a feature table"
  how-to](https://mczielinski.github.io/ob-analytics/howto/feature-table/),
  which ends in a baseline model.

- **Databento market-by-order files** (#100). `DatabentoSource` reads
  Databento's DBN files in the MBO schema, which is a per-order feed: every
  record carries an order id, so a file replays through the full L3 path with
  order lifetimes, queue position and order classification. It reaches many
  venues that no other source in the package does, US equities and futures
  among them.

  Databento reports an execution as a fill record that does not change the
  book, followed by the cancel or modify that takes the size off it. The loader
  pairs the two, so `fill` tells an execution apart from a cancel the trader
  asked for, and each trade names the resting order it hit. The aggressor's
  side comes from the venue rather than a classifier. A book clear deletes the
  orders still resting, and the record's two clocks are kept apart: Databento's
  receive time orders the events, the venue's own becomes
  `exchange_timestamp`.

  A modify that moves an order to another price or makes it bigger is recorded
  as a `changed` event with the new price and size, and the depth follows it
  (see Changed). The loss of queue priority is not modelled. The one modify the
  depth still cannot follow is one that carries a fill and also moves the order
  or changes its size by more than the fill; the loader says how many rows the
  depth will be off by.

  A feed the loader does not understand is refused: a publisher that only sends
  top-of-book or price-level data, because its order ids mean nothing; a
  price-level schema; a file covering more than one book; an action outside
  DBN's own alphabet; an order id too big for the schema's signed 64-bit id. A
  malformed record inside a feed it does understand — no price, or no side on a
  book action — is dropped and counted in a warning, because refusing a whole
  session over a handful of them would be worse.

  Trades are built from the fill records by default, so each names the resting
  order it hit. A trade the publisher sent no fill for — an auction, a trade
  against a non-displayed order, an off-exchange print — is then left out, and
  the loader warns with the volume. `DatabentoSettings(trades_from="prints")`
  builds the trades from the whole tape instead, without makers; use it for
  VWAP, bars, flow toxicity and costs. `DatabentoWriter`
  writes an events frame back out as DBN. `scripts/databento_window.py` sizes a
  query against the in-memory envelope before downloading it, then runs one
  window at a time. `databento` is an optional extra
  (`pip install "ob-analytics[databento]"`). See the ["Process Databento MBO
  files"
  how-to](https://mczielinski.github.io/ob-analytics/howto/databento/).

- **Flow-toxicity results say when they rest on too little data** (#119). VPIN
  and Kyle's λ were designed for markets that trade thousands of times a
  minute, and on a thin tape they used to return a number with no sign that it
  meant little. `KyleLambdaResult` now has `significant` and `diagnostics`:
  λ is flagged when there are fewer than 30 regression windows
  (`KYLE_MIN_WINDOWS`), when `|t|` is below 2 (`KYLE_MIN_T_STAT`), or when the
  fit is undefined. It also carries a confidence interval, `ci_low` /
  `ci_high`, from a block bootstrap over the windows (1000 resamples by
  default, under a millisecond on the bundled sample, seeded with `seed=0` so
  the same trades give the same interval; `n_boot=0` skips it).

  `compute_vpin` records how it ran in the frame's `attrs`: `bucket_volume`,
  `bucket_volume_rule`, `n_buckets`, and `diagnostics`, which flags a result
  with fewer complete buckets than `n_buckets`. `bucket_volume` is now
  optional. Left out, it is picked by the new `vpin_bucket_volume(trades)`,
  which applies the common rule of average daily volume ÷ 50; a session
  shorter than a day is scaled up to a day at the rate it traded
  (`trading_day="24h"` by default). Existing calls are unchanged.

  On the bundled sample, λ at 5-minute windows is flagged on both counts (7
  windows, t = 1.45) and its interval spans zero; VPIN with the default bucket
  fills one bucket and says so. Tutorial chapter 6 and the flow-toxicity
  how-to now show these checks in place of the hand-written caveats.

- **Bars: the trade stream resampled into OHLCV rows** (#148). `bars(trades,
  rule, threshold)` cuts a trades frame into bars and returns one row each with
  open, high, low, close, volume, turnover, VWAP, and the buy/sell split of
  that volume. Five rules ship with it: `time` (a fixed span of the clock),
  `tick` (a fixed number of trades), `volume` and `dollar` (a fixed amount of
  size, or of price × size), and `imbalance` (signed size drifting a set amount
  from where the bar opened). Leave the threshold out and the rule picks one
  aiming at about 50 bars.

  What differs between bar types is only where the boundaries fall, so that is
  all a rule decides: `BarRule` states a `name`, how it reads its `threshold`,
  and which bar each trade belongs to. `register_bar_rule` adds one of your
  own, usable by name with no edit to the package. Feeds that don't label the
  aggressor are classified the same way the flow-toxicity metrics do.

  Bars draw as a `"bars"` plot face on both backends — candles over a strip of
  volume coloured by the net aggressor — and `bars_panel()` puts them in a
  gallery *(later renamed `gallery.bars_card`)*. The demos show a clock cut and a volume cut side by side. See the
  ["Build bars from trades"
  how-to](https://mczielinski.github.io/ob-analytics/howto/bars/).

- **Transaction cost and price impact** (#110). A new `cost` module answers
  what trading cost, rather than what the book advertised.
  `transaction_costs(trades, quotes)` returns one row per trade with the
  effective spread — what the taker paid to cross — split into the realized
  spread the liquidity provider kept and the price impact the trade caused,
  in price units and in basis points. The three add up exactly, trade by
  trade. `cost_summary()` reduces that to volume-weighted session figures and
  reports how many trades each one could be measured on.

  `amihud()` and `roll_spread()` read liquidity from the trade prices alone,
  so they run on a tape with no quotes and no aggressor side: the price move a
  unit of turnover buys, and the spread implied by bid-ask bounce. Roll also
  returns the lag-1 `autocorrelation` of the price changes, which its model
  puts at exactly `-0.5`; how far the number sits from that is how little of
  the price movement the bounce explains. On the bundled capture it is
  `+0.197` and the estimate has no real root, so it is `NaN` rather than a
  number the model does not support. The diagnostic matters in the other
  direction too: when the autocovariance lands negative by chance Roll returns
  a spread that is not there, and the autocorrelation is what catches it.

  The mid a trade is measured against is the last quote *strictly before* it,
  skipping crossed quotes: on a frame built from the same event stream, the
  quote sharing a trade's instant is the book after that trade took the touch,
  and a crossed book has no midpoint at all. A trade in the last horizon of
  the capture has no future mid, so its realized spread is `NaN` rather than
  the final quote reused.

  `transaction_costs` takes `mid_column` to measure against a reference other
  than the plain mid — `"micro_price"` for the size-weighted mid, which on the
  bundled capture reads 1.24 bps against the plain mid's 1.45.

  The decomposition draws as a level-less `transaction_costs` face on both
  backends — two lines with the impact as the band between them — and
  `transaction_costs_panel()` puts it in a gallery. Both demos now include it.
  *(Later removed: `transaction_costs` is a registered metric, so the
  gallery of a run with trades has its card.)*
  See the ["Measure transaction costs"
  how-to](https://mczielinski.github.io/ob-analytics/howto/transaction-costs/).

- **Polymarket prediction markets, through the ccxt source** (#103).
  `ob-analytics capture ccxt --exchange polymarket --pair <token id>` streams
  one outcome's order book and trades over Polymarket's public websocket, with
  no account or API key. `--pair` is Polymarket's token id for the outcome,
  which the Gamma API lists as `clobTokenIds`. Each outcome is its own book,
  and its trades are priced in that outcome.

  Polymarket makes a market's tick finer as the price nears 0 or 1, so a ccxt
  capture now makes its recorded tick size finer when a price arrives between
  two ticks, and counts each change in `tick_size_changes` in `meta.json`. The
  replay then reads every price exactly. See the ["Capture Polymarket
  prediction markets"
  how-to](https://mczielinski.github.io/ob-analytics/howto/polymarket/).

- **Kalshi prediction markets, through the ccxt source** (#102).
  `ob-analytics capture ccxt --exchange kalshi --pair <market ticker>` records
  a Kalshi market's order book and trades from Kalshi's public API, with no
  account or API key, and `ob-analytics process` replays it through the L2
  path. The ccxt source now looks up CCXT's prediction markets
  (`ccxt.prediction`: Kalshi, Polymarket and others) as well as its crypto
  exchanges; before, `--exchange kalshi` failed with "Unknown CCXT exchange".
  `binance` and `hyperliquid` are in both lists, so the plain id keeps meaning
  the crypto exchange and `prediction/<id>` picks the prediction market.

  The captured book is the market's Yes book: a bid to buy No at `p` is
  recorded as an offer to sell Yes at `1 - p`, and a trade is priced in Yes
  and signed from the Yes side. A ccxt capture also records its market's tick
  size in `meta.json`, which `process` and `audit` use. See the ["Capture
  Kalshi prediction markets"
  how-to](https://mczielinski.github.io/ob-analytics/howto/kalshi/).

- **A capture records which rows came from its opening snapshot** (#237).
  `orders.csv` and `depth.csv` gain an `origin` column: `snapshot` for the
  opening book, `stream` for a live message, `shutdown` for a synthetic
  close-out. The capture runner fills it in, so every live source gets it
  without a change, and the loaders carry it through to `events`. Before this,
  the only way to tell a snapshot row from a live one was to compare its
  `exchange_timestamp` with `snapshot_microtimestamp` in `meta.json`.

  `meta.json` also reports `n_snapshot_unconfirmed`: how many orders in the
  opening book no later order event or trade mentioned. The bundled Bitstamp
  sample has 6,294 of 6,512. Almost all of them sit far from the touch and did
  not trade, but two stale asks among them held the best ask for most of the
  session. See ["Capture live
  data"](https://mczielinski.github.io/ob-analytics/howto/live-capture/).

- **`audit` names stale resting orders** (#234). A trade above a resting ask,
  or below a resting bid, shows that the order has gone. An order the venue
  then does not report again within one second is now reported as a
  `stale_orders` warning, and the worst one is named with its id, side, price
  and how long it held the touch. On the bundled Bitstamp sample this names
  ask `2002347646152704`, which held the ask touch for 27 minutes and causes
  almost all of the 91.6% crossed time. The crossing note no longer calls a
  diff feed's crossing normal when the run has stale orders. Nothing is
  removed: `order_book()` still replays what the feed said. New public names:
  `detect_stale_orders`, `StaleOrder`, `DataQualitySummary.stale_orders`, and a
  `tick_size=` argument on `data_quality_summary`.
  *(`StaleOrder` was later removed: `detect_stale_orders` returns a DataFrame
  with one row per stale order.)*

- **A metric registry, so a user metric runs and plots with no core edit**
  (#140). A metric is a plain object with a `name`, a `title`, the `levels` it
  applies to, `compute(result)` and `prepare(frame)` — no base class to
  inherit, the same structural typing sources and writers use. Register it with
  `register_metric(metric)`, or ship it in your own package under the
  `ob_analytics.metrics` entry-point group and `load_metric_plugins()` finds it
  at `import ob_analytics`.

  A registered metric is a level-less plot concept under its own name, so a
  renderer at `(name, None, backend)` is its face. It then appears in
  `available_concepts(result)`, renders through `result.plot(name)`, and gets
  its own gallery card with no `extra_panels=`. Metrics run when asked for, not
  during `Pipeline.run`: `result.metric(name)` computes one and
  `result.metrics()` computes every metric whose `levels` include the run's
  resolution — so an L3-only metric is skipped on an L2 run instead of failing
  on its empty `events` table, and a metric that raises is logged and its card
  dropped, so one broken metric cannot stop the gallery being built. New public
  names: `Metric`,
  `register_metric`, `list_metrics`, `get_metric`, `load_metric_plugins`,
  `PipelineResult.metric` / `.metrics`.
  *(Later changes: a metric declares `needs`, a `Needs`, in place of
  `levels`. `extra_panels=` is gone too: a card of your own is appended to
  `model.analytics`.)* See the ["A new metric"
  how-to](https://mczielinski.github.io/ob-analytics/extending/#4-a-new-metric).

- **`ob-analytics audit`, a data-quality gate** (#108). The old `validate` verb
  is now `audit` (the old name still works), it scores the run against named
  checks, and it **exits non-zero when one fails** — so a script can stop before
  trusting a feed. Five checks are new: orphan orders (changed or deleted with
  no `created` row), non-positive prices, negative volumes or fills, and the two
  clock-order defects — a venue timestamp later than the receive timestamp, and
  messages that arrived out of venue order. `audit` also loads with
  `track_sequence` on, so the dropped-message check (#146) reads a venue
  sequence whenever the feed carries one.

  Each check carries a `Severity`: an **error** fails the run, a **warning**
  fails it only under `--strict`, and **info** never does. A crossed resting
  book is scored by feed type, not by size — an error on a matched book, a
  faithful replay on a diff feed. `--json` emits every check plus an `ok`
  verdict; `--from-parquet` audits a saved `process` output without re-running
  the pipeline. New public names: `Severity`, `QualityCheck`, and
  `DataQualitySummary.ok` / `.errors` / `.warnings` / `.checks`. See the
  ["Check data quality with `audit`" how-to](https://mczielinski.github.io/ob-analytics/howto/audit/).

- **`PipelineResult.to_arrow()` and `PipelineResult.to_polars()`** (#104). Both
  return the run's four tables — `events`, `trades`, `depth`, `depth_summary` —
  keyed by name, with the same keys on every run: on an L2 run `events` is an
  empty table, not a missing key. The Arrow tables carry the schema version and
  tick size in their metadata, the same key-value metadata the Parquet files
  carry, so a reader handed tables in memory is no worse off than one reading
  files. Polars is not a dependency and is not installed; `to_polars()` raises
  `ImportError` with an install hint when it is missing, and Polars keeps no
  schema metadata, so the version and tick size do not survive that conversion.
- **The result keeps the tables built from it** (#498). New accessors on
  `PipelineResult`: `result.lifecycles()`, `result.queue(levels=...)`,
  `result.book(at, ...)`, `result.bars(...)` and `result.features(...)`. Each
  builds its table on the first call and returns the same table on a later
  call with the same settings. `result.book` keeps one snapshot per instant
  and settings. The display-unit tables and the gallery's view of the run are
  kept the same way, so a second `result.plot(...)`, `plot_result(...)` or
  `build_gallery_model(...)` on one result does not convert the tables or find
  the busiest window again. One gallery now builds the order lifecycles once
  (it built them four times) and the queue once. `save_data(result, path,
  extra_tables=["lifecycles", "queue"])` saves the two per-order tables beside
  the four core tables, and `load_result` reads them back, so the accessors of
  the loaded result do not build them again. `cancelled_orders` and the
  per-order `prepare` functions take an optional `lifecycles=` (and the queue
  face `queue=`) so they can reuse a table you already have.
- **The frame-type contract is written down** in
  [Frame types: pandas in, pandas out](https://mczielinski.github.io/ob-analytics/schema/#frame-types-pandas-in-pandas-out):
  public functions take and return pandas, plug-ins are handed pandas, and the
  versioned Parquet is how other tools read the output. The reasoning is in
  `adr/0002-dataframe-library.md`.
- **cryptofeed source for live L2 *and* L3 capture** (`ob-analytics capture
  cryptofeed --exchange <venue> --pair <symbol>`). The per-order complement to
  the CCXT source: venues publishing an order-by-order book record `orders.csv`
  with the venue's own ids and replay through the full reconstruction pipeline;
  the rest record `depth.csv` for the L2 path. The level is discovered from the
  venue's declared channels rather than a hardcoded list, and `--level` forces
  it — except L3 on a venue that publishes none, which raises. Ships as the
  optional `[cryptofeed]` extra, imported lazily. See the new
  "Capture cryptofeed venues" how-to.
- **`sequence` is now written to `orders.csv`.** The capture sink dropped the
  venue sequence on the L3 path, so `detect_sequence_gaps` had nothing to read;
  L2 already kept it. cryptofeed captures also report `sequence_gaps` /
  `sequence_missing` in `meta.json`.

- **L2 (price-level) depth-native ingestion path.** Price-level feeds
  (Binance, Kalshi, Polymarket, most CCXT sources) publish `[price, quantity]`
  levels and diffs with no order IDs; ob-analytics now ingests them as a
  first-class **L2** resolution instead of faking per-order state. A format
  declares its `resolution` (`Level.L2` / `Level.L3`, exposed as
  `ob_analytics.Level`); an L2 format's loader is a `DepthSource` that yields
  the depth frame directly, and `Pipeline.run` takes the price-level path —
  depth metrics / spread and trade-sign classification run, while the per-order
  stages (`set_order_types`, `order_aggressiveness`, queue reconstruction) are
  skipped. `PipelineResult` gains a `resolution` field and, on an L2 run,
  returns an empty (schema-valid) `events` frame. Ships the `depth_csv` format
  (`L2DepthLoader`, `L2TradeReader`, `DepthCsvWriter`, `DepthCsvFormat`) for the
  canonical L2 CSV schema *(later renamed: the protocol `DepthSource` is
  `DepthLoader`, and the classes are `DepthCsvLoader`, `DepthCsvTradeReader`
  and `DepthCsvSource`)*, a `toy_l2_depth()` / `toy_l2_trades()` synthetic
  snapshot+delta fixture, and `data_quality_summary` + the gallery degrade
  gracefully (L3-only faces skipped, not errored). `ob-analytics
  process|validate --format depth_csv` works from the CLI. Unblocks the
  aggregated venue connectors. Documented in a new "Process L2 feeds" how-to.
- **Trade-sign classification** (`ob_analytics.trade_sign`) for feeds that
  don't label the aggressor side. `tick_rule` (last-price-change sign),
  `lee_ready` (quote-midpoint test with a tick-rule fallback), and
  `bulk_volume_classification` (BVC — the buy fraction of a volume bar via the
  standardized-price-change normal CDF). `classify_trade_sign(trades,
  method=..., quotes=...)` is the per-trade entry point. `compute_vpin` and
  `order_flow_imbalance` gain `sign_method` / `quotes` arguments and now
  synthesize `direction` automatically when the trades frame has none — so
  VPIN and OFI run on L2 / aggregated captures, not just L3. A native
  `direction` is still honored unchanged (`sign_method=None`). On the bundled
  Bitstamp L3 sample the classifiers agree with the true maker/taker side
  ~0.83 (tick) / ~0.79 (Lee–Ready) — validated by a test harness.
- **Feed classification.** Every format declares a `FeedType`
  (`matched_book` vs `diff_feed`) through a `feed_type` attribute —
  `BitstampFormat` → `diff_feed`, `LobsterFormat` → `matched_book` — so
  downstream code reasons about crossed books by coordinate, not by format
  name. Exposed as `ob_analytics.FeedType`.
- **`order_book(..., uncross=True)`** evicts crossed resting orders *for
  display*, mirroring the depth engine's crossed-level eviction. The default
  stays faithful, so a diff feed's genuinely crossed resting orders are
  replayed as-is. Threaded through `prepare.book_snapshot(..., uncross=True)`
  (also drives `depth_chart`) and available frame-level as
  `analytics.uncross_book_sides`.
  *(Both were later removed: pass the plot
  `order_book(..., uncross=True)`.)*
- **Per-run data-quality summary.** `data_quality_summary()` and the new
  `ob-analytics validate <source>` CLI verb report the crossed-resting %,
  unmatched-trades %, duplicate ids, and pre-existing-order count. A new
  "Data quality: matched book vs diff feed" explanation page and a `validate`
  how-to document the distinction.

### Changed

- **`queue_position` shows waiting time by starting rank** (#607). It drew
  every touch order's rank through time, one line on top of another. It now
  draws, for each rank an order joined the touch queue at, a box of how long
  the orders waited until they filled or were cancelled, filled and
  cancelled side by side, on a log axis, over the whole run. The payload
  holds `boxes`, `dots` and `rank_labels` in place of one frame per fate;
  `prepare.queue_position` takes `ranks`, `min_box_orders` and
  `wait_floor_s`, and no longer takes `marker_threshold` or `time_bins`.
- **The L2 `order_activity` face counts changes per cell** (#607). It drew
  one dot per change to a price level, tens of thousands on the bundled
  sample. It now draws a grid of time by price, coloured by how many changes
  fell in each cell, as the cancellations face does. The payload holds
  `time_edges`, `price_edges`, `counts` and `count_range` in place of the
  `events`, `created` and `deleted` frames; `time_bins` and the new
  `price_bins` set the grid.
- **Three more cards have a thin-data floor** (#607). `kyle_lambda` draws
  no fit line when the fit has fewer than `KYLE_MIN_WINDOWS` (30) windows,
  and says why; its gallery title then gives no lambda.
  `transaction_costs` leaves out a window of fewer than 10 trades, and
  draws each window's average across the window's full width.
  `trade_imbalance_by_window` leaves a window of fewer than 10 trades (taker
  orders when the trades name them) blank. Each card says what it left out,
  and shows a reason in place of the chart when nothing is left.
  `TradeImbalanceByWindowMetric.compute` takes `min_trades`.

- **Every face thins long data by what shows on the screen, and its card
  says so** (#582). The trade tapes, the trade markers of the depth heatmap
  and the price view, the order lifespans of the L3 order activity map, the
  cost scatter, the Kyle scatter, the hidden-executions and trading-halts
  price lines and the trade imbalance grid now keep only what a plot about
  1,000 pixels wide can show. A thinned payload has a `thinned` entry, and
  the gallery card says how many rows were kept. The L3 trade tape no longer
  turns into one-second averages above 1,500 trades, and the L3 order
  activity map no longer keeps a random sample of the cancelled orders.
- **`prepare.trade_tape` and `prepare.order_activity` take `time_bins`**
  (#582). It replaces `density_threshold` at L3 on the trade tape and
  `max_spans` at L3 on the order activity map, and is keyword-only, so the
  order activity arguments after `max_spans` move up one place.
  `time_bins=None` keeps every row. The L3 tape's legend no longer says "per-s VWAP".
- **The L3 queue composition shows at most 300 ranks** (#582).
  `prepare.liquidity_at_touch(..., level="L3")` takes `max_ranks`, 300 by
  default, and keeps the ranks nearest the front.
- **The L3 book replay builds its frames from one pass over the events**
  (#582). It prepared the bundled sample in about 13.6 s and now takes under
  2 s, with the same frames.
- **The depth heatmap's faint levels follow the data** (#581). A level is
  faint when its size is under the 0.1 quantile of the level sizes, on every
  backend. Before, the limit was a size of 1, so on a BTC book nearly every
  level was faint and on a share book none was.
- **The three heatmap backends draw from one payload** (#581). The payload
  of `prepare.depth_heatmap` gains `image` and `faint_below`. All three
  backends draw this binned image and use the same colour scale: Bokeh drew
  one dot per depth row before, and Matplotlib one line per level. The
  payload of `prepare.book_signals` gains `obi_strip`, and Plotly draws the
  touch OBI from it as two stepped fills, as Matplotlib does, not one bar per
  row.
- **`order_outcome` draws the fill rate per placement-distance bin** (#583),
  not one point per order. `prepare.order_outcome` takes `distance_bins` and
  `min_bin_orders`; `bps_quantiles`, `min_positive_bps` and `bins` are
  removed, and the payload is new.
- **`trade_size` draws the number of trades per size range** (#583), buys up
  and sells down, on a log axis with plain labels, not a jittered strip.
  `prepare.trade_size` takes `size_bins` and `min_trades`, and the payload is
  new.
- **The Databento loader and trade reader warn about data they drop** (#579).
  A `UserWarning` reports orphan cancels, oversized cancels, fills with no
  book record, and `trades_from='prints'` with no prints. A gallery panel that
  fails also warns.
- **`PriceLevelBook` and the compiled depth replay are in
  `ob_analytics.engine`** (#580), beside the queue replay.
  `ob_analytics.depth.PriceLevelBook` is the same class, exported from both
  modules.
- **`engine.crossed_prefix_counts` is compiled with numba** (#580) and is the
  one copy of the crossed-touch rule. It takes numpy arrays, as its signature
  says; a pandas Series no longer works.
- **The plots read the result's per-order tables** (#580). They take the
  lifecycles and the touch queue from `PipelineResult.lifecycles()` and
  `.queue()`, so a table the result already holds, built or loaded from disk,
  is not built again for a plot.
- **The gallery runs the iceberg and hidden-trade detectors only for a face
  that draws them** (#580). A failed detector run now warns at that point,
  not in `build_gallery_model`.
- **The `bokeh` extra needs bokeh 3.2 or later** (#597), not 3.1. The spread
  and cumulative signed volume plots use `figure.varea_step`, which bokeh 3.2
  added.
- **The docs say a wrong-type error is a plain `TypeError`** (#579), outside
  `ObAnalyticsError`. They no longer say Bokeh suits streaming views (#583): a
  Bokeh figure is drawn once and does not update as new data arrives.
- **A metric returns what the function it wraps returns** (#577).
  `result.metric("vpin")` returns a `VpinResult` and
  `result.metric("kyle_lambda")` a `KyleLambdaResult`, as `vpin()` and
  `kyle_lambda()` do; they returned a DataFrame with the fit in `attrs`.
  Each value of `result.metrics()` is what `result.metric(name)` returns.
  `Metric.compute` returns the function's result (a table or a result
  object), and `Metric.prepare(computed, /)` takes it.
- **Settings are keyword-only after the input tables** (#577). For example
  `bars(trades, "volume", 0.5)` -> `bars(trades, rule="volume",
  threshold=0.5)`. This covers `bars`, `features`, `result.bars`,
  `result.features`, `result.book` (`at`), `summarize_depth`,
  `book_imbalance`, `book_levels` (`num_levels`), `filter_depth`,
  `price_level_snapshots` (`times`), `classify_trade_sign`,
  `bulk_volume_classification` (`bucket_volume`), `resolve_direction`,
  `mid_before`, `prevailing_mid` and `volume_buckets` (`context`), and
  `check_bucket_count`.
- **`quotes` and `depth_summary` name two inputs** (#577). A parameter is
  `quotes` when the function reads only the touch, and `depth_summary` when it
  reads the depth bins too. `features(trades, quotes=...)` ->
  `features(trades, depth_summary=...)`; `get_spread`, `micro_price`,
  `hidden_trades` and `order_aggressiveness` take `quotes` where they took
  `depth_summary`.
- **`ob_analytics.engine.BookSnapshot` -> `ob_analytics.engine.BookSides`**
  (#577), so only the user-facing `BookSnapshot` has that name.
  `from ob_analytics.visualization import display_result` ->
  `from ob_analytics import display_result`; the visualization re-export is
  gone.
- **The `scan` functions take `path`, and `aggregate_by_time` takes its
  settings by keyword** (#584). `scan_table(folder, ...)` ->
  `scan_table(path, ...)`, the name `load_data` uses, and the same for
  `read_table`, `aggregate_by_time` and `summarize_depth_file`.
  `aggregate_by_time(path, table, "1min", "mean")` ->
  `aggregate_by_time(path, table, every="1min", how="mean")`.
  `summarize_depth_file` reads the run's level and declarations as
  `load_result` does, and warns when it cannot read them.
- **A windowed run deletes the working folders an earlier run left** (#584).
  `run_windows` works in a `.run_windows-*` folder inside the output folder.
  A run stopped hard cannot delete it, so each run first deletes any such
  folder it finds there.
- **A ccxt or Kalshi capture whose venue gives no tick records one fitted to
  its prices** (#578), instead of none. Every built-in live source names its
  reader (`replay_source`), and `process` and `audit` warn when `--source`
  names a different reader of the same level. The recorded grid attribute of
  the live sources is `recorded_grid`; it was `grid` on the cryptofeed source
  and the Bitstamp capturer, and `grid_seen` on Kraken.
- **`LobsterTradeReader` no longer builds dicts over every event** (#203).
  It looked up each execution's `taker` and `taker_og` in two Python dicts of
  all event ids, one execution at a time. One pandas index lookup now does the
  same. The output is the same, value for value. On one desktop the reader
  fell from 0.79 s to 0.33 s at 5M events, and from 2.82 s to 1.39 s with
  2.5M executions.
- **`BitstampTradeReader` no longer builds a dict over every event** (#203).
  It looked up each trade's `maker_og` / `taker_og` in a Python dict of all
  event ids, so its time grew with the events, not the trades. A pandas index
  lookup now does the same. The output is the same, value for value. On one
  desktop the reader fell from 1.78 s to 0.38 s at 5M events (the bundled
  sample tiled 16 times), about 11% of a whole run, and from 0.096 s to
  0.019 s on the sample.
- **A windowed Databento run no longer grows with the input** (#569).
  `Pipeline.run_windows` used to decide order types over the whole run in
  memory, so its peak grew by about 0.78 GiB per day of AAPL MBO data. It now
  writes the values the rule reads to the run's working folder and decides
  the types one group of orders at a time, and it keeps the trades on disk
  while the depth stages run. With one-hour windows, ten days of AAPL
  (38.7M records) peak at 1.43 GiB, and one day at 1.25 GiB. The output is the
  same, row for row. Loaders other than Databento still read the whole input.
- **The Bitstamp and L2 CSV loaders read one window at a time** (#569). In
  `Pipeline.run_windows`, `BitstampLoader` and `DepthCsvLoader` now read the
  file in parts and sort its rows on disk, in the run's working folder, so
  the file need not be in time order. This covers the bundled sample, the
  Bitstamp, Kraken and cryptofeed captures, and every ccxt or Kalshi capture.
  On the bundled sample repeated eight times, the peak fell from 1,269 MiB to
  477 MiB (Bitstamp) and from 794 MiB to 401 MiB (L2). The output is the same,
  row for row. `WindowedLoader.load_windows` takes a keyword-only `working`
  folder. In a windowed run, a warning about values rounded to the grid comes
  once per part read, and a bad row's number counts from the start of its
  part, with a note giving the file row the part starts at. A run with text
  order ids stops with an error if two ids share a 64-bit hash. LOBSTER still
  reads its whole file.
- **The depth replay is compiled with numba** (#138). `summarize_depth`,
  `DepthSummaryEngine` and `PriceLevelBook` now apply the depth rows in a
  loop that numba compiles to machine code, in place of a dozen small numpy
  calls per row. The outputs are the same, value for value: on the bundled
  sample, the synthetic session and a full Databento AAPL day of 3.7 million
  events. On one desktop, `depth_metrics` fell from 7.15 s to 0.37 s on
  the sample, and from 61.9 s to 6.3 s on the AAPL day, where a whole run
  fell from 90 s to 35 s. numba is now a required dependency
  (`adr/0003-numba-for-the-rebuild-loops.md`). It adds about
  110 MiB to a process's memory. The first call in a new environment
  compiles the loop, which takes a few seconds and about 60 MiB more at its
  peak; numba caches the result on disk for later processes.
  `bench-baseline.json` is recorded again on the CI runner, where every run
  compiles and peak memory rises by 160 to 210 MiB per stage. `PriceLevelBook`'s array attributes are now
  views of the book's storage, so a later `update` can change them.
  `scripts/bench_scale.py` runs the loop once before it times anything, so
  no stage's seconds include the compile.
- **The queue engine is compiled with numba** (#138). `queue_positions`,
  in `ob_analytics.queue` and in the engine, now rebuilds the FIFO queues in
  a loop that numba compiles, in place of the dictionaries, heaps and
  Fenwick trees it walked in Python. The outputs are the same, bit for bit:
  on the bundled sample, the synthetic session, the AAPL day, and random
  event streams checked against a plain model of the rules. On one desktop,
  the `queue_positions` stage fell from 0.70 s to 0.12 s on the sample, from
  0.82 s to 0.11 s on the synthetic session, and from 7.0 s to 1.1 s on the
  AAPL day, where a whole run fell from 35 s to 30 s. Peak memory did not
  rise. The compiled loop is part of the engine, which may now import numba
  as well as numpy (ADR 0003). The first call in
  a new environment compiles it, which takes about four seconds.
  `scripts/bench_scale.py` compiles it before it times anything. The engine's
  `queue_positions` now raises `ValueError` for a visible row with a side
  code other than bid or ask, a `NAT_NS` time or a NaN resting price, which
  the compiled loop cannot queue. `bench-baseline.json` is recorded again on
  the CI runner. Every CI run compiles both loops, which put peak memory 155
  to 270 MiB above the baseline recorded before numba.
- **One contract per table** (#499). `ob_analytics.schemas.TABLES` holds a
  contract for every table the package returns: events, trades, depth,
  depth_summary, order lifecycles, queue positions, book snapshots, bars and
  transaction costs. Each column has its dtype and says whether it is a
  price, a size or neither. `EVENT_COLUMNS`, `EVENT_DTYPES`, `BAR_COLUMNS`,
  `COST_COLUMNS`, `QUEUE_COLUMNS` and the other column tuples are now taken
  from the contracts, with the same contents as before. `display_result`
  reads the price and size tags instead of keeping its own column lists and
  finding size columns by the letters "vol". `schemas.depth_bins` returns
  the side and distance of each `depth_summary` bin column, so no module
  reads those names with a pattern of its own. `docs/schema.md` now also
  describes the queue, bars and costs tables, and a test checks the page
  against the contracts.
- **Four helpers moved down a layer** (#522). Each was the only reason for an
  upward import, so ADR 0001 and the layer test no longer allow those imports.
  `QualityCheck` and `Severity` now live in the shared layer, and
  `ob_analytics.quality` still exports them, so a capture manifest no longer
  imports `quality`. The windowed-loader types moved to `protocols`, so the
  Databento loader no longer imports `_windows`. The "no level given" marker
  of the plot functions moved to `_utils`, so plot data no longer imports
  `pipeline`. `price_level_volume` has a new `warn_overdrawn` option, and
  the private `depth._book_levels` is now the public `depth.book_levels`, so
  the LOBSTER loader uses no private `depth` functions. `book_levels` checks
  its columns and refuses a depth table in display units. It still imports
  `depth` and `quality`, as ADR 0001 allows.
  `quality.book_crossing` and `quality.CROSSED_TOLERANCE_PCT` are now in
  `quality.__all__` and on the Data quality API page.
- **A test checks every layer's imports** (#495). Before, only the engine's
  imports were checked against ADR 0001. `tests/test_layer_imports.py` now
  puts every module in a layer and fails when a module imports from a layer
  above it. ADR 0001 lists the upward imports that stay, and why:
  `Metric.prepare` by design, and a few small helpers for now. The LOBSTER
  loader no longer imports a private name from `quality`. The function it uses
  is now `quality.book_crossing`.
- **seaborn 0.13.2 or later** is required. seaborn 0.13.0 and 0.13.1 draw an
  empty events histogram when the direction column has pandas 3's string type.
- **The README and Getting started describe the current package** (#422):
  every source, the plot backends and all six extras. Both say that live
  capture is supported on Linux and macOS only, and that the docs follow `main`, not
  the newest release.
- **The glossary uses the code's names** (#423). It now defines the
  package's terms by the same names the code uses: the venue, resolution and
  L1/L2/L3, order type, depth bin, rank, and the order events, queue, capture,
  data quality and plot terms, with the column or function name where there
  is one.
- **Every measure reports in the instrument's own units** (#400). VPIN,
  Kyle's λ, order flow imbalance, `transaction_costs`, `cost_summary`,
  `amihud`, `roll_spread`, `trade_impacts` and the `l1_ticker` and
  `book_signals` metrics read `tick_size` and `lot_size` from the frame's
  `attrs` and return prices in the quote currency and sizes in BTC, shares or
  contracts, whether they are given a run's integer ticks and lots or a
  display-unit frame. `result.metric(name)`, `result.plot(name)` and the bare
  function now give the same numbers: `result.plot` and the gallery compute a
  metric on the run as stored instead of on `display_result`, which made
  Amihud differ by 10^10 between the two. A frame with integer prices or sizes
  and no `tick_size` or `lot_size` on its `attrs` now raises `ConfigError`.
  `amihud`, `roll_spread`, `transaction_costs` and `book_signals` are
  registered metrics, so `result.metric("amihud")` and
  `result.plot("transaction_costs")` work and each is a gallery card; the
  demos no longer add their own cost card. `compute_kyle_lambda` takes
  `sign_method` and `quotes` like `compute_vpin` and `order_flow_imbalance`,
  so it no longer needs a `direction` column.

- **Each core helper is written once** (#402). Datetimes become int64
  nanoseconds through one `epoch_ns`, and the loaders parse timestamp columns
  through one `to_utc_ns`. One `validate_columns`, in `schemas`, checks
  required columns, so `validate_events_df`, `validate_trades_df` and
  `validate_depth_df` now name the missing columns sorted, followed by the
  columns available. Each tick helper shares its body with its lot twin.
  `trade_sign.volume_buckets` cuts trades into the equal-volume buckets of
  `compute_vpin` and `bulk_volume_classification`. `depth.imbalance_levels`
  clamps a depth level count to the bins a summary carries. The new
  `PipelineResult.tables()` returns the four core tables, and the demos and
  `process` save a result through it. `Pipeline.run` and
  `Pipeline.run_windows` load their inputs through one path, and
  `scripts/bench_scale.py` times the pipeline's own stages
  (`pipeline.STAGES`). Outputs are unchanged, except that a sign-based VPIN
  can differ in the last bit of a float, because a bucket's volume is now
  added up from its parts. A `compute_vpin(sign_method="bvc")` call with a bad
  `bucket_volume` now reports the error under `compute_vpin`.
- **The mid-price formula is written once** (#510). The feature table, the
  trade signs, the book signals and the depth heatmap's mid line use one
  helper in `depth.py`. The Plotly backend has one colour converter, and a
  helper that only a test used has moved into that test. No output changes.

- **Every event loader casts through `EVENT_DTYPES`, and the validators check
  dtypes** (#379). The Bitstamp, LOBSTER and Databento loaders build their
  events through the new `schemas.cast_events`, which keeps text order ids
  (UUIDs) as `object`. `validate_events_df` and `validate_trades_df` now also
  fail a column whose dtype differs from the map, and the message names the
  column and both dtypes, so a float `volume` or an `object` `direction` no
  longer passes. A custom loader must return the canonical dtypes. LOBSTER's
  `raw_event_type` is now `object`, as the map says. The side, action and
  order-type category lists are written only in `schemas.py`.

- **A loader knows its own feed format** (#348). `PipelineConfig` no longer
  has `price_divisor` or `timestamp_unit`, and refuses an unknown field rather
  than dropping it. LOBSTER's ten-thousandths of a dollar
  (`lobster.LOBSTER_PRICE_DIVISOR`), Databento's fixed-point scale and
  Bitstamp's millisecond epochs are constants of their loaders and writers.
  A saved run whose config records either field still loads. A LOBSTER or
  Databento loader or trade reader takes the grid fields its config does not
  set from that source's grid, a cent tick and whole shares, as a pipeline
  run does; a writer built with no config uses that grid. A `LobsterWriter` refuses a
  tick that is not a whole number of ten-thousandths of a dollar.
- **The source factories take the run's loader** (#348).
  `OfflineSource.create_trade_source(config, ctx, loader)` and
  `compute_depth(events, config, source, ctx, loader)` are handed the loader
  that read the run's events. A plug-in source adds the parameter.
  *(The factory was later renamed `create_trade_reader`.)*

- **A price-level (L2) run's gallery has the book snapshot and depth chart**
  (#344). They were skipped as per-order faces. Their L2 faces now read the
  depth table, so `build_gallery_model` and `available_concepts` include
  `book_snapshot` and `depth_chart` at L2 for every L2 source.
- **The L3 book snapshot and depth chart are cut as the L2 face is** (#344).
  The L3 face showed only the orders within 150 bps of each side's best price,
  then the 40 price levels nearest the touch. It now shows the 40 price levels
  nearest the touch, as the L2 face does, so the two faces of one concept
  cover the same levels. On a thin book or a coarse tick the L3 face can now
  reach further than 150 bps.

- **Every time window starts from the Unix epoch** (#350).
  `order_flow_imbalance` and `compute_kyle_lambda` counted their windows from
  the start of the first day, while time bars and `ofi_by_horizon` counted
  from the epoch, so a window that does not divide a day cut different
  windows: on the bundled sample, `"7s"` gave 92 OFI rows against 94 bars.
  Both are now built on `bars(trades, "time", window)`, and
  `_utils.fixed_window` and `_utils.window_start` are the one place a window
  is read and cut. `amihud`, `roll_spread`, the transaction-cost plot data,
  the clock bar rule and `ofi_by_horizon` use the same helpers
  *(`ofi_by_horizon` was later renamed `trade_imbalance_by_window`)*. Windows that
  divide a day (`"30s"`, `"1min"`, `"5min"`) give the same values as before.
  At `"7s"` on the bundled sample, OFI has 94 rows and Kyle's λ moves from
  1.0007e-05 to 1.0746e-05. Also:
  - `order_flow_imbalance` now needs a `price` column.
  - A window whose trades all have size zero is kept, with `ofi` `NaN`; it
    was dropped.
  - `"1W"` is 7 days counted from the epoch, not a calendar week. A calendar
    step such as `"1ME"`, or a bare number (pandas reads `5` as 5 ns),
    raises `ConfigError` naming the function.
  - Windows are cut in UTC, so a frame in a local time zone, or a
    daylight-saving change, gives the same windows as in UTC.
  - `amihud`'s `first_price` / `last_price` and the OFI metric's
    `last_price` stay `int64` ticks; they turned `float64` when a window
    had no trades.
- **Trade event ids are nullable `Int64`** (#351). `maker_event_id`,
  `taker_event_id`, `maker_og` and `taker_og` were `int64`, `float64` or
  `object` depending on the reader, and a column with a gap could be saved as
  `double`. They are now `Int64` everywhere and are saved as Arrow `int64`
  with a null mask. `maker` and `taker` stay `object`, because an order id can
  be text (Independent Reserve uses UUIDs). No value changed.

- **`Pipeline.run` reads a capture's tick and lot size** (#346). Given a
  capture folder or a file in one, `Pipeline.run` and `Pipeline.run_windows`
  use the `tick_size` and `lot_size` in its `meta.json` when the config does
  not set them. So `Pipeline.from_source("depth_csv").run(capture)` and
  `ob-analytics process capture --source depth_csv` give the same result; the
  first used to raise `ConfigError` on a capture with a 0.001 tick. A tick size
  or lot size you set still wins, and a pipeline given its own loader or trade
  source does not use the record.
- **The `recorded_*` readers in `ob_analytics.depth_l2` are gone** (#346).
  This can break code that imports them. *(The module was later renamed
  `ob_analytics.depth_csv`.)* Use
  `ob_analytics.capture_record.read_record(path)` and its fields instead:
  `recorded_tick_size(p)` is `read_record(p).tick_size`,
  `recorded_sequence_kind(p)` is `read_record(p).sequence_kind`, and so on for
  `source`, `feed_type`, `trade_attribution`, `clocks` and
  `sequence_restarts`. A declaration with a value this version does not know
  is now left out with a warning, where the old readers raised `ValueError`.
- **Bar `turnover` is a float** (#346). It was the integer product of ticks and
  lots on a pipeline result.

- **The quote helpers in `trade_sign` changed** (#345). This can break code
  that called them directly:
  - `prevailing_mid` is the mid at an instant, the instant included, from the
    readable quotes only. Its `allow_exact` and `skip_crossed` settings are
    gone. For the mid a trade arrived into, use the new `mid_before(rows,
    quotes)`; for the row position of that quote, `quote_before(rows,
    quotes)`.
  - `readable_quotes` moved from `ob_analytics.features` to
    `ob_analytics.depth`.
  - `classify_trade_sign` and `resolve_direction` return the ordered
    `buy`/`sell` categorical of the trades schema.
  - `resolve_direction` takes `fallback="tick"` (the default) or
    `fallback=None`, which leaves the unlabelled trades empty when there are
    no quotes.

- **A plot drawn on your own axes leaves your figure's layout alone** (#120).
  With `ax=`, a matplotlib face used to call `tight_layout()` on the figure
  that holds the axes. That moved panels you had placed, and warned when the
  figure held axes `tight_layout` cannot place, such as a gridspec strip or a
  colorbar. A face now lays out only a figure it creates. **If you draw
  panels with `ax=`, call `fig.tight_layout()` yourself once every panel is
  drawn.** On your axes, the `cancellations` colorbar now shares your
  gridspec, so your `tight_layout()` can place it.

- **A metric is computed when its plot is drawn** (#118). Building the gallery
  model, `available_concepts` and `result.plot` of another concept no longer
  run every registered metric. A metric that raises now keeps its gallery card,
  which says why it has no plot, instead of being left out.

- **A plot concept is level-less or drawn at a level, on every backend**
  (#302). Registering a concept at `None` when it is registered at a level on
  any backend, or the reverse, raises a `ValueError` that says which to use.
  So does a renderer key that is not `(concept, level, backend)`.
  `RENDERERS.placements(concept)` lists how a concept is registered. This can
  break code that worked before:
  - Code that registered one plot both ways fails at the second registration.
  - A metric plug-in that does so is skipped when `ob_analytics` is imported,
    with a logged warning.
  - A backend module loaded with `register_plot_backend` that registers a
    built-in concept as the other kind fails to load, so no plot on that
    backend draws until it is fixed.
  - A metric named like a built-in plot drawn at a level, such as
    `trade_size`, cannot register its level-less renderer; give it another
    name.
- **A built-in renderer is registered by its coordinate, not its name**
  (#510). Each renderer in the matplotlib, Plotly and Bokeh modules now
  carries a decorator that names its `(concept, level)`. The concept table no
  longer stores a renderer name, and no code builds a function name from a
  concept or a level. A renderer the table names and no backend registers
  now fails a test instead of failing when its backend is imported. Plug-in
  plots and backends still register with `RENDERERS.register`; nothing
  changes for them.
- **Renderers only draw what the payload holds** (#501). Each number a
  renderer used to work out is now in the face's payload, built once in
  `visualization/_data.py`, so the matplotlib, Plotly and Bokeh pictures of
  one payload agree. A test checks that every backend of a face reads the
  same payload keys.
  - Depth heatmap: `color_limits` (the volume range of the colours, used by
    every backend) and `price_ticks` (from `price_by`, now drawn by Plotly
    and Bokeh too).
  - Order activity: `price_ticks` at both levels, now drawn by Plotly too.
    At L2 each change has a `marker_area`, one size rule for every backend;
    Plotly sized dots from the raw volume, so its dots changed size.
  - Cancellations: both backends draw one grid of counts (`age_edges`,
    `distance_edges`, `bid_counts`, `ask_counts`, `counts`,
    `count_range`), 30 by 30 cells on log axes, set by the new `bins`
    argument. Matplotlib drew hexagons; it now draws the same square cells
    as Plotly.
  - Events histogram: both backends draw the payload's `edges`,
    `bid_counts` and `ask_counts`. Matplotlib's bins changed to the ones
    Plotly drew.
  - Kyle's lambda: the fitted line is the payload's `fit_line`.
  - Book snapshot: `bar_thickness`, which Plotly now uses too. Book replay:
    `size_max`.
  - Queue position: `ends`, the last row of each filled and each cancelled
    order. Plotly now draws the end
    marks and the rank range (`show_markers`, `max_rank`), as matplotlib
    does.
  - Order activity at L3: Plotly now draws the end marks (`show_markers`).
  - Volume percentiles: Plotly now draws the band edges only when
    `perc_line` is on.
  - Bars: `volume_top`, the top of the volume axis.
  - Iceberg overlay: `iceberg_chains`, one chain per iceberg with its side
    and opacity.
  - Liquidity at the touch: Plotly draws the event rug at fixed heights at
    the bottom of the chart, as matplotlib does, not below zero.
- **The capture directory layout** (#150). A capture's files are now in
  `seg-0001/`, `seg-0002/`, ... under `--out`, next to `manifest.json`. Read
  one segment as before, from its `orders.csv` or `depth.csv`; give `process`
  and `audit` the capture directory to read them all. `--out` must be new,
  empty, or a capture of the same venue and pair.
- **Live sources no longer reconnect by themselves** (#150). The Bitstamp
  source reconnected without a new snapshot, so an order deleted while it was
  disconnected stayed on the book to the end of the run, and only a
  `reconnects` count (now removed) recorded it. The ccxt source stopped its
  book or trade loop on a network error and ran on with half its feed. Both now
  end the stream with the error, and the capture starts a new segment.
- **`manifest.json` counts resyncs, not missing sequence numbers** (#309).
  Each segment, and the capture as a whole, records `book_resyncs` in place of
  `sequence_missing`, and `audit` warns about them in a new `book_resyncs`
  check. `dropped` now counts only the messages a source could not use.
  `recorded_sequence_kind` returns `None` when a capture records no kind, as
  `recorded_feed_type` does, in place of taking a `default`.
  *(Both were later removed: read `read_record(path)`.)*

- **The price-level depth follows an order that moves or grows.**
  `price_level_volume` used to count every one of an order's rows on the price
  of its first row, and ignored a rise in its size. It now reads a `changed`
  row that reports no execution and carries a new price as a move: the order's
  volume leaves the old level and joins the new one. A `changed` row that
  reports no execution and a larger size adds the difference where the order
  rests. Deletes and rows that report an execution are still taken off where
  the order rests, whatever price they carry, so the fix for Bitstamp's
  deletes at the wrong price is kept. The price-level rebuild now agrees with
  the per-order rebuild (`book_state`, later renamed `engine.order_book`) on
  these orders. This matters for
  Databento, whose modify can move an order or make it bigger. The Bitstamp and
  LOBSTER outputs are unchanged: neither feed moves or grows an order this way.

- **A trade the venue left unlabelled is now classified on the L3 path too.**
  `Pipeline.run` labels any trade with no aggressor side against the
  reconstructed quotes, filling one subset at a time instead of all or nothing,
  and never overwriting a side the venue did state. This was already what the
  price-level path did; it now also covers a per-order feed that states the
  aggressor on most trades but not all, which is what Databento does for
  auctions, non-displayed orders and off-exchange prints. No change for a feed
  that labels every trade, which is every other source in the package.

- `depth.bin_volume_columns()` is public *(later removed: use
  `schemas.depth_bins(columns)`)*. It returns the per-bps depth-bin
  volume columns a depth summary carries, ordered from the touch outward, and
  it was already the answer `book_imbalance` and `depth_signals` (later
  renamed `book_signals`) needed. The
  feature table needs the same answer, and so does anyone writing a depth
  feature of their own, so it is no longer private. Behaviour is unchanged.

- `trade_sign.resolve_direction()` now makes the guarantee its docstring
  already claimed: the `direction` column it returns holds only `"buy"` and
  `"sell"`. A native column was previously passed back untouched however it
  was filled, and every consumer reads it as `== "buy"` and takes the rest as
  a sell — so a partly-labelled feed did not lose its unlabelled trades, it
  counted them on the wrong side. `compute_vpin`, `order_flow_imbalance`,
  `bars` and the cost metrics were all affected. Rows that are neither side
  are now inferred the same way a wholly unlabelled feed is, with a warning
  saying how many. A feed that labels every trade is passed through unchanged.
  `compute_kyle_lambda` reaches the same guarantee: it still *requires* a
  `direction` column rather than inferring one, but a column being present no
  longer means every row in it is trusted.

- `trade_sign.prevailing_mid()` is now public, and takes `allow_exact`,
  `skip_crossed` *(both later removed: use `mid_before` and `quote_before`)*,
  `mid_column` and `require_covered` — the last quote strictly
  before an instant, crossed books skipped, a named reference column such as
  `micro_price`, and `NaN` rather than the final quote reused once the quotes
  stop reaching. All four default to the previous behaviour, so
  `classify_trade_sign` is unchanged. An empty quote frame now returns all
  `NaN` instead of raising a pandas `MergeError`.

- **Sizes are integer lots plus a `lot_size`, not floats** (issue #226).
  **Breaking: the on-disk schema goes 3.0 → 4.0.** Every `volume` and `fill`
  column is now a whole number of lots (`int64`) instead of a `double` in the
  base asset. The base-asset size is `lots * lot_size`, where `lot_size` is the
  instrument's minimum size increment (`PipelineConfig.lot_size`, default
  `1e-8`; LOBSTER sets `1`, whole shares). This is the size half of the
  integer-tick decision (issue #155) and it fixes a real defect rather than
  only re-expressing the data.

  A price level is a running sum of adds, cancels and fills. A float sum does
  not return to exactly zero when the last order leaves, so a level landed on
  residue such as `5.55e-17`, stayed live, and was reported as the best bid or
  ask ahead of the real one. On the bundled Bitstamp sample that corrupted the
  reported best bid on 25,611 of 313,565 rows (8.2%) and the best ask on 30,096
  (9.6%) — the spread on about one row in eleven. Integer lots cancel exactly,
  so a level empties or it does not, and those counts are now zero.

  It was found by the new cross-check against hftbacktest (issue #224), and
  that is what confirms the fix: replaying an exported session through
  hftbacktest's own L3 reconstruction now agrees with `depth_summary` on the
  best bid and ask for every row across five synthetic seeds, and Nautilus'
  book agrees too. Before the fix the two disagreed on up to 78 rows a seed.

  The change reaches every size-valued column — `depth_summary`'s per-bin
  volumes, `placed_vol` and `filled_vol`, the book snapshot's `liquidity`, and
  the queue's `ahead_volume` and `remaining` — so their sums are exact as well.
  Three float-era workarounds went with it: the Kahan compensation behind
  `filled_vol`, the simulator's `_vol_eps` exhaustion tolerance, and the
  LOBSTER book replay's `1e-12` level cutoff. Loaders convert on the way in;
  the plots and the round-trip and export writers convert back, so what a user
  sees and what another tool reads are unchanged. `lot_size` travels in each
  Parquet file's key-value metadata under `ob_analytics_lot_size`, next to
  `ob_analytics_tick_size`, and `load_data` surfaces it as
  `df.attrs["lot_size"]`. Files written at `1.0`–`3.0` still read, as the
  float-size frames they are. Golden outputs were re-baselined on purpose.

- **The export writers leave out orders that never rested** (issue #224). A
  marketable order is recorded as a transient add on its own side at the touch,
  then the fill, then a delete; `ob_analytics.depth` has always excluded these
  from the book, but the hftbacktest and Nautilus writers were sending them.
  A backtesting engine reads an add as real liquidity, so its book crossed at
  the touch and dropped the resting level the order traded against — its
  reconstruction drifted permanently thinner than ours. Both writers now
  exclude them, which is what makes the two books agree.

- **The order-book engine is its own module** (issue #136). The rebuild
  (`order_book`), the per-order lifecycles, and the FIFO queue reconstruction
  moved out of `analytics.py` / `queue.py` into `ob_analytics/engine/`, behind
  one input and one output: order events in, book states and order lifecycles
  out, and nothing else. The engine **imports no pandas** — everything crosses
  its interface as NumPy arrays, with the shared schema (issue #112) as the
  input, timestamps as int64 UTC nanoseconds (issue #154) and prices as integer
  ticks (issue #155). Results carry a *row index* back into the caller's event
  arrays instead of copying columns out, so adding a column to the schema does
  not widen the interface and the engine never learns a vocabulary — order
  types, venue names — belonging to the layer above.
  `ob_analytics/_engine_frames.py` is the one place pandas and the engine meet;
  `analytics.order_book`, `analytics.order_lifecycles`, and the
  `ob_analytics.queue` functions are now its frame adapters and keep their exact
  signatures, dtypes, column order, and index behaviour. Output is **unchanged
  byte for byte** — the golden-output gates from issue #143 pass on their
  recorded fingerprints. Two things did move: the display window (`max_levels`,
  `bps_range`) and the queue sampling window are set by the frame adapters
  rather than the engine, which reconstructs the whole book and replays to the
  instants it is given. A new import test (`tests/test_engine_boundary.py`)
  keeps the engine free of pandas and of every layer above it. This is what lets
  the inside be replaced with a faster implementation (#138) or fed one event at
  a time (#139) without touching anything else. `Direction`, `Action`, and
  `Outcome` are `IntEnum` code vocabularies that derive their schema strings
  from their own member names, so a code and its label cannot drift apart.
  Two details of the frame code are reproduced deliberately rather than
  rewritten: an order's executed total is accumulated with compensated (Kahan)
  summation, as the pandas aggregation it replaced did, and placement values are
  taken per column as the first non-null among an order's `created` rows. The
  lifecycle table is now covered by `tests/test_golden_synth.py`, which it was
  not before.

- **`order_book`, `order_lifecycles` and `queue_positions` are exported from
  the package root** (#498): `from ob_analytics import order_book,
  order_lifecycles, queue_positions`. This reverses part of #414, which left
  them in `ob_analytics.book` and `ob_analytics.queue` only. They are still
  there too.

- **`BitstampTradeReader` no longer requires integer order ids.** It keyed its
  maker/taker lookup on `int(order_id)`, which crashed on a public trade tape
  carrying no ids (`int(NaN)`) and on venues publishing UUIDs. Integer ids
  behave exactly as before; other ids match on their string form, and a missing
  id resolves to `NaN` instead of raising.

- **One `Source` shape for every data source, file or live** (issue #137;
  settled #145 as "optional extras plus entry-point plug-ins"). File loaders
  and live capturers were two separate designs with two registries; they are
  now one `Source` protocol with two capability refinements — `OfflineSource`
  (replay stored files: the loader / trade-source / writer / depth factories)
  and `LiveSource` (capture a venue: `snapshot` / `stream` /
  `shutdown_synthetic_events`). A source states its `level` (L2/L3) and
  `feed_type`, carries typed `settings`, and registers in the single `SOURCES`
  registry via `register_source`. A source can be both: `BitstampSource` now
  covers offline replay and live capture in one descriptor. This is a breaking
  API change with no back-compat shims:
    - `Format` → `OfflineSource`; `LiveCapturer` → `LiveSource`;
      `BitstampFormat` / `LobsterFormat` / `DepthCsvFormat` →
      `BitstampSource` / `LobsterSource` / `DepthCsvSource`;
      `CcxtCapturer` → `CcxtSource`.
    - `Pipeline(format=...)` → `Pipeline(source=...)`; `Pipeline.from_format`
      → `Pipeline.from_source`.
    - The `FORMATS` / `CAPTURERS` registries and their `register_format` /
      `register_capturer` / `list_formats` / `list_capturers` /
      `get_capturer` helpers are replaced by `SOURCES` / `register_source` /
      `list_sources` / `get_source` (in `ob_analytics.sources`).
    - `PipelineResult.resolution` → `PipelineResult.level` (one coordinate
      name across the codebase; `Source.level`, matching the visualization
      layer).
    - `CaptureConfig.extras` (the untyped settings dict) is removed. Per-source
      settings are now typed `SourceSettings` on the source itself, e.g.
      `CcxtSource(settings=CcxtSettings(exchange="binance", depth_limit=100))`.
    - CLI: `process` / `validate` take `--source` (was `--format`), and the
      `formats` verb is now `sources` (it also shows each source's capability
      and required context).
- **Third-party sources load through entry points.** A source can ship in its
  own package and advertise itself under the `ob_analytics.sources`
  entry-point group; `ob_analytics.sources.load_source_plugins()` discovers and
  registers it at import time, with no edit to ob-analytics. The built-in
  sources (bitstamp, lobster, depth_csv, ccxt) self-register on import and stay
  behind today's `[live]` / `[ccxt]` extras.
- **Prices are now integer ticks, not floats** (issue #155). Every `price`
  column — events, trades, depth, depth_summary, book snapshot, and order
  lifecycles — is a whole number of ticks (`int64`); the quote-currency price is
  `ticks * tick_size`, where `tick_size` is the instrument's minimum price
  increment (`PipelineConfig.tick_size`, default `0.01`). Loaders convert a raw
  price to ticks on load; the plots and the round-trip writers convert back for
  display, so figures and CSV output are unchanged. Storing the exact integer
  removes the float rounding that made small-tick and 0-1 instruments show
  crossed levels that were not real, and the depth engine now bins and compares
  levels on exact integers instead of multiplying and rounding each event —
  LOBSTER's `price_divisor` is now just the raw-feed encoding scale.
  `tick_size` is written to each Parquet file's `ob_analytics_tick_size`
  key-value metadata (a JSON map keyed by instrument, ready for per-`(venue,
  symbol)` ticks in #147) and surfaced on `load_data` frames' `attrs`.
  **Breaking:** the dtype of every `price` column changed from `double` to
  `int64` and the stored numbers changed (prices re-expressed as ticks;
  price-valued analytics such as `trade_impacts` VWAP and Kyle's λ are now in
  tick units — multiply by `tick_size` for the quote currency; scale-free
  metrics such as bps depth and order-book imbalance are unchanged). The
  canonical Parquet **schema version is now `3.0`** (a `1.0` / `2.0` file still
  reads — Parquet is self-describing — as the float-price frame it stored, whose
  prices are not directly comparable to a `3.0` file's ticks; re-save it to move
  it onto the tick model). Golden-output baselines were re-recorded behind the
  correctness gate (#143).
- **Timestamps are now tz-aware UTC nanoseconds** (`timestamp[ns, tz=UTC]`) on
  both clocks — `timestamp` (receive) and `exchange_timestamp` (matching
  engine) — across every table, loader, the synthetic generator, and the toy
  datasets (issue #154). Before, they were tz-naive and in each venue's native
  clock (millisecond-resolution UTC for Bitstamp, US/Eastern for LOBSTER), and
  frames from different venues were declared not comparable. Now every frame sits
  on one UTC clock, so cross-venue frames can be joined or concatenated directly.
  LOBSTER's seconds-after-midnight are converted to UTC from the session date and
  a venue time zone (`RunContext(session_tz=...)`, default `America/New_York`);
  Bitstamp / CCXT keep their wall-clock instants and only gain the zone and the
  nanosecond unit, so their values do not move. The schema also documents a
  same-instant **total order** — `timestamp`, then `sequence`, then `event_id`,
  then `ingest_seq` (`ob_analytics.schemas.time_order_keys`), which the per-order
  reconstructions sort by. **Breaking:** the dtype of every timestamp column
  changed, so the canonical Parquet **schema version is now `2.0`** (a `1.0` file
  still reads — Parquet is self-describing — as the tz-naive frame it stored;
  re-save it to move it onto the UTC clock). Consumers that compared pipeline
  timestamps against tz-naive `pandas.Timestamp`s must now use tz-aware (UTC)
  ones.

### Removed

- **The `sortedcontainers` dependency, three dev tools and three scripts**
  (#415). Nothing imported `sortedcontainers`, and the dev group no longer
  installs `safety`, `codecov` or `pytest-mock`, which nothing ran.
  `scripts/bitstamp_demo.py` and `scripts/lobster_demo.py` copied the
  `bitstamp-demo` and `lobster-demo` CLI commands and had fallen behind them;
  run `python -m ob_analytics bitstamp-demo` from a clone instead.
  `scripts/parse_bitstamp_log.sh` wrote a format that the Bitstamp loader now
  reads 10^8 times too large. The README and the docs home page share one
  hero image, `docs/assets/hero-depth-heatmap.png`, which
  `scripts/make_hero.py` writes. The unused `volume_marker_areas` helper in
  `ob_analytics.visualization._data` is gone.

- **The compiled-engine compare tests** (#416). `tests/test_compare_backends.py`
  waited for a compiled depth engine behind a factory that no plan names, and
  always skipped. A faster engine, if one comes (#138), must pass the golden
  tests, which already fix the output.

- **The pandas-vs-Polars compare tests** (#390). Three tests in
  `tests/test_compare_backends.py` waited for a Polars analytics backend and
  always skipped. ADR 0002 keeps the public API on pandas and does not add
  Polars, so they could never run. The module docstring now describes only the
  compiled-engine gate.

- **`Source.config_defaults()`, `Pipeline.loader`, `Pipeline.trade_source`,
  `Pipeline.writer` and `LobsterWriter(price_divisor=...)`** (#348). A
  source's grid replaces `config_defaults()`. The pipeline builds a loader and
  trade source for each run, so it holds none; to read LOBSTER's trading
  halts, build a `LobsterLoader`, pass it as `Pipeline(loader=...)` and read
  it after the run. For a writer, call `source.create_writer(result.config,
  ctx)`.

- **`scripts/collect_bitstamp_btcusd.py`** (#349). It failed on import since
  #137. Use `ob-analytics capture bitstamp`; the error messages and documents
  that named the script now name the command.

- **The "check" category for hidden trades** (#343). It worked around the
  depth summary dropping crossed levels, which is fixed.
  `prepare.hidden_liquidity_overlay` no longer takes `events` (call it as
  `hidden_liquidity_overlay(icebergs, slices, hidden)`), its output loses the
  `category` column, and `Palette` loses `check_trade`.

- **`analytics.uncross_book_sides`** (#342). It uncrossed a book a second way
  and broke a tie at one price differently from `order_book(..., uncross=True)`,
  so the book snapshot and the book replay could show different books for one
  instant. `prepare.book_snapshot` loses its `uncross` option with it: it draws
  the book it is given, so pass it `order_book(..., uncross=True)` for an
  uncrossed ladder or depth chart.
- **`order_book(min_bid=, max_ask=)`** (#342). Neither setting was ever
  applied. Use `bps_range` or `max_levels`, or filter the returned frames.

### Fixed

- **Plot faults on all three backends are repaired** (#664).
  - *Matplotlib.* The note on time left out of an axis is on a line of its
    own under the label. A cut time axis ends where the data ends. The two
    counts of a Queue Position rank are stacked. The legends of the spread
    and signed-volume plots move off the line. Trade-tape stems fade faster
    when one side has more than 60 trades.
  - *Plotly and Bokeh.* A note longer than 130 characters is split into
    lines. A short problem span in the data quality plot is drawn at least
    one thousandth of the plot wide, and merged spans are paler only when
    they cover a quarter of their lane.
  - *Bokeh.* The fill under a depth curve follows the steps of the curve.
    The Order Lifetime axis label reads "(log)", as on the other backends.
  - *Book replay.* One huge order no longer sets the size axis: it ends at
    the longest bar of any frame, or at three times the longest bar of the
    median frame when that is less (`REPLAY_SIZE_TIMES_USUAL`).
- **`scripts/bench_scale.py` reports each measured process's own peak
  memory.** On Linux it read `ru_maxrss`, which for a child process is never
  less than the memory of the script that started it, so `--out-of-core`
  reported about 830 MiB for every file size. It now reads `VmHWM`. The
  tables in `docs/scale-and-chunking.md` are measured again.
- **The docs are corrected a third time**, from figures recomputed on the
  bundled sample. The how-to guides and the tutorial no longer give counts,
  lags and shares the sample does not produce, the CLI page gives the exit
  code and the message of each kind of error, and the tutorial describes the
  depth heatmap as it is drawn now: light for a small size, dark for a large
  one.
- **The API reference shows what it left out.** `PipelineConfig`'s fields,
  the module constants and the arguments of the `prepare` functions now have
  docstrings the reference can draw; their text was in places it does not
  read.
- **`scripts/make_hero.py` draws the depth heatmap again**, and the image at
  the top of the README is drawn again. The script passed prices in ticks
  where the plot takes them in the quote currency, so the plot was empty.
- **A pull request that changes a docs file the tests read runs CI.** The CI
  workflow skips a pull request that changes only prose. It now runs for
  `ARCHITECTURE.md`, `docs/schema.md` and `docs/api/`, which the module-map,
  schema-page, CLI-flag and API-page tests read.
- **The docs are corrected a second time.** The prose of tutorial chapters 2
  to 5 matches what their cells print, the protocol table on the API page
  lists every member the package checks for, and the glossaries no longer say
  Kraken declares `TradeOrder.VENUE`.
- **The speed job installs its packages without the uv cache.** A job that
  restored the cache measured a peak about 70 MiB lower than one that
  downloaded the same packages, so every change to `uv.lock` failed the check.
  `bench-baseline.json` is recorded again on the CI runner.
- **The `ccxt` extra and the `backtest-engines` group are locked apart.**
  ccxt and Nautilus Trader each pin uvloop to one exact version, and the two
  pins differ, so one environment cannot hold both. `uv sync` refuses the two
  together. Nautilus Trader stays on 1.231.0. `pip install
  "ob-analytics[ccxt]"` is not affected.
- **The Plotly cancellations plot draws both panels on a log axis** (#605). The
  second panel's distance axis was linear. Both axes now also tick at 2 and 5
  between powers of ten.
- **The fill-rate axis shows a percent sign** (#605), on Plotly, Matplotlib and
  Bokeh. The values were already in percent.
- **The spread plot's mean line is thicker** (#605), so it reads clearly over
  the band on every backend.
- **Trading-halt bands cover the real halt** (#595). `LobsterLoader.trading_halts`
  gains a `halt_code` column with LOBSTER's own code (-1 start, 0 quoting, 1
  trading resumes). The trading-halts plot pairs each start with its end. A
  start with no end runs to the end of the plot. A halts table with no
  `halt_code` is still drawn as 30 seconds each side of every row.
- **`prepare.depth_bands` no longer returns `legend_names`** (#595). Read
  `legend_entries`, which holds the same labels with their colours.
- **A Databento file with two book records in one fill slot raises
  `ConfigError`** (#595). The loader used to drop the second record without a
  message.
- **The roadmap marks an issue as blocked only when an arrow into it is
  drawn** (#595). Blockers outside the epic no longer count.
- **`maker_resting_times` raises `ConfigError` on an events table with no
  rows** (#579).
- **The Bokeh heatmap legend on bokeh 3.4 and before** (#597). Moved below the
  plot, the legend also stayed over the data. It is now taken out of the plot
  area first.
- **A saved run that holds the order type `flashed-limit` loads with the
  current name** (#584). `load_data`, `load_result` and the `scan` functions
  convert it to `cancelled-limit`, with a warning, and give the column the
  dtype a current run has. A type this version does not know is kept, with a
  warning.
- **Plotly and Bokeh plots read better** (#585). Plotly figures show prices
  and sizes without SI prefixes (`78,432.5`, not `78.4k`), and a legend no
  longer covers a colour bar, the toolbar or an axis on the right. The Plotly
  cancellations plot uses a log colour scale, so cells other than the densest
  one show. The Plotly book replay's slider labels no longer overlap. The
  Plotly liquidity-at-the-touch plot names its event marks in the legend, and
  its bid line shows under the ask line. The Plotly trade-imbalance price line
  is dark enough to read on a white background. The Bokeh depth heatmap has
  its legend outside the data and draws levels under one unit faint, as the
  other backends do.
- **The L3 book snapshot and depth chart leave out crossed orders** (#585) on
  the wrong side of the touch, in the gallery and in `plot_result`. The
  gallery card says how many.
- **`grid_of(CryptofeedSource())` no longer raises `TypeError`** (#578).
- **A US-equity day with orders under $1 loads on the default Databento
  tick** (#558). A US equity may quote under $1.00 in steps of $0.0001, so on
  2026-11-10 AAPL on Nasdaq held six bids at $0.0001. Since #500, `DatabentoLoader`
  refused the whole day on its default cent tick; before #500, it rounded
  these bids to $0.00 with no warning. An order that enters the book under
  $1.00 at a price on the $0.0001 grid but off the tick grid is now set
  aside: every record of it is left out until the next clear, and one
  `UserWarning` gives the number of orders and records and names
  `PipelineConfig(tick_size=0.0001, price_decimals=4)`, which keeps them.
  `DatabentoLoader.set_aside_orders` holds the count. An order already on
  the book that moves to such a price raises `ConfigError` and names the same
  setting. Every other off-grid book price is still refused. Only the
  Databento loader does this; the other loaders are unchanged.
- **The audit reports the orders set aside under $1** (#562). The count
  was only in a warning while the file loaded and on the loader. It is now
  on `events.attrs` under `SET_ASIDE_ORDERS_ATTR` (`"set_aside_orders"`),
  saved with the run and read back, and reported by `data_quality_summary`
  as `set_aside_orders` and by `audit` as the `set_aside_orders` warning,
  which names `PipelineConfig(tick_size=0.0001, price_decimals=4)`. A
  source that cannot set orders aside reports the check as not checked.
- **Coinbase trade sides stay the taker's with ccxt 4.5.93** (#560). ccxt
  4.5.93 reverses Coinbase's maker side to the taker's itself, so the ccxt
  source's own reversal would have turned it back to the maker's. The source
  no longer reverses it, and the `ccxt` extra now needs ccxt 4.5.93.
  `meta.json` still records `trade_side_reversed` for a Coinbase capture.
- **The matplotlib queue-position face draws in about 1 s, not 25 s** (#539).
  It drew one line for each order. It now draws one line collection for
  each fate, with one path for each order. The paths keep the line caps and
  joins of the old lines, so the picture is the same, pixel for pixel.
- **The Plotly bars card titles its volume axis "Volume"** (#504). It was
  titled "Price", like the price axis.
- **The Plotly bars card colours a flat bar as rising** (#543). Plotly
  coloured a bar that closes where it opened by the close before it, so it
  could be drawn in the sell colour. Each candle now takes its colour from
  `close >= open`, as on the matplotlib card. The legend names the colours
  as the matplotlib legend does: "close up / net buying" and "close down /
  net selling".
- **The order flow imbalance and VPIN cards count taker orders** (#532).
  On an L3 feed, one taker order that fills many resting orders makes many
  trades, so a window could pass the 10-trade floor with one order in it.
  `order_flow_imbalance`, `vpin` and `bulk_volume_classification` now add an
  `n_takers` column next to `n_trades` when the trades have taker ids. It
  counts the distinct taker orders; a trade with no taker id counts as one.
  The cards apply `MIN_TRADES` to `n_takers` when it is there and to
  `n_trades` when it is not, and say which they counted. L2 tables are
  unchanged. On the bundled sample, the imbalance card now keeps 4 of 30
  one-minute windows, down from 10.
- **Five gallery cards are readable on a short capture** (#497). On the
  bundled sample, these cards showed little or nothing true.
  - Book signals: an empty side of the book has a price of 0, and the price
    axis started there. The axis and the spread now use only quotes that can
    be read as a price, so the mid and the micro-price sit inside the axis.
  - Roll spread and Amihud: each measures the whole session by default, so
    each has one value. The card now shows that value as a number, not as a
    point on a time axis. With no value, the card says "No value".
  - VPIN: the gallery fits about 100 buckets to the capture. On the sample a
    bucket holds about three trades, nearly always on one side, so VPIN sat
    near 1. When the median bucket holds fewer than 10 trades, the card now
    says "Too few trades to draw" in place of the chart.
  - Order flow imbalance: a window with fewer than 10 trades is left out, and
    the card says how many were. When no window holds 10 trades, the card
    says "Too few trades to draw".
  - `vpin`, `order_flow_imbalance` and `bulk_volume_classification` return a
    new column, `n_trades`: the number of trades in each bucket or window.
    `prepare.vpin` and `prepare.order_flow_imbalance` take `min_trades`
    (default 10), and so do `result.plot("vpin")` and
    `result.plot("order_flow_imbalance")`.
- **Every L2 face draws on an L2 run** (#492). Each face declares the data it
  needs in a new `Needs`: the tables that must have rows, the tables it reads
  when they have rows, and whether the events must be classified or carry a
  given column. `available_concepts` checks a result against these needs, so
  it no longer builds the gallery model. A gallery card for a face the run
  cannot draw now says what the face needs, where before the card was left
  out with no reason. A run shorter than a minute keeps its whole depth
  summary, so the depth-summary faces draw on it.
- **The Plotly gallery of the bundled sample is 28 MiB, not 231 MiB** (#491).
  Each line carried every row of `depth_summary`, so `book_signals.html`
  alone was 82 MiB. The data functions now thin a long series to 1,000 time
  steps. Each step keeps its first, last, lowest and highest value, so every
  spike is still drawn. Matplotlib gets the same rows. Pass `time_bins=None`
  to a `prepare` function to keep every row.
  - The Plotly depth heatmap draws its levels as one image, not one marker
    per row (32 MiB to 0.3 MiB). Its cells no longer show the volume on
    hover.
  - The L2 order event map keeps one event per spot of the screen, the
    largest (19 MiB to 3 MiB). The liquidity rug keeps one tick per time
    step. The Plotly events histogram sends counts, not every event.
  - A gallery card says when its plot shows thinned data, and how many rows
    it shows.
  - A test builds the Plotly gallery of the sample and fails when a page is
    larger than its size budget.

- **A failed rollback no longer hides the first error** (#524). `save_data`
  and `run_windows` move their files into place all or none. When a move
  fails, they put back the files already moved. Before, if putting back one
  file also failed, that new error replaced the first one, and the files
  after it were not put back. Now every file is put back that can be, and
  the first error is raised. It carries a note for each file that could not
  be put back, with the path of its backup. An interrupt such as Ctrl-C
  during the moves now puts the files back too. A backup that cannot be
  removed after every file is in place now gives a warning instead of an
  error. The backup of a replaced file is now a hidden `.<name>.bak` file
  beside it, or `.<name>.<n>.bak` when that name is taken. Before,
  `save_data` kept it in a temporary folder that it deleted on exit.
- **Three more Plotly pages of the sample are under 2.5 MiB** (#533). They
  sent every point to the page.
  - The L2 cancellations map keeps the largest order of each side on each
    spot of the screen (6.7 MiB to 0.9 MiB). On a log volume axis, the spots
    are cut on the log of the volume.
  - The order outcome plot keeps the largest order of each outcome on each
    spot of the screen (5.3 MiB to 0.1 MiB). Many orders had the same
    distance and size. Where they were stacked, the faded points looked
    darker. The plot no longer shows how many orders are stacked on a spot.
  - The queue position plot keeps each order's lowest, highest and last rank
    in each of 1,000 time steps (3.4 MiB to 1.9 MiB).
    Most orders at the touch had two rows on the same spot, so the plot
    looks the same.
  - Pass `time_bins=None` to `prepare.cancellations` or
    `prepare.queue_position`, or `bins=None` to `prepare.order_outcome`, to
    keep every row.
- **A settings flag works before the path** (#523). `process` and `audit`
  read the arguments twice. The first read finds the source that reads the
  data, and it did not know the settings flags. So when a settings flag came
  before the path and `--source` was not given, its value was read as the
  path: `ob-analytics process --instrument-id 42 capture/` looked for a
  capture named `42`. The first read now knows the settings flags of every
  registered offline source and skips each flag with its value. An on/off
  flag takes no value. The second read still refuses a flag that the reading
  source does not have.
- **Every loader refuses an order price between two ticks** (#500). Only the
  price-level CSV loader checked prices. The Bitstamp, LOBSTER and Databento
  loaders rounded a price to the nearest tick and gave no warning, so on the
  default 0.01 grid 0.036 became 0.04 and landed on another level. Every
  loader now converts prices and sizes through one function,
  `_utils.to_grid`. A price that is not a whole number of ticks raises
  `ConfigError`, which names the column, gives an example value and gives
  the tick size. A value within float error of a whole tick still passes. A
  size between two lots is rounded with a `UserWarning`, as the price-level
  CSV loader already did. It is not refused, because a capture records a lot
  size no finer than `1e-8`: a venue that quotes finer sizes would give a
  capture that cannot be read. Bitstamp's 8-decimal sizes and LOBSTER's and
  Databento's whole sizes are on their default lot grids, so they do not
  warn. Only prices of book levels are checked: an order's price, and every
  price in the LOBSTER orderbook file. An execution can print between two
  ticks (a hidden order filled at the midpoint, as in LOBSTER's type 5 rows,
  or a Bitstamp or Databento trade), so execution prices are rounded to the
  nearest tick as before. A LOBSTER halt's price is a code and a Databento
  clear's price is never read, so they are not checked either.
- **Bitstamp and cryptofeed captures record their tick and lot size** (#500).
  Neither feed gives a tick or lot size, so these captures wrote none to
  `meta.json`, and the replay used the default grid of 0.01 and `1e-8`. A
  cryptofeed L3 capture is read by the Bitstamp loader, so a venue with a
  finer tick was rounded to cents. Each capture now starts from the default
  grid and makes each step ten times finer until every price and size it
  writes sits on it, as a ccxt capture does. It records `tick_size`,
  `lot_size`, `tick_size_changes` and `lot_size_changes`. A capture made
  before this change has no such fields and still loads on the default grid.
  If that capture has a price finer than a cent, it is now refused instead
  of rounded: pass the real tick, e.g. `PipelineConfig(tick_size=0.001,
  price_decimals=3)`.
- **`queue_positions` no longer scans every live level per event** (#489).
  To find the touch, the engine took `max` or `min` over all non-empty price
  levels of a side for every event. On a real capture in time order thousands
  of levels are live, so `queue_positions(result.events)` took about 9 s on the
  bundled sample. The live levels now sit in a heap, and the same call takes
  about 0.65 s on the same desktop. The output is unchanged, byte for byte.
  `queue_age_grid` uses the same heap.
- **`queue_positions` no longer walks a long queue to find an order's rank**
  (#520). For each event, the engine counted the orders ahead of the order and
  added up their sizes, one by one. On the synthetic session a queue holds
  about 620 orders on average, so this was most of the stage's time. A level
  with 32 or more orders now keeps two Fenwick trees (binary indexed trees)
  over its orders in arrival order: one counts the orders, one sums their
  sizes. The rank and the volume ahead are then a short sum, not a walk. The
  synthetic queue stage in `scripts/bench_scale.py` went from about 2.7 s to
  0.9 s on one desktop. The bundled sample's queues are short, so the trees
  rarely help there, and the extra upkeep makes it up to a tenth slower. The
  output is unchanged, byte for byte. The trees need exact sums, so they are
  used only for integer sizes, as a canonical stream has. Float sizes are
  still added one by one.
- **The speed test times `queue_positions` as a user calls it** (#489).
  `scripts/bench_scale.py` passed the events to the engine in the order the
  Bitstamp loader leaves them, by order id, where few levels are live at once.
  It understated the stage about ten times. It now calls the public
  `ob_analytics.queue.queue_positions`, which sorts the events into time order
  first.
- **The speed baseline is recorded again after the queue fixes** (#521).
  `bench-baseline.json` and the stage timings on the Architecture page come
  from a new run on the CI runner, after #489 and #520. On the sample,
  `queue_positions` takes 1.01 s, 7% of a run. Before the two fixes, the
  same call took about 9 s on one desktop, about 40% of a run, not the 6% the
  old table gave. Runner speed varies from run to run, so the baseline comes
  from a run of typical speed: the check fails a stage at twice its baseline,
  and a baseline from a fast runner would fail on a slow one.
- **The speed check allows for the runner's speed** (#536).
  `scripts/bench_scale.py` timed each stage once and failed it at twice its
  baseline. GitHub runners differ in speed by up to about three times, so a
  slow-down of up to twice passed, and a baseline from a fast runner failed
  on a slow one. Now each stage is timed three times and keeps its fastest
  time. Each run also times a small fixed numpy and pandas workload, and a
  stage's seconds are scaled by it before they are compared. The margin is
  now one and a half times the baseline. `bench-baseline.json` gains a
  `reference_seconds` field. A baseline without it still works, at the old
  margin of twice the baseline, until a new one is recorded on the runner.
  The `bench` job takes about a minute longer.
- **No negative depth bins at low prices** (#488). With the default
  `depth_bps=25` and `depth_bins=20`, a best price under about 100 ticks, as on
  every cent-priced prediction market, could give a negative size in the last
  depth bin. The bin boundaries went backwards when the window held fewer
  ticks than bins. Now they never go backwards: a bin left with no tick stays
  at zero, and a side's bins add up to its size in the window. The
  columns and their names do not change, and neither do the values when the
  window holds at least as many ticks as bins. A property test in
  `tests/test_depth_engine.py` checks best prices from 1 tick up.
- **A saved run keeps the loader's counts** (#503). The Databento loader
  counts the records the venue flagged after a gap (`F_MAYBE_BAD_BOOK`), and
  `audit` warns when there are any. A `run_windows` output lost the count, so
  `ob-analytics audit --from-parquet` skipped the check. A normal saved run
  kept it only through pandas' own metadata. Now every Parquet file records
  its loader's counts as a JSON object under the new metadata key
  `ob_analytics_loader_counts` (`schemas.LOADER_COUNTS_KEY`), and `load_data`
  and `load_result` put them back on the frame's `attrs`. A windowed run
  records the sum over its windows. `to_arrow()` records them too. The key is
  optional, so the schema version does not change, and older files still
  load.
- **`run_windows` moves its files into place all or none** (#503). It
  replaced the four output files one at a time, so a failed move left a
  folder with some new files and some old ones. It now uses the same step as
  `save_data`: each old file is kept until every new one is in place, and a
  failed move puts the folder back as it was. The old file is kept as a hard
  link where the file system allows, so a large output is not copied.
- **Docstrings carry no issue numbers** (#421). Published docstrings, `#:`
  attribute comments and the `tick_size` / `price_decimals` field descriptions
  named GitHub issues or plan labels, which mean nothing to a reader. A new
  test, `tests/test_docstrings_no_issue_refs.py`, fails on an issue number
  (`#NNN`) or a plan label (`WS-n`, `Phase n`, an audit label such as `A7-1`)
  in any string or `#:` comment under `ob_analytics/`. The package docstring now
  lists every built-in source, and `prepare.hidden_liquidity_overlay`
  documents its four window parameters.
- **The `run_windows` caveat about `aggressiveness_bps` is gone** (#421). A
  windowed Bitstamp run gives the same `aggressiveness_bps` as a single run,
  and `tests/test_run_windows_aggressiveness.py` checks it. The `run_windows`
  docstring and the "Scale and chunking" page no longer say it can differ.
- **One text on adding a live venue** (#421). "Capture live data" now links to
  "The live capability" in "Extending ob-analytics", which holds the rules
  for a `stream` that were only on the capture page.
- **The gallery asks a backend only for the plots it draws** (#463). Without
  Plotly installed, `ob-analytics process ... --gallery` logged a failure for
  the book replay, which only Plotly draws. Now that card says which backend
  draws the plot, and nothing is logged. A plot that fails to draw or save
  still logs a warning, and its card now gives the reason.
- **The gallery's VPIN card plots a short capture** (#464). VPIN's default
  bucket, a day's volume ÷ 50, filled one bucket on the bundled half-hour
  sample, so the card showed one point and `compute_vpin` warned. The gallery
  now passes `bucket_volume="fit"`, a new `compute_vpin` setting: when the
  default would fill fewer than `n_buckets` buckets, each bucket is the total
  volume ÷ (2 × `n_buckets`). The card says when it did so. `compute_vpin`,
  `result.metric("vpin")` and `result.plot("vpin")` keep the default and
  still warn when a bucket size fills too few buckets.
- **The Matplotlib `book_signals` plot no longer runs out of memory** (#462).
  It drew the touch OBI strip as one bar per depth-summary row, about 313,000
  bars on the bundled sample, and went past 3 GB. The strip is now two stepped
  fills, buy above zero and sell below, each reduced to the highest and lowest
  value in each of 4,000 time columns. On the sample the plot peaks at about
  675 MiB, and `ob-analytics process ... --gallery` finishes under a 3 GB cap.
- **Data problems reach a Python user** (#399). The package turns its loguru
  logger off, so these went unseen; each is now a `UserWarning`: Databento
  records dropped for no price or no side, Databento fills that do not
  account for all the printed trade volume, orders `set_order_types` cannot
  classify, Bitstamp duplicate cancellations, a LOBSTER run with no
  orderbook file, and a Parquet file with no schema version.
- **Plot warnings reach a Python user** (#510). Three plot warnings still went
  to the logger the package turns off. Each is now a `UserWarning`: a theme
  that a renderer cannot take, a hidden-liquidity overlay that fails and is
  left out of the gallery, and a book replay whose frame interval is widened
  to fit `max_frames`.
- **A run with no trades offers no trade metric** (#399).
  `available_concepts` listed VPIN, Kyle's λ, order flow imbalance and the
  cost metrics, which cannot be drawn, and `result.metrics()` raised.
  `result.metrics()`, the gallery and `plot_result` now use one test of
  whether a metric applies (`ob_analytics.metrics.skip_reason`; later
  replaced by `Needs.unmet` and `metrics.applicable_metrics`), and
  `result.plot("vpin")` on such a run says that it needs trades.
- **The Bitstamp-format loader numbers events in time order** (#456). It
  numbered them by order id, so rows of two orders at one instant came in the
  order their ids sort. Bitstamp's ids rise with time; Independent Reserve's
  UUIDs do not, and the order of those rows then changed the rebuilt depth
  and the icebergs found (the bundled sample with its ids
  hashed lost one of its two icebergs). Rows of different orders at one
  instant now follow the venue's `sequence` when the file has one, then
  their file order. Each order's own rows are unchanged.
- **`detect_icebergs` no longer stops on UUID order ids** (#314). On an
  Independent Reserve capture, a refill made `detect_icebergs` raise
  `ValueError`, and the gallery left out its hidden-liquidity overlay. The
  slices now keep each order `id` as the feed writes it.
- **`detect_icebergs` reads a result in display units** (#510). On a result
  from `display_result`, whose sizes are floats, it raised `TypeError` when it
  cast the slice sizes to integers. The gallery then left out its
  hidden-liquidity overlay without a word; the new plot warning showed it.
  Float sizes now stay floats.
- **The Bokeh depth heatmap draws the hidden-liquidity overlay** (#410).
  With `backend="bokeh"`, the iceberg chains and refill markers and the
  trades against hidden orders were left out without a word. Bokeh now draws
  them as Matplotlib and Plotly do.
- **`BitstampWriter` keeps a capture's `origin` and `sequence` columns**
  (#401). It wrote only the order columns, so a capture read, run and written
  again lost which part of the capture wrote each row, and the clock checks
  then counted the opening book's rows. `DepthCsvWriter` keeps `sequence` too,
  as it already kept `origin`. The capture's file names and columns are now
  in `ob_analytics.capture_files`, which the capture, the crash repair, the
  readers and both writers share.
- **A wheel holds only the package** (#415). The wheel and sdist `include`
  patterns now start with `/`, so hatchling no longer packs an
  `ob_analytics` folder found below the root, such as one in an agent
  worktree, and they leave out hidden files and `__pycache__`. A wheel built
  from a checkout with agent worktrees under `.claude/` held 45 MB of them;
  `.claude/` is now ignored by git too. CI fails when a wheel holds a file
  outside `ob_analytics/` and its metadata, or a hidden file or cache inside
  the package (`scripts/check_wheel_contents.py`).
- **CI lints and type-checks `scripts/`** (#415), as the pre-commit `ty`
  hook now does too, and the scripts pass. `build_gallery.py`,
  `build_tutorial.py`, `check_links.py` and `smoke_wheel.py` read their
  arguments with `argparse`, so `--help` prints usage instead of running the
  script; `build_gallery.py` takes `--output`. Ruff now checks for broad
  `except Exception`, `except: pass` and `exec` (`BLE001`, `S110`, `S102`),
  so each `noqa` comment for those rules marks a reviewed case and a new one
  fails the lint. A registry's `in` check now catches only the `TypeError`
  of an unhashable key.

- **Every reader refuses a bad file with `ConfigError`** (#418). The
  Bitstamp, LOBSTER, `depth_csv`, DBN and Parquet readers and
  `read_manifest` returned a frame built from some bad files, or raised an
  error from pandas, pyarrow, databento or `json`. Each now raises
  `ConfigError` when a file is not text, is not laid out as its format says,
  ends part way through a row or record, or has a required cell that is
  empty or holds something other than a number, a time, a side or an action
  where one belongs. Some of these the readers used to take: a LOBSTER row
  with an unknown event type was left out, a Bitstamp order with no time read
  as `NaT`, a trade side that was not `buy` or `sell` read as unknown, and a
  DBN file cut inside a record gave the records before the cut. An empty
  side, venue time or Bitstamp trade order id is still allowed, and an empty
  `trades.csv` reads as no trades.

- **A Bitstamp order message that cannot be parsed ends the segment.** The
  Bitstamp capture left such a message out and carried on with a book that
  no longer matched the venue's, as cryptofeed did before #398. A snapshot
  row or live order event it cannot parse, or one with an unknown
  `order_type`, now raises `UnmappedMessageError`, so the segment ends and
  the next one starts from a fresh snapshot. A trade it cannot parse is still
  left out and counted in `dropped`. `UnmappedMessageError` moved to
  `ob_analytics.live`, so a plug-in L3 source can raise it too.

- **A segment that closes by itself after a second signal has no error.**
  When a second Ctrl-C or SIGTERM arrived just as a segment was finishing on
  its own, the manifest still said a second signal had stopped it, and
  `capture_errors` failed. A segment that is late to stop after the time
  limit is still recorded as such.

- **Reading a `.dbn.zst` file closes it on Python 3.14** (#416). From 3.14
  databento decompresses with the standard library, whose reader leaves the
  file it wraps open, so `read_mbo_frame` leaked one file handle per
  compressed file. It now closes the file itself.

- **The gallery page is written as UTF-8 on every platform** (#416). The page
  declares UTF-8, but it was written in the locale's encoding, so on Windows
  a non-ASCII title could show wrongly or fail to write.

- **Live capture reports what it lost, and stops on a second signal**
  (#398).
  - ccxt and cryptofeed counted lost messages as `errors`, but the manifest
    and `audit` read `dropped`, so `dropped_messages` passed a capture that
    lost frames. cryptofeed now counts them in `dropped`, as Bitstamp does.
    ccxt's `errors` only counted the error that ends the stream, which is
    already `capture_error`, so it is gone, and the runner no longer adds a
    stream error to `errors`.
  - `audit` has a new `capture_errors` warning for a segment that ended on
    an error or was slow to stop, and runs `dropped_messages` and `capture_errors` on a single
    capture from its `meta.json` too.
  - A source whose `diagnostics()` raises lost its counters with only a
    debug message. The capture now warns and records `diagnostics_error` in
    `meta.json` and the manifest, and `dropped_messages` fails, since the
    count is not known. `audit` also warns, not only logs at debug level,
    when it cannot read the sequence kind a capture's source declares.
  - A cryptofeed source with no venue said L2 but declared an L3 feed type
    and trade attribution. All three now say L2 until the venue is known.
  - An L3 cryptofeed message that cannot be mapped ends the segment, as in
    ccxt, so the next segment starts from a new opening book. Before, the
    message was left out and the capture went on with a wrong book.
  - A second SIGINT or SIGTERM stops a capture at once: a segment still
    closing is cancelled and closed from its files. Every file is closed
    even when one fails to flush (recorded as `capture_error` with the phase
    `close`), and `meta.json` is written last. The row counts in `meta.json`
    also survive a cancelled segment.

- **A Databento file with records after an unrepaired gap warns, and `audit`
  says so.** Databento marks the records after a gap it could not repair with
  `F_MAYBE_BAD_BOOK`. The loader counted them in a loguru message, which the
  package switches off, so a user never saw it and `audit` passed the file.
  The loader now calls `warnings.warn`, keeps the count as
  `DatabentoLoader.maybe_bad_book_records` and on the events' `attrs` (under
  `schemas.MAYBE_BAD_BOOK_ATTR`), and `data_quality_summary` reports it as
  `maybe_bad_book_records`, with a **records after a gap** line and a
  `maybe_bad_book` warning when it is above zero. A source whose feed has no
  such flag shows the check as `not checked` (#389).

- **"What each feed shows" says why Kraken book drift is not noticed**
  (#391). Kraken sends a checksum of its book, but the checks in ccxt and
  cryptofeed are both off by default, and the package turns on neither.
  Kraken sends no sequence number, so the only sign of drift is a crossed
  book, which the `crossed_book` check reports.

- **A source keeps nothing from a run, and `run(ctx=...)` reaches the
  loader** (#348). `LobsterSource` and `DatabentoSource` kept the last loader
  they built, and LOBSTER read its depth from that loader's orderbook file.
  With one `LobsterSource()` serving two pipelines, a run near $100 came out
  with a best bid of 150.0, from the other run's file. The loader and trade
  source were built when the pipeline was, so a `trading_date`, `symbol` or
  `venue` given to `run(ctx=...)` was dropped, and the LOBSTER how-to's
  `Pipeline(source=LobsterSource()).run(path, ctx=ctx)` raised
  `trading_date is required`. Both are now built for each run, from that
  run's context. A `LobsterLoader` built by hand read prices 10,000 times too
  large (100000000 ticks for $100.00); it now reads the prices and sizes a
  pipeline run reads.

- **The L2 book snapshot and depth chart read the depth table** (#344). Both
  faces of the gallery's `book_snapshot` and `depth_chart` were built from
  `order_book(events)`, the book rebuilt from the per-order events. The L2
  face is now built from the depth table with `price_level_snapshots`, as the
  L2 book replay already was, and only the L3 face reads the per-order book.
  On a LOBSTER file with few levels the per-order book keeps orders the file
  lost sight of and is crossed: on the 10-level AAPL sample of 21 June 2012
  the L2 snapshot showed a best bid of 587.85 over a best ask of 582.39, and
  now shows 582.28 and 582.39, as the orderbook file does. On a diff feed
  such as Bitstamp, the L2 face now leaves out a stale crossed level, as the
  depth summary does.
- **A LOBSTER run warns when the book rebuilt from its message file is
  crossed** (#344). A message file holds only the events inside the requested
  price levels, so an order cancelled or filled outside them keeps resting in
  that book. When it is crossed for more than 0.05% of the session time,
  `LobsterSource` warns with `warnings.warn` and gives the share and the
  cause. The 10-level AAPL sample is crossed 99.2% of the time and warns; the
  50-level sample is never crossed and does not. The depth table, read from
  the orderbook file, is not affected, so the `crossed_book` check of `audit`
  does not count this crossing; `audit` reports it separately as
  `per_order_crossed_pct`. Without an orderbook file the depth table is
  rebuilt from the same messages, and the warning says so. The LOBSTER how-to
  and "What each feed shows" now state the limit: the per-order views are
  complete only when the requested levels cover every price an order reaches.
- **The matplotlib OFI horizon face no longer crashes** (#349). Its time axis
  came only from the filled bands, so a grid of zeros drew none and saving
  failed with `RuntimeError: ... raster overflow`; one non-zero value widened
  the axis to about four years. The axis now spans the grid's own times (one
  second each side when the grid has one step), and an all-missing grid shows
  the "no data" title.
- **`process` and `audit` build their pipeline in one place** (#349). The two
  copies had drifted: `process` printed a literal `%s` instead of the source
  name when `--trading-date` was missing, and `capture` printed `%r` instead of
  the source name for an offline-only source. Both messages now name the
  source.
- **A quote that cannot be read as a price gives no mid anywhere** (#355).
  `depth.readable_quotes` decides when a quote can be read: both sides are
  above zero and the bid is not above the ask. Some readers still used their
  own test or none. `micro_price`, and so the `micro_price` column of
  `depth_signals` (later renamed `book_signals`), gave `0` for a quote with an
  empty side, and the
  `mid_price` column gave a mid halfway to zero. The price view and the book
  signals face drew those mids, and the trade tape hung its stems off them.
  Now each of these is `NaN` (no line is drawn) for a quote with an empty
  side or a crossed book, and the trade tape takes its mid from the nearest
  quote that can be read. A locked book (bid equal to ask) is still read. The
  imbalance columns are unchanged, since all the volume on one side is a true
  imbalance. The Level 1 quote table reads an empty side with the same test,
  and blanks only the empty side. On the bundled Bitstamp sample 16 of the
  313,561 depth summary rows cannot be read; the transaction-cost numbers are
  unchanged.

- **The Bitstamp-format loader puts an order's rows in time order** (#354).
  It put the `created` row first and the rest by size, largest first, which
  assumed an order's size only falls. Some captures in this format raise an
  order's size, so the rows came out of order and the fills were wrong: an
  order of 5 lots that fell to 3 and then rose to 8 showed its 8 before its 3.
  The loader now keeps the `created` row first and puts the rest in order by
  `timestamp`. Rows that share an instant follow the file's `sequence` column
  when it has one; a `deleted` row then goes last, and the rest keep their
  order in the file. A row with no sequence number, such as a fill a
  cryptofeed capture took from the trade tape, keeps its place after the row
  before it in the file. `fill` is still taken only from drops in size, so a rise has `fill` 0. The bundled Bitstamp
  sample gives the same events, trades, `depth` and `depth_summary` as before.

- **The depth summary keeps crossed price levels** (#343). When a new quote
  crossed a level on the other side, `PriceLevelBook` deleted that level for
  good, so the depth summary lost it for the rest of the run while the depth
  table kept it. It now keeps every level, as the depth table does, and leaves
  crossed levels out only of the touch it reports, by the rule of
  `order_book(..., uncross=True)`: the level updated less recently is left
  out until the newer quote leaves. A locked touch is uncrossed the same way.
  `PriceLevelBook.quoted_bids()` and `quoted_asks()` give the levels the touch
  is read from; the depth summary, `price_level_snapshots` and `LobsterWriter`
  read them. On the bundled Bitstamp sample the summary's touch now matches
  `order_book(uncross=True)` at 299 of 300 sampled instants on each side
  (241 and 165 before), no row is locked (53,498 before), `hidden_trades`
  flags 0 trades where it flagged 29 that all had a visible maker, and 48
  trades have a negative effective spread (73 before). A matched book
  (LOBSTER, Databento) is never crossed and does not change. `depth_metrics`
  is also faster: 9.35 s against 11.44 s on the sample.

- **The empty `events` and `trades` tables have a loader's dtypes** (#351).
  The empty `events` table of an L2 run had `volume` and `fill` as `float64`
  and `direction`, `action` and `type` as `object`, so `save_data` wrote
  `double` size columns for every L2 run, and `pd.concat` of an L3 and an L2
  run's events turned every L3 size into a float. The empty `trades` table,
  which a trade reader returns for a capture with no trades, had every column
  as `object`. Both now match the maps.
- **The Databento loader writes one row per kind of change** (#353). A cancel
  or modify that follows a fill and leaves the order resting can also take off
  more than the fill, move the order, or make it bigger. The loader wrote that
  as one `changed` row that was both an execution and a reduction, which the
  schema does not allow, so the depth took off only the fill and kept the rest
  on the level. On an order of 8, `F 3` then `C 5` left 2 lots on the level
  after the order had gone. The loader now writes two rows for such a record:
  one with the fill and the size left after it, at the price where the order
  rests, then one with no fill and the record's own price and size. Both share
  the record's `original_number`, and the trade names the first as its maker.
  The warning that a modify with a fill left the depth off is gone, since the
  depth now follows it. A cancel that takes off less than the fill charged to
  it, or a fill larger than the order had resting, is warned about; the book
  keeps the size the cancel or modify leaves, and an oversized fill is capped
  on the execution row.
- **`read_mbo_frame` closes the DBN file it opens** (#353). A store the caller
  opened is left open. The `run_windows` docstring no longer mentions the
  removed warning.

- **Every rebuild puts an order at one price** (#342). An order rests at the
  price of its `created` row, and after that only a `changed` row with no
  fill moves it. The depth table followed this rule, but the per-order book
  (`order_book`) and the queue tables put an order at the price of its latest
  row. Bitstamp reports a taker's fill at the price it traded at, so an order
  that crossed and then rested showed at one price on the L2 faces and at
  another on the L3 faces. The rule is now worked out in one place,
  `_engine_frames.resting_price`, and `order_book`, `queue_positions`,
  `queue_age_grid`, `price_level_volume`, the windowed run's carry and
  `DatabentoWriter` all read it. An id that is cancelled and placed again now
  rests at its new price in every rebuild; the depth table kept it at its
  first price. A `changed` row with no fill and a new price (a Databento
  modify) now moves the order to the back of its new queue in
  `queue_positions` and `queue_age_grid`, as it already moved it in the depth
  table. `queue_positions` reports the move as a `deleted` row at the old
  price and a `created` row at the new one. `order_book`, `queue_positions`
  and `queue_age_grid` now need the `fill` column, and the two queue
  functions also need `type`: classify the events with `set_order_types`
  first.
- **The touch-queue faces leave market orders out** (#342). `queue_age_grid`
  and `queue_positions` kept market orders, which never rest. A Bitstamp taker
  is created at its limit and fills at other prices, so the grid added it and
  never removed it. On the bundled sample one such order was the
  `liquidity_at_touch` L3 bid queue from 02:36 to the end: the grid's touch
  queue differed from the book at 184 of 200 bid samples and 173 of 200 ask
  samples. It now matches the book at every sample. On the synthetic golden
  session, `queue_positions` loses the 251 rows of its 92 market orders and no
  other row changes.

- **A saved run reloads with its own units** (#346). `ob-analytics gallery` and
  `audit --from-parquet` rebuilt a saved run with the default lot size and
  price decimals, so a LOBSTER or Databento run (lot size 1) showed every size
  10^8 times too small, and a 0.001 tick was rounded to the cent. They now use
  `load_result`.
- **The L2 loaders warn about a size between two lots** (#346). Such a size is
  rounded to the nearest lot, which is not the venue's size; the warning names
  `lot_size`.
- **A large price or size on its grid is no longer read as off it** (#346).
  The grid test allowed a fixed 1e-6 of a step, but dividing a large value by
  a small step misses a whole number by more: 1251.81488791 at a lot of 1e-8
  is 125181488790.99998 lots. The allowance now grows with the number of steps.
- **A size too large for `int64` lots is refused** (#346). Converting a size to
  lots wrapped a level above about 9.2e10 units (at the default lot of 1e-8) to
  a negative number, and the L2 loader then dropped the level. It now raises
  `ConfigError` that names `lot_size`.
- **Bar turnover and VWAP, and `trade_impacts`' VWAP, no longer wrap** (#346).
  Price in ticks times size in lots passed `int64` on a busy day: four trades
  of 4,000 BTC at 78,000.00 gave a negative turnover and VWAP. They are
  computed as floats, as `amihud` already was.

- **Every Bitstamp trade finds its taker** (#352). An instant order bought by
  quote amount is created with size 0 and then shows 0 or one lot, never what
  it bought. The trade reader matched a trade to a row only by its fill size,
  so these trades had no taker and their orders were classed `unknown`. When
  no row shows the trade's size and the taker is an order created with size
  0, the reader now takes that order's `deleted` row, else its latest row.
  Every other trade is still matched on size only: an order with no row of the
  trade's size has lost a message, and the trade stays unmatched so
  `unmatched_trades` reports it. On the bundled sample all 284 takers resolve
  (282 before), and orders 2002354918830080 and 2002351232385027 are classed
  `market`. As market orders they no longer rest in the price-level rebuild,
  so `depth` and `depth_summary` lose their 4 rows (313,565 to 313,561),
  including the one row whose best bid was a single lot from one of them.

- **A trade is read against the quote it arrived into, everywhere** (#345).
  Lee–Ready read the quote stamped at the trade's own instant. On a feed whose
  trades and book events share one clock (LOBSTER, Databento) that quote is
  the book after the trade took the touch, which pulls the mid toward the
  trade price and flips signs. With quotes 99/101, then 99/104 at the trade's
  instant, an unlabelled buy at 101 was labelled `sell`, and
  `transaction_costs` then gave it an effective spread of -2.0. It is now a
  `buy` at +2.0. Lee–Ready, `transaction_costs`, `hidden_trades`,
  `order_aggressiveness` and the windowed run all use one rule,
  `trade_sign.quote_before`: the last quote strictly before the row, in event
  order. On a LOBSTER AAPL hour (30 levels), Lee–Ready now agrees with the
  feed's own side on 95.9% of trades, against 85.2%; on the bundled Bitstamp
  sample it is 72.9% against 73.2%. The pipeline's own tables do not change on
  the bundled Bitstamp sample or the synthetic session, where every trade is
  labelled by the venue.
- **`hidden_trades` reads the spread just before the maker's fill in event
  order** (#345). It read the spread before the fill's whole instant, so a
  visible order placed or filled earlier in that instant was missed. On the
  LOBSTER AAPL day (10 levels) it now flags 11,304 of the 11,332 executions
  against hidden orders, against 9,645, still with none that is not one. On
  the bundled Bitstamp sample it flags 29 trades, against 41: the 12 it drops
  each had a visible maker placed at the trade price earlier in the same
  instant.
- **One test of a quote that can be read** (#345). `prevailing_mid` and the
  effective spread kept a quote with an empty side, so a buy at the ask just
  after the bid side emptied cost 20,000 bps; it is now measured against the
  last quote with both sides. `depth.readable_quotes` (moved from
  `features`) is the one test: both sides above zero and the bid not above the
  ask. `prevailing_mid`, `mid_before`, `hidden_trades`, the feature table and
  the depth heatmap's spread line all use it.
- **The pipeline fills a missing trade direction by the same rule as the
  metrics** (#345). The pipeline and `resolve_direction` disagreed on which
  trades needed a direction (missing, against neither `buy` nor `sell`) and on
  the dtype (ordered against unordered). The pipeline now calls
  `resolve_direction(..., fallback=None)`, and both write the trades schema's
  ordered `buy`/`sell` categorical. A run with no quotes still leaves the
  unlabelled trades empty, now with a `UserWarning` rather than a log line.
- **LOBSTER depth is stamped with the right event after a cross trade or a
  halt** (#340). The orderbook file has a row for every message, type 6
  (cross trade) and type 7 (halt) included, but the events keep only types 1
  to 5. `lobster_depth_from_orderbook` paired the two by position, so after
  the first type 6 or 7 message every book state carried a later event's time
  and `event_id`, and the last states were lost. Each event now reads the
  orderbook row of its own message, named by `original_number`. A
  `LobsterSource` run raises `ConfigError` on an orderbook file with more or
  fewer rows than the message file, where before it logged a warning a
  Python user never saw. `lobster_depth_from_orderbook` called on its own
  checks the count only when given `message_rows`.
- **LOBSTER depth sizes are `int64` lots** (#340). Sizes read from the
  orderbook file were `float64` share counts, so `depth.volume` and every
  size column of `depth_summary` were floats, against the schema, and with a
  `lot_size` other than 1 they were in different units from the events. They
  are now converted with `lot_size`, as the message sizes are.
- **`LobsterWriter` writes the run's own book** (#340). The writer rebuilt the
  orderbook file from the events with rules of its own that only fitted frames
  read from LOBSTER. On a frame from any other source it raised `TypeError`
  (the missing `raw_event_type`), and without that column it wrote a book
  that differed from the run's depth. It now writes the book after each
  event from the `depth` table it is given, or from `price_level_volume`
  when there is none, through `PriceLevelBook`, the book the depth summary is
  built on. Reading the files back gives the run's book after every event:
  the depth summary read back equals the run's, as far as the written levels
  reach. Both files are written in time order, and an empty level's dummy
  price is no longer multiplied by the price divisor. The writer refuses,
  with `ConfigError`, a run with no events, repeated `event_id`s, events or
  depth in display units, and a `price_divisor` too coarse for the tick (with
  a cent tick, a divisor of 1 wrote 100.01 and 100.02 as the same price).
  Events with no `depth` table now need the `type` column that
  `set_order_types` adds, so events straight from `LobsterLoader.load` are
  refused: pass the run's `depth`, or run `set_order_types` first. Prices are encoded as exact
  integers, and a writer built with no config uses LOBSTER's own grid
  (`price_divisor=10_000`, whole shares) instead of the general defaults.
- **One rule for a `deleted` row, and the loaders and writer that broke it**
  (#341). The schema now says what a `deleted` row holds when its order also
  traded: `fill` is the executed part, `volume` the part removed without
  trading, and the two add up to what the order had resting. An order filled
  in full ends with `volume` 0. See "Volume and fill" in the schema page.
  - The Databento loader put the size in both columns, so an order filled in
    full came off its price level twice and other orders at that price lost
    their size from `depth` and `depth_summary`. Bids of 5 and 3 at 100.00,
    with the 5 filled, now leave 3 at 100.00, not 0. A cancel that asks to
    remove more than its order holds now removes only what the order holds.
  - `DatabentoWriter` is now the inverse of that rule. A `deleted` row is a
    `C` for everything the order had resting. It writes an `F` only for a fill
    the order took while resting. An order that took liquidity when it
    arrived is written from when it rests, as an `A` for the size it had
    left, or not at all if nothing was left. Pass `"trades"` with the events
    so the writer knows every fill an aggressor took; without them it knows
    only the `market` orders' fills. A synthetic session written to DBN and
    read back now has the same trades and the same final book; before, every
    trade came back twice and filled orders stayed resting. A size that is
    not a whole number of units now raises a `ValueError` instead of being
    rounded.
  - The Bitstamp loader now puts each order's `created` row first. It sorted
    an order's rows by size, so an instant order bought by quote amount,
    created with size 0, had its `created` row last and a phantom 1-lot fill.
    A rise in size is no longer read as a fill.
  - `price_level_volume` keeps `int64` sizes after a partial cancel. One
    LOBSTER type 2 or Databento partial `C` made the whole `depth.volume`
    column, and the `depth_summary` sizes, `float64`.
  - `price_level_volume` no longer hides a level the events overdraw. It
    clipped only the size it reported, so the level stayed short for the
    rest of the run: overdrawn by 5 and then given an order of 4, it read 0.
    It now holds the level's running total at zero, so the same level reads
    4, and it warns with the level and the first event. `audit` counts those
    rows as `negative_level` (a warning). The bundled sample, the toy
    session and a synthetic session have none.
- **The book replay keeps its click script in a notebook** (#121). IPython
  displayed a `BookReplayFigure` through Plotly's own renderer, which drops
  the script that makes trades clickable, and the tutorial build dropped the
  figure entirely. The figure now displays as HTML in a notebook, as
  documented.
- **Stale orders and crossing are measured correctly on display tables.**
  `display_result` converts sizes to base-asset floats. `price_level_volume`
  summed those floats, and a level whose last order left could keep a
  remainder such as `3e-17` in place of `0`. The level then stayed in the
  faithful book. On the bundled sample, 22,915 depth rows kept a remainder.
  `detect_stale_orders` reported a `touch_seconds` of `0.0` for the stale ask
  at 78,333, which holds the touch for 1,645.7 s, and `data_quality_summary`
  reported the book crossed 92.03% of the time against 91.61%.
  `price_level_volume` now sums float sizes that sit on a decimal grid as
  whole multiples of that grid, the way it sums integer lots, so the display
  tables give the same results as the pipeline's own tables. Float sizes on no
  decimal grid, such as a size worked out by float subtraction, are still
  summed as floats, and `price_level_volume` now warns when it does that.
- **The price-level depth is replayed in event order.** `price_level_volume`
  and `depth_metrics` sorted rows on the timestamp alone, so the rows of one
  instant were replayed bids first, then asks, by price, and a
  `depth_summary` row was not always the book after the event it names. On
  the bundled Bitstamp sample, for 44,043 of 156,719 new limit orders the last
  row before the order was replayed after it, so "the book before the order"
  already held the order. Both now use the order the per-order rebuild uses
  (`schemas.time_order_keys`: the timestamp, then `sequence`, `event_id` and
  `ingest_seq` where present). Each level's running total is also taken in
  that order, so every `depth` row holds the level's volume after its own
  event, and `depth` carries the `sequence` and `ingest_seq` columns over from
  the events when they have them. The book replay (`price_level_snapshots`)
  uses the same order, so its touch still equals the depth summary's. On the
  sample, the book at the end of an
  instant changes at 2,634 of 130,244 instants (the best bid or ask at 2,453),
  because removing crossed levels depends on the order rows arrive in, and
  `aggressiveness_bps` changes on 28,898 of 314,057 events. On a synthetic
  session, which is never crossed, every event's last `depth_summary` row now
  matches the per-order rebuild.
- **`aggressiveness_bps` is measured against the book at the order's own
  time.** `order_aggressiveness` found the book standing before each order by
  taking the `depth_summary` row with the next-lower `event_id`. That is only
  correct when event ids are in time order. The Bitstamp loader numbers events
  after sorting them by order id, so on Bitstamp that row could come from any
  time in the session. On the bundled sample, 51,805 of 156,718 new orders
  were measured against a book from after the order, and 7,399 against a book
  more than a minute away, up to 30 minutes. The lookup now uses the
  documented event order (`time_order_keys`): the last `depth_summary` row
  with an earlier `timestamp`, or with the same `timestamp` and a lower
  `event_id`. `aggressiveness_bps` changes on 45,087 of the sample's 314,057
  event rows (14.4%). Databento, LOBSTER and the synthetic generator number
  events in time order, so their values do not change.
- **`compute_vpin` refuses a bucket size in the wrong units.** Sizes are
  integer lots, so `bucket_volume=5.0` on the Bitstamp sample means 5e-8 BTC
  and asked for about 300 million buckets, enough to run the machine out of
  memory. `compute_vpin` and `bulk_volume_classification` now raise
  `ValueError` when a bucket would make more than `MAX_VOLUME_BUCKETS` (one
  million) buckets, and say which units `bucket_volume` is in. The how-to
  pages that passed `bucket_volume=5.0` now size the bucket from the trades.
- **Docs written before lots and UTC timestamps are corrected.** The schema
  page gives the current version, `4.0`. The step-by-step and synthetic-data
  pages say timestamps are tz-aware UTC. Tutorial chapter 3's LOBSTER round
  trip now passes `lot_size=1.0`; without it every size was written as a
  fraction of a lot, and the round trip read back no executed volume.
- **The tutorial pages show no warnings** (#120). Chapter 3 now reads its
  LOBSTER files back with the toy's tick size. With LOBSTER's one-cent
  default, $99 came back as 9900 ticks against the original 99, so the
  books before and after the round trip did not match. An empty book
  snapshot no longer draws an empty legend. The docs build now fails when a
  tutorial cell prints a warning or a figure fails to draw, and when a
  gallery recipe raises a warning.
- **An Independent Reserve capture no longer keeps orders cancelled before
  it started** (#315). cryptofeed takes the opening book from the venue's REST
  interface when the first stream message arrives. The venue serves that book
  from a cache, and its orders are older than its `CreatedTimestampUtc`, so the
  book could be a few seconds older than the stream. An order cancelled in
  between stayed in the book until the capture ended, and a trade at a price
  past it made the book crossed: 13 orders in a 12-minute capture, two of them
  at the best ask. The cryptofeed source now uses its own Independent Reserve
  feed, which fetches the book again, once a second, until it was created at
  least 3 s after the first message. The stream waits meanwhile and loses
  nothing. After 15 tries it uses the last book and logs a warning.
- **Coinbase captures through ccxt record the taker's side** (#308). Coinbase
  reports each trade with the side of the maker, and ccxt passes it on
  unchanged, so every Coinbase capture had its trade signs reversed, and so did
  order flow imbalance, VPIN and everything else built on them. The ccxt source
  now reverses the side for the `coinbase` venue, on both its websocket and
  REST trades, and records `trade_side_reversed` in `meta.json`. A Coinbase
  capture without that key was made before this change: reverse its signs.
  `coinbaseexchange` needs no change, because ccxt already reverses its side.
- **An Independent Reserve order no longer stays in the book after its cancel**
  (#313). Before 3.0, cryptofeed forgets an Independent Reserve order after its
  first change, even when the order still has size, and skips every later
  message for it. So the cancel after a partial fill never reached the
  capture, the order stayed in the book until the capture ended, and `audit`
  reported it as a stale resting order. The cryptofeed source now uses a
  subclass of cryptofeed's Independent Reserve feed that keeps the order while
  it rests. cryptofeed 3.0 fixes this too, but needs Python 3.13.
- **`audit` no longer stops on UUID order ids** (#311). A stale resting order
  from an Independent Reserve capture made `audit` raise `ValueError`.
  `StaleOrder.id` (later the `id` column of the `detect_stale_orders` frame)
  now holds the id as the feed writes it (`int | str`), and the
  text and JSON reports print it.
- **cryptofeed's Independent Reserve trades are linked to their orders**
  (#311). The trades now carry both order ids (`BidGuid` and `OfferGuid`) in
  `buy_order_id` and `sell_order_id`, and each fill is recorded from the trade,
  as on Bitstamp. On a per-change book, a fill that the trade and the book both
  report is recorded once, and a book message that repeats an order's size
  writes no row.
- **An Independent Reserve capture's `trades.csv` no longer holds other
  markets' trades** (#316). The venue sends a market's trade channel the
  trades of its other markets for the same coin, so a BTC-AUD capture also got
  BTC-NZD and BTC-SGD trades, priced in NZD and SGD. `audit` read them as
  trades through the book and reported resting orders as stale. The cryptofeed
  source now writes a trade to `trades.csv` only when it is for the capture's
  pair, and counts the others as `other_market_trades` in `meta.json`. The
  venue keeps one book for all its markets, so a trade left out still reports
  the fill of any order it names in the capture, at the order's price.
- **`audit` no longer reports lost messages on cryptofeed captures that lost
  none** (#309). On Bitfinex and Blockchain.com cryptofeed's sequence number
  counts every message on the connection, trades and heartbeats too, and on
  Independent Reserve cryptofeed passes on no change to an order it does not
  hold. So the book rows skip numbers, and `audit` reported each skip as a
  `sequence_gaps` error. The cryptofeed source now declares
  `sequence_kind = SequenceKind.MONOTONIC` and records it in `meta.json`, so
  `audit` checks only that the number never goes back. `meta.json` reports
  `sequence_out_of_order` in place of `sequence_gaps` and `sequence_missing`,
  so a long capture's manifest no longer counts the skips as dropped messages.
  A capture whose `meta.json` records no `sequence_kind`, such as one made
  before this change, is checked the way the source that made it declares now,
  not the way `--source` does.
- **A quiet book no longer gives a blank depth heatmap** (#303). The heatmap
  leaves out each price level that does not change in the window. When no
  level changed, as in a short capture of a quiet prediction market, that left
  out every level and drew blank axes, with only `Not enough data for any price
  level` in the log. Now the heatmap draws every level in that case, with a
  note under the title that no level changed. When the heatmap really is
  empty, the note says why: no depth data, no level between two named prices,
  no level in the chosen volume range, or no resting orders in the time
  window. All three backends put the note on its own line under the title and
  write it to the log. An empty heatmap still draws the midprice and trades. A
  spread or trades frame with no rows in the window no longer sets a NaN price
  range that left out every level. The gallery's depth-heatmap card names
  `plot_result(result, "depth_heatmap", show_all_depth=True)`, and the Kalshi
  and Polymarket how-tos describe the case. The matplotlib heatmap also no
  longer goes blank when one level has a single row in the window.

- **The gallery prepares each card's data once** (#303). The backend columns
  of a card now share one prepared payload, so the prepare step runs, and logs,
  once per card instead of once per backend.

- **The clock checks compare two real clocks, and run on L2** (#310). Where a
  venue sent no time, the cryptofeed and ccxt sources wrote the time they
  handled the message into `exchange_timestamp`, which is later than the
  receive time. On cryptofeed's Bitfinex and Blockchain.com books, and on the
  Independent Reserve opening book, `audit` then failed the capture on
  `exchange_time_after_receive`. Such rows now copy the receive time, as
  LOBSTER's one clock fills both columns. The new `Clocks` declaration
  (`BOTH`, `RECEIVE_ONLY` or `VENUE_ONLY`) says which clocks a source's rows
  carry. LOBSTER declares `VENUE_ONLY`. A live capture records `clocks` and
  `books_without_venue_time` in `meta.json`; read it with `recorded_clocks`
  *(later removed: read `read_record(path).clocks`)*.
  With one clock, `audit` does not run the two clock checks and says why. The
  L2 depth frame now keeps `exchange_timestamp` when `depth.csv` has it, so the
  clock checks run on L2 captures, which before were never checked.
  The clock checks leave out the opening book's rows (`origin` `snapshot`),
  whose clocks the capture may not have measured; the L2 depth frame now keeps
  `origin` for this.
- **A cryptofeed REST opening book replays before the message that changed
  it** (#310). On Binance and Independent Reserve, cryptofeed fetches the
  opening book while it handles the first live message, and hands the book
  over first with a later receipt time. On Binance (L2), replay applied the
  message and then the book's older size. On Independent Reserve (L3), with
  sequences tracked, the numbered message sorted before the book. The capture
  now holds a book with no delta until the next one arrives, and places it
  1 ms before a message received earlier. The message keeps its own receipt
  time, and the book's rows are marked as the opening book.
- **A Bitstamp capture no longer keeps trades from before its snapshot**
  (#301). It already skipped order messages from before the REST snapshot, but
  kept the trades from the same time. The orders those trades filled are not in
  the capture, so `audit` counted the trades as unmatched: up to 52% of a
  segment's trades with 30-second segments. The trades are now skipped and
  counted as `pre_snapshot_trades_skipped` in `meta.json`. At a roll, the
  previous segment already has these trades.
- **`raw.jsonl` no longer stops a cryptofeed capture of independent_reserve
  or blockchain.** cryptofeed reads these venues' date and time strings as
  `datetime`, `date` and `time` values, which `raw.jsonl` could not write, so
  every segment failed unless `--no-raw` was passed. They are now written as
  ISO 8601 strings. Any other value or dict key that JSON cannot hold is
  written as text (`str(value)`), and a frame JSON cannot hold at all, such as
  one that refers to itself, is skipped. Neither stops the capture. Each
  segment's `meta.json` names the types written as text (`raw_text_types`) and
  counts the skipped frames (`n_raw_frames_skipped`); the manifest adds up
  `raw_frames_skipped`, and the capture logs each kind of warning once.
- **A custom plot keeps working after it is added to the gallery** (#302).
  The "A new plot" guide registered a plot at `Level.L2`, then registered it
  again at `None` to put it in the gallery. After the second step,
  `plot("cumvol")` raised and told you to pass `Level.L3`, which was not
  registered. The guide now registers its example once, at `None`, draws the
  gallery on the one backend it registered, and shows how a plot drawn at a
  level goes into the gallery as a `PlotConcept`. A test runs the guide's plot
  section as written. See Changed for the rule that replaces the second
  registration.
- **A gallery card added the wrong way says how to fix it** (#312). A
  level-less plot added to `GalleryModel.concepts`, a plot drawn at a level
  added to `GalleryModel.analytics`, or a `PlotConcept` variant at a level no
  renderer is registered at, showed a bare "Not available", the same as a
  renderer that raised. The gallery now checks each card against the levels
  its renderers are registered at. When they disagree, the card says how the
  plot is registered and how to change the model, and the log has the same
  text once. A backend that cannot be loaded says so on its cards, and is
  tried once instead of once for each card. A backend with no renderer for a
  plot that other backends draw still shows a bare "Not available".
- **On Python 3.11, a capture stops each segment when asked** (#296). The
  live sources waited for messages with `asyncio.wait_for`, which on Python
  3.11 can drop a cancel that arrives with a message. A roll then left the old
  segment streaming next to the new one to the end of the capture, with no
  further rolls, and SIGTERM or Ctrl-C did nothing. The sources now use
  `asyncio.timeout`, and ruff bans `asyncio.wait_for` in this repository. The
  runner cancels a stream again while it keeps yielding items, so a plug-in
  source with the same pattern cannot block a stop; a stream that is closing
  its connection is left to finish. Python 3.12 and later were not affected.
- **A segment that does not stop cannot hold up the capture** (#296). A
  segment asked to stop has 20 seconds to close. After that it is cancelled
  and closed from its files, like a segment a crash left open. The manifest
  keeps why it was stopped and records the delay as its error, not as a gap.
  If closing its files fails, the error says so and the capture carries on.
  A segment covers the market only until it is asked to stop, and one asked
  to stop before its first live event covers nothing, so it no longer adds a
  second gap next to the real one.
  At the end of a capture all running segments are stopped together, so
  SIGTERM ends a capture in under a minute even when a source hangs.
- **`audit` no longer fails a complete Databento file** (#298). Databento
  numbers every message on the venue's channel, so the numbers in one
  instrument's events skip the other instruments' messages and the trade and
  fill records, which become trades. `audit` read every skip as a lost message
  and failed a sound file with a `sequence_gaps` error. `DatabentoSource` now
  declares `sequence_kind = SequenceKind.MONOTONIC`, so `audit` checks only
  that the numbers never go back. `audit` reads a source's declared
  `sequence_kind` when no capture `meta.json` records one; read it with the
  new `sequence_kind_of`. `recorded_sequence_kind` returns `None` when the
  capture records none, as `recorded_feed_type` does.
  *(Both `recorded_*` readers were later removed: read `read_record(path)`.)*

- **A Bitstamp L3 capture through cryptofeed passes `audit`** (#284).
  cryptofeed's Bitstamp L3 channel is `detail_order_book`: a picture of the top
  100 bids and top 100 asks about 10 times a second, not every order. Four
  defects followed from that:
  - An order that dropped past the 100th place was recorded as deleted, and
    as created again when it came back. It now stays tracked at its last size
    until the book shows its price again. This removes the duplicate created
    ids, and the clock errors the Bitstamp reader made from them.
  - Book rows carried the venue's time in both clock columns. `timestamp` is
    now the time the capture received the message, like the trades.
  - Trades dropped the maker and taker order ids that Bitstamp sends. They are
    now read from the raw message.
  - A fill showed only as a size change between two pictures, so a fully
    filled order read as cancelled. A trade that names a tracked order now
    reports its fill as it arrives, and a filled order is deleted at size 0,
    as the native Bitstamp feed reports it. A picture that shows an order gone
    before its trade arrives holds the delete for up to 2 seconds for it.

  On a 90-second capture, makers now link on 40 of 42 trades, up from 16. For
  analysis, the native `bitstamp` source still shows more: every order,
  takers included.

- **A capture that fails now exits non-zero and says why** (#283).
  `ob-analytics capture` used to exit 0 and write `"errors": 0` to
  `meta.json` when the stream raised, or when the source's optional extra was
  missing. A source is now checked before the capture starts: a missing
  extra, or an unknown ccxt or cryptofeed venue, stops the run with status 1
  and creates no output directory. An error in the snapshot, the stream or
  the shutdown events keeps the rows already written, is recorded in
  `meta.json` as `capture_error` and `capture_error_phase` and counted in
  `errors`, and makes the command exit 1. A source can take part in the early
  check by adding a `preflight()` method (`SupportsPreflight`).
- **A Binance capture no longer loses price levels near the top of the book**
  (#101). ccxt deletes the levels of a Binance book that fall past the depth
  it is given, and Binance sends a level again only when it changes. After
  the price moved away and back, the captured book had holes in its top 20
  levels. The ccxt source now asks for the whole Binance book (see #275
  below for what it does with that book) and never gives ccxt less than
  1,000 levels a side to track, so a level rarely falls out of what ccxt
  itself knows. ccxt's opening snapshot is now as deep as `--depth-limit`
  (never less than 1,000 levels), so a Binance capture can record up to the
  5,000 levels a side that Binance sends, about 1% from the price. A deeper
  `--depth-limit` is refused.
- **`audit` no longer fails every ccxt capture with missing sequence
  numbers** (#101). The ccxt `nonce` only rises: a Binance diff covers a range
  of update IDs, and ccxt can apply several diffs before it returns a book. A
  capture now records `"sequence_kind": "monotonic"` in `meta.json`, and
  `audit` then checks only that the number never goes back. Captures made
  before this change record no kind and are still read as contiguous.
- **ccxt book rows are stamped with the time they arrived** (#101). The
  `timestamp` of a ccxt `depth.csv` row was the venue's book time, while its
  trades used the receive time. ccxt stamps its first Binance book with its
  own snapshot's time and then applies older diffs, so sorting on that time
  swapped two updates and left a stale level: `audit` reported the book
  crossed for 90% of a session. `timestamp` is now the receive time, and the
  venue's time is kept in a new `exchange_timestamp` column.
- **A ccxt book that loses sync is fetched again** (#101). When ccxt finds a
  missing Binance diff it drops its book and raises an error, which used to
  end the book for the rest of the capture while trades went on. The capture
  now asks for the book again (up to 10 times) and counts it as
  `book_resyncs` in `meta.json`.
- **A venue that refuses your location gives a one-line error.** Binance
  answers HTTP 451 from some countries. `capture ccxt` now says so and names
  `--exchange binanceus` and `--market-data-mirror`, instead of printing a
  traceback.
- **A level that only left `--depth-limit`, not the book, is no longer
  recorded as cancelled** (#275). Every ccxt capture used to crop
  `depth.csv`/`raw.jsonl` to the top `--depth-limit` levels a side, so a
  level that was still resting just outside that crop read as a `0` row when
  the price moved, the same as a real cancel — 28% of the removals in a
  five-minute Binance BTC/USDT capture. The capture now records whatever
  ccxt reports, uncropped: Coinbase, Bitstamp and OKX ignore `--depth-limit`
  and always hand ccxt their whole book (over 20,000 levels a side on
  Coinbase); Binance and its family are asked for their whole book too (see
  #101 above). Kraken is unaffected, because it subscribes at exactly
  `--depth-limit` levels and drops a level from its own book once the price
  moves it out of that window — a `0` row there can still be either a real
  cancel or Kraken's own window exit, which is inherent to how Kraken
  reports its book. `docs/howto/ccxt.md` now says what a `0` row means, per
  venue.
- **`compute_vpin` now warns when its default bucket size is too big for the
  capture** (#274). The default `bucket_volume` (average daily volume ÷ 50)
  scales a short capture up to a full day, so the bundled sample fills only
  one bucket and the trailing `vpin_avg` never covers a full window. That was
  already recorded in `attrs["diagnostics"]`, easy to miss on a frame that
  otherwise looks fine — `compute_vpin` now also raises a `UserWarning` when
  there are fewer complete buckets than `n_buckets`, naming a smaller
  `bucket_volume` or `n_buckets` as the fix. The flow-toxicity how-to gains a
  short-captures section with a working example on the sample.

- **The VPIN chart draws an empty panel when no bucket is complete.** A
  capture with less volume than one bucket gives `compute_vpin` zero rows, and
  `plot("vpin", ...)` then raised: a `TypeError` with matplotlib, a `KeyError`
  with both backends when the frame had no columns. Both backends now draw the
  axes with "(no complete buckets)" in the title. `compute_vpin` now returns
  its usual columns and dtypes when it has no rows, where before it returned a
  frame with no columns (or, with `sign_method="bvc"`, columns of object
  dtype).
- **A price-level file no longer has its prices rounded to the tick size.**
  `L2DepthLoader` and `L2TradeReader` (later renamed `DepthCsvLoader` and
  `DepthCsvTradeReader`) converted each price to the nearest
  whole number of ticks, so a price finer than `tick_size` moved without a
  warning: a Kalshi price of 0.036 loaded as 0.04 at the default 0.01 tick,
  and the most traded Kalshi markets quote in tenths of a cent. Both now raise
  `ConfigError` when a price is not a whole number of ticks, and say which
  tick size to set. A ccxt capture records its market's tick size in
  `meta.json`, and `ob-analytics process` and `ob-analytics audit` read it
  from there (`recorded_tick_size`), so a CLI replay needs no extra option.
  *(`recorded_tick_size` was later removed: read
  `read_record(path).tick_size`.)*

- **A streamed ccxt capture no longer writes a trade twice.** ccxt's
  Polymarket websocket handed back a trade it had already delivered, together
  with the next new one, and only a polled capture skipped repeats. Every ccxt
  capture now skips a trade identical to one it has written: same id, time,
  price, size and side. Two fills that share a Polymarket id (the settling
  transaction) are both kept. `meta.json` counts the skipped repeats in
  `duplicate_trades`.

- **A polled ccxt capture no longer records trades from before it started.**
  On a venue without websockets, the first poll of the trade tape returns the
  venue's recent history, which on Kalshi reached back nine hours. Those trades
  were written with the capture's receive time, as if they had just happened.
  The capture now drops trades older than its opening book.

- **A Bitstamp capture no longer starts from a snapshot older than its stream**
  (#237). The capturer subscribes to the WebSocket, then fetches the REST book.
  It assumed the stream already covered the moment the book describes, but it
  often does not: in a live test the first order message came 0.7 s after the
  snapshot's `microtimestamp`, and the bundled sample shows the same 0.74 s gap.
  An order deleted in that gap stayed in the capture until the synthetic
  `deleted` at shutdown. In the bundled sample, one such ask was the best ask for
  89% of the session.

  The capturer now fetches the book again, a second apart and up to 10 times,
  until some buffered order message is at or before the snapshot's
  `microtimestamp`. `meta.json` gains `snapshot_fetches` and
  `snapshot_overlap`. In the live test, the second fetch no longer listed any
  of the 15 orders that were gone. Eight of those were orders that trades
  printed through.

- **A price level now empties when the order resting on it goes away.**
  `price_level_volume` added an order's volume at the price on its `created`
  row and subtracted it at the price on whichever later row removed it. Those
  two prices are not always the same: Bitstamp reports a `deleted` carrying a
  price the order never rested at for 1.3% of orders, and the subtraction then
  landed on a level the volume was never added to, leaving the created level
  holding it for the rest of the session. Every later row now subtracts at the
  order's created price, so `+v` and `-v` always cancel on one level.

  On the bundled Bitstamp sample this removed 104 price levels holding 29.95
  BTC that no order was resting on. They were the reported touch on both sides
  — best bid $78,495.00 against a real best bid of $78,350.00, and best ask
  $78,324.00 against a real best ask of $78,333.00 — so `best_bid_price` moves
  on 35.7% of `depth_summary` rows and `best_ask_vol` on 68.9%. The per-order
  rebuild (`engine.book_state`, later renamed `engine.order_book`) tracks
  orders by id and never had this problem;
  the two rebuilds now agree on how long that book is crossed.

- **`aggressiveness_bps` is NaN, not an infinity, against a zero touch.** The
  depth engine reports a zero price for an empty side, and the Bitstamp sample
  also carries orders priced at zero (`audit` reports these as
  `nonpositive_price`). Dividing by that produced a signed infinity that
  travelled through every downstream mean. A distance from a price that is not
  tradeable has no value, so it is now NaN.

- **Order lifecycles read every filled order as cancelled when sizes were
  floats** (#226 regression). `order_lifecycles` summed each order's fills and
  cast the total to `int64`. On integer lots that is exact, but the function
  also accepts base-asset floats, and it is handed them on every gallery run:
  `display_result` converts a whole result to display units before any face
  builds. Base-asset sizes are mostly below 1, so a 0.121 BTC fill truncated to
  `0`, the order read as never executed, and the three lifecycle-derived L3
  faces — **Order Activity**, **Order Outcome** and **Queue Position** — drew a
  book of nothing but cancellations. On the bundled Bitstamp sample the Order
  Activity face lost 224 of its 226 filled spans. The sum now keeps the units it
  was given, integer lots summing exactly and base-asset floats with the
  compensation that was dropped as part of #226.

  LOBSTER was never affected: its lot size is 1, so a truncated size equals the
  size. Every LOBSTER face is pixel-identical across the change.

- **LOBSTER's `fill` column was `float64`, not integer lots** (#226). A `0.0`
  literal in the expression that built it widened the whole column, so a
  schema-4.0 LOBSTER run wrote base-asset-looking floats that were really lot
  counts. Nothing raised; the values only differ from the correct ones once the
  lot size is not 1.

---

## [0.1.0] - 2026-07-01

First public release (PyPI). The Python port of the R
[obAnalytics](https://cran.r-project.org/package=obAnalytics) package, reworked
into a pipeline API with pluggable formats, flow-toxicity metrics, L2/L3
visualization, and Matplotlib/Plotly backends — plus the packaging,
documentation, and distribution that make it installable. The sections below also
record how the API was deliberately de-bloated and unified during the port (the
pipeline's numeric output is unchanged — the regression fingerprints pass; only
the *shape* of the public API moved). See
[Extending ob-analytics](https://github.com/mczielinski/ob-analytics/blob/main/docs/extending.md).

### Packaging & distribution

- The bundled Bitstamp sample ships gzip-compressed (`orders.csv.gz`,
  ~23 MB → ~2.9 MB installed); `sample_csv_path()` returns the `.gz` path, read
  transparently by pandas. No API change.
- Published documentation site (GitHub Pages), `CITATION.cff`, an explicit
  GPL-2.0-or-later license section, and a "Scale envelope" doc.
- PyPI release workflow (`release.yml`, trusted publishing), package classifiers
  and project URLs, and `ob_analytics.__version__`.
- Fixed quickstart and API-reference documentation drift.

### Breaking

- **Pydantic models removed.** `ob_analytics.models` (`OrderEvent`, `Trade`,
  `DepthLevel`, `OrderBookSnapshot`) deleted; the data contract is now
  column-list constants + `validate_events_df` / `validate_trades_df` /
  `validate_depth_df` in `ob_analytics.schemas`.
- **`metrics/` package removed.** `ToxicityMetric`, `Vpin`, `Ofi`,
  `KyleLambda`, `register_metric`, and `list_metrics` are gone. Call
  `compute_vpin`, `compute_kyle_lambda`, and `order_flow_imbalance` on
  `result.trades` directly.
- **`Pipeline(metrics=...)` removed.** Metrics are no longer a pipeline stage —
  compute them after the run.
- **`PipelineConfig.vpin_bucket_volume` removed** — pass `bucket_volume=` to
  `compute_vpin`.
- **`PipelineResult` slimmed** to exactly `events`, `trades`, `depth`,
  `depth_summary`, and `config`. The `vpin`, `ofi`, `metrics`, `metadata`, and
  `extras` attributes are gone.
- **The thirteen `plot_*` wrappers removed** → one
  `plot(name, *, backend="matplotlib", ax=None, **data)` dispatcher keyed by
  `(plot_name, backend)`; renderers self-register into `RENDERERS`.
- **Global theme state removed.** `set_plot_theme` / `get_plot_theme` /
  `_current_theme` deleted; pass `theme=PlotTheme(...)` to `plot()`.
- **Exception hierarchy collapsed** to `ObAnalyticsError` + `ConfigError`.
  `InvalidDataError`, `MatchingError`, `InsufficientDataError`, and
  `ConfigurationError` are removed.
- **Top-level `__all__` trimmed** to ~22 orchestration names. Low-level helpers
  now import from their submodules — `ob_analytics.bitstamp`,
  `ob_analytics.lobster`, `ob_analytics.analytics`, `ob_analytics.depth`,
  `ob_analytics.data`, `ob_analytics.visualization`, `ob_analytics.flow_toxicity`.
- **`Format` is now a `typing.Protocol`** — there is no base class to inherit;
  any conforming object is recognised structurally.
- **Low-level helpers no longer re-exported from the package root** (e.g.
  `depth_metrics` is now `from ob_analytics.depth import depth_metrics`).
- **`RunContext.extras` and `Format.collect_extras` removed.** LOBSTER trading
  halts are read from `LobsterLoader.trading_halts` and composed into the
  gallery via `extra_panels=`.
- **`DepthMetricsEngine.update()` removed** → the public hot-path method is
  `update_side(price, volume, side, out)`.

### Added

- **`ob_analytics.schemas`** — the single data contract: column-list constants
  (`EVENT_COLUMNS`, `TRADE_COLUMNS`, `DEPTH_COLUMNS`) plus the `validate_*`
  functions, run at the pipeline's Protocol boundaries. Replaces the Pydantic
  model layer.
- **One generic `Registry[K, V]`** (`ob_analytics._registry`) backs the format,
  writer, capturer, and renderer registries. Register through the public
  helpers `register_format`, `register_writer`, `register_capturer`, and
  `RENDERERS.register` / `register_plot_backend`.
- **Unified `plot()` dispatcher** + `RENDERERS` registry keyed by
  `(plot_name, backend)`, so new plots and backends plug in without a wrapper
  function. The HTML gallery composes custom panels via `extra_panels=`.
- **`ob_analytics.live`** — optional sub-package for live order-book capture:
  the `LiveCapturer` protocol (with an optional `SupportsDiagnostics`
  capability), `CaptureConfig`, `CaptureResult`, `CaptureSink`, and a generic
  asyncio runner. Capture output drops straight into the pipeline (`orders.csv`
  schema unchanged). Install with `pip install "ob-analytics[live]"`.
- **`ob-analytics capture <venue>`** CLI verb with a built-in `bitstamp`
  capturer (`ob_analytics/live/bitstamp.py`); `--list` shows registered
  capturers. `scripts/collect_bitstamp_btcusd.py` is now a thin wrapper around
  it.
- **`TradeSource` protocol** and **`BitstampTradeReader`** — read an
  authoritative companion `trades.csv` and join it to events via the `fill`
  column.
- **`RunContext`** dataclass (`ob_analytics.protocols`, re-exported at the top
  level) for per-run parameters such as LOBSTER `trading_date` that don't
  belong on long-lived `Format` instances.
- **Docs** — `docs/extending.md` (add a data source / writer / plot / metric /
  capturer).
- **Tests** — `test_bitstamp.py`, `test_cli.py` (subprocess smoke tests for all
  CLI subcommands), `test_exceptions.py`, `test_data_registry.py`, a regression
  snapshot suite pinning demo Parquet hashes + the Kyle-λ baseline, and
  `ob_analytics/__main__.py` (`python -m ob_analytics`).

### Changed

- **Bundled sample** — `ob_analytics/_sample_data/` now ships `orders.csv` and
  `trades.csv` from a modern BTC/USD live capture (replaces the legacy 2015
  orders-only slice).
- **Demos consolidated** into `ob_analytics._demos`; `scripts/bitstamp_demo.py`,
  `scripts/lobster_demo.py`, and the `bitstamp-demo` / `lobster-demo` CLI
  subcommands are now thin argparse wrappers. Behaviour unchanged.
- **Performance** — the LOBSTER book is maintained as a `SortedDict` (no
  per-event re-sort), Bitstamp trade→event resolution is indexed, LOBSTER depth
  uses a single strategy, the Plotly import is memoised, and depth metrics sum
  active levels into bps bins. Numeric output is unchanged (pinned by the
  regression snapshots).
- `compute_kyle_lambda` computes its OLS via `np.linalg.lstsq` (was hand-rolled;
  agrees with the prior implementation to `rtol=1e-10`).
- **Internal modules reorganized** (renames from the 0.x line): e.g.
  `event_processing.py` → `bitstamp.py`, validation/time helpers → `_utils.py`,
  and the visualization modules split into a `visualization/` subpackage.
- Type checking is Astral's `ty` (not mypy); lint and format are Ruff.

### Removed

- **`pacman` order type.** A legacy artifact of the 2015 Bitstamp HTTP API,
  where a single `order_id` could appear at multiple prices over its lifetime.
  Modern Bitstamp WS v2 and LOBSTER do not produce this pattern (price-modifies
  become cancel + new id). The `type` Categorical no longer includes
  `"pacman"`, the set-subtraction classification path is gone, and
  `LobsterLoader` no longer renumbers hidden-execution ids (raw type 5 now
  retains the native LOBSTER `id=0`).
- **Bitstamp trade inference.** A companion `trades.csv` next to `orders.csv` is
  now required. Removed: Needleman–Wunsch matching, `BitstampMatcher`,
  `BitstampTradeInferrer`, the `MatchingEngine` / `TradeInferrer` protocols,
  `NeedlemanWunschMatcher`, and the `match_cutoff_ms` / `price_jump_threshold`
  fields on `PipelineConfig`.
- **Zombie detection** — `get_zombie_ids` and the `zombie_offset_seconds` /
  `skip_zombie_detection` config fields.
- **LOBSTER `LobsterMatcher`** — removed; `LobsterTradeInferrer` renamed to
  `LobsterTradeReader` with `load(events, source)`.
- Legacy Bitstamp-only wrappers `load_event_data`, `event_match`,
  `match_trades`, `process_data`, and `plot_price_levels_faster`.
- 12 unused runtime dependencies (scikit-learn, scipy, jupyter, bokeh, …) and
  stale dev dependencies (black, flake8 + plugins, darglint).

### Fixed

- `depth_metrics` no longer overflows for prices > $9,999.99 — dynamic
  `dict[int, int]` state replaces the fixed array.
- `best_bid` / `best_ask` are tracked correctly from the first event (were
  initialised with dataset-wide max/min).
- `datetime_to_epoch` uses `.astype("int64")` instead of the deprecated
  `.view("int64")`.
- All `print()` replaced with `loguru` logging; all bare `assert` statements
  replaced with raised exceptions; `plt.show()` removed from plot functions
  (callers control display).
