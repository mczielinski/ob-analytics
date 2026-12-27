---
title: Home
---

# ob-analytics

**Limit order book analytics and visualization for Python.**

Load order events, attach the venue's trades, classify order types, compute
depth metrics, and visualize market microstructure. It reads Bitstamp CSV,
[LOBSTER](https://lobsterdata.com/) message and orderbook files, Databento
market-by-order (DBN) files, and price-level (L2) depth CSV. It can also
capture live data from Bitstamp, Kalshi, Kraken, any venue that
[CCXT](https://github.com/ccxt/ccxt) supports, and the venues of
[cryptofeed](https://github.com/bmoscon/cryptofeed).

![A depth heatmap of the bundled Bitstamp BTC/USD sample](assets/hero-depth-heatmap.png)

*Standing volume at every price over ten minutes of the bundled Bitstamp
BTC/USD capture — one of the 23 figures in the [gallery](gallery/index.md).
The [tutorial](tutorial/index.md) builds this one up from first principles.*

Three lines get you there:

```python
from ob_analytics import Pipeline, sample_csv_path

result = Pipeline().run(sample_csv_path())         # load + classify + depth
result.plot("depth_heatmap")                       # the figure above
```

## Explore the docs

<div style="display:flex;flex-wrap:wrap;gap:1rem;margin:1.5rem 0;" markdown>

<div style="flex:1 1 260px;border:1px solid #ccc;border-radius:6px;padding:1rem;" markdown>
### [Getting started](quickstart.md)
Install, run the pipeline on the bundled sample, and render your first plot —
about ten minutes.
</div>

<div style="flex:1 1 260px;border:1px solid #ccc;border-radius:6px;padding:1rem;" markdown>
### [Tutorial](tutorial/index.md)
A guided tour from what a price *is* through L3 order-book reconstruction,
depth, and flow toxicity — every figure built up on toy data first.
</div>

<div style="flex:1 1 260px;border:1px solid #ccc;border-radius:6px;padding:1rem;" markdown>
### [Examples](gallery/index.md)
A gallery of 23 of the figures the package draws, each with the exact code
that produced it.
</div>

<div style="flex:1 1 260px;border:1px solid #ccc;border-radius:6px;padding:1rem;" markdown>
### [How-to guides](howto/full-control.md)
Task-focused recipes: your own data, LOBSTER, Databento, L2 feeds, custom
loaders, theming and export, live capture, the CLI.
</div>

<div style="flex:1 1 260px;border:1px solid #ccc;border-radius:6px;padding:1rem;" markdown>
### [Reference](api/pipeline.md)
Module-by-module API docs, the [data contracts](api/schemas.md), and a
[glossary](glossary.md) of the microstructure terms.
</div>

<div style="flex:1 1 260px;border:1px solid #ccc;border-radius:6px;padding:1rem;" markdown>
### [Architecture](architecture.md)
Pipeline stages, design decisions, the class diagram, the module map, and the
scale envelope.
</div>

</div>

## What it does

| Stage | Description |
|-------|-------------|
| **Load & normalize** | Parse Bitstamp CSV, a LOBSTER message file or a Databento DBN file into a uniform event DataFrame; a price-level (L2) depth CSV loads straight into the depth frame |
| **Build trades** | Bitstamp and depth CSV: companion `trades.csv`. LOBSTER: execution rows (types 4/5) in the message file. Databento: the trade and fill records in the DBN file |
| **Classify orders** | Label as market, resting-limit, cancelled-limit, market-limit, pre-existing, or unknown (L3 sources only) |
| **Depth & metrics** | Price-level volume, best bid/ask, spread, depth bins in basis points |
| **Flow toxicity** *(post-run)* | VPIN, Kyle's lambda, trade imbalance from `result.trades` |
| **Bars** *(post-run)* | Resample `result.trades` into OHLCV rows by the clock, trade count, volume, turnover, or trade imbalance |
| **Transaction cost** *(post-run)* | Effective and realized spread, price impact, Amihud illiquidity, Roll's implied spread |
| **Feature table** *(post-run)* | One row per bar, one column per measurement — spread, depth, imbalance, micro-price, signed volume, toxicity — with no look-ahead |
| **Visualize / export** | Depth heatmaps, order activity, trade charts, galleries; Matplotlib or Plotly, and Bokeh for seventeen of the plots; Parquet and the other formats `list_writers()` names |

## Pipeline

```mermaid
flowchart LR
    subgraph in["Inputs"]
        CSV[Bitstamp orders + trades]
        LOB[LOBSTER msg + orderbook]
        DBN[Databento MBO file]
        L2[L2 depth CSV + trades]
        LIVE[Live capture folder]
    end

    subgraph pipeline["Pipeline"]
        direction TB
        L[Load & normalize]
        T[Build trades]
        C[Classify orders]
        D[Depth metrics]
        L --> T --> C --> D
    end

    subgraph out["Outputs"]
        EV[Events · Trades]
        DP[Depth · Summary]
        VZ[Plots · Parquet · other formats]
    end

    CSV --> L
    LOB --> L
    DBN --> L
    L2 --> L
    LIVE --> L
    pipeline --> EV
    pipeline --> DP
    EV & DP --> VZ
```

All processing stages are pluggable via [Protocol interfaces](api/protocols.md).
See the [Architecture](architecture.md) page for the full class diagram, design
decisions, and module map.

## Other data sources

=== "LOBSTER"

    <!-- docs-test: skip needs LOBSTER files -->

    ```python
    from ob_analytics import LobsterSource, Pipeline, RunContext

    result = Pipeline(
        source=LobsterSource(),
        ctx=RunContext(trading_date="2012-06-21"),
    ).run("/path/to/lobster_data")
    ```

=== "Databento"

    <!-- docs-test: skip needs a Databento file -->

    ```python
    from ob_analytics import Pipeline

    result = Pipeline.from_source("databento").run("aapl-20240212.mbo.dbn.zst")
    ```

    Needs the `databento` extra. See
    [Process Databento files](howto/databento.md).

=== "L2 depth CSV"

    <!-- docs-test: skip needs an L2 depth.csv -->

    ```python
    from ob_analytics import Pipeline

    result = Pipeline.from_source("depth_csv").run("my_l2_run/")
    ```

    A price-level feed has no orders, so the per-order stages do not run. See
    [Process L2 feeds](howto/l2-depth.md).

=== "Live capture"

    ```bash
    ob-analytics capture bitstamp --pair btcusd --minutes 10 -o capture/
    ob-analytics process capture/ -o results/
    ```

    `ob-analytics sources` lists the sources that capture: `bitstamp`,
    `kalshi`, `kraken`, `ccxt` and `cryptofeed`. See
    [Capture live data](howto/live-capture.md).

=== "Command line"

    ```bash
    ob-analytics process orders.csv -o results/
    ob-analytics gallery results/ -o my_gallery/
    ob-analytics bitstamp-demo orders.csv
    ```

    See [Run from the command line](howto/cli.md) for every subcommand.

=== "Your own venue"

    Implement the [`EventLoader`](api/protocols.md) protocol — any object whose
    `load()` returns validator-passing frames is a loader. See
    [Plug in custom components](howto/custom-components.md).
