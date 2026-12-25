---
title: Protocols
---

# Protocol Interfaces

Contracts that pluggable pipeline components must satisfy. Uses structural
(duck) typing — implement the members the table lists and it works, no
inheritance required.

| Protocol | Members | Purpose |
|----------|---------|---------|
| `EventLoader` | `session_tz` · `load(path) → DataFrame` | Parse raw L3 data into events |
| `DepthLoader` | `session_tz` · `load(path) → DataFrame` | Load an L2 price-level feed into the depth frame |
| `TradeReader` | `load(events, path) → DataFrame` | Build the canonical trades DataFrame |
| `DataWriter` | `target` · `write(data, dest)` | Serialize pipeline outputs |
| `Source` | `name` · `level` · `feed_type` · `settings_class` · `settings` · `__init__(*, settings)` | The shape shared by every data source, file or live |
| `OfflineSource` | `create_loader` · `create_trade_reader` | A `Source` that replays stored files |
| `SupportsWriter` | `create_writer` | Optional: write a run in the source's own format |
| `SupportsComputeDepth` | `compute_depth` | Optional: supply the depth the venue ships |
| `SupportsRequiredContext` | `required_context` | Optional: name the `RunContext` fields a run needs |
| `LiveSource` | `snapshot` · `stream` · `shutdown_synthetic_events` | A `Source` that captures a live venue feed |
| `Metric` | `name` · `title` · `needs` · `compute(result)` · `prepare(computed)` | A measurement taken from a finished run, drawn as a level-less plot |
| `BarRule` | `name` · `default_threshold(frame, target_bars)` · `normalize(threshold)` · `assign(frame, threshold)` | A rule that cuts the trades into bars |
| `Feature` | `name` · `columns` · `requires` · `compute(frame)` | One measured column set of a feature table |

`Needs` is not a protocol. It is the declaration a `Metric` gives as `needs`:
the tables and columns it reads from a run.

A `Source` declares two coordinates: a `FeedType` (`matched_book`, `diff_feed`
or `price_levels`; see [Data quality](../data-quality.md)) and a `Level` (`L2` vs
`L3`; see [Process L2 feeds](../howto/l2-depth.md)). It also declares a
`TradeAttribution`: which orders of a trade its order events can name (see
[Check data quality](../howto/audit.md)). A source that records the venue's
sequence number may also declare a `SequenceKind`: whether a skipped number
means a lost message. A source whose data has one clock declares `Clocks`, so
the clock checks know there is nothing to compare. A source whose trades come
on a different connection from its order events declares `TradeOrder`, so the
stale-order check orders the two by the venue's time. It declares the class of
its settings as `settings_class`, is built as `SourceClass(settings=...)`, and
registers in the source registry (see [Sources](sources.md)). It may state the tick and lot size its
data is usually on as `grid`, which a run's config starts from.

A run carries these declarations on its result as `FeedDeclarations`, and
`result.audit()` holds the run to them.

A source keeps nothing from a run. The pipeline builds each run's loader and
trade reader from that run's config and `RunContext`, so one source can serve
many runs and many pipelines.

::: ob_analytics.protocols.Level

::: ob_analytics.protocols.FeedType

::: ob_analytics.protocols.TradeAttribution

::: ob_analytics.protocols.trade_attribution_of

::: ob_analytics.protocols.SequenceKind

::: ob_analytics.protocols.sequence_kind_of

::: ob_analytics.protocols.Clocks

::: ob_analytics.protocols.clocks_of

::: ob_analytics.protocols.TradeOrder

::: ob_analytics.protocols.trade_order_of

::: ob_analytics.protocols.FeedDeclarations

::: ob_analytics.protocols.declarations_of

::: ob_analytics.protocols.grid_of

::: ob_analytics.protocols.EventLoader

::: ob_analytics.protocols.DepthLoader

::: ob_analytics.protocols.TradeReader

::: ob_analytics.protocols.DataWriter

::: ob_analytics.protocols.WriteTarget

::: ob_analytics.protocols.Source

::: ob_analytics.protocols.OfflineSource

::: ob_analytics.protocols.SupportsWriter

::: ob_analytics.protocols.SupportsComputeDepth

::: ob_analytics.protocols.SupportsRequiredContext

::: ob_analytics.protocols.required_context_of

::: ob_analytics.protocols.RunContext

::: ob_analytics.live.LiveSource

::: ob_analytics.live.UnmappedMessageError

::: ob_analytics.protocols.Metric

::: ob_analytics.protocols.Needs

::: ob_analytics.protocols.BarRule

::: ob_analytics.protocols.Feature
