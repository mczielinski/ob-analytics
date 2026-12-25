---
title: Visualization
---

# Visualization

To plot straight from a pipeline result, the one-liner `plot_result` (or
`result.plot`) names a concept and wires up the prepare function and context
for you; `available_concepts(result)` lists what a given result can render:

```python
from ob_analytics import Pipeline, sample_csv_path
from ob_analytics.visualization import plot_result

result = Pipeline().run(sample_csv_path())

fig = plot_result(result, "depth_heatmap")          # drawn at L2 only
fig = result.plot("trade_tape", "L3", backend="plotly")
```

For full control, the unified `plot()` dispatcher renders a *concept* at a
resolution *level* on a chosen backend from already-prepared data. Prepare the
payload with the function of the same name in the public `prepare` namespace
and spread it as keyword arguments. Each `prepare` function takes `level=` by
the same rule as `plot()`, below:

```python
from ob_analytics.visualization import plot, prepare

fig = plot("trade_tape", level="L2", **prepare.trade_tape(result.trades, level="L2"))
```

`backend="matplotlib"` (default) returns a Matplotlib figure;
`backend="plotly"` returns an interactive Plotly figure (requires
`pip install ob-analytics[interactive]`); `backend="bokeh"` returns a Bokeh
figure (requires `pip install ob-analytics[bokeh]`) for seventeen concepts:
`trade_tape`, `depth_heatmap`, `book_snapshot`, `depth_chart`,
`order_outcome`, `trade_size`, `volume_profile`,
`cumulative_signed_volume`, `spread`, `book_shape`, `cost_to_trade`,
`event_rate`, `order_lifetime`, `data_quality`, `mid_response`,
`time_of_day` (a grid of one figure per measure) and `book_signals` (a grid
of two panels). A Bokeh figure is drawn once
and does not update as new data arrives. Renderers never call `plt.show()`.

Every concept declares a resolution **level** — `Level.L2` (Market-By-Price
aggregate) or `Level.L3` (Market-By-Order, per order). A concept registered at
a single level resolves it automatically, so you pass only the concept name;
*comparable* concepts (both `L2` and `L3` registered) take an explicit
`level=`. The `prepare` functions follow the same rule:
`prepare.depth_heatmap(...)` needs no level, and `prepare.trade_tape(...)`
needs `level="L2"` or `level="L3"`, with the arguments of that face.

Concepts with both L2 and L3 faces: `trade_tape`, `order_activity`,
`book_snapshot`, `depth_chart`, `book_replay`, `liquidity_at_touch`,
`event_rate`, `data_quality`. L2-only: `depth_heatmap`, `depth_bands`,
`book_shape`, `events_histogram`, `price_view`, `spread`, `cost_to_trade`,
`trade_size`, `volume_profile`, `cumulative_signed_volume`, `mid_response`,
`time_of_day`. L3-only:
`cancellations`, `order_outcome`, `order_lifetime`, `queue_position`,
`hidden_executions`.
Level-less: `time_series`, which only `plot` draws, and
the analytics `vpin`, `trade_imbalance`,
`kyle_lambda`, `trade_imbalance_by_window`, `l1_ticker`, `book_signals`,
`transaction_costs`, `amihud`, `roll_spread`, `bars`, `trading_halts`. All
but the last two are also registered [metrics](metrics.md), so
`result.plot("vpin")` computes and draws them. `result.plot("bars")` draws
`result.bars()` in display units, and takes the settings `bars()` takes,
such as `rule="volume", threshold=0.5`. A result does not draw
`trading_halts` or `time_series`: prepare them with `prepare` and draw them
with `plot`.

The level says what data a face needs. An L2 face needs only aggregated data:
the depth table, the depth summary and the trades. So every L2 face draws on
an L2 run, and on an L3 run it shows the aggregated view of the same book. An
L3 face needs per-order events, and some L3 faces also need the order types or
a column that only one source fills. For example, `hidden_executions` needs
LOBSTER's `raw_event_type`. `available_concepts(result)` checks these needs
against the result. In the gallery, the card of a face that the run cannot
draw says what the face needs.

## Book replay

`book_replay` steps through the book over part of a run. The ladder shows the
book at one instant per `interval`. Beside it, the trades panel shows every
trade of the replay and the mid, with a line at the time on screen. Drag the
slider, or press a play button: `Play 1×` is real time, and each speed in
`speeds` gets a button. A speed is smooth only when a frame lasts about 50 ms
or less, so at 1 s per frame, `Play 20×` glides and the slower speeds step.
For smoother slow playback, pass a shorter `interval`. The file grows with the
number of frames, which `max_frames` caps at 600. When `interval` would need
more frames, the replay uses a longer interval and logs a warning.

`result.plot()` and the gallery replay the gallery's zoom window: the busiest
stretch of trading (`busiest_window`), half as long as a run shorter than two
hours, or a quarter as long as a longer run. They set `interval` to 1 s, or
longer so that the window fits in about 300 frames. On the sample data the
window is about 15 minutes, so each frame is about 3 s and every speed steps.
To choose the window and the interval yourself, pass `start_time`, `end_time`
and `interval`:

```python
import pandas as pd

start = result.trades["timestamp"].iloc[100]
fig = result.plot(
    "book_replay", "L2", backend="plotly",
    start_time=start, end_time=start + pd.Timedelta("5min"), interval="1s",
)
```

Click a trade to move the replay to the last frame at or before it. The price
level the trade took is marked in the trade's colour: the ask for a buy, the
bid for a sell.

The L2 face replays the depth table, so its touch equals the depth summary's
at every frame. The L3 face rebuilds the per-order book from the events at
each frame, with stale crossed orders removed (`uncross=True`, the default
here) so that both faces show the same market. Pass `uncross=False` for the
faithful L3 book. Every frame keeps one price range: the mid's path, wide
enough for about `price_levels` price levels per side. A crossed frame has no
mid, so it adds its best bid and best ask to the path instead.

```python
from ob_analytics.visualization import plot_result

fig = plot_result(result, "book_replay", "L3", backend="plotly")
fig.write_html("replay.html")
```

The replay is drawn by Plotly only, and the concept table says so: asking
another backend for it raises a `KeyError` that names Plotly. The clicking
needs a script, which Plotly cannot store inside a figure, so the replay is a
`BookReplayFigure`: a Plotly figure that adds the script whenever it becomes
HTML (`write_html`, `to_html`, `show`, and display in a notebook). In a
notebook it displays as HTML, so the notebook must be trusted for the
clicking to work.

::: ob_analytics.visualization.prepare.book_replay

## Dispatcher

::: ob_analytics.visualization.plot

## Prepare functions

One function per concept, in the `prepare` namespace. Each turns a result's
tables into the keyword arguments `plot()` takes for that concept.
`prepare.book_replay` is under [Book replay](#book-replay).

::: ob_analytics.visualization.prepare.amihud

::: ob_analytics.visualization.prepare.bars

::: ob_analytics.visualization.prepare.book_shape

::: ob_analytics.visualization.prepare.book_signals

::: ob_analytics.visualization.prepare.book_snapshot

::: ob_analytics.visualization.prepare.cancellations

::: ob_analytics.visualization.prepare.cost_to_trade

::: ob_analytics.visualization.prepare.cumulative_signed_volume

::: ob_analytics.visualization.prepare.data_quality

::: ob_analytics.visualization.prepare.depth_bands

::: ob_analytics.visualization.prepare.depth_chart

::: ob_analytics.visualization.prepare.depth_heatmap

::: ob_analytics.visualization.prepare.event_rate

::: ob_analytics.visualization.prepare.events_histogram

::: ob_analytics.visualization.prepare.hidden_executions

::: ob_analytics.visualization.prepare.hidden_liquidity_overlay

::: ob_analytics.visualization.prepare.kyle_lambda

::: ob_analytics.visualization.prepare.l1_ticker

::: ob_analytics.visualization.prepare.liquidity_at_touch

::: ob_analytics.visualization.prepare.mid_response

::: ob_analytics.visualization.prepare.order_activity

::: ob_analytics.visualization.prepare.order_lifetime

::: ob_analytics.visualization.prepare.order_outcome

::: ob_analytics.visualization.prepare.price_view

::: ob_analytics.visualization.prepare.queue_position

::: ob_analytics.visualization.prepare.roll_spread

::: ob_analytics.visualization.prepare.spread

::: ob_analytics.visualization.prepare.time_of_day

::: ob_analytics.visualization.prepare.time_series

::: ob_analytics.visualization.prepare.trade_imbalance

::: ob_analytics.visualization.prepare.trade_imbalance_by_window

::: ob_analytics.visualization.prepare.trade_size

::: ob_analytics.visualization.prepare.trade_tape

::: ob_analytics.visualization.prepare.trading_halts

::: ob_analytics.visualization.prepare.transaction_costs

::: ob_analytics.visualization.prepare.volume_profile

::: ob_analytics.visualization.prepare.vpin

## Theme and Saving

Pass `theme=PlotTheme(...)` to `plot()` to override `DEFAULT_THEME` for a
single call, on any backend; there is no global theme to set.

::: ob_analytics.visualization.PlotTheme

::: ob_analytics.visualization.DEFAULT_THEME

::: ob_analytics.visualization.Palette

::: ob_analytics.visualization.DEFAULT_PALETTE

::: ob_analytics.visualization.save_figure

## Display windows

The gallery picks one time window and one price band per run, and every face
it clips gets the same bounds. Pass them to your own faces to match it.

::: ob_analytics.visualization.busiest_window

::: ob_analytics.visualization.focus_window

::: ob_analytics.visualization.FocusWindow

::: ob_analytics.visualization.format_time_axis

## Renderer registry

Every plot of the package is declared once, in a concept table, at the
coordinate `(concept, level, backend)` (where *level* is a `Level` or `None`
for level-less analytics). The table says which backends draw each plot, and
the built-in backends register their renderers into `RENDERERS` from it.
Asking a backend for a plot it does not draw raises `UnknownNameError`
(also a `KeyError`) that names the backends that do. A concept is level-less or drawn at a level, and the
same kind on every backend: registering it the other way raises `ConfigError`.
Register a whole new backend module with
`register_plot_backend` (or advertise it under the `ob_analytics.plot_backends`
entry-point group), or a single renderer directly with
`RENDERERS.register((concept, level, backend), fn)`; `plot()`, `plot_result()`
and the gallery find such a renderer as they find the table's. To see how a
concept is registered before adding to it, list its `(level, backend)` pairs
with `RENDERERS.placements(concept)`. Plotly and Bokeh register their
renderers when they are first used, so before that the list holds
Matplotlib's alone.

::: ob_analytics.visualization.register_plot_backend

::: ob_analytics.visualization.load_plot_backend_plugins

::: ob_analytics.visualization.RENDERERS

::: ob_analytics.visualization.RendererRegistry
