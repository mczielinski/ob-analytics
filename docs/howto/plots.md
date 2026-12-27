---
title: Choose a plot
---

# Choose a plot

Every plot answers one question about a run. This page lists the questions,
names the plot for each, and names the function that returns the same numbers
as a table. Draw any of them with one call:

```python
from ob_analytics import Pipeline, sample_csv_path

result = Pipeline().run(sample_csv_path())
fig = result.plot("spread")
```

[Theme plots, save artefacts, and export data](output.md) covers themes,
backends and saving a figure. [Build the plot gallery](gallery.md) draws all
of them on one page.

## What a run can draw

A plot has an L2 face (drawn from the depth tables and the trades), an L3 face
(drawn from the per-order events), or both. `available_concepts` lists the
faces this run has. A plot with both takes the level as a second argument:

```python
from ob_analytics.visualization import available_concepts

faces = available_concepts(result)
print(faces["event_rate"], faces["spread"], faces["order_lifetime"])

fig = result.plot("event_rate", "L3")
```

<!-- docs-test: output -->

```text
['L2', 'L3'] ['L2'] ['L3']
```

## The book

| Question | Plot | Table |
|---|---|---|
| How wide was the spread, and when did it widen? | `spread` | [`quoted_spread`](../api/depth.md#ob_analytics.depth.quoted_spread) |
| How much rests at each distance from the touch, on average? | `book_shape` | [`book_shape`](../api/depth.md#ob_analytics.depth.book_shape) |
| What would it cost to trade one size at once? | `cost_to_trade` | [`cost_to_trade`](../api/cost.md#ob_analytics.cost.cost_to_trade) |
| How fast did the book change? | `event_rate` | [`event_rate`](../api/analytics.md#ob_analytics.analytics.event_rate) |
| When in the day is the book wide, heavy or busy? | `time_of_day` | [`time_of_day_profile`](../api/analytics.md#ob_analytics.analytics.time_of_day_profile) |

`quoted_spread` is the table behind the Spread plot: best ask minus best bid,
in the quote currency and in basis points of the mid. With a `window`, each
spread counts for as long as it held:

```python
from ob_analytics.depth import quoted_spread

spread = quoted_spread(result.depth_summary, window="10min")
print(spread.round(3).to_string(index=False))
```

<!-- docs-test: output -->

```text
                timestamp  spread  spread_bps  spread_min  spread_max
2026-05-02 02:30:00+00:00   1.018       0.130         1.0        53.0
2026-05-02 02:40:00+00:00   1.026       0.131         1.0        14.0
2026-05-02 02:50:00+00:00   1.068       0.136         1.0        30.0
2026-05-02 03:00:00+00:00   1.014       0.129         1.0        15.0
```

The mean stays near one dollar while `spread_max` shows the brief widenings,
which is why the plot draws a band from the smallest to the largest spread
around its line.

Cost to Trade walks the book for one size, so it needs the size. Left out, it
is the run's 99th-percentile trade. The plots `plot_result` draws from the
depth summary (`book_shape`, `spread`, `time_of_day`, `mid_response`,
`depth_bands`, `price_view` and the L2 `liquidity_at_touch`) leave out the
run's first minute, while the book fills. Time of Day compares days,
so it needs a run of two days or more: on a shorter run the figure says so.

```python
fig = result.plot("cost_to_trade", size=1.0)       # one bitcoin
fig = result.plot("event_rate", "L2")              # price-level changes per second
```

## The trades

| Question | Plot | Table |
|---|---|---|
| At which prices was the volume traded? | `volume_profile` | [`volume_profile`](../api/bars.md#ob_analytics.bars.volume_profile) |
| Who took liquidity, buyers or sellers? | `cumulative_signed_volume` | — |
| How did the mid move after a trade? | `mid_response` | [`mid_response`](../api/analytics.md#ob_analytics.analytics.mid_response) |

```python
from ob_analytics import mid_response

moves = mid_response(result.trades, result.depth_summary, horizons=["1s", "30s"])
print(moves[["horizon", "direction", "n_trades", "mid_move_bps"]].round(2).to_string(index=False))
```

<!-- docs-test: output -->

```text
        horizon direction  n_trades  mid_move_bps
0 days 00:00:01       buy       162          1.32
0 days 00:00:01      sell       122         -0.68
0 days 00:00:30       buy       161          1.43
0 days 00:00:30      sell       118         -0.64
```

The mid rose after buys and fell after sells. The plot draws the same means
with a 95% interval, one line for each side. A trade with no aggressor side
gets one inferred: by Lee–Ready in Mid Response, and by the tick rule in the
other two.

```python
fig = result.plot("mid_response", horizons=["1s", "5s", "30s"])
fig = result.plot("volume_profile", price_bins=30)
```

## The orders

`order_lifetime` shows how long orders lived before they filled or were
cancelled. It is an L3 plot, with `order_outcome` and `queue_position`:
[Follow orders through the queue](order-queues.md) covers all three and their
tables.

## Zoom to a window

Most plots show the whole run. To look at part of it, pass `start_time` and
`end_time` to a plot that takes them. `busiest_window` finds the stretch with
the most rows of the frame you give it, so pass the trades to find the
busiest trading:

```python
from ob_analytics.visualization import busiest_window

start, end = busiest_window(result.trades, "5min")
fig = result.plot("cumulative_signed_volume", start_time=start, end_time=end)
fig = result.plot("spread", start_time=start, end_time=end)
```

The gallery uses the same function for the plots it draws over a window, such
as the book replay: half of a run shorter than two hours, a quarter of a
longer one. The note on each gallery card says which window its plot shows.

`focus_window` does the same for the price axis. It returns the band around
the median trade price that holds the trading (three standard deviations
each way by default), so far-off orders do not stretch the axis:

```python
from ob_analytics import display_result
from ob_analytics.visualization import focus_window

band = focus_window(display_result(result).trades)
fig = result.plot(
    "depth_heatmap",
    start_time=start, end_time=end,
    price_from=band.price_from, price_to=band.price_to,
)
```

`result.plot` draws in display units (dollars and bitcoin here), so the band
is taken from the trades of `display_result(result)`, not from the raw trades
in ticks.

## More

The [visualization reference](../api/visualization.md) lists every plot, the
level of each, and the `prepare` function that takes each plot's settings.
