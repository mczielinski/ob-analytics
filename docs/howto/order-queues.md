---
title: Follow orders through the queue
---

# Follow orders through the queue

A per-order (L3) feed says what happened to each order: when it was placed,
where it stood in the queue at its price, and whether it filled or was
cancelled. This page builds those tables from a run and draws the three plots
that read them. A price-level (L2) run has no per-order events, so none of
this applies to it.

## One row per order

`result.lifecycles()` collapses the events into one row per order, from
placement to outcome. It is
[`order_lifecycles(result.events)`](../api/book.md#ob_analytics.book.order_lifecycles),
built once and kept on the result.

```python
from ob_analytics import Pipeline, sample_csv_path

result = Pipeline().run(sample_csv_path())
lifecycles = result.lifecycles()
print(lifecycles["outcome"].value_counts().to_string())
```

<!-- docs-test: output -->

```text
outcome
cancelled    149978
resting        6518
filled          302
partial          91
```

Each row has the order's `id`, `direction`, `price`, `placed_ts` and
`placed_vol`, its `filled_vol`, its `end_ts` and its `outcome`. A `partial`
order filled in part and was then removed. A `resting` order was still in the
book when the data ended, so it has no `end_ts`. Orders already in the book
when the capture began have no placement and are left out. Prices and sizes
are whole ticks and lots, as in every table of a pipeline result.

## How orders ended

Two functions count the outcomes. `fill_rate_by_distance` groups the orders by
how far from the touch they were placed (`aggressiveness_bps`: below zero
behind the best price on the order's side, above zero improving it):

```python
from ob_analytics import fill_rate_by_distance, outcomes_by_lifetime

by_distance = fill_rate_by_distance(lifecycles, distance_bins=5)
print(by_distance[["distance_low", "distance_high", "n_orders", "n_filled", "fill_rate"]].to_string(index=False))
```

<!-- docs-test: output -->

```text
 distance_low  distance_high  n_orders  n_filled  fill_rate
         -inf          -0.64     29796        42   0.001410
        -0.64           0.13     65276       119   0.001823
         0.13           0.26     25643         2   0.000078
         0.26            inf     29481         5   0.000170
```

The bins are cut to hold about the same number of orders, and bins whose
rounded edges are equal merge, so five became four here. Pass a list of edges
in basis points to choose them yourself.

`outcomes_by_lifetime` groups the orders by how long they lived, in bins
evenly spaced on a log scale:

```python
by_lifetime = outcomes_by_lifetime(lifecycles, lifetime_bins=6)
print(by_lifetime.round(3).to_string(index=False))
```

<!-- docs-test: output -->

```text
 lifetime_low  lifetime_high  n_orders  n_filled  n_partial  n_cancelled
        0.000          0.011    105137       140         33       104964
        0.011          0.115     17395         9          1        17385
        0.115          1.236     12437        42          5        12390
        1.236         13.260     10943        62         15        10866
       13.260        142.295      4061        40         36         3985
      142.295       1526.964       398         9          1          388
```

Lifetimes are in seconds. Both functions leave out the orders still resting,
because their outcome is not known yet.

## Where an order stood in the queue

`result.queue()` replays the events and gives each order's place in the queue
at its price level, by price-time priority. It is
[`queue_positions(result.events)`](../api/queue.md#ob_analytics.queue.queue_positions),
built once and kept.

```python
queue = result.queue()
print(queue.columns.tolist())
```

<!-- docs-test: output -->

```text
['timestamp', 'id', 'direction', 'price', 'action', 'rank', 'queue_len', 'ahead_volume', 'remaining', 'age_s']
```

There is one row per event of an order while it rests at the best bid or ask.
`rank` counts from 1 at the front, `ahead_volume` is the size of the orders
ahead of it, `queue_len` is the number of orders at the level, and `age_s` is
the seconds since the order was placed. `result.queue(levels="all")` keeps
every price level, not only the touch.

`queue_waits` joins the queue to the lifecycles: one row per order that is in
the queue and whose life ended, with the rank it joined at and how long it
then waited. With the touch queue, that is the orders that rested at the best
bid or ask at some time, about half of the sample's ended orders.

```python
from ob_analytics import queue_waits

waits = queue_waits(queue, lifecycles)
front = waits[waits["start_rank"] == 1]
print(front.groupby("outcome")["wait_s"].median().to_string())
```

`queue_age_grid` looks at the same queue from the other side: the age of the
order at each rank of one touch, at evenly spaced instants.

```python
from ob_analytics.queue import queue_age_grid

ages = queue_age_grid(result.events, side="bid", n_time=200)
print(ages.shape)
```

The table has one row per rank and one column per instant. A cell is empty
where the queue was shorter than that rank.

## The plots

Three plots draw these tables, and one more draws the age grid. Each is an L3
face, so `result.plot` needs no level for the first three:

| Plot | Table it draws | Question |
|---|---|---|
| `order_outcome` | `fill_rate_by_distance` | How often did orders fill, by where they were placed? |
| `order_lifetime` | `outcomes_by_lifetime` | How long did filled and cancelled orders live? |
| `queue_position` | `queue_waits` | How long did an order wait, by the rank it joined at? |
| `liquidity_at_touch`, level `"L3"` | `queue_age_grid` | How old is the liquidity at the touch? |

```python
from ob_analytics.visualization import save_figure

fig = result.plot("order_outcome", distance_bins=[-5, -1, 0, 1])
save_figure(fig, "order_outcome.png")

fig = result.plot("queue_position", ranks=5)
save_figure(fig, "queue_position.png")

fig = result.plot("order_lifetime", lifetime_bins=20)
fig = result.plot("liquidity_at_touch", "L3")
```

`result.plot` reuses the lifecycles and the queue the result already holds.
Order Lifetime counts the orders that ended at the instant they were placed
in a bar of their own, labelled "instant", and Queue Position leaves them out
of the boxes and says how many.

## The book at one instant

`result.book(at=...)` rebuilds the per-order book at one time and returns its
bids and asks, one row per resting order:

```python
at = result.trades["timestamp"].iloc[100]
book = result.book(at=at, max_levels=5)
print(len(book.bids), len(book.asks))
```

Each call reads the events up to its instant. For the book at many instants,
[`ob_analytics.engine.order_books`](../api/engine.md#ob_analytics.engine.order_books)
reads the events once. It works on the engine's arrays, not on frames; the
[engine reference](../api/engine.md) describes them. The `book_replay` plot
uses it to step through the book (see
[Book replay](../api/visualization.md#book-replay)).
