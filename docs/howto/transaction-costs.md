---
title: Measure transaction costs
---

# Measure effective spread, price impact, and illiquidity

What a trade cost is not what the book advertised. The quoted spread is the
distance between the best bid and the best ask; the **effective spread** is
what the taker actually paid, measured from the mid-price the trade crossed.
Part of that payment is the liquidity provider's compensation — the
**realized spread** — and part is the price moving against them because the
trade carried information — the **price impact**. The three add up:

```
effective spread = realized spread + price impact
```

Run the pipeline first, then measure `result.trades` against
`result.depth_summary`.

## The decomposition

```python
from ob_analytics import Pipeline, sample_csv_path
from ob_analytics import transaction_costs, cost_summary

result = Pipeline().run(sample_csv_path())
costs = transaction_costs(result.trades, result.depth_summary, horizon="5s")

summary = cost_summary(costs)
print(f"effective {summary.effective_spread_bps:.2f} bps"
      f" = realized {summary.realized_spread_bps:.2f}"
      f" + impact {summary.price_impact_bps:.2f}")
```

On the bundled Bitstamp capture:

```
effective 1.42 bps = realized -0.35 + impact 1.77
```

Read that as: the average unit traded paid 1.42 basis points to cross, the
market then moved 1.77 basis points in the taker's favour, and the liquidity
provider was left 0.35 basis points down. A *negative* realized spread means
the flow was, on average, informed — the same story VPIN and Kyle's λ tell,
measured in the currency a taker pays. On this capture, read the split with
care: a sixth of the trades have a negative effective spread, so the mid
they are measured from is not the one the taker faced, and every figure here
carries that error (see [below](#trust-the-book-before-you-trust-the-cost)).

`costs` is one row per trade, so the distribution is there too:

```python
costs["effective_spread_bps"].describe()
costs[costs["effective_spread_bps"] < 0]      # trades that printed inside the touch
```

On this capture 48 of the 284 trades come back with a negative effective
spread. That is a fact about the capture, not about the market — see
[below](#trust-the-book-before-you-trust-the-cost).

`cost_summary` weights every figure by trade size, which is why it reports
what the average *unit traded* cost rather than what the average *trade*
cost. It also reports `n_trades` and `n_realized` separately: a trade in the
last horizon of the capture has no future mid to measure against, so it
carries an effective spread but no realized spread.

## Which mid to measure against

By default the reference is the plain mid, taken from the last quote
**strictly before** the trade: the quote the trade arrived into. On a feed whose
trades and book events share one clock, such as LOBSTER or Databento, the quote
stamped at the trade's own instant is the book after the trade took the touch,
so it is not used. A quote with an empty side or a crossed book is not a price,
so it is skipped, and the trade is measured against the last quote before it
that has both sides and is not crossed. Pass `mid_column` to measure against something
else — most usefully the micro-price, the size-weighted mid that leans toward
the side carrying the heavier opposite book:

```python
from ob_analytics.depth import book_signals

quotes = book_signals(result.depth_summary)   # adds mid_price and micro_price
costs = transaction_costs(
    result.trades, quotes, horizon="5s", mid_column="micro_price"
)
```

On the bundled capture that moves the effective spread from 1.42 to 1.36 bps.
The micro-price is the better forecast of where the price is going, so
measuring against it charges the taker for crossing but not for the move the
book was already leaning toward. The two answer different questions — what the
trade cost against the posted mid, or against the best available guess at fair
value — so the choice is yours to make deliberately.

## Choosing the horizon

The realized spread is read one *horizon* after the trade, and there is no
neutral choice. Too short and the price has not finished reacting, so impact
is understated. Too long and unrelated moves are charged to this trade. Five
minutes is the equity convention; on a fast crypto tape the price moves
further in five minutes than the whole spread is wide, so the estimate turns
to noise. On the bundled capture:

| horizon | effective | realized | impact | spread of realized |
| ------- | --------- | -------- | ------ | ------------------ |
| 1s      | 1.42      | -0.44    | 1.87   | 2.8                |
| 5s      | 1.42      | -0.35    | 1.77   | 2.4                |
| 30s     | 1.42      | -2.91    | 4.33   | 4.6                |
| 1min    | 1.42      | -1.77    | 3.19   | 5.6                |
| 5min    | 1.42      | -0.21    | 1.66   | 11.6               |

All in basis points. The effective spread does not depend on the horizon at
all; the split does, and its noise grows steadily with it. Pick a horizon
short enough that the spread of the realized figure is small beside the
effective spread, and report the horizon beside the number.

## Illiquidity from the trade prices alone

Two measures need no quotes and no aggressor side, so they run on any tape —
including an aggregated feed that labels nothing.

**Amihud illiquidity** is the price move a unit of turnover buys. A market
where heavy turnover barely moves the price scores low:

```python
from ob_analytics import amihud

illiq = amihud(result.trades, window="5min")
illiq[["timestamp", "abs_return", "turnover", "amihud"]]
```

It carries a unit: one over the turnover unit, which is the quote currency
(price in dollars times size in BTC on this capture). That is what published
figures use, and it is the same whether you pass the run's integer ticks and
lots or a display-unit result.

**Roll's implied spread** reads the spread out of the bounce between hitting
the bid and lifting the ask, which makes successive price changes negatively
correlated:

```python
from ob_analytics import roll_spread

roll_spread(result.trades)
```

On the bundled capture this returns `NaN`. That is the estimator saying its
model does not fit, and the two diagnostic columns beside it say how badly.

Roll assumes the bounce is the *only* thing moving the price, which fixes the
lag-1 autocorrelation of the price changes at exactly `-0.5`. Check that
number first. On a synthetic tape built to Roll's own model it comes back at
`-0.497` and the estimate recovers the spread to within a fraction of a per
cent. On the bundled capture it is `+0.197` — the wrong sign entirely.

The reason is not the trend, and not the integer tick grid: prices are exact
whole ticks and are converted to floats before any arithmetic. It is that
this capture is *sparse* relative to how fast the instrument moves. It prints
a trade every 6.3 seconds on average, and over that gap BTC moves far further
than half a spread:

| | USD |
| --- | --- |
| median quoted spread | 1.00 (half-spread `c` = 0.50) |
| sd of the price change between consecutive trades | 4.93 |
| share of `var(Δp)` the bounce would explain (`2c²/var`) | **2.1%** |
| autocovariance Roll needs (`-c²`) | -0.25 |
| autocovariance observed | **+4.78** |

The bounce is two per cent of what is moving the price, so there is nothing
for the estimator to find, and the autocovariance comes out positive where
the formula has no real root. Sampling more often will not help — the tape
cannot trade more often than it does. Roll needs a dense tape, or a spread
wide enough to dominate the price move between trades.

Watch for the opposite failure too. When the autocovariance lands *negative*
by chance, Roll returns a number rather than `NaN`, and a number that is not
there is worse than a gap. A pure random walk with no bounce at all does this
roughly half the time. The autocorrelation is what catches it: far from
`-0.5` means the estimate is noise, whether or not it has a root.

Where quotes exist, measure the spread with `transaction_costs` instead of
inferring it. Roll is for the tapes where they do not.

## Plotting it

`transaction_costs`, `amihud` and `roll_spread` are registered
[metrics](../api/metrics.md), so a result computes and draws each one in one
call. The cost decomposition draws as two lines, with the price impact as the
band between them:

```python
from ob_analytics.visualization import save_figure

fig = result.plot("transaction_costs", horizon="5s", window="1min")
save_figure(fig, "transaction_costs.png")

result.metric("amihud", window="5min")   # the same table amihud() returns
result.plot("roll_spread", window="5min")
```

`horizon` goes to `transaction_costs` and `window` to the plot's averaging.
Each is also a gallery card, so `generate_gallery(result, ...)` and
`ob-analytics bitstamp-demo` draw them with no extra work. To draw a cost
table you built yourself, for example against the micro-price, prepare it
directly:

```python
from ob_analytics.visualization import plot, prepare

fig = plot("transaction_costs", **prepare.transaction_costs(costs, window="1min"))
```

The plot's averaging is a function of its own, so you can get the same
numbers as a table without the plotting package. Each window weights a trade
by its size, as `cost_summary` does, and the three columns are in basis
points:

```python
from ob_analytics.cost import transaction_costs_by_window

per_minute = transaction_costs_by_window(costs, window="1min")
```

## Feeds without a native aggressor side

The effective spread needs to know which side crossed. L3 crypto labels it;
L2 and aggregated feeds do not, so `transaction_costs` classifies with the
same machinery the flow-toxicity metrics use — Lee–Ready against the quotes
you passed in, by default. Lee–Ready reads the same quote as the effective
spread, the last one strictly before the trade. So, measured against the plain
mid, a classified trade above that mid is a buy, and its effective spread is
positive. (Lee–Ready always reads the plain mid, so with `mid_column` the two
can disagree.) To use the tick rule instead:

```python
costs = transaction_costs(result.trades, result.depth_summary, sign_method="tick")
```

A native `direction` is honored as-is unless `sign_method` overrides it. See
[Compute flow toxicity](flow-toxicity.md#feeds-without-a-native-aggressor-side).

## Trust the book before you trust the cost

Every number here inherits the quality of the book it is measured against. A
*negative* effective spread — the taker apparently paying less than the mid —
means the mid was not the one the taker faced. Quotes with a crossed book or an
empty side are already skipped, because neither has a midpoint.

On the bundled capture, few of the 48 negative effective spreads come from
stale orders, and most of them come from the order in which the feed reports
things:

- **Stale orders are a small part.** The capture holds two stale asks (see
  [Check data quality](audit.md)). Moving their deletes back to the moment a
  trade proved them gone leaves 45 negative spreads and an effective spread of
  1.44 bps. The depth summary leaves a stale ask out of its touch while a
  newer bid crosses it, so the stale asks reach it only while nothing does.
- **Message order explains most of it.** Bitstamp sends order messages and
  trade prints on separate channels, and either can arrive first. In 42 of the
  48 trades the taker's own order reaches the order stream before the print,
  so the book read just before the print can already include it.
- **The size of the effect.** Give each trade the time of its maker's fill
  event in place of the print's, and `transaction_costs` reads the mid just
  before that. This leaves 14 negative spreads and gives an effective spread
  of 0.79 bps instead of 1.42. Neither
  instant is exactly the one the taker saw, so on a feed like this the
  effective spread is uncertain by about that much.

A matched book such as LOBSTER or Databento reports each execution as a change
to the book at the same instant, so this timing problem does not arise there.
Run the audit first:

```bash
ob-analytics audit orders.csv
```

See [Check data quality](audit.md) and
[Matched book, diff feed and price levels](../data-quality.md).

## Related

- [Transaction Costs API](../api/cost.md) — parameters and return types
- [Glossary: transaction cost](../glossary.md#transaction-cost) — what each measure means, with citations
- [Compute flow toxicity](flow-toxicity.md) — VPIN, Kyle's λ and trade imbalance
