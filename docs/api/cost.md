---
title: Transaction Costs
---

# Transaction cost and liquidity

What trading cost, and what liquidity was there to trade against. The quoted
spread says what the book advertised; these say what a taker actually paid,
and split that payment into the part the liquidity provider kept and the part
the market moved:

```
effective spread = realized spread + price impact
```

Two of the measures need quotes and an aggressor side. Two read the trade
prices alone, so they work on a bare tape. One reads the book: what it would
have cost to trade a given size at once.

See [Measure transaction costs](../howto/transaction-costs.md) for a worked
example, and [Glossary: transaction cost](../glossary.md#transaction-cost) for
what each measure means.

## Per-trade costs

::: ob_analytics.cost.transaction_costs

::: ob_analytics.cost.cost_summary

::: ob_analytics.cost.transaction_costs_by_window

## Cost of walking the book

::: ob_analytics.cost.cost_to_trade

## Price-only liquidity

::: ob_analytics.cost.amihud

::: ob_analytics.cost.roll_spread

## Models

::: ob_analytics.cost.CostSummary
