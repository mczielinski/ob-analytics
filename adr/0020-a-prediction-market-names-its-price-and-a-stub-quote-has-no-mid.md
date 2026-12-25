---
status: accepted
date: 2026-12-11
decided: "2026-12-11 (plot review, second pass)"
---

# A prediction market names its price and its unit, and a stub quote has no mid

The plot review of 2026-12-10 left three items open. A second pass drew
every gallery plot for Bitstamp, AAPL, two Kalshi markets and two Polymarket
markets. This record holds the two rules that came out of it, and the one
item that was checked and needed no change.

## Context

- **A prediction market's axes said "Price" and "instrument units".** A
  Kalshi or Polymarket price runs from 0 to 1 and is the price of a contract
  that pays 1 if its outcome happens. A reader who does not know the venue
  cannot tell this from "Price", and "instrument units" does not say the
  sizes are contracts or shares.
- **A stub quote drew a spike.** Before the open, AAPL had a quote with the
  bid near 350 and the ask at 356.36. Its mid is 3 dollars from any trade.
  The change that came with ADR 0018 blanked a mid outside the price axis,
  but a trade that arrived into this quote took its mid into the axis range,
  so the line still went to it.
  *Corrected 2026-12-25: this read "ADR 0018 blanked". No record holds that
  rule. It is `blank_off_axis` in `visualization/_data_common.py`, added on
  2026-12-11 in the change that also added ADR 0018 and ADR 0019.*
- **Kalshi trade sides looked wrong.** On a 15-minute bitcoin market 47% of
  the buys printed at or below the polled best bid, and the net signed
  volume was +250,000 while the price went to 0.

## Decision

1. **The run's venue names the price and the unit.** A run whose rows carry
   one `venue` of `kalshi` or `polymarket` has a price unit, "0 to 1; pays 1
   if the outcome happens", and a size unit, "contracts" on Kalshi and
   "shares" on Polymarket (`price_unit_of`, `size_unit_of` in
   `visualization/gallery.py`). Every price axis writes the price unit after
   its name (`price_label` in `visualization/_labels.py`). A caller can pass
   `price_unit` or `size_unit` to name them for any run.
2. **A quote more than 30 times as wide as the usual spread is not read.**
   The trade tape and the depth heatmap leave such a quote out before they
   take a mid (`without_stub_quotes` in `visualization/_data_common.py`).
   The usual spread is the median spread of the readable quotes the plot was
   given. The mid line holds the last mid before the stub quote, as it does
   over any quote that cannot be read.
3. **The Kalshi trade sides are right and are not changed.** On that run 99%
   of the upticks are buys and 98% of the downticks are sells. The trades
   sit off the book because the book was polled every 1.2 seconds in a
   market with 30 trades a second. The net buying is true: 172,000 of the
   250,000 contracts were bought at 1 cent or less as the market went to 0.

## Rejected

- **Read a prediction market from its prices.** A price between 0 and 1 is
  also a cheap coin, so the prices alone do not say what the market is.
- **Call the price "probability".** The price is what a contract costs. It
  is near the market's probability, but fees and the spread sit between the
  two, so the axis says what is traded.
- **Apply the stub-quote rule to the measures.** The mid a trade arrived
  into also feeds the effective spread and trade signing. Those read every
  readable quote, as before. This record changes what two plots draw.
- **A fixed width in price for a stub quote.** A dollar is wide for AAPL and
  narrow for bitcoin. The rule compares a quote with its own run.

## Consequences

- A run with no `venue` column, or a venue this record does not name, reads
  "Price" and "instrument units" as before.
- A market whose spread is usually one tick and widens to more than 30 ticks
  has those quotes left out of the tape's mid line.
- Level 1 Quote and Book Signals still mark a quote past their axis with a
  triangle. They show the quotes themselves, so a stub quote belongs there.
