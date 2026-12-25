---
status: accepted
date: 2026-12-11
decided: "2026-12-11 (plot review, third pass)"
---

# A plot shows the usual state of the run, and names what it left out

The third pass of the plot review read every gallery plot for Bitstamp,
AAPL, two Kalshi markets and two Polymarket markets with the owner. Each
rule below repairs a plot that was true to its numbers but told the reader
something false about the run.

## Context

- **The Bitstamp book snapshot looked empty.** Its bars were one tick
  (0.01) tall on an axis of 80 dollars, thinner than a pixel.
- **The Kalshi book snapshot had only asks.** It was drawn at the end of
  the busiest window, when the market had settled at 0.
- **The Bitstamp quote fell to zero at the end.** A capture that stops
  closes every open order, 7,630 on that run. The best quote walked down
  the book as they went, so Spread read "largest 4,733" and two quote
  plots marked a quote off the axis.
- **The Kalshi events histogram was a comb.** Its bins were 9 ticks wide
  over prices that sit 10 ticks apart above 0.10.
- **Orders that ended at once hid the rest.** On Bitstamp 6,100 of 32,590
  orders at the touch ended within a microsecond of joining. They were in
  the same bars and boxes as the orders that waited.
- **Kyle's lambda had no fit.** It used 5-minute windows and needs 30, so
  a 20-minute run could never have one.
- **Two time axes covered three minutes of a 20-minute run.** The trade
  tape and the signed volume ran from the first trade to the last.
- **The Kalshi volume profile put its weight at 0.** 371,000 of 1.26
  million contracts traded at 1 cent or less, for 482 of 357,000 dollars.
- **3,120 crossed-book episodes drew a solid band** while the book was
  crossed 0.1% of the time.

## Decision

1. **The book faces show the last usual moment of the busiest window.**
   That is the end of the window, unless the mid there is outside the
   middle 80% of the window's mids. The book is then drawn at the last
   time the mid was inside (`Scene.snapshot_time`). A window with fewer
   than 100 quotes keeps its end.
2. **A ladder bar is at least 1/160 of the price axis tall**
   (`book_bar_thickness`). At L3 a white line divides the orders of a
   level.
3. **The closing deletes of a capture make no quote.** The gallery leaves
   the depth-summary rows of the closing rows out of every plot and every
   metric card (`_without_closing_quotes`). `result.metric(name)` is not
   changed.
4. **A histogram bin holds whole steps of the price grid that covers most
   of the range** (`_usual_price_step`). The L2 changes map has one row
   for each price level when the levels are few.
5. **Orders that ended at once are counted apart.** Order Lifetime gives
   them a bar of their own, labelled "instant". Queue Position leaves
   them out of the boxes and says how many.
6. **The gallery picks the longest Kyle window that gives 60 windows**,
   from 5 minutes down to 5 seconds.
7. **The gallery's trade tape and signed volume cover the whole run.**
8. **A prediction market's volume profile is by value**, size times
   price. Other markets keep size.
9. **Merged problem spans are paler** when the problem holds a small
   share of their time, and the note says so. Trade-tape stems are fainter
   when one side has more than 60 trades.
   *Corrected 2026-12-25: this read "400". The limit has been 60 since the
   change this record came with (`STEMS_AT_FULL_STRENGTH` in
   `visualization/_matplotlib.py`), and only the Matplotlib backend fades
   the stems.*
   *Note 2026-12-25: three later changes of the same day. Merged spans are
   paler only when they cover a quarter of their lane or more (`DENSE_LANE`):
   a few thin marks stay at full strength. A span is drawn at least one thousandth
   of the plot wide, so a short problem can be seen. The stems fade by more
   than in proportion, as the count's share to the power 1.5.*
10. *Added 2026-12-25.* **One huge order does not set the size axis of a
    book replay.** The axis every frame shares ends at the longest bar of
    any frame, or at three times the longest bar of the median frame when
    that is less (`REPLAY_SIZE_TIMES_USUAL`). A longer bar runs off the end
    of the axis.

## Rejected

- **Draw the book at the middle of the window.** On the test file with a
  crossed book the middle is a different book from the one the tests and
  the docs describe, and the end is the usual choice when nothing is
  wrong with it.
- **Drop the closing rows from the events.** The orders did end there.
  Only the quote they make is false.
- **A log axis for Event Rate.** The plot stacks three kinds of event,
  and a stack on a log axis gives the bottom kind most of the height. The
  quiet hours before the AAPL open stay small because they are small.
- **Hide a card that has too little data.** Some of these cards draw the
  few points they have beside the text, and the text tells the reader why
  the plot is thin.
- **Change Book Shape for Kalshi.** Its distances are in basis points
  because the venue has two price grids, and the tick rule needs one. The
  repair belongs in `depth.py` and is not part of this record.

## Consequences

- A book snapshot of a run that ends far from its usual price is not at
  the time its window ends. The title gives the time.
- The largest spread and the last quote of a live capture are those before
  it stopped.
- A caller of `prepare_volume_profile_data` passes `by="value"` to get the
  same weighting. The default is size.
