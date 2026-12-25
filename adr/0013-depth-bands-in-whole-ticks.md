---
status: accepted
date: 2026-12-07
decided: "2026-12-07 (#643)"
---

# The depth bands face draws whole ticks where a depth bin is narrower than a tick

The depth summary keeps its basis-point depth bins as they are. The
`depth_bands` plot reads them back into distances in ticks when the bins are
narrower than a tick, and draws one band per tick.

## Context

A depth bin is `depth_bps` basis points of the best price wide. The engine
counts in whole ticks: it takes the ticks that lie within
`depth_bps × depth_bins` basis points of the best price and shares them out
among the bins (`fill_breaks` in `ob_analytics/engine/_depth_replay.py`).

On a prediction market the price is between 0 and 1 and the tick is 0.01 or
0.001. At a best bid of 0.37 with the default settings, the bins cover 2
ticks. Each tick is alone in one bin and 18 bins are empty. Which bin a tick
is in depends on the best price: one tick from the best bid is in bin 8 when
the bins cover 2 ticks and in bin 6 when they cover 3.

The face drew one band per bin. So the same resting orders changed colour
each time the best price moved by a tick, and a book that had barely changed
looked like a busy one (#643).

## Options

1. **Change the engine** to make bins of whole ticks when a bin is narrower
   than a tick. The columns are named `bid_vol<N>bps`, so a column would hold
   something other than its name says. `book_shape`, `book_imbalance` and the
   feature tables read the same columns and label them in basis points. The
   schema version would change for a problem only one plot has.
2. **Tell the user to widen the bins**, as the how-to pages did
   (`depth_bps=500`). The bins then cover the whole book below the best bid,
   a bin is one or two ticks, and the bands still change colour as the best
   price moves.
3. **Read the bins back into ticks in the face.** When the bins cover no more
   ticks than there are bins, each tick is alone in one bin. Given the best
   price of a row, the engine's rule says which bin that is. So the size at
   each distance in ticks can be read from the bins with no loss.

## The decision

Option 3.

1. `_tick_bands` in `ob_analytics/depth.py` reads a depth summary back into
   `bid_vol<K>ticks` and `ask_vol<K>ticks` columns, `K` ticks from the best
   price. It uses the engine's own `fill_breaks`, and `_bin_window_ticks`
   repeats the engine's arithmetic for how many ticks the bins cover. It
   returns `None` unless every row can be read exactly.
2. `prepare_depth_bands_data` draws these tick bands when it gets them, and
   names them "best bid", "bid, 1 tick away" and so on. It needs the tick
   size: integer tick prices, or `tick_size` on the frame's `attrs`, which a
   pipeline result has.
3. When a bin is wider than a tick but under `DEPTH_BAND_MIN_TICKS` (4)
   ticks, the bins cannot be read back, and a bin holds 1 or 2 ticks
   depending on the best price. The face adds neighbouring bins up until a
   band is at least 4 ticks wide, which makes the change small beside the
   band.
4. Otherwise a band is one depth bin, as before.

The face also averages each band over time steps, weighting each state of
the book by how long it was held, and draws the averages as steps. Before,
it took the plain mean of the rows in each second or minute, so a state that
lasted 50 seconds counted the same as one that lasted a millisecond.

## Consequences

- The depth summary, its schema and every other reader of the depth bins are
  unchanged.
- The tick bands show only what the bins cover: 5% of the best price by
  default, which is 2 or 3 ticks at 0.37. The how-to pages say how to choose
  `depth_bps` to cover more while a bin stays narrower than a tick.
- `_bin_window_ticks` must follow `write_side` in
  `ob_analytics/engine/_depth_replay.py`. `tests/test_tick_wide_faces.py`
  builds a summary with the engine and checks the tick bands against the
  book it was built from, so a change to one without the other fails.
- The `book_shape` face still draws bins that are mostly empty on such a
  book. It can use `_tick_bands` in the same way.
  *Note 2026-12-25: it does since 2026-12-11 (`_book_shape_in_ticks` in
  `ob_analytics/visualization/_data_book.py`).*
