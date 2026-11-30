---
status: accepted
date: 2026-11-30
decided: "2026-11-23 (#178)"
---

# Parquet scans read one batch at a time, with no read-ahead

`ob_analytics/scan.py` reads a saved table in batches with Arrow's
pre-buffering, threads and read-ahead all turned off. The settings were chosen
from measurements made for #178. This record was written later, from code
comments.

## Context

The scan functions exist so that a table larger than memory can be filtered
and aggregated (#178). Their memory must stay level as the file grows. Arrow's
defaults work against that.

- **Pre-buffering** fetches the bytes of the coming row groups ahead of the
  reader and keeps them. Memory grew with the part of the file already read:
  about 0.7 GiB after 20 million rows of a depth summary, against about
  0.25 GiB, level, with pre-buffering off.
- **Threads and read-ahead** decode row groups before they are asked for, as
  fast as they can. Any aggregation is slower than the reader, so decoded
  batches pile up. On a depth summary of 5 million rows Arrow held about
  1.3 GiB with threads and about 0.3 GiB without, at the same speed.

## The decision

1. **Pre-buffering is off.** The files are local, so fetching ahead saves no
   time.
2. **Threads and read-ahead are off.** The scanner decodes a batch when the
   consumer asks for it.
3. **Batches arrive in the file's order.** A rolling computation over them
   sees the rows as a single read would.

## What would reopen this

The settings trade nothing away today: the measured speed was the same with
threads and without. Each of these would change that.

- **A scan of a file on remote storage.** Each read is then a round trip,
  and pre-buffering exists to join many small reads into few. Evidence: a
  scan of a file on object storage that runs several times slower than the
  same scan with Arrow's defaults. The direction is to choose the settings
  from the file system, local or remote, and to keep them off for local
  files.
- **A measured speed gain from threads.** Decoding was not the slow part on
  the depth summary. A table with wide or heavily compressed columns could
  differ. Reopen if threads give 2x or better on a real table of 5 million
  rows or more, and only with a bound on read-ahead, so memory still does
  not grow with the file.
- **An Arrow release that bounds read-ahead memory.** If the scanner gains a
  limit on the bytes it holds, the defaults may become safe. Repeat the two
  measurements above (20 million and 5 million rows of a depth summary)
  before any setting is turned back on. Memory that stays level as the file
  grows is the test, not the size of one run.

A larger machine does not reopen this. The scan functions exist for the
table that is larger than memory, whatever the memory is.

## Consequences

- Peak memory of a scan depends on the batch size and not on the file size.
- A scan of a file on remote storage would be slower than Arrow's default. No
  such use exists today; this decision should be looked at again if one does.

## Related

- #178 (the scale goal).
- `docs/scale-and-chunking.md` describes what a scan can and cannot answer.
