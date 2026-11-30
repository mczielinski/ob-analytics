---
status: accepted
date: 2026-11-30
decided: "2026-09-27 (#296)"
---

# Live capture waits with `asyncio.timeout`, never `asyncio.wait_for`

Code that waits for a message with a time limit uses
`async with asyncio.timeout(...)`. `asyncio.wait_for` is banned by a lint
rule. The choice was made when #296 was fixed. This record was written later,
from that issue and from code comments.

## Context

On Python 3.11, `asyncio.wait_for` drops a cancel that arrives in the same
loop tick as the result it awaits (CPython gh-86296, fixed in 3.12). The
package supports 3.11.

The capture supervisor stops a segment by cancelling its stream. A source that
waited for its next message with `wait_for` could lose that cancel when a
message arrived at the same moment. The segment then carried on, and the
capture could not roll to the next segment or stop (#296).

## The decision

1. **Every timed wait in the package uses `asyncio.timeout`.**
2. **ruff bans `asyncio.wait_for`** through `flake8-tidy-imports`
   (`TID251`) in `pyproject.toml`.
3. **The runner cancels a stream again until it ends**
   (`_runner._cancel_until_done`). The bundled sources do not wait with
   `wait_for`, but a plug-in source may, and the runner cannot check that.

## What would reopen this

- **Python 3.11 is no longer supported.** When `requires-python` is 3.12 or
  later, the fault is gone for every user. The repeated cancel in the runner
  can be removed then. The lint ban can go too, though the code already
  uses `asyncio.timeout` everywhere, so nothing is gained by a return to
  `wait_for`.
- **A second way to lose a cancel.** If a capture again fails to stop a
  segment on a Python where `wait_for` is fixed, the cause is something
  else, and the repeated cancel must stay until it is found. The evidence is
  what #296 showed: a capture that does not roll to its next segment, or
  does not exit on SIGTERM.

Nothing about speed or scale bears on this decision. It is a correctness
rule for one interpreter version.

## Consequences

- A new live source that needs a time limit writes
  `async with asyncio.timeout(seconds):` around the wait.
- The repeated cancel can be removed when 3.11 is no longer supported.

## Related

- #296.
