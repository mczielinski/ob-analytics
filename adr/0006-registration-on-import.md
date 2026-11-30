---
status: accepted
date: 2026-11-30
decided: "2026-08-30 (sources, #137); 2026-11-06 (one loader for every registry)"
---

# Built-ins register on import, and optional libraries load on first use

Each source, writer, metric and plot backend that ships with the package adds
itself to its registry when its module is imported. A module that needs an
optional library imports that library only when it is first used. The
source shape was decided in #137. This record was written later, from that
issue and from code comments.

## Context

[ADR 0001](0001-layered-architecture-with-a-shared-schema.md) gives sources one
plug-in shape (#137). Writers (#216), metrics, bar rules, features and plot
backends follow it. A name such as `"lobster"` or `"parquet"` must resolve the
same way whether the package or a third party supplied it.

Several built-in sources need a library from an optional extra: ccxt,
cryptofeed, websockets, cryptography. A user without the extra must still be
able to list the source and read what it needs.

## The decision

1. **A built-in registers itself.** The registration call is at the bottom of
   the module, after the class it registers. There is one way to resolve a
   name and no special case for a built-in.
2. **Importing `ob_analytics` imports every built-in source module.** The
   import is what registers them. The source classes are also the public entry
   points for each venue.
3. **Entry points load after the built-ins.** `ob_analytics/__init__.py` calls
   the five loaders (`load_source_plugins`, `load_metric_plugins`,
   `load_bar_rule_plugins`, `load_feature_plugins`, `load_writer_plugins`)
   after its imports. Plot backends that other packages advertise load with
   `ob_analytics.visualization`.
4. **Registration never depends on an extra.** A module that registers a
   source does not import an optional library at module level. The library,
   or the helper module that imports it (`live/bitstamp.py`,
   `live/_cryptofeed_venues.py`), is imported when a capture starts. A capture
   without the extra stops with a message that names the extra to install.
5. **Plot backends follow the same rule.** matplotlib is a required
   dependency and is imported with the visualization package, which registers
   its renderers. plotly and bokeh are optional: their backend modules are
   imported, and register, on the first `plot` call that names them.

## What would reopen this

Importing every built-in source is cheap today. On 2026-11-30
`import ob_analytics` took about 1.5 seconds, of which pandas was 0.63 and
numba 0.44. The eight source modules together took about 0.06 seconds, 4
percent of the total.

- **The source modules pass about 20 percent of import time**, or 0.3
  seconds, measured with `python -X importtime`. This is most likely when
  the number of built-in sources grows several times over, or when one of
  them needs a heavy library to define its class. The direction is the one
  plot backends already take: the registry holds the name and the module
  path, and the module is imported the first time the name is resolved.
- **A built-in source that cannot be defined without its extra**, for
  example a class that must inherit from a venue library's base class. It
  would have to register lazily, which makes it a special case and breaks
  decision 1. Move every source to lazy registration at that point, not
  one.
- **A core without sources.** #145 settled on optional extras and plug-ins
  inside one package. If the sources are split into their own packages,
  they register through entry points and decision 2 goes away.

Slow import as a whole does not reopen this. It points at pandas and numba,
which ADR 0002 and ADR 0003 cover.

## Consequences

- `ob-analytics sources` lists every source on a plain install.
- A missing extra is reported when a capture starts, not at import.

## Related

- #137 (the source plug-in), #216 (writers), #145 (optional extras and
  plug-ins).
