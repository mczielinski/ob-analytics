"""Where each plot is drawn, and which level a call means.

:mod:`ob_analytics.visualization._concepts` declares every built-in plot and
registers its ``(concept, level, backend)`` coordinates here with
:func:`declare`.  The plot data code and the plot entry points read them
back from this module, so neither imports the table of plots, which imports
the plot data code.

A plot registered straight into
:data:`~ob_analytics.visualization.RENDERERS` by another package is found
too: :func:`placements` adds those registrations to the declared ones.
"""

from __future__ import annotations

from collections.abc import Iterable

from ob_analytics._utils import _UNSET
from ob_analytics.exceptions import ConfigError, UnknownNameError
from ob_analytics.protocols import Level
from ob_analytics.visualization._renderers import (
    RENDERERS,
    RendererKey,
    missing_plot,
)

_DECLARED: list[RendererKey] = []


def declare(coordinates: Iterable[RendererKey]) -> None:
    """Record the coordinates of the built-in plots, in table order."""
    _DECLARED[:] = coordinates


def placements(key: str) -> tuple[tuple[Level | None, str], ...]:
    """Each ``(level, backend)`` *key* is drawn at, in order, without repeats.

    The declared coordinates first, then any a plug-in registered straight
    into :data:`~ob_analytics.visualization.RENDERERS`.
    """
    declared = [(lvl, b) for (c, lvl, b) in _DECLARED if c == key]
    return tuple(dict.fromkeys([*declared, *RENDERERS.placements(key)]))


def backends(key: str, level: Level | None) -> tuple[str, ...]:
    """The backends that draw *key* at *level*."""
    return tuple(b for lvl, b in placements(key) if lvl == level)


def levels(key: str, backend: str) -> tuple[Level | None, ...]:
    """The levels *backend* draws *key* at."""
    return tuple(lvl for lvl, b in placements(key) if b == backend)


def _missing(
    key: str, level: Level | None, backend: str, *, any_level: bool
) -> UnknownNameError:
    concepts = {c for c, _, _ in [*_DECLARED, *RENDERERS.list()]}
    return missing_plot(
        key, level, backend, placements(key), sorted(concepts), any_level=any_level
    )


def require_backend(key: str, backend: str) -> None:
    """Raise unless *backend* draws *key* at some level.

    Raises
    ------
    UnknownNameError
        If *backend* does not draw *key*.  The message names the backends
        that do, or the plots closest to *key* when it is not a plot.
    """
    if not levels(key, backend):
        raise _missing(key, None, backend, any_level=True)


def require(key: str, level: Level | None, backend: str) -> None:
    """Raise unless *backend* draws *key* at *level*.

    Raises
    ------
    UnknownNameError
        If *backend* does not draw *key* at *level*.  The message names the
        backends that do, or, when none does, the levels *key* is drawn at.
    """
    if backend not in backends(key, level):
        raise _missing(key, level, backend, any_level=False)


def pick_level(
    concept: str,
    level: Level | str | None,
    backend: str,
    choices: Iterable[Level | None] | None = None,
) -> Level | None:
    """Return the level to draw *concept* at, for every plot entry point.

    A *level* the caller gave is used as given (``"L2"`` becomes
    ``Level.L2``; ``None`` is the level of a level-less plot).  A *level* left
    out (``_UNSET``) resolves to the only one of *choices*: the levels the
    caller can draw *concept* at for its data, or, when it passes none, the
    levels *backend* draws *concept* at.  More than one is a choice the
    caller must make.

    Raises
    ------
    UnknownNameError
        If *choices* is not given and *backend* does not draw *concept*.
    ConfigError
        If *level* was left out and *concept* can be drawn at more than one
        level.
    """
    if level is not _UNSET:
        return None if level is None else Level(level)
    if choices is None:
        require_backend(concept, backend)
        choices = levels(concept, backend)
    ordered = sorted(set(choices), key=str)
    if len(ordered) > 1:
        shown = " or ".join(f'level="{lvl}"' for lvl in ordered)
        raise ConfigError(
            f"Plot concept {concept!r} has a plot at each of "
            f"{', '.join(str(lvl) for lvl in ordered)}; pass {shown}."
        )
    return ordered[0]
