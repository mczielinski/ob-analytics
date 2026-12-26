"""Visualization functions for limit order book analytics.

The unified :func:`plot` dispatcher renders a plot *concept* at a resolution
*level* on a chosen backend, from already-prepared data::

    from ob_analytics.visualization import plot, prepare
    fig = plot("trade_tape", "L2", backend="matplotlib",
               **prepare.trade_tape(trades, level="L2"))

Every plot is a coordinate ``(concept, level, backend)``, where *level* is a
:class:`Level` (``L2``/``L3``) or ``None`` for level-less analytics.  One
concept table declares each plot of the package and the backends that draw
it; each backend registers its renderers into :data:`RENDERERS` at the
coordinates the table gives it.
Other packages add plots and backends through :data:`RENDERERS` and
:func:`register_plot_backend`.  ``backend="matplotlib"`` (default) returns a
Matplotlib figure; ``backend="plotly"`` returns an interactive Plotly
figure; ``backend="bokeh"`` returns a Bokeh figure for seventeen concepts
(``trade_tape``, ``depth_heatmap``, ``book_snapshot``, ``depth_chart``,
``order_outcome``, ``event_rate``, ``time_of_day``, ``order_lifetime``,
``book_shape``, ``spread``, ``cost_to_trade``, ``trade_size``,
``volume_profile``, ``cumulative_signed_volume``, ``mid_response``,
``data_quality`` and ``book_signals``).
Every figure is drawn once: none updates as new data arrives.
Asking a backend for a plot it does not draw raises and names the backends
that do: the book replay, for one, is drawn by Plotly only.

A concept drawn at one level resolves it, so callers pass only the concept
name; a concept drawn at both L2 and L3 needs ``level=``.  The same rule holds
for :func:`plot_result` and ``PipelineResult.plot``.

Plot types: the trade tape, depth heatmaps, order activity maps, order book
snapshots and replays, depth bands, event histograms, and the plots of the
metrics.  :func:`~ob_analytics.visualization.gallery.available_concepts`
lists the ones a run can draw.
"""

from __future__ import annotations

import importlib
import inspect
import warnings
from typing import Any

from matplotlib.axes import Axes

from ob_analytics._utils import _UNSET
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import Level
from ob_analytics.schemas import checked_session_tz
from ob_analytics.visualization import (  # noqa: F401
    _concepts,
    _data as _viz_data,
    _levels,
)
from ob_analytics.visualization._clock import on_clock
from ob_analytics.visualization._labels import plot_words
from ob_analytics.visualization._matplotlib import format_time_axis, save_figure
from ob_analytics.visualization._palette import DEFAULT_PALETTE, Palette
from ob_analytics.visualization._renderers import (
    RENDERERS,
    RendererFn,
    RendererRegistry,
    _load_backend,
    load_plot_backend_plugins,
    register_plot_backend,
)
from ob_analytics.visualization._theme import DEFAULT_THEME, PlotTheme

# The `prepare_*` implementations live in `_data`; the `prepare` namespace
# (lazily exposed via __getattr__ below) names them after their concepts.


def _accepts_theme(renderer: RendererFn) -> bool:
    """Whether *renderer* takes a ``theme`` keyword (by name or ``**kwargs``).

    Renderers written before themes applied to every backend take only
    ``(data)``; :func:`plot` must not pass them ``theme=``.
    """
    try:
        params = inspect.signature(renderer).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.name == "theme" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params
    )


def _check_ax(ax: Axes | None, backend: str) -> None:
    """Refuse *ax* for a backend other than Matplotlib.

    Raises
    ------
    ConfigError
        If *ax* is given and *backend* is not ``"matplotlib"``.
    """
    if ax is not None and backend != "matplotlib":
        raise ConfigError(
            f"ax= is a Matplotlib axes, but backend {backend!r} makes its own "
            "figure. Leave ax out, or use backend='matplotlib'."
        )


def plot(
    concept: str,
    level: Level | str | None = _UNSET,
    *,
    backend: str = "matplotlib",
    ax: Axes | None = None,
    **data: Any,
) -> Any:
    """Render *concept* at *level* on *backend* from already-prepared *data*.

    Prepare data with the function of the same name in
    :mod:`ob_analytics.visualization.prepare` and spread it as keyword
    arguments::

        from ob_analytics.visualization import plot, prepare
        fig = plot("trade_tape", "L2", backend="matplotlib",
                   **prepare.trade_tape(trades, level="L2"))

    Parameters
    ----------
    concept : str
        Plot concept, e.g. ``"trade_tape"`` or ``"order_activity"``.
    level : Level or str or None, optional
        Resolution level (``Level.L2``/``"L2"`` or ``Level.L3``/``"L3"``).
        Leave it out when *backend* draws the concept at one level; it is
        required when *backend* draws the concept at both L2 and L3.
    backend : str, optional
        Registered backend name (default ``"matplotlib"``).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on (Matplotlib only; another backend refuses it).  The
        figure that holds *ax* is yours: the face draws on *ax* and leaves the
        figure's layout alone, so call ``fig.tight_layout()`` (or use a
        layout engine) once all the panels are drawn.  Without *ax*, the face
        creates its own figure and lays it out.
    **data
        Prepared plot data, as returned by the matching ``prepare`` function.
        May include ``theme=PlotTheme(...)`` to override :data:`DEFAULT_THEME`
        for this call, on any backend.  May also include ``session_tz``, an
        IANA time zone such as ``"America/New_York"``: the time axis is then
        drawn on that zone's clock and its label names the zone, in place of
        UTC.  And ``size_unit``, the name of the instrument's unit such as
        ``"BTC"`` or ``"shares"``, which the size axes write in place of
        "instrument units".  And ``time_cuts``, pairs of times with no data
        between them, such as the close of one session and the open of the
        next: a time axis leaves each span out and says so.  And
        ``price_unit``, what a price is on this market, such as ``"0 to 1;
        pays 1 if the outcome happens"``, which the price axes write after
        "Price".

    Returns
    -------
    matplotlib.figure.Figure or plotly.graph_objects.Figure or a Bokeh object
        The backend's figure.  On Bokeh that is a ``bokeh.plotting.figure``
        for a plot of one panel and a Bokeh layout for a plot of several
        (``time_of_day`` and ``book_signals``).

    Raises
    ------
    UnknownNameError
        If *backend* is not registered, or does not draw *concept* (at
        *level*).  The message names the backends that do.
    ConfigError
        If *level* was left out and *backend* draws *concept* at both L2 and
        L3, *ax* is given for a backend other than Matplotlib, or
        ``session_tz`` is not a time zone.
    """
    theme = data.pop("theme", None)
    session_tz = data.pop("session_tz", None)
    size_unit = data.pop("size_unit", None)
    time_cuts = data.pop("time_cuts", None)
    price_unit = data.pop("price_unit", None)
    if session_tz is not None:
        session_tz = checked_session_tz(session_tz)
    _load_backend(backend)

    _check_ax(ax, backend)
    level = _levels.pick_level(concept, level, backend)
    _levels.require(concept, level, backend)
    renderer = RENDERERS.get((concept, level, backend))
    kwargs: dict[str, Any] = {}
    if theme is not None:
        if _accepts_theme(renderer):
            kwargs["theme"] = theme
        else:
            warnings.warn(
                f"The {backend!r} renderer for {concept!r} takes no theme= "
                "argument; ignoring the theme.",
                UserWarning,
                stacklevel=2,
            )
    with plot_words(session_tz, size_unit, time_cuts, price_unit) as words:
        data = on_clock(data, words.time_zone)
        if backend == "matplotlib":
            return renderer(data, ax, **kwargs)
        return renderer(data, **kwargs)


# The shared display windows: the busiest stretch of time, and the
# mid-anchored price band, each decided once per gallery build.
FocusWindow = _viz_data.FocusWindow
busiest_window = _viz_data.busiest_window
focus_window = _viz_data.focus_window

# Plot backends that other packages advertise through entry points.
load_plot_backend_plugins()

__all__ = [
    "DEFAULT_PALETTE",
    "DEFAULT_THEME",
    "RENDERERS",
    "FocusWindow",
    "Level",
    "Palette",
    "PlotTheme",
    "RendererRegistry",
    "available_concepts",
    "busiest_window",
    "focus_window",
    "format_time_axis",
    "load_plot_backend_plugins",
    "plot",
    "plot_result",
    "prepare",
    "register_plot_backend",
    "save_figure",
]


def __getattr__(name: str) -> Any:
    """Lazily expose the result-level plotting API (PEP 562).

    ``plot_result`` / ``available_concepts`` live in :mod:`.gallery`, which
    imports :func:`plot` from this package; importing them eagerly here would
    create a cycle.  ``prepare`` is re-exported lazily for symmetry.
    """
    if name in ("plot_result", "available_concepts"):
        from ob_analytics.visualization import gallery

        return getattr(gallery, name)
    if name == "prepare":
        # importlib (not ``from . import prepare``) so the submodule import does
        # not re-enter this __getattr__ and recurse.
        return importlib.import_module("ob_analytics.visualization.prepare")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
