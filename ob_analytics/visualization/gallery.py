"""Reusable plot gallery generator for ob-analytics.

A :class:`GalleryModel` is the single source of truth: leveled order-book
:class:`PlotConcept` objects (each with up to one :class:`PlotSpec` variant per
:class:`~ob_analytics.visualization.Level`) plus a separate list of level-less
cards.  A *view* (``l2`` / ``l3`` / ``both`` / ``comparison``)
projects that model into gallery cards; :func:`generate_gallery` renders every
selected face across the backend (or L2|L3) column axis, saves the figures, and
writes a standalone HTML page.

Usage::

    from ob_analytics.visualization.gallery import generate_gallery

    gallery_path = generate_gallery(result, "output/gallery/", view="both")
"""

from __future__ import annotations

import html as html_mod
import inspect
import json
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger
from matplotlib.axes import Axes

from ob_analytics._capture_edges import closing_rows
from ob_analytics._utils import (
    _UNSET,
    empty_events,
    ticks_to_price_if_integer,
)
from ob_analytics.depth import get_spread
from ob_analytics.display import display_result
from ob_analytics.exceptions import ConfigError, UnknownNameError
from ob_analytics.flow_toxicity import TRADE_IMBALANCE_WINDOWS
from ob_analytics.pipeline import PipelineResult
from ob_analytics.protocols import Level
from ob_analytics.quality import DataQualitySummary
from ob_analytics.schemas import SYMBOL_COLUMN, VENUE_COLUMN
from ob_analytics.visualization import (
    PlotTheme,
    _check_ax,
    _concepts,
    _data as _viz_data,
    _levels,
    plot,
    save_figure,
)
from ob_analytics.visualization._clock import UTC, on_clock
from ob_analytics.visualization._labels import plot_words
from ob_analytics.visualization._renderers import (
    _BACKEND_MODULES,
    _kind_text,
    _load_backend,
    _same_kind,
)
from ob_analytics.visualization._thinning import Thinned, long_gaps

__all__ = [
    "GalleryModel",
    "PlotConcept",
    "PlotSpec",
    "available_concepts",
    "bars_card",
    "build_gallery_model",
    "generate_gallery",
    "kyle_lambda_card",
    "plot_result",
    "time_cuts_of",
    "trade_imbalance_by_window_card",
    "trading_halts_card",
]

VIEWS = ("l2", "l3", "both", "comparison")


@dataclass
class PlotSpec:
    """How to prepare and label a single plot face.

    A spec carries no level of its own -- the level is a coordinate on the
    owning :class:`PlotConcept` (for leveled concepts) or ``None`` (for the
    level-less analytics in :attr:`GalleryModel.analytics`).

    Parameters
    ----------
    name : str
        Identifier / file stem for level-less cards (e.g. ``"vpin"``).  For a
        concept variant the file stem is derived from the concept + level, so
        ``name`` is only metadata there.
    title : str
        Human-readable title (used directly for analytic cards; concept cards
        take their title from the concept).
    plot_name : str
        Dispatcher concept key for :func:`ob_analytics.visualization.plot`.
    prepare : Callable
        ``prepare_<name>_data`` helper returning the renderer payload.
    prep_kwargs : dict
        Keyword arguments passed to *prepare*.
    note : str
        A sentence a level-less card shows under its plots.  A concept card
        takes its note from the concept.
    """

    name: str
    title: str
    plot_name: str
    prepare: Callable[..., dict]
    prep_kwargs: dict[str, Any] = field(default_factory=dict)
    note: str = ""


@dataclass(frozen=True)
class PlotConcept:
    """A level-neutral plot identity with up to one variant per :class:`Level`.

    The ``key`` never carries a level; the level lives in the registry
    coordinate ``(concept, level, backend)`` and in the keys of ``variants``.
    ``unavailable`` holds each face the run cannot draw, keyed by its level,
    with the sentence that says what the face needs; the gallery shows it on
    the card in place of the plot.

    Parameters
    ----------
    key : str
        The concept's name, with no level in it.
    title : str
        The title of the gallery card.
    variants : dict of Level to PlotSpec
        The face at each level the run can draw.
    note : str, optional
        The text under the card on how to read the plot.  Empty by default.
    unavailable : dict of Level to str, optional
        Each face the run cannot draw, with the sentence that says what it
        needs.
    """

    key: str
    title: str
    variants: dict[Level, PlotSpec]
    note: str = ""
    unavailable: dict[Level, str] = field(default_factory=dict)

    def at(self, level: Level) -> PlotSpec | None:
        """Return the variant registered at *level*, or ``None``."""
        return self.variants.get(level)

    @property
    def comparable(self) -> bool:
        """True when both an L2 and an L3 face are registered.

        Derived, never curated: the existence of both variants *is* the
        L2<->L3 pairing, so it can never drift out of sync with what is built.
        """
        return Level.L2 in self.variants and Level.L3 in self.variants


@dataclass
class GalleryModel:
    """The gallery's inventory: leveled concepts + level-less analytics.

    ``session_tz`` is the run's session time zone, or ``None``: the gallery
    draws every time axis on that zone's clock, and on UTC without one.
    ``size_unit`` is the name of the instrument's unit, such as ``"BTC"`` or
    ``"shares"``, or ``None`` when it is not known: the size axes then read
    "instrument units".  ``time_cuts`` are the spans of time the run has
    no data in (:func:`time_cuts_of`), which a time axis leaves out.
    ``price_unit`` says what a price is on the run's market
    (:func:`price_unit_of`), or is ``None`` when the price axes read only
    "Price".  Set any of them before the gallery is drawn to change it.
    """

    concepts: list[PlotConcept]
    analytics: list[PlotSpec] = field(default_factory=list)
    session_tz: str | None = None
    size_unit: str | None = None
    time_cuts: tuple[tuple[pd.Timestamp, pd.Timestamp], ...] = ()
    price_unit: str | None = None


def _zoom_window(
    trades: pd.DataFrame, clock: pd.DataFrame
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The gallery's zoom window: the busiest stretch of trading.

    The window is half of the run when the run is shorter than two hours,
    and a quarter of it otherwise (see :func:`~ob_analytics.visualization.busiest_window`).
    *clock* (the events, or the depth on a price-level run) sets the run's
    length, and picks the window when there are no trades.
    """
    t_min, t_max = clock["timestamp"].min(), clock["timestamp"].max()
    duration = t_max - t_min
    if pd.isna(duration) or duration <= pd.Timedelta(0):
        return t_min, t_max
    width = duration / 2 if duration < pd.Timedelta(hours=2) else duration / 4
    return _viz_data.busiest_window(trades if not trades.empty else clock, width)


def _window_over(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return (*start*, *end*) if it holds a row of *frame*, else *frame*'s span.

    The shared zoom window comes from one clock (events or depth), but some
    faces are given the depth summary with its first minute dropped.  On a
    short or sparse capture the two need not overlap, and a window with no
    rows leaves the face nothing to draw.  A zoom window derived from *frame*
    alone would not fix that: it can fall between two sparse rows.  So the
    face keeps the shared window when it can, and otherwise shows all of
    *frame*.  An empty *frame* returns the window unchanged.
    """
    ts = frame["timestamp"]
    if ts.empty or ts.between(start, end).any():
        return start, end
    return ts.min(), ts.max()


def _concept_cards(scene: _concepts.Scene) -> list[PlotConcept]:
    """One :class:`PlotConcept` per table concept with a gallery face.

    Every face comes from the concept table.  A face whose needs *scene*
    meets is bound to it; one whose needs it does not meet goes in
    :attr:`PlotConcept.unavailable` with what it needs.
    """
    cards: list[PlotConcept] = []
    for entry in _concepts.CONCEPTS:
        variants: dict[Level, PlotSpec] = {}
        unavailable: dict[Level, str] = {}
        title = entry.title.format(snapshot=scene.snapshot_label)
        for level, face in entry.faces.items():
            if level is None or face.needs is None or face.bind is None:
                continue
            reason = face.needs.unmet(scene)
            if reason is not None:
                unavailable[level] = reason
                continue
            binding = face.bind(scene)
            variants[level] = PlotSpec(
                entry.key, title, entry.key, binding.prepare, binding.kwargs
            )
        if variants or unavailable:
            note = entry.note
            if "{snapshot}" not in entry.title:
                note = " ".join(filter(None, [note, _window_note(scene, variants)]))
            cards.append(
                PlotConcept(entry.key, title, variants, note, unavailable=unavailable)
            )
    return cards


def _window_note(scene: _concepts.Scene, variants: dict[Level, PlotSpec]) -> str:
    """Say which stretch of the run each face of a card shows.

    A face bound with a start and an end time shows that window; any other
    face shows the whole run.  The card says so, because the gallery zooms
    some faces to one stretch of the run and a reader cannot tell which from the
    axis alone.  A face drawn from the scene's depth summary does not show
    the start of the run that the summary leaves out, and the card says that
    too.  The times are on the run's clock: its session time zone, or UTC.
    When the card's faces differ, each level is named.
    """
    clock = scene.events if not scene.events.empty else scene.depth
    if clock.empty:
        return ""
    run = (clock["timestamp"].min(), clock["timestamp"].max())
    zone = scene.session_tz or UTC
    one_day = on_clock(run[0], zone).date() == on_clock(run[1], zone).date()
    skipped = scene.summary_skipped

    def stamp(time: pd.Timestamp) -> str:
        local = on_clock(time, zone)
        return f"{local:%H:%M:%S}" if one_day else f"{local:%Y-%m-%d %H:%M:%S}"

    def shown(spec: PlotSpec) -> str:
        start = spec.prep_kwargs.get("start_time")
        end = spec.prep_kwargs.get("end_time")
        late = bool(skipped) and any(
            value is scene.depth_summary for value in spec.prep_kwargs.values()
        )
        if start is None or end is None or (start <= run[0] and end >= run[1]):
            return f"the whole run{_skipped_text(skipped) if late else ''}"
        if late and start < run[0] + skipped:
            start = run[0] + skipped
        return f"{stamp(start)} to {stamp(end)} {zone}, not the whole run"

    texts = {level: shown(spec) for level, spec in variants.items()}
    if not texts:
        return ""
    if len(set(texts.values())) == 1:
        return f"Shows {next(iter(texts.values()))}."
    return " ".join(
        f"{level.value} shows {text}."
        for level, text in sorted(texts.items(), key=lambda item: item[0].value)
    )


def _skipped_text(skipped: pd.Timedelta) -> str:
    """How a card says that its faces leave out the start of the run."""
    minutes = skipped / pd.Timedelta(minutes=1)
    length = "minute" if minutes == 1 else f"{minutes:g} minutes"
    return f" except its first {length}, while the book fills"


def _compute_settings(metric: Any) -> frozenset[str]:
    """The keyword names *metric*'s ``compute`` takes after the result."""
    params = list(inspect.signature(metric.compute).parameters.values())[1:]
    return frozenset(
        p.name for p in params if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
    )


def _metric_payload(metric: Any, result: PipelineResult, **settings: Any) -> dict:
    """Compute *metric* over *result* and prepare its payload.

    Each keyword in *settings* goes to the method that names it: to
    ``compute`` when its signature has it, otherwise to ``prepare``, so
    ``plot_result(result, "vpin", bucket_volume=5.0, threshold=0.8)`` sets
    the bucket size of the measurement and the alert line of the picture.
    """
    names = _compute_settings(metric)
    compute = {k: v for k, v in settings.items() if k in names}
    prepare = {k: v for k, v in settings.items() if k not in names}
    return metric.prepare(metric.compute(result, **compute), **prepare)


#: Settings the gallery picks for a metric in place of the metric's defaults.
#: VPIN's default bucket (a day's volume ÷ 50) fills one bucket on a capture
#: of half an hour, so the gallery has ``vpin`` fit it to the capture.
_GALLERY_SETTINGS: dict[str, dict[str, Any]] = {
    "vpin": {"bucket_volume": "fit"},
    "kyle_lambda": {"window": lambda result: _kyle_window(result)},
}

_KYLE_WINDOWS = ("5min", "2min", "1min", "30s", "15s", "10s", "5s")
"""The windows the gallery tries for Kyle's lambda, longest first."""


def _kyle_window(result: PipelineResult) -> str:
    """The longest window that cuts the run's trading into enough windows for a fit.

    Enough is twice :data:`~ob_analytics.flow_toxicity.KYLE_MIN_WINDOWS`,
    since a window in which nothing traded is left out of the fit.  A run
    too short for that at any window takes the shortest.
    """
    from ob_analytics.flow_toxicity import KYLE_MIN_WINDOWS

    stamps = result.trades["timestamp"]
    if stamps.empty:
        return _KYLE_WINDOWS[0]
    span = stamps.max() - stamps.min()
    for window in _KYLE_WINDOWS:
        if span / pd.Timedelta(window) >= 2 * KYLE_MIN_WINDOWS:
            return window
    return _KYLE_WINDOWS[-1]


_WHOLE_RUN_NOTE = "Shows the whole run."


def _metric_cards(result: PipelineResult) -> list[PlotSpec]:
    """Build one card per registered metric that applies to *result*.

    A metric registered in :data:`~ob_analytics.metrics.METRICS` becomes a
    gallery card without any edit here: its ``name`` is the level-less plot
    concept the card dispatches on, so a renderer registered at
    ``(name, None, backend)`` draws it.  A metric that does not apply to
    this run (see :meth:`~ob_analytics.protocols.Needs.unmet`) is skipped.

    The metric is computed when its card is prepared, not here, so building
    the model (which every :func:`plot_result` call does) costs nothing for
    the metrics it does not draw.  A metric that raises fails only its own
    card, which says why.

    *result* is the run as it is, not converted with
    :func:`~ob_analytics.display.display_result`: every metric reports in the
    instrument's own units from the run's own frames, so a card shows the
    numbers ``result.metric(name)`` returns.  A metric measures every row of
    the run, and its card says so.  There are two exceptions.  The quotes a
    live capture made by closing every open order as it stopped are left
    out (:func:`_without_closing_quotes`), so a quote line does not end
    with a fall to zero.  The other is a setting
    in :data:`_GALLERY_SETTINGS`: VPIN's buckets are fitted to the capture,
    and the card says so when that changed them.
    """
    from ob_analytics.metrics import applicable_metrics

    result = result._keep("market_quotes", lambda: _without_closing_quotes(result))
    return [
        PlotSpec(
            metric.name,
            metric.title,
            metric.name,
            partial(
                _metric_payload, metric, result, **_gallery_settings(metric, result)
            ),
            note=_WHOLE_RUN_NOTE,
        )
        for metric in applicable_metrics(result)
    ]


def _gallery_settings(metric: Any, result: PipelineResult) -> dict[str, Any]:
    """The :data:`_GALLERY_SETTINGS` for *metric* that its ``compute`` takes.

    A plug-in metric registered under a built-in name keeps its own defaults
    for any setting its ``compute`` does not name.
    """
    names = _compute_settings(metric)
    settings = _GALLERY_SETTINGS.get(metric.name, {})
    return {
        k: v(result) if callable(v) else v for k, v in settings.items() if k in names
    }


def _display(result: PipelineResult) -> PipelineResult:
    """Return *result* in display units, converted once and kept on *result*.

    The gallery, :func:`plot_result` and :meth:`PipelineResult.plot` read the
    display tables through here, so a second plot of one result does not
    convert its tables again.
    """
    return result._keep(
        "display", lambda: _without_closing_quotes(display_result(result))
    )


def _without_closing_quotes(result: PipelineResult) -> PipelineResult:
    """*result* with no depth summary row from the rows a capture wrote as it stopped.

    A live capture ends with a ``deleted`` row for every order still open
    (:func:`~ob_analytics._capture_edges.closing_rows`).  Nobody cancelled
    those orders, but the depth summary follows them down to an empty book,
    and a plot of the quotes then ends with a fall to zero.  The quote before
    them is the last one the market made, so the plots stop there.
    """
    events, summary = result.events, result.depth_summary
    if events.empty or summary.empty:
        return result
    if "event_id" not in events.columns or "event_id" not in summary.columns:
        return result
    closing = events["event_id"].to_numpy()[closing_rows(events)]
    keep = ~summary["event_id"].isin(closing).to_numpy()
    if keep.all():
        return result
    return replace(result, depth_summary=summary[keep])


def _hidden_liquidity_overlay(raw_result: PipelineResult) -> dict[str, pd.DataFrame]:
    """Iceberg refills and trades against hidden orders, in display units.

    They are overlaid on the depth heatmap and the per-order activity map, so
    hidden liquidity shows without reading the tables, and the hidden
    executions card draws the trades.  They cover the whole run: each face
    cuts them to the window it draws and thins them to what the screen can
    show, so the marks stop only where the face's own window does.
    A failed detector run, unit conversion or clip must not stop
    the gallery (as a failed metric fails only its own card), so any failure
    drops the overlay and gives a warning.  A run with no per-order events has
    no overlay.
    """
    if raw_result.events.empty:
        return {}
    try:
        from ob_analytics.hidden_liquidity import (
            hidden_trades as find_hidden_trades,
            iceberg_slices,
        )

        # Detected on raw ticks (exact price equality), then its own price
        # columns are converted to display units the same way display_result()
        # converted the core frames -- the overlay must land on the axes it
        # draws over. Legacy-safe like display_result(): only an
        # integer (tick) column is converted, so a pre-tick result whose
        # events/trades already carry display-unit floats is not scaled twice.
        slices = iceberg_slices(raw_result.events, raw_result.trades)
        hidden = find_hidden_trades(
            raw_result.events, raw_result.trades, raw_result.depth_summary
        ).table
        tick_size = getattr(raw_result.config, "tick_size", 1.0)
        decimals = getattr(raw_result.config, "price_decimals", None)

        slices_display = slices.assign(
            price=ticks_to_price_if_integer(
                slices["price"], tick_size, decimals=decimals
            )
        )
        hidden_display = hidden.assign(
            price=ticks_to_price_if_integer(
                hidden["price"], tick_size, decimals=decimals
            ),
            best_bid_price=ticks_to_price_if_integer(
                hidden["best_bid_price"], tick_size, decimals=decimals
            ),
            best_ask_price=ticks_to_price_if_integer(
                hidden["best_ask_price"], tick_size, decimals=decimals
            ),
        )
        return _viz_data.prepare_hidden_liquidity_overlay(
            slices_display, hidden_display
        )
    except Exception as e:  # noqa: BLE001 -- one bad overlay must not sink the gallery
        warnings.warn(
            f"Gallery: the hidden-liquidity overlay failed and is left out: {e!r}",
            UserWarning,
            stacklevel=2,
        )
        return {}


def build_gallery_model(result: PipelineResult) -> GalleryModel:
    """Build the default gallery model from pipeline results.

    Each order-book concept comes from the concept table
    (:mod:`ob_analytics.visualization._concepts`), with a variant at each
    level whose data the run has: a price-level (L2) run has no per-order
    events, so it gets the L2 faces only.  Each face the run cannot draw is
    kept in :attr:`~PlotConcept.unavailable`, with what the face needs.  A
    concept with both an L2 and an L3 variant is
    :attr:`~PlotConcept.comparable`.  The analytics are one
    card per registered metric that applies to the run; callers may append
    more (built with the ``*_card`` helpers) to :attr:`GalleryModel.analytics`.

    Parameters
    ----------
    result : PipelineResult
        Pipeline output.

    Returns
    -------
    GalleryModel

    Notes
    -----
    What every face is drawn from (the run in display units, its busiest
    window and price band) is built on the first call and kept on *result*,
    so a later call, :func:`plot_result` and
    :meth:`~ob_analytics.pipeline.PipelineResult.plot` reuse it.  Each call
    returns a new model, so adding cards to one does not change the next.
    The per-order tables come from
    :meth:`~ob_analytics.pipeline.PipelineResult.lifecycles` and
    :meth:`~ob_analytics.pipeline.PipelineResult.queue`, so a face uses a
    table the result already holds, and builds one only when it is drawn.
    """
    # The metrics report in the instrument's own units, so they read the
    # result before it is converted to display units.
    scene = result._keep("gallery_scene", lambda: _scene(result))
    return GalleryModel(
        concepts=_concept_cards(scene),
        analytics=_metric_cards(result),
        session_tz=result.session_tz,
        size_unit=size_unit_of(result),
        time_cuts=time_cuts_of(result),
        price_unit=price_unit_of(result),
    )


_PAIR = re.compile(r"^([A-Za-z0-9]+)/[A-Za-z]+$")

_BITSTAMP_PAIR = re.compile(r"^([a-z0-9]+?)(usdt|usdc|usd|eur|gbp|btc|eth|pax)$")
"""A Bitstamp pair as the venue writes it, such as ``btcusd``: base, then quote."""


def time_cuts_of(
    result: PipelineResult,
) -> tuple[tuple[pd.Timestamp, pd.Timestamp], ...]:
    """The spans of time *result* has no data in, which a time axis leaves out.

    The spans are read from the run itself and not from a venue's trading
    hours: they are the long gaps
    (:func:`~ob_analytics.visualization._thinning.long_gaps`) between the
    times of the run's events, or of its depth when it has no events.  So a
    venue that changes its hours, or trades through the night, needs no
    change here: a night with data in it is not a gap.  Pass ``time_cuts``
    to :func:`plot_result` to set the spans yourself; an empty list draws
    every time axis whole.
    """

    def read() -> tuple[tuple[pd.Timestamp, pd.Timestamp], ...]:
        clock = result.events if len(result.events) else result.depth
        if "timestamp" not in clock.columns:
            return ()
        return tuple(long_gaps(clock["timestamp"]))

    return result._keep("time_cuts", read)


def size_unit_of(result: PipelineResult) -> str | None:
    """The name of the unit *result*'s sizes are in, when the run records it.

    A run whose rows are tagged with one ``symbol`` written as a pair with a
    slash, such as ``"BTC/USD"``, trades its base asset: the unit is
    ``"BTC"``.  So does a Bitstamp run whose symbol is written the venue's
    way, such as ``"btcusd"``.  A run whose rows are tagged with one prediction-market
    ``venue`` trades what that venue calls its unit: ``"contracts"`` on
    Kalshi and ``"shares"`` on Polymarket.  Any other run gives ``None``: a symbol such as ``"AAPL"``,
    ``"BTC-PERPETUAL"`` or ``"BTC/USD:USD"`` does not say whether the sizes
    are shares, coins or contracts, and a run with no ``symbol`` column says
    nothing.  Pass ``size_unit`` to
    :func:`plot_result` or :func:`generate_gallery` to name the unit yourself.
    """
    return result._keep(
        "size_unit",
        lambda: _pair_base(result) or _prediction_words(result)[0],
    )


PREDICTION_PRICE_UNIT = "0 to 1; pays 1 if the outcome happens"
"""What a price is on a prediction market."""

PREDICTION_SIZE_UNITS = {"kalshi": "contracts", "polymarket": "shares"}
"""The name each prediction-market venue gives the unit it trades."""


def price_unit_of(result: PipelineResult) -> str | None:
    """What a price of *result* is, when the run records its venue.

    A run whose rows are tagged with one prediction-market ``venue``
    (:data:`PREDICTION_SIZE_UNITS`) has prices from 0 to 1: the price of a
    contract that pays 1 if its outcome happens, so the price is also the
    market's probability of the outcome.  Its price axes say so
    (:data:`PREDICTION_PRICE_UNIT`).  Any other run gives ``None`` and its
    price axes read "Price".  Pass ``price_unit`` to :func:`plot_result` or
    :func:`generate_gallery` to say what a price is yourself.
    """
    return result._keep("price_unit", lambda: _prediction_words(result)[1])


def _prediction_words(result: PipelineResult) -> tuple[str | None, str | None]:
    venues = _venues(result)
    if len(venues) != 1:
        return None, None
    unit = PREDICTION_SIZE_UNITS.get(next(iter(venues)))
    return unit, PREDICTION_PRICE_UNIT if unit else None


def _pair_base(result: PipelineResult) -> str | None:
    symbols: set[str] = set()
    for frame in (result.trades, result.events, result.depth):
        if SYMBOL_COLUMN in frame.columns:
            symbols.update(str(s) for s in frame[SYMBOL_COLUMN].dropna().unique())
    if len(symbols) != 1:
        return None
    symbol = next(iter(symbols))
    pair = _PAIR.match(symbol)
    if pair is None and _venues(result) == {"bitstamp"}:
        pair = _BITSTAMP_PAIR.match(symbol)
    return pair.group(1).upper() if pair else None


def _venues(result: PipelineResult) -> set[str]:
    venues: set[str] = set()
    for frame in (result.trades, result.events, result.depth):
        if VENUE_COLUMN in frame.columns:
            venues.update(str(v).lower() for v in frame[VENUE_COLUMN].dropna().unique())
    return venues


def _scene(raw_result: PipelineResult) -> _concepts.Scene:
    """Build what every gallery face of *raw_result* is drawn from.

    The per-order tables come from the result's own accessors, so the plots
    and a caller share one copy, and a table loaded from disk is used as it
    is.  The scene converts each to display units when a face first reads it.
    The overlay detectors need integer-tick prices (exact equality), so they
    read *raw_result*, and they run only when a face that draws the overlay
    asks for it.
    """
    result = _display(raw_result)

    events = result.events
    trades = result.trades
    depth = result.depth
    depth_summary = result.depth_summary

    # The clock that sets the run's length: the events, or the depth on a
    # price-level run, which has no events.
    clock = events if not events.empty else depth

    zoom_start, zoom_end = _zoom_window(trades, clock)
    # One mid-anchored price band feeds every clipped face, so faces that get
    # the same bounds stay comparable on shared axes.
    focus = _viz_data.focus_window(trades)

    offset = clock["timestamp"].min() + pd.Timedelta(minutes=1)
    summary = depth_summary[depth_summary["timestamp"] >= offset]
    if summary.empty or len(summary) == len(depth_summary):
        # A run shorter than a minute keeps its whole summary, so the
        # summary faces draw whenever the run has a summary, as
        # available_concepts says.
        summary = depth_summary
    summary_start, summary_end = _window_over(summary, zoom_start, zoom_end)

    return _concepts.Scene(
        events=events,
        trades=trades,
        depth=depth,
        depth_summary=summary,
        spread=get_spread(depth_summary),
        zoom_start=zoom_start,
        zoom_end=zoom_end,
        summary_start=summary_start,
        summary_end=summary_end,
        focus=focus,
        session_tz=raw_result.session_tz,
        summary_skipped=offset - clock["timestamp"].min()
        if summary is not depth_summary
        else pd.Timedelta(0),
        build_lifecycles=lambda: display_result(
            raw_result.lifecycles(), table="lifecycles", config=raw_result.config
        ),
        build_queue=lambda: display_result(
            raw_result.queue(), table="queue", config=raw_result.config
        ),
        build_overlay=lambda: _hidden_liquidity_overlay(raw_result),
        build_audit=lambda level: _audit_at(raw_result, level),
        priced_zero_to_one=price_unit_of(raw_result) is not None,
    )


def _audit_at(raw_result: PipelineResult, level: Level) -> DataQualitySummary:
    """The data quality summary of *raw_result* at *level*.

    At L3 it is the run's own audit.  At L2 it is the audit of the depth
    table alone, as of a price-level run: the run with its events left out.
    """
    if level is Level.L3:
        return raw_result.audit()
    return replace(raw_result, events=empty_events(), level=Level.L2).audit()


def plot_result(
    result: PipelineResult,
    concept: str,
    level: Level | str | None = _UNSET,
    *,
    backend: str = "matplotlib",
    ax: Axes | None = None,
    theme: PlotTheme | None = None,
    size_unit: str | None = None,
    price_unit: str | None = None,
    **overrides: Any,
) -> Any:
    """Render one plot *concept* straight from a :class:`PipelineResult`.

    The one-liner the gallery is built on, without the gallery: it derives the
    same per-face context (spread, focus window, snapshot) via
    :func:`build_gallery_model` -- the single source of truth for how each
    concept binds to its prepare function -- then prepares and renders the face.
    So ``plot_result(result, "depth_heatmap")`` replaces calling
    ``prepare.depth_heatmap`` with the run's tables yourself.

    Parameters
    ----------
    result : PipelineResult
        Pipeline output (``events`` / ``trades`` / ``depth`` / ``depth_summary``).
    concept : str
        Concept key, e.g. ``"trade_tape"`` (see :data:`available_concepts`).
        The name of a registered metric works too; a metric is level-less, so
        *level* does not apply to it.  A metric measures *result* as it is,
        not converted with :func:`~ob_analytics.display.display_result`, and
        draws what ``result.metric(concept)`` returns.  ``"bars"`` draws
        ``result.bars()`` in display units.
    level : Level or str, optional
        ``"L2"`` / ``"L3"`` (or a :class:`Level`).  Leave it out when *result*
        has the concept at one level; it is required when *result* has the
        concept at both L2 and L3 (an L3 run has most concepts at both).
    backend : str
        ``"matplotlib"`` (default), ``"plotly"``, or ``"bokeh"``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on, as in :func:`~ob_analytics.visualization.plot`
        (Matplotlib only).
    theme : PlotTheme or None
        Theme for this call, on any backend; ``None`` uses
        :data:`~ob_analytics.visualization.DEFAULT_THEME`.
    size_unit : str, optional
        The name of the instrument's unit, such as ``"shares"``, for the size
        axes.  Left out, it is read from the run when the run records it
        (:func:`size_unit_of`), and the axes read "instrument units" when it
        does not.
    price_unit : str, optional
        What a price is on this market, for the price axes.  Left out, it is
        read from the run when the run records it (:func:`price_unit_of`),
        and the axes read "Price" when it does not.
    **overrides
        Extra keyword arguments merged over the prepare call (e.g.
        ``col_bias=0.1`` for the depth heatmap).  For a metric, each goes to
        its ``compute`` when that names it and to its ``prepare`` otherwise,
        e.g. ``bucket_volume=5.0, threshold=0.8`` for ``"vpin"``.  For
        ``"bars"``, each keyword ``result.bars()`` takes goes to it, e.g.
        ``rule="volume", threshold=0.5``.

    Returns
    -------
    A Matplotlib, Plotly or Bokeh figure, per *backend*.

    Raises
    ------
    UnknownNameError
        If *concept* is not built for this result, has no variant at *level*,
        is not drawn by *backend*, or *backend* is not registered.  The
        message names what is available: for a missing backend, the
        backends that draw the plot.
    ConfigError
        If *level* was left out and *result* has *concept* at both L2 and
        L3, or *ax* is given for a backend other than Matplotlib.
    """
    cuts = overrides.pop("time_cuts", None)
    with plot_words(
        result.session_tz,
        size_unit or size_unit_of(result),
        time_cuts_of(result) if cuts is None else cuts,
        price_unit or price_unit_of(result),
    ):
        return _plot_result(
            result, concept, level, backend=backend, ax=ax, theme=theme, **overrides
        )


def _plot_result(
    result: PipelineResult,
    concept: str,
    level: Level | str | None,
    *,
    backend: str,
    ax: Axes | None,
    theme: PlotTheme | None,
    **overrides: Any,
) -> Any:
    """Do what :func:`plot_result` does, with the run's zone and unit set."""
    from ob_analytics.metrics import METRICS

    _load_backend(backend)
    _check_ax(ax, backend)

    # A face registered at a level keeps its name, so a metric with the same
    # name cannot hide it.
    is_face = any(lvl is not None for lvl, _ in _levels.placements(concept))
    metric = None if is_face or concept not in METRICS else METRICS.get(concept)
    if metric is not None and metric.needs.unmet(result) is None:
        # A registered metric is a level-less concept: it has no L2/L3
        # variants, and it measures the run's own frames, so it is drawn
        # without building the gallery model or converting the result.
        resolved = _levels.pick_level(concept, level, backend)
        _levels.require(concept, resolved, backend)
        data = _metric_payload(metric, result, **overrides)
        if theme is not None:
            data["theme"] = theme
        return plot(concept, resolved, backend=backend, ax=ax, **data)

    entry = _concepts.concept(concept)
    face = None if entry is None else entry.faces.get(None)
    if face is not None and face.bind is not None and face.needs is not None:
        if (reason := face.needs.unmet(result)) is not None:
            raise UnknownNameError(
                "concept",
                concept,
                (),
                hint=f"It is not built for this result: {reason}.",
            )
        resolved = _levels.pick_level(concept, level, backend)
        _levels.require(concept, resolved, backend)
        binding = face.bind(result)
        data = binding.prepare(**{**binding.kwargs, **overrides})
        if theme is not None:
            data["theme"] = theme
        return plot(concept, resolved, backend=backend, ax=ax, **data)

    model = build_gallery_model(result)
    concept_map = {c.key: c for c in model.concepts if c.variants}
    unavailable = next((c.unavailable for c in model.concepts if c.key == concept), {})
    pc = concept_map.get(concept)
    if pc is None:
        metric_names = sorted(spec.name for spec in model.analytics)
        built_elsewhere = bool(_levels.placements(concept)) or concept in METRICS
        reason = None if metric is None else metric.needs.unmet(result)
        if reason is not None:
            hint = f"It is not built for this result: {reason}."
        elif unavailable:
            hint = f"It is not built for this result. {_needs_text(unavailable)}"
        elif face is not None and metric is None:
            hint = (
                "A result does not draw it. Prepare it with "
                f"prepare.{concept}(...) and draw it with plot({concept!r}, ...)."
            )
        elif built_elsewhere:
            hint = "It is not built for this result."
        else:
            hint = None
        raise UnknownNameError(
            "concept", concept, sorted(concept_map) + metric_names, hint=hint
        )

    resolved = _levels.pick_level(concept, level, backend, pc.variants)
    spec = None if resolved is None else pc.at(resolved)
    if spec is None:
        have = ", ".join(sorted(lvl.value for lvl in pc.variants))
        hint = f"It is drawn at {have}."
        if resolved is not None and resolved in unavailable:
            hint = f"{hint} {_needs_text({resolved: unavailable[resolved]})}"
        raise UnknownNameError(
            f"{_kind_text([resolved]).removeprefix('at ')} concept",
            concept,
            (),
            hint=hint,
        )
    _levels.require(concept, resolved, backend)

    data = spec.prepare(**{**spec.prep_kwargs, **overrides})
    if theme is not None:
        data["theme"] = theme
    return plot(concept, resolved, backend=backend, ax=ax, **data)


def _needs_text(unavailable: dict[Level, str]) -> str:
    """Say what each face in *unavailable* needs, one sentence per level."""
    return " ".join(
        f"At {level}, {reason}."
        for level, reason in sorted(unavailable.items(), key=lambda kv: kv[0].value)
    )


def available_concepts(result: PipelineResult) -> dict[str, list[str]]:
    """Concept keys built for *result*, mapped to their available level names.

    A discoverability companion to :func:`plot_result`: shows what
    ``plot_result(result, concept, level=...)`` can render for this dataset
    (which varies by format -- e.g. ``hidden_executions`` is LOBSTER-only).
    It reads what each face needs from the concept table and checks *result*
    for it, so it draws nothing and builds no gallery model.

    A registered metric is listed too, with an empty level list: a metric is
    level-less, so ``plot_result(result, "amihud")`` takes no ``level=``.
    So is a level-less concept drawn from the result itself, such as
    ``"bars"``.
    """
    from ob_analytics.metrics import applicable_metrics

    concepts: dict[str, list[str]] = {}
    for entry in _concepts.CONCEPTS:
        drawn = sorted(
            level.value
            for level, face in entry.faces.items()
            if level is not None
            and face.needs is not None
            and face.needs.unmet(result) is None
        )
        if drawn:
            concepts[entry.key] = drawn
        face = entry.faces.get(None)
        if (
            face is not None
            and face.bind is not None
            and face.needs is not None
            and face.needs.unmet(result) is None
        ):
            concepts[entry.key] = []
    metrics = {m.name: [] for m in applicable_metrics(result) if m.name not in concepts}
    return {**concepts, **metrics}


def bars_card(bars: pd.DataFrame, *, label: str = "") -> PlotSpec:
    """Build a bars card for :attr:`GalleryModel.analytics`.

    *bars* is a table from :func:`ob_analytics.bars.bars`.  *label* names
    the rule and threshold it was cut with and is shown in the chart title;
    the default reads them off the frame.  Prices are drawn as they arrive, so
    cut the bars from a display-unit trades frame (see
    :func:`~ob_analytics.display.display_result`) when the rest of the gallery is
    in the quote currency.
    """
    label = label or _viz_data.bars_label(bars)
    rule = bars.attrs.get("bar_rule")
    return PlotSpec(
        # The file stem, so two cuts of the same trades do not overwrite each
        # other's image; the concept both of them draw under is "bars".
        f"bars_{rule}" if rule else "bars",
        f"Bars ({label})" if label else "Bars",
        "bars",
        _viz_data.prepare_bars_data,
        {"bars": bars, "label": label},
    )


def trade_imbalance_by_window_card(
    trades: pd.DataFrame,
    *,
    windows: tuple[str, ...] = TRADE_IMBALANCE_WINDOWS,
    grid: str = "5s",
    start_time: pd.Timestamp | None = None,
    end_time: pd.Timestamp | None = None,
) -> PlotSpec:
    """Build a trade-imbalance-by-window card for :attr:`GalleryModel.analytics` (one band per window).

    Parameters
    ----------
    trades : pandas.DataFrame
        The trades.
    windows : tuple of str, optional
        The lengths of the trailing windows, one band each.  Left out, they
        are :data:`~ob_analytics.flow_toxicity.TRADE_IMBALANCE_WINDOWS`.
    grid : str, optional
        The time between two values of a band, ``"5s"`` by default.
    start_time, end_time : pandas.Timestamp, optional
        The window to draw.  ``None`` (the default) is the first and the last
        time of *trades*.
    """
    return PlotSpec(
        "trade_imbalance_by_window",
        "Trade Imbalance by Window",
        "trade_imbalance_by_window",
        _viz_data.prepare_trade_imbalance_by_window_data,
        {
            "trades": trades,
            "windows": windows,
            "grid": grid,
            "start_time": start_time,
            "end_time": end_time,
        },
    )


def kyle_lambda_card(kyle_result: Any) -> PlotSpec:
    """Build a Kyle's lambda card for :attr:`GalleryModel.analytics`.

    The title gives lambda only when the card draws its fit line: when the
    fit has at least :data:`~ob_analytics.flow_toxicity.KYLE_MIN_WINDOWS`
    windows.

    Parameters
    ----------
    kyle_result : KyleLambdaResult
        What :func:`~ob_analytics.flow_toxicity.kyle_lambda` returns.
    """
    from ob_analytics.flow_toxicity import KYLE_MIN_WINDOWS

    title = "Kyle's Lambda"
    if kyle_result.n_windows >= KYLE_MIN_WINDOWS:
        title = f"Kyle's Lambda (lambda={kyle_result.lambda_:.4f})"
    return PlotSpec(
        "kyle_lambda",
        title,
        "kyle_lambda",
        _viz_data.prepare_kyle_lambda_data,
        {"kyle_result": kyle_result},
    )


def trading_halts_card(trades: pd.DataFrame, halts: pd.DataFrame) -> PlotSpec:
    """Build a trading-halts card for :attr:`GalleryModel.analytics`.

    LOBSTER halts are not part of the slim :class:`PipelineResult`; read them
    from :attr:`~ob_analytics.lobster.LobsterLoader.trading_halts` and pass
    them here.

    Parameters
    ----------
    trades : pandas.DataFrame
        The trades, for the price line.
    halts : pandas.DataFrame
        The halts to shade.
    """
    return PlotSpec(
        "trading_halts",
        "Trading Halts",
        "trading_halts",
        _viz_data.prepare_trading_halts_data,
        {"trades": trades, "halts": halts},
    )


@dataclass
class _Panel:
    """One column within a gallery card: what to render and how to display it.

    The render coordinate (``concept``/``level``/``prepare``) drives
    :func:`ob_analytics.visualization.plot`; the display fields
    (``backend``/``stem``/``label``/...) drive the HTML.  ``rendered`` and
    ``reason`` are set by the render loop and consumed by :func:`_render_panel`.
    A panel with no ``prepare`` is a face the run cannot draw: ``reason``
    says what it needs, and the render loop skips it.
    """

    concept: str
    level: Level | None
    prepare: Callable[..., dict] | None
    prep_kwargs: dict[str, Any]
    backend: str
    stem: str
    label: str
    panel_cls: str
    role: str  # "primary" | "secondary" | "equal"
    rendered: bool = False
    reason: str = ""  # why the panel was not drawn, shown on the card


@dataclass
class _Card:
    """A gallery card: a title, one panel per column, and a how-to-read note."""

    title: str
    panels: list[_Panel]
    note: str = ""


_LEVEL_LABEL: dict[Level, str] = {
    Level.L2: "L2 -- MBP (aggregate)",
    Level.L3: "L3 -- MBO (per order)",
}


def _panel_cls(backend: str) -> str:
    style = _BACKEND_STYLES.get(backend)
    return style.panel_cls if style else f"{backend}-panel"


def _backend_panels(
    concept: str,
    level: Level | None,
    spec: PlotSpec,
    stem: str,
    backends: list[str],
) -> list[_Panel]:
    """One panel per backend (the column axis for l2/l3/both views)."""
    panels: list[_Panel] = []
    for i, backend in enumerate(backends):
        panels.append(
            _Panel(
                concept=concept,
                level=level,
                prepare=spec.prepare,
                prep_kwargs=spec.prep_kwargs,
                backend=backend,
                stem=stem,
                label=_backend_label(backend),
                panel_cls=_panel_cls(backend),
                role="primary" if i == 0 else "secondary",
            )
        )
    return panels


def _needs_panel(concept: str, level: Level, reason: str, backend: str) -> _Panel:
    """The one panel of a face the run cannot draw: it says what the face needs."""
    return _Panel(
        concept=concept,
        level=level,
        prepare=None,
        prep_kwargs={},
        backend=backend,
        stem=f"{concept}.{level}",
        label=_LEVEL_LABEL[level],
        panel_cls=_panel_cls(backend),
        role="equal",
        reason=f"This run cannot draw this face: {reason}.",
    )


def _comparison_backend(backends: list[str]) -> str:
    """The single backend used for the side-by-side L2|L3 comparison view."""
    return "plotly" if "plotly" in backends else backends[0]


def _project(
    model: GalleryModel,
    view: str,
    backends: list[str],
) -> list[_Card]:
    """Project *model* into gallery cards for *view*.

    ``l2`` / ``l3`` / ``both`` lay each selected face across the *backend*
    column axis, then the analytics, which have no level; ``comparison`` pairs the
    L2 and L3 faces of each :attr:`~PlotConcept.comparable` concept in a single
    card with an L2|L3 column axis on one backend.
    """
    if view not in VIEWS:
        raise UnknownNameError("gallery view", view, VIEWS)

    if view == "comparison":
        backend = _comparison_backend(backends)
        cards = []
        for concept in model.concepts:
            # Comparable concepts get an L2|L3 column pair; single-face
            # concepts get a one-column card labeled "L2-only" / "L3-only"
            # rather than being dropped from the view silently.  A face the
            # run cannot draw keeps its column, which says what it needs.
            panels = []
            faces = {**concept.variants, **concept.unavailable}
            for level in sorted(faces, key=lambda lvl: lvl.value):
                if level in concept.unavailable:
                    panel = _needs_panel(
                        concept.key, level, concept.unavailable[level], backend
                    )
                    if len(faces) == 1:
                        panel.label = f"{panel.label}  ·  {level.value}-only"
                    panels.append(panel)
                    continue
                spec = concept.variants[level]
                label = _LEVEL_LABEL[level]
                if len(faces) == 1:
                    label = f"{label}  ·  {level.value}-only"
                panels.append(
                    _Panel(
                        concept=concept.key,
                        level=level,
                        prepare=spec.prepare,
                        prep_kwargs=spec.prep_kwargs,
                        backend=backend,
                        stem=f"{concept.key}.{level}",
                        label=label,
                        panel_cls=_panel_cls(backend),
                        role="equal",
                    )
                )
            cards.append(_Card(concept.title, panels, note=concept.note))
        return cards

    levels_for_view = {
        "l2": (Level.L2,),
        "l3": (Level.L3,),
        "both": (Level.L2, Level.L3),
    }[view]

    cards = []
    for concept in model.concepts:
        for level in levels_for_view:
            spec = concept.at(level)
            title = f"{concept.title} -- {level}"
            if spec is None:
                if level in concept.unavailable:
                    panel = _needs_panel(
                        concept.key, level, concept.unavailable[level], backends[0]
                    )
                    cards.append(_Card(title, [panel], note=concept.note))
                continue
            stem = f"{concept.key}.{level}"
            cards.append(
                _Card(
                    title,
                    _backend_panels(concept.key, level, spec, stem, backends),
                    note=concept.note,
                )
            )

    # Analytics are level-less: every leveled view includes them.
    for spec in model.analytics:
        cards.append(
            _Card(
                spec.title,
                _backend_panels(spec.plot_name, None, spec, spec.name, backends),
                note=spec.note,
            )
        )
    return cards


def generate_gallery(
    result: PipelineResult | None,
    output_dir: str | Path,
    *,
    model: GalleryModel | None = None,
    view: str = "both",
    backends: list[str] | None = None,
    title: str = "ob-analytics Plot Gallery",
    size_unit: str | None = None,
    price_unit: str | None = None,
) -> Path:
    """Render a gallery view and write a standalone HTML page.

    Parameters
    ----------
    result : PipelineResult or None
        Pipeline output.  May be ``None`` when *model* is supplied (the result
        is only consulted by :func:`build_gallery_model`).
    output_dir : str or Path
        Root directory for gallery output.
    model : GalleryModel, optional
        Inventory to render.  Defaults to :func:`build_gallery_model`.
    view : str
        One of ``"l2"``, ``"l3"``, ``"both"`` (default), ``"comparison"``.
    backends : list of str, optional
        Backends to render.  Defaults to ``["plotly", "matplotlib"]`` when
        plotly is installed (plotly is the primary column), else
        ``["matplotlib"]``.  Pass ``"bokeh"`` explicitly to add a Bokeh
        column -- it is not auto-detected like plotly since it covers only
        seventeen concepts (``trade_tape``, ``depth_heatmap``,
        ``book_snapshot``, ``depth_chart``, ``order_outcome``,
        ``event_rate``, ``time_of_day``, ``order_lifetime``, ``book_shape``,
        ``spread``, ``cost_to_trade``, ``trade_size``, ``volume_profile``,
        ``cumulative_signed_volume``, ``mid_response``, ``data_quality`` and
        ``book_signals``);
        other concepts render as "Not available" in that column.  In
        ``comparison`` view the backend axis collapses to a single backend
        (plotly if available) so the two columns carry L2 vs L3.
    title : str
        Gallery page title.
    size_unit : str, optional
        The name of the instrument's unit, such as ``"shares"``, for the size
        axes.  Left out, the model's ``size_unit`` is used, which
        :func:`build_gallery_model` reads from the run when the run records
        it; the axes read "instrument units" when it does not.
    price_unit : str, optional
        What a price is on this market, for the price axes.  Left out, the
        model's ``price_unit`` is used (:func:`price_unit_of`).

    Returns
    -------
    Path
        Path to the generated HTML gallery file.

    Notes
    -----
    Every time axis is drawn on the clock of the model's ``session_tz`` (the
    run's session time zone) and its label names the zone; without one the
    axes are in UTC.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if backends is None:
        try:
            import plotly  # noqa: F401

            backends = ["plotly", "matplotlib"]
        except ImportError:
            backends = ["matplotlib"]

    if model is None:
        if result is None:
            raise ConfigError(
                "generate_gallery requires either `result` or an explicit `model`."
            )
        model = build_gallery_model(result)

    cards = _project(model, view, backends)

    # Load each backend the cards draw once, before the placement check reads
    # the registry.  The comparison view draws one backend, so it loads one.
    drawn = list(dict.fromkeys(p.backend for card in cards for p in card.panels))
    unloaded: dict[str, str] = {}
    for backend in drawn:
        try:
            _load_backend(backend)
        except Exception as e:  # noqa: BLE001 -- the other backends still draw
            unloaded[backend] = (
                str(e)  # a name that was never registered: the error names it
                if backend not in _BACKEND_MODULES
                else f"The {backend!r} backend could not be loaded: {e}"
            )
    loaded = frozenset(drawn).difference(unloaded)

    rendered_dirs: set[str] = set()
    logged: set[str] = set()
    for card in cards:
        logger.info("Gallery: generating {}", card.title)
        # The backend columns of a card share one prepared payload, so the
        # prepare step runs (and logs) once per face, not once per backend.
        prepared: dict[tuple[int, int], dict | Exception] = {}
        for panel in card.panels:
            if panel.prepare is None:  # a face the run cannot draw
                continue
            panel.reason = unloaded.get(panel.backend) or _misplaced(panel, loaded)
            if panel.reason:
                if panel.reason not in logged:
                    logger.warning("Gallery: {}", panel.reason)
                    logged.add(panel.reason)
                continue
            drawn_by = _levels.backends(panel.concept, panel.level)
            if drawn_by and panel.backend not in drawn_by:
                # The registry says other backends draw this plot and this one
                # does not (the book replay is Plotly only), so this backend is
                # not asked for it and there is no failure to warn about.  When
                # the gallery was not asked for any of those backends, the card
                # says which one would draw it.  (One that failed to load says
                # so in its own column.)
                if not set(drawn) & set(drawn_by):
                    panel.reason = _drawn_elsewhere(drawn_by)
                continue
            if panel.backend not in rendered_dirs:
                (out / panel.backend).mkdir(parents=True, exist_ok=True)
                rendered_dirs.add(panel.backend)
            with plot_words(
                model.session_tz,
                size_unit or model.size_unit,
                model.time_cuts,
                price_unit or model.price_unit,
            ):
                panel.rendered = _render_and_save(panel, out, plt, prepared)
        for extra in (_payload_note(prepared), _thinned_note(prepared)):
            if extra:
                card.note = f"{card.note} {extra}" if card.note else extra

    coverage = _fill_coverage_card(result)
    if coverage is not None:
        cards.insert(0, coverage)
    html_path = out / "gallery.html"
    _write_gallery_html(html_path, cards, title)
    logger.info("Gallery: {} cards ({} view) saved to {}", len(cards), view, out)
    return html_path


def _fill_coverage_card(result: PipelineResult | None) -> _Card | None:
    """A card saying what share of the printed trade volume the trades hold.

    A Databento run builds its trades from the fills, and a trade with no
    fill behind it (an auction, say) is not among them.  When the fills hold
    less volume than the trade prints, every trade plot shows only part of
    what traded, and this card, placed first, says how much.  Otherwise it
    is ``None``.
    """
    from ob_analytics.schemas import FILLED_TRADE_VOLUME_ATTR, PRINTED_TRADE_VOLUME_ATTR

    if result is None:
        return None
    attrs = result.events.attrs
    filled = int(attrs.get(FILLED_TRADE_VOLUME_ATTR, 0))
    printed = int(attrs.get(PRINTED_TRADE_VOLUME_ATTR, 0))
    if not 0 < filled < printed:
        return None
    share = filled / printed
    shown = f"{share:.0%}" if 0.01 <= share <= 0.99 else f"{share:.2%}"
    return _Card(
        "Trades shown",
        [],
        note=(
            f"The trade plots show {shown} of the printed trade "
            "volume: they are built from the fills, and trades with no fill "
            "behind them (auctions, trades against hidden orders) are left out."
        ),
    )


def _misplaced(panel: _Panel, backends: frozenset[str]) -> str:
    """Say why *panel* does not match its registered renderers, or return ``""``.

    The model decides how a panel is drawn: a :class:`PlotConcept` in
    :attr:`GalleryModel.concepts` is drawn at the level of each variant, and a
    :class:`PlotSpec` in :attr:`GalleryModel.analytics` is drawn level-less.
    The concept table (with any plug-in renderers) decides it separately,
    from the levels it declares the plot at.  Only the renderers on *backends*, the gallery's own
    loaded backends, are read, so the answer does not depend on what else was
    imported.  The panel does not match when it is the other kind, or when
    none of *backends* has a renderer at its level.  The text says how to fix
    the model.  A plot drawn by another of *backends* but not by this one is
    not a mismatch, and neither is a plot none of them draws, so both return
    ``""``.
    """
    levels = {lvl for lvl, b in _levels.placements(panel.concept) if b in backends}
    if not levels:
        return ""
    registered = f"{panel.concept!r} is registered {_kind_text(levels)}"
    if not _same_kind(next(iter(levels)), panel.level):
        if panel.level is None:
            return (
                f"{registered}, but the gallery model has it in analytics, which "
                "is drawn level-less. Add it to GalleryModel.concepts as a "
                "PlotConcept instead."
            )
        return (
            f"{registered}, but the gallery model has it in concepts, which is "
            "drawn at a level. Add it to GalleryModel.analytics as a PlotSpec "
            "instead."
        )
    if panel.level is not None and panel.level not in levels:
        return (
            f"{registered}, but its PlotConcept has a variant at {panel.level}. "
            f"Remove that variant, or register a renderer at {panel.level}."
        )
    return ""


def _drawn_elsewhere(backends: tuple[str, ...]) -> str:
    """Say that only *backends*, none of them in the gallery, draw a plot."""
    names = " or ".join(_backend_label(b) for b in backends)
    verb, them = ("draws", "it") if len(backends) == 1 else ("draw", "them")
    return f"Only {names} {verb} this plot, and this gallery does not use {them}."


def _backend_label(backend: str) -> str:
    style = _BACKEND_STYLES.get(backend)
    return style.label if style else backend.capitalize()


def _payload_note(prepared: dict[tuple[int, int], dict | Exception]) -> str:
    """The first ``note`` a card's prepared payloads carry, or ``""``.

    A prepare step that changed a setting for the gallery, or left something
    out, says so in its payload's ``note``, and the card shows it after its
    own note.
    """
    for payload in prepared.values():
        if isinstance(payload, dict) and payload.get("note"):
            return str(payload["note"])
    return ""


def _thinned_note(prepared: dict[tuple[int, int], dict | Exception]) -> str:
    """Say that a card's lines show thinned data, or return ``""``.

    A prepare step that thinned its series puts a
    :class:`~ob_analytics.visualization._thinning.Thinned` in its payload's
    ``thinned``; the card says how many rows the lines show.
    """
    for payload in prepared.values():
        if isinstance(payload, dict) and isinstance(payload.get("thinned"), Thinned):
            return payload["thinned"].note
    return ""


NO_WEBGL_NOTE = (
    "This plot has more points than a browser draws without WebGL, and WebGL "
    "is off in this browser. Turn on hardware acceleration in the browser's "
    "settings to see the plot. The Matplotlib backend draws the same plot as "
    "a picture."
)

_NO_WEBGL_SCRIPT = """
(function () {
  var gl = null;
  try {
    var canvas = document.createElement("canvas");
    gl = canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
  } catch (e) {}
  if (gl) { return; }
  var plot = document.getElementById("{plot_id}");
  var note = document.createElement("p");
  note.className = "ob-no-webgl";
  note.setAttribute("role", "alert");
  note.style.cssText =
    "font: 15px sans-serif; margin: 16px; padding: 12px; border: 1px solid #888;";
  note.textContent = %s;
  plot.parentNode.insertBefore(note, plot);
})();
"""


def _no_webgl_script(fig: Any) -> str | None:
    """The script a Plotly page runs to say that it needs WebGL, or ``None``.

    A face with more points than :data:`~ob_analytics.visualization._plotly.WEBGL_FROM`
    in one trace is drawn with WebGL, because SVG is too slow for it.  In a
    browser with WebGL off, Plotly draws no plot and writes only that WebGL
    is not supported.  The script puts :data:`NO_WEBGL_NOTE` over that, which
    says what to do.  A figure with no WebGL trace
    needs no script.
    """
    if not any(str(trace.type).endswith("gl") for trace in fig.data):
        return None
    return _NO_WEBGL_SCRIPT % json.dumps(NO_WEBGL_NOTE)


def _fit_panel_width(fig: Any) -> None:
    """Let a Bokeh figure take the width of the gallery panel it is shown in.

    A Bokeh figure has a fixed width in pixels.  In a gallery column narrower
    than that it would be cut off, with a scrollbar.  The height stays as the
    face set it.
    """
    from bokeh.models import LayoutDOM

    for model in fig.select({"type": LayoutDOM}):
        model.sizing_mode = "stretch_width"


def _render_and_save(
    panel: _Panel,
    out: Path,
    plt: Any,
    prepared: dict[tuple[int, int], dict | Exception],
) -> bool:
    """Render one panel to a figure and persist it; return success.

    *prepared* caches payloads by (prepare function, keyword arguments) so
    panels of one card that differ only by backend prepare once.  Renderers
    do not modify their payload, so sharing it is safe.  A prepare that
    raises is cached as its error, so it is not run again for the next
    backend.
    """
    assert panel.prepare is not None  # the render loop skips the needs panels
    key = (id(panel.prepare), id(panel.prep_kwargs))
    if key not in prepared:
        try:
            prepared[key] = panel.prepare(**panel.prep_kwargs)
        except Exception as e:  # noqa: BLE001 -- one bad panel must not sink the gallery
            warnings.warn(
                f"Gallery: {panel.backend} {panel.stem} failed: {e}",
                UserWarning,
                stacklevel=2,
            )
            prepared[key] = e
    payload = prepared[key]
    if isinstance(payload, Exception):
        # Where a metric is computed, so the card says why it has no plot.
        panel.reason = f"Preparing the data failed: {payload}"
        return False
    try:
        fig = plot(panel.concept, panel.level, backend=panel.backend, **payload)
    except Exception as e:  # noqa: BLE001
        warnings.warn(
            f"Gallery: {panel.backend} {panel.stem} failed: {e}",
            UserWarning,
            stacklevel=2,
        )
        panel.reason = f"Drawing the plot failed: {e}"
        return False

    target = out / panel.backend / panel.stem
    try:
        if panel.backend == "matplotlib":
            save_figure(fig, f"{target}.png")
            plt.close(fig)
        elif panel.backend == "plotly":
            fig.write_html(
                f"{target}.html",
                include_plotlyjs="cdn",
                post_script=_no_webgl_script(fig),
            )
        elif panel.backend == "bokeh":
            from bokeh.io import save as bokeh_save

            _fit_panel_width(fig)
            bokeh_save(
                fig, filename=f"{target}.html", resources="cdn", title=panel.stem
            )
        else:  # custom backend: best-effort PNG
            save_figure(fig, f"{target}.png")
        return True
    except Exception as e:  # noqa: BLE001
        warnings.warn(
            f"Gallery: persisting {panel.backend} {panel.stem} failed: {e}",
            UserWarning,
            stacklevel=2,
        )
        panel.reason = f"Saving the plot failed: {e}"
        return False


@dataclass(frozen=True)
class _BackendStyle:
    """Per-backend display metadata for the gallery HTML."""

    label: str
    panel_cls: str


_BACKEND_STYLES: dict[str, _BackendStyle] = {
    "plotly": _BackendStyle("Plotly", "plotly-panel"),
    "matplotlib": _BackendStyle("Matplotlib", "mpl-panel"),
    "bokeh": _BackendStyle("Bokeh", "bokeh-panel"),
}


def _render_panel(panel: _Panel, escaped_title: str) -> str:
    """Render one ``<div class="panel">`` for a card column."""
    classes = f"panel {panel.panel_cls} panel-{panel.role}"

    if not panel.rendered:
        body = '<p class="na">Not available</p>'
        if panel.reason:
            body += f'<p class="na-reason">{html_mod.escape(panel.reason)}</p>'
    elif panel.backend == "plotly":
        body = (
            f'<iframe src="plotly/{panel.stem}.html" loading="lazy" '
            f'title="{escaped_title} ({panel.label})"></iframe>'
        )
    elif panel.backend == "bokeh":
        body = (
            f'<iframe src="bokeh/{panel.stem}.html" loading="lazy" '
            f'title="{escaped_title} ({panel.label})"></iframe>'
        )
    elif panel.backend == "matplotlib":
        body = (
            f'<img src="matplotlib/{panel.stem}.png" alt="{escaped_title}" '
            f'onclick="zoom(this.src)">'
        )
    else:
        body = (
            f'<img src="{panel.backend}/{panel.stem}.png" alt="{escaped_title}" '
            f'onclick="zoom(this.src)">'
        )

    return f'<div class="{classes}"><h3>{panel.label}</h3>{body}</div>'


def _write_gallery_html(
    path: Path,
    cards: list[_Card],
    title: str,
) -> None:
    """Write the standalone HTML gallery page from projected *cards*."""
    rendered_cards: list[str] = []
    for card in cards:
        escaped_title = html_mod.escape(card.title)
        panels = "".join(_render_panel(p, escaped_title) for p in card.panels)
        note_html = (
            f'<div class="card-note">{html_mod.escape(card.note)}</div>'
            if card.note
            else ""
        )
        rendered_cards.append(
            '<div class="card">'
            f'<div class="card-title">{escaped_title}</div>'
            f"{note_html}"
            f'<div class="card-body">{panels}</div></div>'
        )

    escaped_title = html_mod.escape(title)
    content = (
        "\n".join(rendered_cards)
        if rendered_cards
        else ('<p class="empty">No plots for this view.</p>')
    )

    html = f"""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{escaped_title}</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  background:#1a1a2e;color:#e0e0e0;padding:20px}}
h1{{text-align:center;margin-bottom:24px;color:#e94560}}
.card{{margin-bottom:32px;border:1px solid #333;border-radius:8px;
  overflow:hidden;background:#16213e}}
.card-title{{background:#0f3460;padding:12px 20px;font-size:1.1em;
  font-weight:600;color:#e94560}}
.card-note{{padding:8px 20px;font-size:.9em;color:#9fb3c8;background:#10182e;
  border-bottom:1px solid #333;font-style:italic}}
.card-body{{display:flex;gap:0}}
.panel{{text-align:center;padding:10px;min-width:0}}
.panel-primary{{flex:2}}
.panel-secondary{{flex:1}}
.panel-equal{{flex:1}}
.panel+.panel{{border-left:1px solid #333}}
.panel h3{{margin-bottom:8px;font-size:.85em;text-transform:uppercase;letter-spacing:1px}}
.mpl-panel h3{{color:#81c784}}
.plotly-panel h3{{color:#ffb74d}}
.bokeh-panel h3{{color:#4fc3f7}}
.panel img{{max-width:100%;height:auto;border-radius:4px;cursor:pointer;transition:transform .2s}}
.panel img:hover{{transform:scale(1.02)}}
.panel iframe{{width:100%;border:none;border-radius:4px;background:#1e1e1e}}
.panel-primary iframe{{height:600px}}
.panel-secondary iframe{{height:300px}}
.panel-equal iframe{{height:500px}}
.panel .na{{color:#666;font-style:italic;margin-top:40px}}
.panel .na-reason{{color:#9fb3c8;font-size:.9em;margin:8px 16px 0}}
.empty{{text-align:center;color:#888;font-style:italic;margin-top:40px}}
.overlay{{display:none;position:fixed;top:0;left:0;width:100%;height:100%;
  background:rgba(0,0,0,.9);z-index:1000;justify-content:center;
  align-items:center;cursor:zoom-out}}
.overlay.active{{display:flex}}
.overlay img{{max-width:95%;max-height:95%}}
</style>
</head>
<body>
<h1>{escaped_title}</h1>
{content}
<div class="overlay" id="lb" onclick="this.classList.remove('active')">
  <img id="lb-img" src="">
</div>
<script>
function zoom(s){{document.getElementById("lb-img").src=s;document.getElementById("lb").classList.add("active")}}
</script>
</body>
</html>"""

    # The page declares UTF-8, so write it as UTF-8 whatever the locale is.
    path.write_text(html, encoding="utf-8")
