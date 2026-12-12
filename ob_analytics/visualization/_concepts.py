"""Every plot the package draws, declared once.

A plot is a coordinate ``(concept, level, backend)``: what it shows, at which
resolution (``Level.L2``, ``Level.L3``, or ``None`` for a level-less
analytic), and which library draws it.  :data:`CONCEPTS` declares each
concept once: its gallery title and note, and at each level the backends
that draw it, the data it needs, and how the gallery binds that data from a
run.  :data:`PLOTS` is the same table keyed by the coordinate.

An L2 face needs only aggregated data: the depth table, the depth summary
and the trades.  So every L2 face draws on a price-level run, and on a
per-order run it shows the aggregated view of the same book.  A face that
needs per-order events is an L3 face.

The gallery, :func:`~ob_analytics.visualization.plot_result` and
:func:`~ob_analytics.visualization.plot` read this table to know where a plot
is drawn, so a backend a plot does not have is a declared fact (the book
replay is Plotly only) rather than a missing registration.  The backend
modules only draw: each marks its renderers with
:func:`~ob_analytics.visualization._renderers.renders`, which registers a
function at its coordinate when the module is imported.  A test checks that
the built-in backends register exactly the coordinates of this table.

A plot registered straight into :data:`~ob_analytics.visualization.RENDERERS`
by another package (a plug-in plot or backend) is not in this table.
:func:`~ob_analytics.visualization._levels.placements` adds those
registrations to the table's, so a plug-in plot is found the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from ob_analytics.book import order_book
from ob_analytics.depth import _readable_mid, price_level_changes, price_level_snapshots
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import Level, Needs
from ob_analytics.quality import DataQualitySummary
from ob_analytics.visualization import _data, _levels
from ob_analytics.visualization._clock import UTC, on_clock
from ob_analytics.visualization._renderers import RendererKey

L2, L3 = Level.L2, Level.L3

BUILTIN_BACKENDS: tuple[str, ...] = ("matplotlib", "plotly", "bokeh")

_ALL = BUILTIN_BACKENDS
_MPL_PLOTLY = ("matplotlib", "plotly")
_PLOTLY = ("plotly",)


SNAPSHOT_MIN_QUOTES = 100
"""The fewest quotes a zoom window needs before the book faces look in it for
a moment more usual than its end."""


@dataclass
class Scene:
    """What every gallery face of one run is drawn from.

    The gallery builds one scene per run, in display units, and each face
    takes its data from it.  So faces that show the same window, or the same
    price band, get the same bounds.

    Attributes
    ----------
    events, trades, depth : pandas.DataFrame
        The run's tables.  ``events`` is empty on a price-level (L2) run.
    depth_summary : pandas.DataFrame
        The depth summary without its first minute, while the book fills.
    spread : pandas.DataFrame
        The best bid and ask through time.
    zoom_start, zoom_end : pandas.Timestamp
        The busiest stretch of the run (:func:`~ob_analytics.visualization.busiest_window`).
        The book faces show the book at :attr:`snapshot_time`, most often its end.
    summary_start, summary_end : pandas.Timestamp
        The window of the depth-summary faces: the zoom window when it holds
        a summary row, else the whole summary.
    focus : FocusWindow
        The price band the clipped faces share.
    session_tz : str or None
        The time zone of the run's trading session
        (:attr:`~ob_analytics.pipeline.PipelineResult.session_tz`), or
        ``None`` when the source knows none.
    summary_skipped : pandas.Timedelta
        How much of the run's start ``depth_summary`` leaves out: one minute,
        or nothing on a run shorter than that.
    priced_zero_to_one : bool
        Whether the run is a prediction market, whose price is between 0 and
        1.  The volume profile then draws the value traded at each price.
    build_lifecycles, build_queue : callable
        Return the run's lifecycles and touch queue in display units.  The
        gallery reads them from the result's own accessors, so a table the
        result already holds, built or loaded from disk, is not built again.
    build_overlay : callable
        Returns the hidden-liquidity overlay of the whole run, or an empty
        dict when there is none.  The depth heatmap and the per-order
        activity map cut it to the window they draw, and the hidden
        executions card draws its trades.
    build_audit : callable
        Takes a level and returns a data quality summary.  At L2 it is the
        audit of the depth table alone; at L3 it is the run's own audit,
        whatever the run's level.  On a price-level (L2) run the two are the
        same.
    """

    events: pd.DataFrame
    trades: pd.DataFrame
    depth: pd.DataFrame
    depth_summary: pd.DataFrame
    spread: pd.DataFrame
    zoom_start: pd.Timestamp
    zoom_end: pd.Timestamp
    summary_start: pd.Timestamp
    summary_end: pd.Timestamp
    focus: _data.FocusWindow
    session_tz: str | None
    summary_skipped: pd.Timedelta
    build_lifecycles: Callable[[], pd.DataFrame] = field(repr=False, compare=False)
    build_queue: Callable[[], pd.DataFrame] = field(repr=False, compare=False)
    build_overlay: Callable[[], dict[str, pd.DataFrame]] = field(
        repr=False, compare=False
    )
    build_audit: Callable[[Level], DataQualitySummary] = field(
        repr=False, compare=False
    )
    priced_zero_to_one: bool = False

    @property
    def per_order(self) -> bool:
        """Whether the run has per-order events (an L3 run)."""
        return not self.events.empty

    @property
    def classified(self) -> bool:
        """Whether the events carry the ``type`` the book rebuild reads."""
        return self.per_order and "type" in self.events.columns

    @property
    def price_band(self) -> dict[str, float | None]:
        """The focus band as the ``price_from``/``price_to`` keywords."""
        return {"price_from": self.focus.price_from, "price_to": self.focus.price_to}

    @cached_property
    def price_level_book(self) -> Any:
        """The book at :attr:`snapshot_time` from the depth table, or ``None``."""
        if self.depth.empty:
            return None
        return price_level_snapshots(self.depth, times=[self.snapshot_time])[0]

    @cached_property
    def per_order_book(self) -> Any:
        """The book at :attr:`snapshot_time` rebuilt from the events, or ``None``.

        Uncrossed: an order on the wrong side of the touch is left out, as
        on the L2 book (see :attr:`crossed_note`).
        """
        if not self.classified:
            return None
        return order_book(self.events, at=self.snapshot_time, uncross=True)

    @cached_property
    def crossed_note(self) -> str:
        """What uncrossing :attr:`per_order_book` left out, or ``""``."""
        book = self.per_order_book
        if book is None:
            return ""
        crossed = order_book(self.events, at=self.snapshot_time)
        left_out = [
            f"{n} {side} order{'s' if n > 1 else ''} priced {where}"
            for n, side, where in (
                (len(crossed.asks) - len(book.asks), "ask", "below the best bid"),
                (len(crossed.bids) - len(book.bids), "bid", "above the best ask"),
            )
            if n
        ]
        return f"The L3 book leaves out {' and '.join(left_out)}." if left_out else ""

    @cached_property
    def lifecycles(self) -> pd.DataFrame:
        """One row per order, in display units.

        Read from :meth:`~ob_analytics.pipeline.PipelineResult.lifecycles`
        when a face first asks for it, and kept.
        """
        return self.build_lifecycles()

    @cached_property
    def queue(self) -> pd.DataFrame:
        """The touch queue, in display units.

        Read from :meth:`~ob_analytics.pipeline.PipelineResult.queue` when a
        face first asks for it, and kept.
        """
        return self.build_queue()

    @cached_property
    def overlay(self) -> dict[str, pd.DataFrame]:
        """The hidden-liquidity overlay, or an empty dict when there is none.

        The detectors run when a face that draws the overlay first asks for
        it, so a gallery or plot without such a face never runs them.
        """
        return self.build_overlay()

    @cached_property
    def audit(self) -> DataQualitySummary:
        """The run's data quality summary, built when a face first asks for it."""
        return self.build_audit(L3)

    @cached_property
    def price_level_audit(self) -> DataQualitySummary:
        """The data quality summary of the depth table alone.

        On a price-level (L2) run this is :attr:`audit`.
        """
        return self.audit if not self.per_order else self.build_audit(L2)

    @property
    def run_span(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """The first and last time of the run's events, or of its depth on an L2 run."""
        clock = self.events if self.per_order else self.depth
        return clock["timestamp"].min(), clock["timestamp"].max()

    @property
    def snapshot_label(self) -> str:
        """The time of the book faces, for their titles, on the run's clock."""
        return on_clock(self.snapshot_time, self.session_tz or UTC).strftime("%H:%M")

    @cached_property
    def snapshot_time(self) -> pd.Timestamp:
        """The time of the book faces: the last usual moment of the zoom window.

        This is the end of the window, unless the mid there is outside the
        middle 80% of the window's mids.  A market that has settled ends
        with its price at 0 or 1 and one side of its book gone, and a book
        drawn then shows little.  The book is then drawn at the last time
        the mid was inside that middle.  A window with fewer than
        :data:`SNAPSHOT_MIN_QUOTES` quotes is too short to say what is
        usual, and keeps its end.
        """
        summary = self.depth_summary
        quotes = {"best_bid_price", "best_ask_price"}
        if summary.empty or not quotes <= set(summary.columns):
            return self.zoom_end
        rows = summary[summary["timestamp"].between(self.zoom_start, self.zoom_end)]
        mid = _readable_mid(rows)
        seen = np.isfinite(mid)
        if seen.sum() < SNAPSHOT_MIN_QUOTES:
            return self.zoom_end
        low, high = np.quantile(mid[seen], [0.1, 0.9])
        usual = np.flatnonzero(seen & (mid >= low) & (mid <= high))
        if usual[-1] == np.flatnonzero(seen)[-1]:
            return self.zoom_end
        return rows["timestamp"].iloc[int(usual[-1])]


@dataclass(frozen=True)
class Binding:
    """A face's data for one run: the prepare function and its keywords."""

    prepare: Callable[..., dict]
    kwargs: dict[str, Any]


#: Binds a face's data, from a scene or, for a level-less face, the result.
Binder = Callable[[Any], Binding]


@dataclass(frozen=True)
class Face:
    """One concept at one level.

    Attributes
    ----------
    backends : tuple of str
        The backends that draw this face.
    needs : Needs or None
        The data the face reads from a run.  ``None`` exactly when *bind* is.
    bind : callable or None
        How the face's data is bound.  A face with a level binds it from a
        :class:`Scene` that has what *needs* says, for the gallery.  A
        level-less face binds it from the result, for
        :func:`~ob_analytics.visualization.plot_result`.  ``None`` for a face
        neither builds: a metric (it has its own card) or a plot drawn only by
        :func:`~ob_analytics.visualization.plot`.
    points : int
        The face's point budget: the most data points its figure holds.  A
        face whose data grows with the run thins it in its prepare step,
        and its card says so when it did.  A test draws every face on a
        generated day of about 500,000 trades and checks that the Plotly
        figure holds no more than this, and that its page stays small.
    """

    backends: tuple[str, ...]
    needs: Needs | None = None
    bind: Binder | None = None
    points: int = field(kw_only=True)

    def __post_init__(self) -> None:
        if (self.needs is None) != (self.bind is None):
            raise ConfigError(
                "A face declares needs without a binder, or a binder without needs."
            )
        if self.points < 1:
            raise ConfigError(
                f"A face needs a point budget of 1 or more, got {self.points}."
            )


@dataclass(frozen=True)
class Concept:
    """One plot concept: its gallery card and its face at each level.

    *title* may hold ``{snapshot}``, the time of the book faces.
    """

    key: str
    faces: Mapping[Level | None, Face]
    title: str = ""
    note: str = ""


def _bound(prepare: Callable[..., dict], **kwargs: Any) -> Binding:
    return Binding(prepare, kwargs)


def _with_scene_tables(
    prepare: Callable[..., dict], s: Scene, *tables: str
) -> Callable[..., dict]:
    """*prepare*, handed the scene's per-order *tables* when the card is drawn.

    The tables are read from *s* only then, so a model that never draws the
    card does not build them, and every card of one scene shares one copy.
    """

    def call(**kwargs: Any) -> dict:
        return prepare(**{**{name: getattr(s, name) for name in tables}, **kwargs})

    return call


def _with_overlay(prepare: Callable[..., dict], s: Scene) -> Callable[..., dict]:
    """*prepare*, handed the scene's hidden-liquidity overlay when the card is drawn.

    The overlay is read from *s* only then, so the detectors run only for a
    card that draws it.  It is cut to the times and prices the card draws
    (:func:`~ob_analytics.visualization._data.overlay_in_window`), so its
    marks cover the whole time axis of the card.  The payload's ``thinned``
    says so when marks were left out.
    """

    def call(**kwargs: Any) -> dict:
        window = {
            name: kwargs[name]
            for name in ("start_time", "end_time", "price_from", "price_to")
            if name in kwargs
        }
        if "time_bins" in kwargs:
            window["time_bins"] = kwargs["time_bins"]
        overlay, marks_thinned = _data.overlay_in_window(s.overlay, **window)
        payload = prepare(**{**overlay, **kwargs})
        payload["thinned"] = _data.join_thinned(payload.get("thinned"), marks_thinned)
        return payload

    return call


# Each binder is called only for a scene that has what its face needs (see
# Needs.unmet), so none checks the run itself.


def _trade_tape_l2(s: Scene) -> Binding:
    start, end = s.run_span
    return _bound(
        _data.prepare_trade_tape_l2_data,
        trades=s.trades,
        spread=s.spread,
        start_time=start,
        end_time=end,
    )


def _trade_tape_l3(s: Scene) -> Binding:
    return _bound(
        _data.prepare_trade_tape_l3_data,
        events=s.events,
        trades=s.trades,
    )


def _depth_heatmap(s: Scene) -> Binding:
    return _bound(
        _with_overlay(_data.prepare_depth_heatmap_data, s),
        depth=s.depth,
        spread=s.spread,
        trades=s.trades,
        **s.price_band,
    )


def _order_activity_l2(s: Scene) -> Binding:
    # The depth heatmap's price band, so the map clips around the touch:
    # changes at far levels would otherwise squash the activity.
    return _bound(
        _data.prepare_order_activity_l2_data,
        depth=s.depth,
        **s.price_band,
    )


def _order_activity_l3(s: Scene) -> Binding:
    return _bound(
        _with_overlay(
            _with_scene_tables(_data.prepare_order_activity_l3_data, s, "lifecycles"),
            s,
        ),
        events=s.events,
        **s.price_band,
    )


def _cancellations_l3(s: Scene) -> Binding:
    return _bound(
        _with_scene_tables(_data.prepare_cancellations_l3_data, s, "lifecycles"),
        events=s.events,
    )


def _book(level: Level) -> Binder:
    """The book faces read the book of their own level (see ``book_snapshot``)."""

    def bind(s: Scene) -> Binding:
        if level is L2:
            return _bound(
                _data.prepare_book_snapshot_data,
                order_book=s.price_level_book,
                level=level,
            )

        def prepare(**kwargs: Any) -> dict:
            data = _data.prepare_book_snapshot_data(**kwargs)
            # The card says which crossed orders the scene's book left out; a
            # book the caller passed in its place is drawn as it is.
            if kwargs.get("order_book") is s.per_order_book:
                data["note"] = s.crossed_note
            return data

        return _bound(prepare, order_book=s.per_order_book, level=level)

    return bind


#: The most frames the gallery's book replay holds: enough to scrub the zoom
#: window smoothly, few enough to keep the page small and quick to build.
REPLAY_FRAMES = 300


def _book_replay(level: Level) -> Binder:
    def bind(s: Scene) -> Binding:
        interval = max(pd.Timedelta("1s"), (s.zoom_end - s.zoom_start) / REPLAY_FRAMES)
        book = {"depth": s.depth} if level is L2 else {"events": s.events}
        return _bound(
            _data.prepare_book_replay_data,
            trades=s.trades,
            level=level,
            start_time=s.zoom_start,
            end_time=s.zoom_end,
            interval=interval,
            **book,
        )

    return bind


def _order_outcome(s: Scene) -> Binding:
    return _bound(
        _with_scene_tables(_data.prepare_order_outcome_data, s, "lifecycles"),
        events=s.events,
    )


def _event_rate_l2(s: Scene) -> Binding:
    return _bound(_data.prepare_event_rate_l2_data, depth=s.depth, events=s.events)


def _event_rate_l3(s: Scene) -> Binding:
    return _bound(_data.prepare_event_rate_l3_data, events=s.events)


def _time_of_day(s: Scene) -> Binding:
    return _bound(
        _data.prepare_time_of_day_data,
        depth_summary=s.depth_summary,
        trades=s.trades,
        depth=s.depth,
        tz=s.session_tz or "UTC",
    )


def _order_lifetime(s: Scene) -> Binding:
    return _bound(
        _with_scene_tables(_data.prepare_order_lifetime_data, s, "lifecycles"),
        events=s.events,
    )


def _with_audit(s: Scene, audit: str) -> Callable[..., dict]:
    """The data quality payload, handed the scene's *audit* when the card is drawn.

    The audit runs only then, so a model that never draws the card does not
    run it.
    """

    def call(**kwargs: Any) -> dict:
        return _data.prepare_data_quality_data(
            **{"summary": getattr(s, audit), **kwargs}
        )

    return call


def _data_quality_l2(s: Scene) -> Binding:
    start, end = s.run_span
    return _bound(_with_audit(s, "price_level_audit"), start_time=start, end_time=end)


def _data_quality_l3(s: Scene) -> Binding:
    start, end = s.run_span
    return _bound(_with_audit(s, "audit"), start_time=start, end_time=end)


def _mid_response(s: Scene) -> Binding:
    return _bound(
        _data.prepare_mid_response_data,
        trades=s.trades,
        depth_summary=s.depth_summary,
    )


def _queue_position(s: Scene) -> Binding:
    return _bound(
        _with_scene_tables(_data.prepare_queue_position_data, s, "queue", "lifecycles"),
        events=s.events,
    )


def _liquidity_at_touch_l2(s: Scene) -> Binding:
    # The event strip beneath the series is drawn on a per-order run only.
    events = {"events": s.events} if s.per_order else {}
    return _bound(
        _data.prepare_liquidity_at_touch_l2_data,
        depth_summary=s.depth_summary,
        start_time=s.summary_start,
        end_time=s.summary_end,
        **events,
    )


def _liquidity_at_touch_l3(s: Scene) -> Binding:
    return _bound(
        _data.prepare_liquidity_at_touch_l3_data,
        events=s.events,
        start_time=s.zoom_start,
        end_time=s.zoom_end,
        both_sides=True,
    )


def _depth_bands(s: Scene) -> Binding:
    return _bound(
        _data.prepare_depth_bands_data,
        depth_summary=s.depth_summary,
        start_time=s.summary_start,
        end_time=s.summary_end,
    )


def _book_shape(s: Scene) -> Binding:
    return _bound(_data.prepare_book_shape_data, depth_summary=s.depth_summary)


def _spread(s: Scene) -> Binding:
    # The whole run, not the zoom window: the face reads how the spread
    # changed over the day, and it averages a long run into short windows.
    return _bound(_data.prepare_spread_data, depth_summary=s.depth_summary)


def _cost_to_trade(s: Scene) -> Binding:
    return _bound(_data.prepare_cost_to_trade_data, depth=s.depth, trades=s.trades)


def _price_view(s: Scene) -> Binding:
    return _bound(
        _data.prepare_price_view_data,
        depth_summary=s.depth_summary,
        trades=s.trades,
        start_time=s.summary_start,
        end_time=s.summary_end,
    )


def _prepare_level_change_histogram(
    depth: pd.DataFrame,
    *,
    val: str = "price",
    bw: float | None = None,
    price_from: float | None = None,
    price_to: float | None = None,
    **kwargs: Any,
) -> dict:
    """The events histogram of the price-level changes: where the book changed.

    The changes are found here, when the card is drawn, not when the gallery
    model is built, so a model that never draws this card costs nothing.
    """
    changes = price_level_changes(depth)
    changes = changes[["timestamp", "direction", "price", "volume"]]
    if bw is None:
        # The bin width is a hundredth of the focus band, so the near-touch
        # distribution stays readable; the prepare step clips to the band.
        if price_from is not None and price_to is not None:
            price_window = price_to - price_from
        else:  # no focus band (a degenerate tape): use the tail span
            prices = changes["price"]
            price_window = prices.quantile(0.99) - prices.quantile(0.01)
        bw = float(price_window) / 100
    kwargs.setdefault("tick_size", depth.attrs.get("tick_size"))
    return _data.prepare_events_histogram_data(
        changes,
        val=val,
        bw=bw,
        price_from=price_from,
        price_to=price_to,
        **kwargs,
    )


def _events_histogram(s: Scene) -> Binding:
    return _bound(_prepare_level_change_histogram, depth=s.depth, **s.price_band)


def _trade_size(s: Scene) -> Binding:
    return _bound(_data.prepare_trade_size_data, trades=s.trades)


def _volume_profile(s: Scene) -> Binding:
    return _bound(
        _data.prepare_volume_profile_data,
        trades=s.trades,
        by="value" if s.priced_zero_to_one else "size",
    )


def _cumulative_signed_volume(s: Scene) -> Binding:
    start, end = s.run_span
    return _bound(
        _data.prepare_cumulative_signed_volume_data,
        trades=s.trades,
        start_time=start,
        end_time=end,
    )


def _hidden_executions(s: Scene) -> Binding:
    # The trades the depth heatmap marks with stars, so the card and the
    # stars agree; a run with none draws the trade price only.
    def prepare(**kwargs: Any) -> dict:
        kwargs.setdefault("hidden_trades", s.overlay.get("hidden_trades"))
        return _data.prepare_hidden_executions_data(**kwargs)

    return _bound(prepare, events=s.events, trades=s.trades)


def _bars(result: Any) -> Binding:
    """Bind the bars face from a result's own :meth:`bars`, in display units.

    A level-less face is bound from the result itself by
    :func:`~ob_analytics.visualization.plot_result`, not from a scene, and
    the gallery does not build it.  Each keyword :meth:`bars` takes goes to
    it, and the others go to the prepare step.
    """
    import inspect

    from ob_analytics.display import display_result

    def prepare(**kwargs: Any) -> dict:
        takes = inspect.signature(result.bars).parameters
        settings = {k: v for k, v in kwargs.items() if k in takes}
        rest = {k: v for k, v in kwargs.items() if k not in takes}
        table = display_result(
            result.bars(**settings), table="bars", config=result.config
        )
        return _data.prepare_bars_data(table, **rest)

    return _bound(prepare)


# How the depth heatmap picks its levels, said in its note.
_HIDDEN_LEVELS_NOTE = (
    "Levels that do not change in the window are left out unless no level "
    'changes; plot_result(result, "depth_heatmap", show_all_depth=True) '
    "keeps them all."
)

# What the book faces read: the depth table at L2, the book rebuilt from the
# classified events at L3.
_BOOK_L2 = Needs(("depth",))
_BOOK_L3 = Needs(("events",), classified=True)

CONCEPTS: tuple[Concept, ...] = (
    Concept(
        "trade_tape",
        {
            L2: Face(
                _ALL,
                Needs(("trades",), uses=("depth_summary",)),
                _trade_tape_l2,
                points=40_000,
            ),
            L3: Face(
                _ALL,
                Needs(("events", "trades")),
                _trade_tape_l3,
                points=100_000,
            ),
        },
        "Trade Tape",
        "Executions over time: each dot sits at the trade price, sized by "
        "volume and coloured by aggressor side, with a stem to a reference "
        "line. L2: the line is the mid, and a stem starts at the mid before "
        "its trade; a run with no best bid and ask gets a rolling median of "
        "trade prices instead. L3: the line is that rolling median, and a bar "
        "traces how long the consumed maker order had rested.",
    ),
    Concept(
        "depth_heatmap",
        {
            L2: Face(
                _ALL,
                Needs(("depth",), uses=("trades",)),
                _depth_heatmap,
                points=20_000,
            )
        },
        "Depth Heatmap",
        "Resting liquidity through time: one row per price level, colored by "
        "the size resting there on a log scale; the thin dark line is the "
        "midprice. Triangles mark executions (aggressor side). A blank cell "
        "means the level held no size. Pass col_bias=1.0 for a linear scale "
        "from zero. On a per-order run, diamonds mark suspected "
        "iceberg refills (joined by a line per iceberg) and stars mark trades "
        f"against hidden orders. {_HIDDEN_LEVELS_NOTE}",
    ),
    Concept(
        "order_activity",
        {
            L2: Face(
                _MPL_PLOTLY,
                Needs(("depth",)),
                _order_activity_l2,
                points=25_000,
            ),
            L3: Face(
                _MPL_PLOTLY,
                Needs(("events",), classified=True),
                _order_activity_l3,
                points=250_000,
            ),
        },
        "Order Activity",
        "Order placement and removal. L2: where the book changed - the "
        "number of times a price level gained or lost size, counted in each "
        "cell of time and price, from the depth table; darker = busier, and a "
        "removal can be a cancel or a fill. L3: each order is "
        "one lifespan from placement to "
        "outcome - brown = cancelled, indigo = filled (in full or in part), "
        "pink = still resting when the window or the data ended, drawn to "
        "the end of the window. L3 also "
        "overlays iceberg refills and trades against hidden orders.",
    ),
    Concept(
        "cancellations",
        {
            L3: Face(
                _MPL_PLOTLY,
                Needs(("events",), classified=True, columns=("aggressiveness_bps",)),
                _cancellations_l3,
                points=5_000,
            )
        },
        "Cancellations",
        "Pulled orders, counted by how long each rested (across) and where "
        "it was placed against the best price on its own side (up and down). "
        "The middle row holds orders placed at the touch; orders placed "
        "inside the spread are above it and orders placed behind the touch "
        "below it, each on a log scale in basis points. A first column "
        "marked with < holds orders cancelled within one step of the data's "
        "clock. Each cell holds whole ticks and whole clock steps. A price "
        "level has no order identity, so this needs per-order events.",
    ),
    Concept(
        "book_snapshot",
        {
            L2: Face(_ALL, _BOOK_L2, _book(L2), points=5_000),
            L3: Face(_ALL, _BOOK_L3, _book(L3), points=5_000),
        },
        "Book Snapshot ({snapshot})",
        "The resting book at one instant. L2: total size per price level, "
        "from the depth table. L3: one segment per order, from the book "
        "rebuilt from the events. One large order and many small ones of the "
        "same total size look the same on L2 and different on L3.",
    ),
    Concept(
        "depth_chart",
        {
            L2: Face(_ALL, _BOOK_L2, _book(L2), points=5_000),
            L3: Face(_ALL, _BOOK_L3, _book(L3), points=5_000),
        },
        "Depth Chart ({snapshot})",
        "Cumulative size from the touch outwards: how far the price moves to "
        "fill X units. L2 reads the depth table; L3 marks each order along "
        "the curve.",
    ),
    Concept(
        "book_replay",
        {
            L2: Face(
                _PLOTLY,
                Needs(("depth",), uses=("trades",)),
                _book_replay(L2),
                points=250_000,
            ),
            L3: Face(
                _PLOTLY,
                Needs(("events",), uses=("trades",), classified=True),
                _book_replay(L3),
                points=600_000,
            ),
        },
        "Book Replay",
        "The book through the zoom window. Drag the slider or press a play "
        "button (1x is real time); the line on the trades panel marks the "
        "time shown. Click a trade to move there: its price level is marked "
        "in the trade's colour. L2: one bar per price level, from the depth "
        "table. L3: one segment per order. Both remove stale crossed orders, "
        "so the trades sit around the mid. Drawn by Plotly only.",
    ),
    Concept(
        "order_outcome",
        {
            L3: Face(
                _ALL,
                Needs(("events",), columns=("aggressiveness_bps",)),
                _order_outcome,
                points=1_000,
            )
        },
        "Order Outcome",
        "How often orders filled, by how far from the touch they were placed. "
        "Each bar is one placement-distance bin (in bps): below 0 the order "
        "was placed behind the touch, the bar labelled 0 holds the orders "
        "that joined the touch, and above 0 the order improved it. Indigo "
        "is the share that filled in full, pink the share that filled in "
        "part, and the rest were cancelled. The bins are cut at round "
        "distances, so they do not hold equal numbers of orders: the number "
        "on each bar is its orders, and a faded bar holds too few to read a "
        "rate from. Orders still resting when the data ended are left out, "
        "and so are the orders a capture closed only because it stopped.",
    ),
    Concept(
        "event_rate",
        {
            L2: Face(
                _ALL, Needs(("depth",), uses=("events",)), _event_rate_l2, points=5_000
            ),
            L3: Face(_ALL, Needs(("events",)), _event_rate_l3, points=5_000),
        },
        "Event Rate",
        "How fast the book changed: events per second through the run, "
        "counted in windows of round length and stacked by kind, so the top "
        "edge is the total. L2: the times a price level gained or lost size, "
        "from the depth table. L3: orders created, changed and deleted. The "
        "opening book and the rows a capture writes for the orders still open "
        "when it stops are not market activity: they are left out, and the "
        "subtitle says how many.",
    ),
    Concept(
        "time_of_day",
        {
            L2: Face(
                _ALL,
                Needs(("depth_summary",), uses=("trades", "depth")),
                _time_of_day,
                points=5_000,
            )
        },
        "Time of Day",
        "When in the day the book is wide, heavy or busy, over a run of two "
        "days or more: the spread, the volume traded and the price-level "
        "changes per second in each 30-minute window, compared across the "
        "days. The line is the median day, the dark band the middle half of "
        "the days and the light band the lowest to the highest. The hours "
        "are on the clock of the run's session time zone when the source "
        "records one, such as LOBSTER or a Databento equity file, and on the "
        "UTC clock otherwise; the chart names its clock.",
    ),
    Concept(
        "order_lifetime",
        {
            L3: Face(
                _ALL,
                Needs(("events",)),
                _order_lifetime,
                points=1_000,
            )
        },
        "Order Lifetime",
        "How long orders lived, from placement to fill or cancel, on a log "
        "scale: each bar is the share of the orders of one outcome whose "
        "lifetime falls in that range. Indigo = filled (in full or in part), "
        "brown = cancelled. Each outcome's bars add up to 100%, so the few "
        "filled orders compare with the many cancelled ones. Orders still "
        "resting when the data ended are left out, and so are the orders a "
        "capture closed only because it stopped; the subtitle says how many.",
    ),
    Concept(
        "queue_position",
        {
            L3: Face(
                _MPL_PLOTLY,
                Needs(("events",), classified=True),
                _queue_position,
                points=5_000,
            )
        },
        "Queue Position",
        "How long orders at the touch waited, by the rank they joined the "
        "queue at (1 = front), over the whole run. Each box is one rank and "
        "one outcome: indigo = filled (in full or in part), brown = "
        "cancelled. The box spans the middle half of the waits, the line is "
        "the median, and the whiskers run from the 10th to the 90th "
        "percentile. The wait runs from joining the queue to filling or "
        "cancelling. A wait shorter than one step of the data's clock is "
        "drawn at the bottom tick, marked with <. A group of fewer than 5 "
        "orders is drawn as dots. Orders still resting are left out.",
    ),
    Concept(
        "liquidity_at_touch",
        {
            L2: Face(
                _MPL_PLOTLY,
                Needs(("depth_summary",), uses=("events",)),
                _liquidity_at_touch_l2,
                points=40_000,
            ),
            L3: Face(
                _MPL_PLOTLY,
                Needs(("events",), classified=True),
                _liquidity_at_touch_l3,
                points=100_000,
            ),
        },
        "Liquidity at the Touch",
        "Liquidity a marketable order meets first. L2: resting size at the "
        "best ask (above zero) and the best bid (below zero). On a "
        "per-order run, an event rug beneath (gray = created, brown = "
        "cancelled, indigo = filled) marks when the book "
        "churned. L3: the "
        "touch queue's composition, asks over bids - each cell is the age of "
        "the order at that rank; pale = recent churn, dark = sticky "
        "liquidity. The colour scale ends near the 99th percentile of the "
        "ages when a few orders are much older than the rest.",
    ),
    Concept(
        "depth_bands",
        {
            L2: Face(
                _MPL_PLOTLY,
                Needs(("depth_summary",)),
                _depth_bands,
                points=60_000,
            )
        },
        "Depth Bands",
        "Resting size over time, stacked by distance from the best price: "
        "asks above zero, bids below, the band nearest the best price "
        "darkest. A band is one depth bin. On a book only a few ticks wide, "
        "where a bin is narrower than a tick, a band is one tick. Each value "
        "is the average over a short time step.",
    ),
    Concept(
        "book_shape",
        {L2: Face(_ALL, Needs(("depth_summary",)), _book_shape, points=1_000)},
        "Book Shape",
        "The average shape of the book over the whole run: the resting "
        "volume in each bps bin from the touch, bids to the left and asks to "
        "the right. Each side's bins are measured from the best price on that "
        "side, and the first bin holds the best price. Each state of the book "
        "counts for as long as it held.",
    ),
    Concept(
        "spread",
        {L2: Face(_ALL, Needs(("depth_summary",)), _spread, points=10_000)},
        "Spread",
        "The quoted spread through time: best ask minus best bid, in the quote "
        "currency. Quotes with an empty side or a crossed book are skipped. On "
        "a long run each point is the mean over a short window, weighted by "
        "time, and the band runs from the smallest to the largest spread in "
        "it, so a brief widening still shows.",
    ),
    Concept(
        "cost_to_trade",
        {
            L2: Face(
                _ALL,
                Needs(("depth", "trades")),
                _cost_to_trade,
                points=5_000,
            )
        },
        "Cost to Trade",
        "What it would cost to buy or to sell one size at once, through the "
        "run: the average price of walking the book from the touch, against "
        "the mid, in bps. Green = buying from the asks, magenta = selling to "
        "the bids. The size is the run's 99th-percentile trade unless one is "
        "given. A gap means that side held less than the size, or a side of the "
        "book was empty.",
    ),
    Concept(
        "price_view",
        {
            L2: Face(
                _MPL_PLOTLY,
                Needs(("depth_summary",), uses=("trades",)),
                _price_view,
                points=40_000,
            )
        },
        "Price View",
        "The spread as a ribbon (best bid to best ask) with the "
        "volume-weighted microprice through it - it leans toward the side "
        "with the heavier opposite book (where price is likely to go). Dots "
        "are executions by aggressor side.",
    ),
    Concept(
        "events_histogram",
        {L2: Face(_MPL_PLOTLY, Needs(("depth",)), _events_histogram, points=1_000)},
        "Events Histogram (price)",
        "Where the book changed: the number of price-level changes in the "
        "depth table, binned by price within the focus window, one outline "
        "per side. Each bin holds a whole number of ticks.",
    ),
    Concept(
        "trade_size",
        {L2: Face(_ALL, Needs(("trades",)), _trade_size, points=1_000)},
        "Trade Size",
        "How big trades are: the number of trades in each size range, buys "
        "above the line and sells below it. Trade size is heavy-tailed, so the "
        "size axis is in powers of ten. It starts above the smallest 1% of "
        "trades, so a few tiny trades do not stretch it; the card says how "
        "many it leaves out.",
    ),
    Concept(
        "volume_profile",
        {L2: Face(_ALL, Needs(("trades",)), _volume_profile, points=1_000)},
        "Volume Profile",
        "Where the volume traded: the size traded in each price range, buys "
        "and sells stacked. Long bars mark the prices where most business was "
        "done; a gap is a price range that traded nothing. Each bar is "
        "centred on the prices it holds. A trade with no aggressor side has "
        "one inferred by the tick rule.",
    ),
    Concept(
        "cumulative_signed_volume",
        {L2: Face(_ALL, Needs(("trades",)), _cumulative_signed_volume, points=30_000)},
        "Cumulative Signed Volume",
        "Who took liquidity over the run: the running sum of buy volume minus "
        "sell volume, from zero at the first trade. It rises while buyers "
        "take liquidity and falls while sellers do. A trade with no aggressor "
        "side has one inferred by the tick rule.",
    ),
    Concept(
        "mid_response",
        {
            L2: Face(
                _ALL,
                Needs(("trades", "depth_summary")),
                _mid_response,
                points=1_000,
            )
        },
        "Mid Response",
        "How the mid price moved after a trade: the mean move, in bps of the "
        "mid the trade arrived into, at a few fixed waits after it. One line "
        "is after buys and one after sells; each band is a 95% interval for the "
        "mean. The waits are evenly spaced, not to scale. On a per-order run "
        "the fills of one taker order count once. A trade with no aggressor "
        "side has one inferred by Lee-Ready.",
    ),
    Concept(
        "hidden_executions",
        {
            L3: Face(
                _MPL_PLOTLY,
                Needs(("events",), uses=("trades",), columns=("raw_event_type",)),
                _hidden_executions,
                points=40_000,
            )
        },
        "Hidden Executions",
        "Executions against hidden orders scattered over the trade price "
        "line - liquidity that never showed in the visible book. They are the "
        "trades that printed inside the visible spread, the same trades the "
        "depth heatmap marks with stars.",
    ),
    Concept(
        "data_quality",
        {
            L2: Face(_ALL, Needs(("depth",)), _data_quality_l2, points=10_000),
            L3: Face(
                _ALL,
                Needs(("events",), classified=True),
                _data_quality_l3,
                points=10_000,
            ),
        },
        "Data Quality",
        "When the capture went wrong, on one time axis, from the audit "
        "(result.audit()). Top: the intervals in which the book was crossed, "
        "with the best bid above the best ask. Middle: each stale order, from "
        "the trade that showed it was gone until its next event, or the end "
        "of the run. "
        "Bottom: a mark at each break in the venue's sequence numbers. Each "
        "lane's label gives the audit's count. L2: the audit of the depth "
        "table alone, which has no stale orders to find. L3: the run's own "
        "audit.",
    ),
    # Level-less analytics, and time_series, which plot() alone draws.  The
    # gallery draws a metric from its own card and the others from the
    # *_card helpers, so none binds from a scene.
    *(
        Concept(key, {None: Face(_MPL_PLOTLY, points=points)})
        for key, points in (
            ("time_series", 10_000),
            ("l1_ticker", 40_000),
            ("vpin", 5_000),
            ("trade_imbalance", 10_000),
            ("transaction_costs", 10_000),
            ("trade_imbalance_by_window", 40_000),
            ("kyle_lambda", 10_000),
            ("trading_halts", 10_000),
            ("amihud", 5_000),
            ("roll_spread", 5_000),
        )
    ),
    Concept("book_signals", {None: Face(_ALL, points=100_000)}),
    Concept(
        "bars",
        {None: Face(_MPL_PLOTLY, Needs(("trades",)), _bars, points=10_000)},
        "Bars",
        "The trades resampled into bars: a candle per bar over a signed-volume "
        "strip. plot_result draws it from result.bars().",
    ),
)

PLOTS: dict[RendererKey, Face] = {
    (concept.key, level, backend): face
    for concept in CONCEPTS
    for level, face in concept.faces.items()
    for backend in face.backends
}
_levels.declare(PLOTS)

_BY_KEY: dict[str, Concept] = {concept.key: concept for concept in CONCEPTS}


def concept(key: str) -> Concept | None:
    """The table's entry for *key*, or ``None`` when the table has none."""
    return _BY_KEY.get(key)


_OTHER_TITLES: dict[str, str] = {"trading_halts": "Trading Halts"}


def face_title(key: str, detail: str = "") -> str:
    """The title every backend writes on the face *key*.

    It is the title of the face's gallery card: the concept's title, or the
    title of the metric registered under *key*.  So one face has one title in
    Matplotlib, Plotly and Bokeh, and the figure and its card agree.  *detail*
    says what this one figure shows (the instant of a book, the side of a
    queue, that there is no data) and follows the title after a colon::

        face_title("spread")                      # 'Spread'
        face_title("price_view", "no data")       # 'Price View: no data'
    """
    from ob_analytics.metrics import METRICS

    declared = concept(key)
    if declared is not None and declared.title:
        title = declared.title.replace(" ({snapshot})", "")
    elif key in _OTHER_TITLES:
        title = _OTHER_TITLES[key]
    elif key in METRICS:
        title = METRICS.get(key).title
    else:
        title = key.replace("_", " ").title()
    return f"{title}: {detail}" if detail else title
