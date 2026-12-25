"""A time axis leaves out the spans a run has no data in."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ob_analytics.visualization import _matplotlib as backend, plot, prepare
from ob_analytics.visualization._cuts import CutTime, columns_between_cuts
from ob_analytics.visualization._labels import (
    plot_words,
    time_cuts,
    time_cuts_text,
)
from ob_analytics.visualization.gallery import time_cuts_of

if TYPE_CHECKING:
    from ob_analytics.pipeline import PipelineResult

T0 = pd.Timestamp("2026-11-09 23:00:00", tz="UTC")
CLOSE = T0 + pd.Timedelta(hours=1)
OPEN = CLOSE + pd.Timedelta(hours=8)
END = OPEN + pd.Timedelta(hours=3)


def _two_sessions() -> pd.DatetimeIndex:
    evening = pd.date_range(T0, CLOSE, freq="1s")
    morning = pd.date_range(OPEN, END, freq="1s")
    return pd.DatetimeIndex(evening.append(morning))


class _Run:
    def __init__(self, events: pd.DataFrame, depth: pd.DataFrame) -> None:
        self.events, self.depth = events, depth

    def _keep(self, key, build):
        return build()


def _cuts_of(run: _Run) -> tuple:
    return time_cuts_of(cast("PipelineResult", run))


def _frame(times: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"timestamp": times})


class TestTheSpansAreReadFromTheRun:
    def test_a_night_with_no_events_is_a_span(self) -> None:
        run = _Run(_frame(_two_sessions()), _frame(_two_sessions()[:0]))

        assert _cuts_of(run) == ((CLOSE, OPEN),)

    def test_a_night_with_events_is_not_a_span(self) -> None:
        through = pd.date_range(T0, END, freq="1s")

        assert _cuts_of(_Run(_frame(through), _frame(through[:0]))) == ()

    def test_a_run_with_no_events_reads_its_depth(self) -> None:
        run = _Run(_frame(_two_sessions()[:0]), _frame(_two_sessions()))

        assert _cuts_of(run) == ((CLOSE, OPEN),)


class TestTheWordsOfACut:
    def test_one_span_is_named_by_its_clock_times(self) -> None:
        with plot_words("America/New_York", None, [(CLOSE, OPEN)]):
            assert (
                time_cuts_text() == "no data from 19:00 to 03:00, left out (grey band)"
            )

    def test_a_span_of_a_day_or_more_names_the_day(self) -> None:
        with plot_words(None, None, [(CLOSE, CLOSE + pd.Timedelta(days=2))]):
            assert time_cuts_text() == (
                "no data from Nov 10 00:00 to Nov 12 00:00, left out (grey band)"
            )

    def test_several_spans_are_counted(self) -> None:
        later = (END, END + pd.Timedelta(hours=8))
        with plot_words(None, None, [(CLOSE, OPEN), later]):
            assert time_cuts_text() == "2 spans with no data, left out (grey bands)"

    def test_no_span_has_no_words(self) -> None:
        assert time_cuts_text() == ""
        assert time_cuts() == []

    def test_an_inner_block_keeps_or_clears_the_spans(self) -> None:
        with plot_words(None, None, [(CLOSE, OPEN)]):
            with plot_words("UTC"):
                assert len(time_cuts()) == 1
            with plot_words(None, None, []):
                assert time_cuts() == []


class TestCutTime:
    def _cut(self) -> CutTime:
        return CutTime(np.array([[10.0, 18.0], [30.0, 40.0]]), 0.5)

    def test_time_outside_the_spans_keeps_its_scale(self) -> None:
        cut = self._cut()

        assert cut.forward([2.0, 10.0]).tolist() == [2.0, 10.0]
        assert np.diff(cut.forward([20.0, 25.0, 30.0])).tolist() == [5.0, 5.0]
        assert np.diff(cut.forward([40.0, 45.0])).tolist() == [5.0]

    def test_each_span_is_one_gutter_wide(self) -> None:
        cut = self._cut()

        assert np.diff(cut.forward([10.0, 18.0])).tolist() == [0.5]
        assert np.diff(cut.forward([30.0, 40.0])).tolist() == [0.5]

    def test_the_inverse_gives_the_time_back(self) -> None:
        cut = self._cut()
        times = np.array([0.0, 9.0, 12.0, 18.0, 25.0, 33.0, 40.0, 50.0])

        assert np.allclose(cut.inverse(cut.forward(times)), times)

    def test_the_time_inside_the_spans_is_measured(self) -> None:
        assert self._cut().closed(12.0, 35.0) == 6.0 + 5.0


def _line_figure() -> plt.Figure:
    times = _two_sessions()[::60]
    fig, ax = plt.subplots()
    ax.plot(mdates.date2num(times), np.arange(len(times)))
    backend.format_time_axis(ax)
    ax.set_xlabel("Time (UTC)")
    return fig


class TestCutTimeAxes:
    def test_the_night_takes_a_gutter_and_the_label_says_so(self) -> None:
        fig = _line_figure()
        ax = fig.axes[0]

        with plot_words(None, None, [(CLOSE, OPEN)]):
            backend._cut_time_axes(fig.axes)

        to_screen = ax.transData.transform
        close, opening, end = mdates.date2num([CLOSE, OPEN, END])
        night = to_screen((opening, 0))[0] - to_screen((close, 0))[0]
        morning = to_screen((end, 0))[0] - to_screen((opening, 0))[0]
        assert 0 < night < 0.05 * morning
        assert ax.get_xlabel() == (
            "Time (UTC)\nno data from 00:00 to 08:00, left out (grey band)"
        )
        plt.close(fig)

    def test_no_tick_is_inside_the_night(self) -> None:
        fig = _line_figure()
        ax = fig.axes[0]

        with plot_words(None, None, [(CLOSE, OPEN)]):
            backend._cut_time_axes(fig.axes)
        fig.canvas.draw()

        close, opening = mdates.date2num([CLOSE, OPEN])
        ticks = ax.get_xticks()
        assert len(ticks) >= 3
        assert not ((ticks > close) & (ticks < opening)).any()
        plt.close(fig)

    def test_an_axis_with_no_span_in_view_is_left_as_it_is(self) -> None:
        fig = _line_figure()
        ax = fig.axes[0]
        far = (END + pd.Timedelta(days=3), END + pd.Timedelta(days=4))

        with plot_words(None, None, [far]):
            backend._cut_time_axes(fig.axes)

        assert ax.get_xscale() == "linear"
        assert ax.get_xlabel() == "Time (UTC)"
        plt.close(fig)

    def test_an_axis_that_is_not_a_time_axis_is_left_as_it_is(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [0.0, 1.0])

        with plot_words(None, None, [(CLOSE, OPEN)]):
            backend._cut_time_axes(fig.axes)

        assert ax.get_xscale() == "linear"
        plt.close(fig)


class TestImageColumnsBetweenCuts:
    def test_one_image_with_no_span(self) -> None:
        edges = np.linspace(0.0, 1.0, 11)

        assert columns_between_cuts(edges, np.empty((0, 2))) == [(0, 10)]

    def test_the_columns_inside_a_span_are_in_no_image(self) -> None:
        edges = np.linspace(0.0, 12.0, 13)

        assert columns_between_cuts(edges, np.array([[1.0, 9.0]])) == [
            (0, 1),
            (9, 12),
        ]


def _trades(times: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": times,
            "price": 100.0 + np.sin(np.arange(len(times)) / 20.0),
            "volume": 1.0,
            "direction": pd.Categorical(
                np.where(np.arange(len(times)) % 2, "buy", "sell"), ["buy", "sell"]
            ),
        }
    )


SAMPLED = _two_sessions()[::30]
LAST = SAMPLED.max()


def _ms(time: pd.Timestamp) -> float:
    return time.value / 1e6


def test_a_face_drawn_with_time_cuts_leaves_the_span_out() -> None:
    data = prepare.trade_tape(_trades(SAMPLED), level="L2")

    whole = plot("trade_tape", "L2", **data)
    cut = plot("trade_tape", "L2", time_cuts=[(CLOSE, OPEN)], **data)

    assert whole.axes[0].get_xscale() == "linear"
    assert cut.axes[0].get_xscale() == "function"
    assert "left out" in cut.axes[0].get_xlabel()
    plt.close("all")


class TestPlotly:
    @pytest.fixture(autouse=True)
    def _needs_plotly(self) -> None:
        pytest.importorskip("plotly")

    def _tape(self, **words) -> Any:
        data = prepare.trade_tape(_trades(SAMPLED), level="L2")
        return plot("trade_tape", "L2", backend="plotly", **words, **data)

    def test_the_axis_is_whole_with_no_span(self) -> None:
        assert not self._tape().layout.xaxis.rangebreaks

    def test_a_span_is_a_range_break_that_keeps_its_two_ends(self) -> None:
        fig = self._tape(time_cuts=[(CLOSE, OPEN)])

        (gap,) = fig.layout.xaxis.rangebreaks
        start, end = (pd.Timestamp(bound, tz="UTC") for bound in gap.bounds)
        assert CLOSE < start < CLOSE + pd.Timedelta(seconds=1)
        assert OPEN - pd.Timedelta(seconds=1) < end < OPEN

    def test_the_axis_says_what_it_left_out_and_marks_the_place(self) -> None:
        fig = self._tape(time_cuts=[(CLOSE, OPEN)])

        assert fig.layout.xaxis.title.text.endswith(
            "no data from 00:00 to 08:00, left out (grey band)"
        )
        (mark,) = fig.layout.shapes
        assert pd.Timestamp(mark.x0, tz="UTC") == OPEN

    def test_a_span_outside_the_data_changes_nothing(self) -> None:
        far = (END + pd.Timedelta(days=3), END + pd.Timedelta(days=4))

        fig = self._tape(time_cuts=[far])

        assert not fig.layout.xaxis.rangebreaks
        assert "left out" not in fig.layout.xaxis.title.text

    def test_a_large_trace_over_a_cut_axis_is_not_drawn_with_webgl(self) -> None:
        import plotly.graph_objects as go

        from ob_analytics.visualization import _plotly

        many = pd.date_range(T0, END, periods=_plotly.WEBGL_FROM + 1)
        trace = {"x": many, "y": np.zeros(len(many))}

        assert _plotly._scatter(go, **trace).type == "scattergl"
        with plot_words(None, None, [(CLOSE, OPEN)]):
            assert _plotly._scatter(go, **trace).type == "scatter"
            assert _plotly._scatter(go, x=np.arange(len(many)), y=many).type == (
                "scattergl"
            )


def _bokeh_places_ticks_from_code() -> bool:
    try:
        from bokeh.models import CustomJSTicker  # noqa: F401
    except ImportError:
        return False
    return True


draws_a_cut_axis = pytest.mark.skipif(
    not _bokeh_places_ticks_from_code(),
    reason="this Bokeh cannot place ticks from code, so it draws no cut axis",
)


class TestBokeh:
    @pytest.fixture(autouse=True)
    def _needs_bokeh(self) -> None:
        pytest.importorskip("bokeh")

    def _tape(self, **words):
        data = prepare.trade_tape(_trades(SAMPLED), level="L2")
        return plot("trade_tape", "L2", backend="bokeh", **words, **data)

    def _column(self, source: Any, name: str) -> np.ndarray:
        from ob_analytics.visualization import _bokeh

        return cast("np.ndarray", _bokeh._ms(source.data[name]))

    def _times(self, fig) -> np.ndarray:
        from ob_analytics.visualization import _bokeh

        columns, _ = _bokeh._time_columns(fig)
        parts = [_bokeh._ms(source.data[name]) for source, name in columns]
        times = np.concatenate([part for part in parts if part is not None])
        return times[np.isfinite(times)]

    def test_the_axis_is_whole_with_no_span(self) -> None:
        from bokeh.models import DatetimeTicker

        fig = self._tape()

        assert isinstance(fig.xaxis[0].ticker, DatetimeTicker)
        assert self._times(fig).max() == _ms(LAST)

    @draws_a_cut_axis
    def test_the_marks_after_a_span_move_left_by_all_but_a_gutter(self) -> None:
        fig = self._tape(time_cuts=[(CLOSE, OPEN)])

        times = self._times(fig)
        shown = ((LAST - T0) - (OPEN - CLOSE)) / pd.Timedelta(1, "ms")
        assert times.min() == _ms(T0)
        assert times.max() - times.min() == pytest.approx(1.02 * shown, rel=1e-9)

    @draws_a_cut_axis
    def test_the_ticks_and_the_label_are_for_the_cut_axis(self) -> None:
        from bokeh.models import BoxAnnotation, CustomJSTicker, CustomJSTickFormatter

        fig = self._tape(time_cuts=[(CLOSE, OPEN)])

        axis = fig.xaxis[0]
        assert isinstance(axis.ticker, CustomJSTicker)
        assert isinstance(axis.formatter, CustomJSTickFormatter)
        assert axis.ticker.args["knots"] == [_ms(CLOSE), _ms(OPEN)]
        assert axis.axis_label.endswith(
            "no data from 00:00 to 08:00, left out (grey band)"
        )
        bands = fig.select({"type": BoxAnnotation})
        assert [band.left for band in bands if band.fill_color == "gray"] == [
            _ms(CLOSE)
        ]

    def test_a_span_outside_the_data_changes_nothing(self) -> None:
        from bokeh.models import DatetimeTicker

        far = (END + pd.Timedelta(days=3), END + pd.Timedelta(days=4))

        fig = self._tape(time_cuts=[far])

        assert isinstance(fig.xaxis[0].ticker, DatetimeTicker)
        assert self._times(fig).max() == _ms(LAST)

    @draws_a_cut_axis
    def test_a_hover_reads_the_true_time(self) -> None:
        from bokeh.models import ColumnDataSource, CustomJSHover, HoverTool
        from bokeh.plotting import figure

        from ob_analytics.visualization import _bokeh

        times = SAMPLED
        fig = figure(x_axis_type="datetime")
        source = ColumnDataSource({"left": times, "y": np.zeros(len(times))})
        fig.scatter(x="left", y="y", source=source)
        fig.add_tools(
            HoverTool(
                tooltips=[("time", "@left{%T}"), ("at", "$x{%F %T}")],
                formatters={"@left": "datetime", "$x": "datetime"},
            )
        )

        with plot_words(None, None, [(CLOSE, OPEN)]):
            _bokeh._cut_time_axes(fig)

        (hover,) = cast("list[Any]", fig.select({"type": HoverTool}))
        assert hover.tooltips[0] == ("time", "@left_true_time{%T}")
        assert hover.formatters["@left_true_time"] == "datetime"
        assert isinstance(hover.formatters["$x"], CustomJSHover)
        assert self._column(source, "left_true_time").max() == _ms(LAST)
        assert self._column(source, "left").max() < _ms(LAST)

    @draws_a_cut_axis
    def test_a_fixed_range_is_moved_with_the_marks(self) -> None:
        from bokeh.models import Range1d
        from bokeh.plotting import figure

        from ob_analytics.visualization import _bokeh

        fig = figure(x_axis_type="datetime", x_range=Range1d(start=T0, end=END))

        with plot_words(None, None, [(CLOSE, OPEN)]):
            _bokeh._cut_time_axes(fig)

        span = cast("Any", fig.x_range)
        assert span.start == _ms(T0)
        assert span.end < _ms(END)
