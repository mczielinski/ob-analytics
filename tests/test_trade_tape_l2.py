"""The L2 trade tape: its reference line, size key and draw order."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ob_analytics.protocols import Level
from ob_analytics.visualization import _concepts, plot, prepare
from ob_analytics.visualization._data import lollipop_marker_areas, trade_tape_layers
from ob_analytics.visualization._data_trades import CROWDED_TAPE

_FALLBACK = "rolling median of trade prices"


def _at(seconds: list[float]) -> pd.DatetimeIndex:
    start = pd.Timestamp("2026-01-05 14:30", tz="UTC")
    return start + pd.to_timedelta(seconds, unit="s")


def _trades(
    seconds: list[float],
    prices: list[float],
    directions: list[str],
    volumes: list[float] | None = None,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": _at(seconds),
            "price": prices,
            "volume": volumes or [1.0] * len(seconds),
            "direction": directions,
        }
    )


def _quotes(seconds: list[float], bids: list[float], asks: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": _at(seconds),
            "best_bid_price": bids,
            "best_bid_vol": [10.0 if bid else 0.0 for bid in bids],
            "best_ask_price": asks,
            "best_ask_vol": [10.0 if ask else 0.0 for ask in asks],
        }
    )


@pytest.fixture
def one_tick_market() -> dict[str, pd.DataFrame]:
    """Trades on both sides of a book that stays at 0.29 bid, 0.30 ask."""
    return {
        "trades": _trades(
            [1, 2, 3, 4], [0.30, 0.30, 0.29, 0.30], ["buy", "buy", "sell", "buy"]
        ),
        "spread": _quotes([0], [0.29], [0.30]),
    }


def _tape(data: dict) -> pd.DataFrame:
    return pd.concat([data["buys"], data["sells"]]).sort_values("timestamp")


class TestMid:
    def test_stems_start_at_the_mid(self, one_tick_market) -> None:
        data = prepare.trade_tape(level="L2", **one_tick_market)

        assert data["mid_label"] == "mid"
        assert _tape(data)["mid"].tolist() == pytest.approx([0.295] * 4)
        assert (data["buys"]["price"] > data["buys"]["mid"]).all()
        assert (data["sells"]["price"] < data["sells"]["mid"]).all()

    def test_line_is_the_book_mid_over_the_window(self) -> None:
        data = prepare.trade_tape(
            _trades([10, 40], [101.0, 103.0], ["buy", "buy"]),
            level="L2",
            spread=_quotes([0, 20, 30, 99], [99, 101, 101, 500], [101, 103, 103, 502]),
        )

        line = data["mid_line"]
        assert line["timestamp"].tolist() == list(_at([10, 20, 40]))
        assert line["mid"].tolist() == [100.0, 102.0, 102.0]

    def test_a_quote_at_the_trade_instant_is_not_its_mid(self) -> None:
        data = prepare.trade_tape(
            _trades([10], [101.0], ["buy"]),
            level="L2",
            spread=_quotes([0, 10], [99, 101], [101, 103]),
        )

        assert data["buys"]["mid"].tolist() == [100.0]

    def test_an_unreadable_book_holds_the_last_mid(self) -> None:
        data = prepare.trade_tape(
            _trades([1, 4], [101.0, 101.0], ["buy", "buy"]),
            level="L2",
            spread=_quotes([0, 2, 3], [99, 0, 101], [101, 101, 103]),
        )

        line = data["mid_line"]
        assert line["timestamp"].tolist() == list(_at([1, 3, 4]))
        assert line["mid"].tolist() == [100.0, 102.0, 102.0]
        assert data["buys"]["mid"].tolist() == [100.0, 102.0]

    def test_quotes_after_the_last_trade_leave_no_line(self) -> None:
        data = prepare.trade_tape(
            _trades([1, 2], [101.0, 101.0], ["buy", "buy"]),
            level="L2",
            spread=_quotes([5], [99], [101]),
        )

        assert data["mid_label"] == "mid"
        assert data["mid_line"].empty

    def test_a_trade_before_the_first_quote_has_no_stem(self) -> None:
        data = prepare.trade_tape(
            _trades([0, 5], [101.0, 101.0], ["buy", "buy"]),
            level="L2",
            spread=_quotes([2], [99], [101]),
        )

        assert data["mid_label"] == "mid"
        assert data["buys"]["mid"].isna().tolist() == [True, False]

    def test_the_price_axis_holds_the_stem_starts(self) -> None:
        data = prepare.trade_tape(
            _trades([1, 2], [101.0, 102.0], ["buy", "buy"]),
            level="L2",
            spread=_quotes([0], [99], [101]),
        )

        assert data["y_range"][0] < 100.0


class TestFallback:
    @pytest.mark.parametrize(
        "spread",
        [None, _quotes([], [], []), _quotes([0], [0], [101])],
        ids=["no quotes", "empty", "one-sided"],
    )
    def test_the_line_is_not_called_the_mid(self, spread) -> None:
        data = prepare.trade_tape(
            _trades([1, 2, 3], [10.0, 11.0, 12.0], ["buy", "sell", "buy"]),
            level="L2",
            spread=spread,
        )

        assert data["mid_label"] == _FALLBACK
        assert data["mid_line"]["mid"].tolist() == [10.5, 11.0, 11.5]


class TestSizeKey:
    def test_sizes_match_the_markers(self) -> None:
        volumes = [float(v) for v in range(1, 101)]
        data = prepare.trade_tape(
            _trades(list(range(100)), [10.0] * 100, ["buy"] * 100, volumes),
            level="L2",
        )

        labels = [label for label, _ in data["size_key"]]
        areas = [area for _, area in data["size_key"]]
        assert labels == ["size 11", "size 50", "size 100"]
        assert areas[-1] == lollipop_marker_areas(np.array(volumes)).max()
        assert areas[1] == pytest.approx(
            lollipop_marker_areas(np.array(volumes))[volumes.index(50.0)]
        )

    def test_the_largest_trade_is_the_largest_marker(self) -> None:
        volumes = [float(v) for v in range(1, 100)] + [140_000.0]
        data = prepare.trade_tape(
            _trades(list(range(100)), [10.0] * 100, ["buy"] * 100, volumes),
            level="L2",
        )

        areas = data["buys"].set_index("volume")["marker_area"]
        assert areas[140_000.0] == areas.max()
        assert areas[140_000.0] > 1.5 * areas[99.0]
        assert data["size_key"][-1][0] == "size 140,000"

    def test_a_crowded_tape_has_smaller_markers(self) -> None:
        def largest(count: int) -> float:
            data = prepare.trade_tape(
                _trades(
                    list(range(count)),
                    [10.0 + (i % 50) for i in range(count)],
                    ["buy", "sell"] * (count // 2),
                ),
                level="L2",
            )
            return float(data["buys"]["marker_area"].max())

        assert largest(4 * CROWDED_TAPE) == pytest.approx(largest(CROWDED_TAPE) / 4)
        assert largest(CROWDED_TAPE // 2) == largest(CROWDED_TAPE)

    def test_one_size_has_one_entry(self) -> None:
        data = prepare.trade_tape(
            _trades([1, 2], [10.0, 10.0], ["buy", "sell"], [5.0, 5.0]), level="L2"
        )

        assert [label for label, _ in data["size_key"]] == ["size 5"]


def test_neither_side_is_always_drawn_on_top() -> None:
    buys, sells = (
        _trades(list(range(40)), [10.0] * 40, [side] * 40) for side in ("buy", "sell")
    )

    layers = trade_tape_layers(buys, sells)

    order = [side for side, _ in layers]
    assert order[:4] == ["buy", "sell", "sell", "buy"]
    assert sum(len(rows) for side, rows in layers if side == "buy") == 40
    assert sum(len(rows) for side, rows in layers if side == "sell") == 40


def test_the_gallery_face_reads_the_spread(one_tick_market) -> None:
    concept = next(c for c in _concepts.CONCEPTS if c.key == "trade_tape")
    face = concept.faces[Level.L2]
    assert face.needs is not None and face.bind is not None
    times = one_tick_market["trades"]["timestamp"]
    span = {"run_span": (times.min(), times.max())}
    scene: Any = type("Scene", (), one_tick_market | span)()

    binding = face.bind(scene)
    data = binding.prepare(**binding.kwargs)

    assert face.needs.uses == ("depth_summary",)
    assert data["mid_label"] == "mid"


def _legend(figure: Any, backend: str) -> list[str]:
    if backend == "matplotlib":
        return [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    if backend == "plotly":
        return [trace.name for trace in figure.data if trace.showlegend is not False]
    return [item.label.value for item in figure.legend[0].items]


def _title(figure: Any, backend: str) -> str:
    if backend == "matplotlib":
        return figure.axes[0].get_title(loc="left") or figure.axes[0].get_title()
    if backend == "plotly":
        return figure.layout.title.text
    return figure.title.text


@pytest.mark.parametrize("backend", ["matplotlib", "plotly", "bokeh"])
@pytest.mark.parametrize("with_quotes", [True, False], ids=["mid", "fallback"])
def test_each_backend_names_the_line_and_the_sizes(
    one_tick_market, backend: str, with_quotes: bool
) -> None:
    if backend != "matplotlib":
        pytest.importorskip(backend)
    if not with_quotes:
        one_tick_market.pop("spread")
    data = prepare.trade_tape(level="L2", **one_tick_market)

    figure = plot("trade_tape", "L2", backend=backend, **data)

    line = "mid" if with_quotes else _FALLBACK
    assert sorted(_legend(figure, backend)) == sorted(
        ["buy (lifts ask)", "sell (hits bid)", line, "size 1"]
    )
    assert "Trade Tape" in _title(figure, backend)


def _key_sizes(figure: Any, backend: str) -> list[float]:
    if backend == "matplotlib":
        handles = figure.axes[0].get_legend().legend_handles
        return [h.get_markersize() for h in handles if h.get_label()[:4] == "size"]
    if backend == "plotly":
        return [t.marker.size for t in figure.data if (t.name or "")[:4] == "size"]
    return [
        item.renderers[0].glyph.line_width
        for item in figure.legend[0].items
        if item.label.value[:4] == "size"
    ]


@pytest.mark.parametrize("backend", ["matplotlib", "plotly", "bokeh"])
def test_the_size_key_grows_with_the_volume(backend: str) -> None:
    if backend != "matplotlib":
        pytest.importorskip(backend)
    volumes = [float(v) for v in range(1, 101)]
    data = prepare.trade_tape(
        _trades(list(range(100)), [10.0] * 100, ["buy"] * 100, volumes), level="L2"
    )

    sizes = _key_sizes(plot("trade_tape", "L2", backend=backend, **data), backend)

    assert len(sizes) == 3
    assert sizes == sorted(set(sizes))


def test_the_legend_takes_more_rows_when_one_is_wider_than_the_figure(
    one_tick_market,
) -> None:
    import warnings

    import matplotlib.pyplot as plt

    from ob_analytics.visualization import PlotTheme

    data = prepare.trade_tape(**one_tick_market, level="L2")
    large = PlotTheme(style="whitegrid", context="talk", font_scale=1.1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figure = plot("trade_tape", "L2", theme=large, **data)
    (ax,) = figure.axes
    legend = ax.get_legend()
    renderer = figure.canvas.get_renderer()

    assert legend.get_window_extent(renderer).width <= ax.bbox.width
    plt.close(figure)
