"""The hidden-liquidity marks cover the face, and the hidden executions card shows the same trades."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text

from ob_analytics.visualization import _concepts, _data, plot, prepare
from ob_analytics.visualization._thinning import Thinned

START = pd.Timestamp("2026-11-10 09:00", tz="UTC")


def _at(minutes: float) -> pd.Timestamp:
    return START + pd.Timedelta(minutes=minutes)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def trades() -> pd.DataFrame:
    """A trade a minute for six hours, at prices from 350 to 353.59."""
    n = 360
    return pd.DataFrame(
        {
            "timestamp": [_at(i) for i in range(n)],
            "price": 350.0 + np.arange(n) * 0.01,
            "volume": 10.0 + np.arange(n) % 5,
            "direction": pd.Categorical(
                ["buy", "sell"] * (n // 2), categories=["buy", "sell"]
            ),
        }
    )


@pytest.fixture
def overlay(trades: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Marks through the whole six hours: three icebergs and a hidden trade each 30 minutes."""
    slices = pd.DataFrame(
        {
            "iceberg": [1, 1, 2, 2, 2, 3, 3],
            "slice": [1, 2, 1, 2, 3, 1, 2],
            "timestamp": [_at(m) for m in (10, 20, 150, 160, 170, 340, 350)],
            "price": [350.5, 350.5, 351.5, 351.5, 351.5, 353.0, 353.0],
            "volume": [100.0] * 7,
            "direction": pd.Categorical(
                ["bid", "bid", "ask", "ask", "ask", "bid", "bid"],
                categories=["bid", "ask"],
            ),
            "confidence": pd.Categorical(["high"] * 7),
        }
    )
    hidden = trades.iloc[::30].assign(
        best_bid_price=lambda d: d["price"] - 0.02,
        best_ask_price=lambda d: d["price"] + 0.02,
    )
    return prepare.hidden_liquidity_overlay(slices, hidden)


@pytest.fixture
def events(trades: pd.DataFrame) -> pd.DataFrame:
    """Per-order events of a feed whose own codes are letters, as Databento's are."""
    return pd.DataFrame(
        {
            "timestamp": trades["timestamp"],
            "price": trades["price"],
            "volume": trades["volume"],
            "direction": "bid",
            "raw_event_type": ["A", "C"] * (len(trades) // 2),
        }
    )


def _scene(overlay: dict, **tables: pd.DataFrame) -> Any:
    return SimpleNamespace(overlay=overlay, **tables)


class TestOverlayInWindow:
    def test_with_no_bounds_the_whole_run_is_kept(self, overlay: dict) -> None:
        cut, thinned = _data.overlay_in_window(overlay)
        assert thinned is None
        for key, frame in overlay.items():
            pd.testing.assert_frame_equal(cut[key], frame)

    def test_the_marks_reach_both_ends_of_a_face_of_the_whole_run(
        self, overlay: dict, trades: pd.DataFrame
    ) -> None:
        first, last = trades["timestamp"].iloc[0], trades["timestamp"].iloc[-1]
        cut, _ = _data.overlay_in_window(overlay, start_time=first, end_time=last)
        hidden = cut["hidden_trades"]["timestamp"]
        assert hidden.min() == first
        assert hidden.max() >= last - pd.Timedelta(minutes=30)
        assert cut["iceberg_refills"]["timestamp"].min() == _at(20)
        assert cut["iceberg_refills"]["timestamp"].max() == _at(350)

    def test_it_is_cut_to_the_times_and_prices_of_the_face(self, overlay: dict) -> None:
        cut, _ = _data.overlay_in_window(
            overlay,
            start_time=_at(100),
            end_time=_at(200),
            price_from=351.0,
            price_to=352.0,
        )
        assert cut["iceberg_lines"]["iceberg"].unique().tolist() == [2]
        assert cut["iceberg_refills"]["timestamp"].tolist() == [_at(160), _at(170)]
        hidden = cut["hidden_trades"]
        assert hidden["timestamp"].tolist() == [_at(120), _at(150), _at(180)]
        assert hidden["price"].between(351.0, 352.0).all()

    def test_an_iceberg_with_one_slice_left_loses_its_line(self, overlay: dict) -> None:
        cut, _ = _data.overlay_in_window(overlay, start_time=_at(165))
        assert cut["iceberg_lines"]["iceberg"].unique().tolist() == [3]
        assert cut["iceberg_refills"]["timestamp"].tolist() == [_at(170), _at(350)]

    def test_marks_on_one_spot_of_the_screen_leave_the_largest(self) -> None:
        n = 5_000
        times = [_at(0) + pd.Timedelta(seconds=i) for i in range(n)]
        hidden = pd.DataFrame(
            {
                "timestamp": times,
                "price": 350.0,
                "volume": np.arange(n, dtype=float),
            }
        )
        refills = hidden.assign(iceberg=1, slice=2, direction="bid")
        whole = {
            "iceberg_lines": refills,
            "iceberg_refills": refills,
            "hidden_trades": hidden,
        }
        cut, thinned = _data.overlay_in_window(whole, time_bins=100)
        assert len(cut["hidden_trades"]) == 100
        assert len(cut["iceberg_refills"]) == 100
        assert len(cut["iceberg_lines"]) == n
        assert cut["hidden_trades"]["volume"].max() == n - 1
        assert isinstance(thinned, Thinned)
        assert "iceberg refills" in thinned.note
        assert "hidden-order trades" in thinned.note

    def test_marks_with_no_volume_are_all_kept(self, overlay: dict) -> None:
        bare = {
            key: pd.concat([frame.drop(columns="volume")] * 400)
            for key, frame in overlay.items()
        }
        cut, thinned = _data.overlay_in_window(bare, time_bins=10)
        assert thinned is None
        assert len(cut["hidden_trades"]) == len(bare["hidden_trades"])

    def test_no_overlay_stays_none(self) -> None:
        assert _data.overlay_in_window({}) == ({}, None)


class TestFacesGetTheOverlayOfTheirOwnWindow:
    @staticmethod
    def _handed(overlay: dict, **kwargs: Any) -> dict:
        seen: dict = {}

        def face(**given: Any) -> dict:
            seen.update(given)
            return {"thinned": None}

        payload = _concepts._with_overlay(face, _scene(overlay))(**kwargs)
        return {**seen, "payload": payload}

    def test_a_face_of_the_whole_run_gets_every_mark(self, overlay: dict) -> None:
        handed = self._handed(overlay)
        for key, frame in overlay.items():
            pd.testing.assert_frame_equal(handed[key], frame)

    def test_a_face_of_a_window_gets_the_marks_inside_it(self, overlay: dict) -> None:
        handed = self._handed(
            overlay, start_time=_at(100), end_time=_at(200), price_from=351.0
        )
        times = handed["hidden_trades"]["timestamp"]
        assert times.tolist() == [_at(120), _at(150), _at(180)]
        assert handed["start_time"] == _at(100)

    def test_the_card_says_when_marks_were_left_out(self, overlay: dict) -> None:
        many = {
            **overlay,
            "hidden_trades": pd.concat([overlay["hidden_trades"]] * 40),
        }
        handed = self._handed(many, time_bins=5)
        assert len(handed["hidden_trades"]) < len(many["hidden_trades"])
        assert "hidden-order trades" in handed["payload"]["thinned"].note

    def test_a_run_with_no_overlay_draws_none(self) -> None:
        handed = self._handed({})
        assert "hidden_trades" not in handed
        assert handed["payload"]["thinned"] is None


class TestHiddenExecutionsCard:
    def test_it_draws_the_trades_the_overlay_marks(
        self, overlay: dict, events: pd.DataFrame, trades: pd.DataFrame
    ) -> None:
        scene = _scene(overlay, events=events, trades=trades)
        binding = _concepts._hidden_executions(scene)
        card = binding.prepare(**binding.kwargs)
        stars = _data.overlay_in_window(overlay)[0]["hidden_trades"]
        assert card["has_hidden"]
        assert card["source"] == "inside_spread"
        assert card["hidden"]["timestamp"].tolist() == stars["timestamp"].tolist()
        assert card["hidden"]["price"].tolist() == stars["price"].tolist()

    def test_a_feed_with_other_event_codes_still_shows_its_hidden_trades(
        self, overlay: dict, events: pd.DataFrame, trades: pd.DataFrame
    ) -> None:
        card = prepare.hidden_executions(
            events, trades, hidden_trades=overlay["hidden_trades"]
        )
        assert len(card["hidden"]) == len(overlay["hidden_trades"])
        assert len(card["marker_area"]) == len(card["hidden"])

    def test_the_side_is_the_side_of_the_resting_hidden_order(
        self, overlay: dict, events: pd.DataFrame, trades: pd.DataFrame
    ) -> None:
        card = prepare.hidden_executions(
            events, trades, hidden_trades=overlay["hidden_trades"]
        )
        aggressor = overlay["hidden_trades"]["direction"].astype(str)
        resting = aggressor.map({"buy": "ask", "sell": "bid"})
        assert card["direction"].tolist() == resting.tolist()

    def test_it_is_cut_to_the_window(
        self, overlay: dict, events: pd.DataFrame, trades: pd.DataFrame
    ) -> None:
        card = prepare.hidden_executions(
            events,
            trades,
            start_time=_at(100),
            end_time=_at(200),
            hidden_trades=overlay["hidden_trades"],
        )
        assert card["hidden"]["timestamp"].tolist() == [_at(120), _at(150), _at(180)]

    def test_with_no_trade_inside_the_spread_the_card_says_so_in_words(
        self, overlay: dict, events: pd.DataFrame, trades: pd.DataFrame
    ) -> None:
        none = overlay["hidden_trades"].iloc[:0]
        card = prepare.hidden_executions(events, trades, hidden_trades=none)
        assert not card["has_hidden"]
        assert "inside the spread" in card["none_text"]

    def test_without_the_trades_it_draws_what_the_feed_marks(
        self, plot_trades: pd.DataFrame, plot_hidden_executions: pd.DataFrame
    ) -> None:
        card = prepare.hidden_executions(plot_hidden_executions, plot_trades)
        assert card["source"] == "feed"
        assert len(card["hidden"]) == len(plot_hidden_executions)

    def test_a_feed_that_marks_none_says_so_in_words(
        self, events: pd.DataFrame, trades: pd.DataFrame
    ) -> None:
        card = prepare.hidden_executions(events, trades)
        assert not card["has_hidden"]
        assert "does not mark" in card["none_text"]

    @pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
    @pytest.mark.parametrize("source", ["inside_spread", "feed"])
    def test_no_card_shows_an_internal_code(
        self,
        backend: str,
        source: str,
        overlay: dict,
        events: pd.DataFrame,
        trades: pd.DataFrame,
    ) -> None:
        pytest.importorskip(backend)
        hidden = (
            overlay["hidden_trades"].iloc[:0] if source == "inside_spread" else None
        )
        card = prepare.hidden_executions(events, trades, hidden_trades=hidden)
        assert card["source"] == source
        fig = plot("hidden_executions", backend=backend, level="L3", **card)
        if backend == "matplotlib":
            shown = " ".join(text.get_text() for text in fig.findobj(Text))
        else:
            shown = fig.to_json()
        assert card["none_text"].split("\n")[0] in shown
        assert "raw_event_type" not in shown
        assert "==" not in shown

    @pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
    def test_the_card_draws_one_marker_for_each_hidden_trade(
        self, backend: str, overlay: dict, events: pd.DataFrame, trades: pd.DataFrame
    ) -> None:
        pytest.importorskip(backend)
        card = prepare.hidden_executions(
            events, trades, hidden_trades=overlay["hidden_trades"]
        )
        fig = plot("hidden_executions", backend=backend, level="L3", **card)
        wanted = len(overlay["hidden_trades"])
        if backend == "matplotlib":
            drawn = sum(len(c.get_offsets()) for c in fig.axes[0].collections)
        else:
            drawn = sum(
                len(trace.x) for trace in fig.data if "markers" in (trace.mode or "")
            )
        assert drawn == wanted
