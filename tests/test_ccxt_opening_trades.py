"""A ccxt capture writes no trade from before its opening book."""

from __future__ import annotations

import asyncio
import json
import time

import pandas as pd
import pytest

from ob_analytics.live import CaptureConfig, CcxtSettings, CcxtSource
from ob_analytics.live._runner import run_capturer


class _ScriptedExchange:
    """A ccxt exchange that serves one book, then scripted trade batches."""

    def __init__(self, venue: str, book: dict, trades: list[list[dict]], *, ws: bool):
        self.id = venue
        self._book = book
        self._trades = list(trades)
        self._book_served = False
        self.has = {
            "watchOrderBook": ws,
            "watchTrades": ws,
            "fetchOrderBook": True,
            "fetchTrades": True,
        }
        self.options: dict = {}
        self.since_asked: list[int | None] = []

    async def fetch_order_book(self, symbol, limit=None):
        if self._book_served:
            raise asyncio.CancelledError
        self._book_served = True
        return self._book

    async def watch_order_book(self, symbol, limit=None):
        raise asyncio.CancelledError

    async def fetch_trades(self, symbol, since=None):
        self.since_asked.append(since)
        return await self.watch_trades(symbol)

    async def watch_trades(self, symbol):
        if not self._trades:
            raise asyncio.CancelledError
        return self._trades.pop(0)

    async def close(self):
        pass


def _trade(trade_id: str, timestamp_ms: int | None) -> dict:
    return {
        "id": trade_id,
        "timestamp": timestamp_ms,
        "price": 0.5,
        "amount": 1.0,
        "side": "buy",
    }


def _capture(exchange, tmp_path) -> tuple[pd.DataFrame, dict]:
    source = CcxtSource(settings=CcxtSettings(exchange=exchange, poll_interval=0.0))
    out = tmp_path / "cap"
    config = CaptureConfig(pair="KXTEST", out_dir=out, minutes=0.05)
    asyncio.run(run_capturer(source, config))
    meta = json.loads((out / "meta.json").read_text())
    return pd.read_csv(out / "trades.csv"), meta


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


_BOOK_WITHOUT_TIME = {"bids": [[0.37, 100.0]], "asks": [[0.38, 100.0]]}


class TestBookWithoutVenueTime:
    def test_history_before_the_opening_book_is_dropped(self, tmp_path):
        hours_ago = _now_ms() - 4 * 3_600_000
        later = _now_ms() + 60_000
        exchange = _ScriptedExchange(
            "kalshi",
            _BOOK_WITHOUT_TIME,
            [
                [
                    _trade("old-1", hours_ago),
                    _trade("old-2", hours_ago + 1),
                    _trade("new", later),
                ]
            ],
            ws=False,
        )
        trades, meta = _capture(exchange, tmp_path)
        assert trades["trade_id"].tolist() == ["new"]
        assert meta["trades_before_opening_book"] == 2
        assert meta["trade_events"] == 1

    def test_no_written_trade_is_older_than_the_opening_book(self, tmp_path):
        start = _now_ms()
        history = [_trade(f"h{i}", start - 1_000 * (i + 1)) for i in range(50)]
        fresh = [_trade(f"f{i}", start + 60_000 + i) for i in range(5)]
        exchange = _ScriptedExchange(
            "kalshi", _BOOK_WITHOUT_TIME, [history + fresh], ws=False
        )
        trades, meta = _capture(exchange, tmp_path)
        opened = pd.read_csv(tmp_path / "cap" / "depth.csv")["timestamp"].min()
        assert (trades["exchange_timestamp"] >= opened).all()
        assert len(trades) == 5
        assert meta["trades_before_opening_book"] == 50

    def test_the_tape_is_asked_for_trades_since_the_opening_book(self, tmp_path):
        before = _now_ms()
        exchange = _ScriptedExchange("kalshi", _BOOK_WITHOUT_TIME, [[]], ws=False)
        _capture(exchange, tmp_path)
        assert exchange.since_asked[0] is not None
        assert before <= exchange.since_asked[0] <= _now_ms()


@pytest.mark.parametrize("ws", [False, True], ids=["polled", "websocket"])
class TestBookWithVenueTime:
    def test_the_venue_time_of_the_book_is_the_cut_off(self, ws, tmp_path):
        book = {**_BOOK_WITHOUT_TIME, "timestamp": 5_000}
        exchange = _ScriptedExchange(
            "fake",
            book,
            [[_trade("old", 4_999), _trade("at", 5_000), _trade("new", 6_000)]],
            ws=ws,
        )
        trades, meta = _capture(exchange, tmp_path)
        assert trades["trade_id"].tolist() == ["at", "new"]
        assert meta["trades_before_opening_book"] == 1

    def test_a_trade_without_a_time_is_kept(self, ws, tmp_path):
        book = {**_BOOK_WITHOUT_TIME, "timestamp": 5_000}
        exchange = _ScriptedExchange("fake", book, [[_trade("untimed", None)]], ws=ws)
        trades, meta = _capture(exchange, tmp_path)
        assert trades["trade_id"].tolist() == ["untimed"]
        assert meta["trades_before_opening_book"] == 0
