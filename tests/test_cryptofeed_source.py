"""Tests for the cryptofeed L2/L3 capturer (issue #134) -- no network.

A fake cryptofeed exchange class and a fake ``FeedHandler`` feed scripted
book/trade callbacks, so the capturer's level discovery, translation, and the
capture -> replay round-trip are exercised deterministically without cryptofeed
or a socket.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from ob_analytics.exceptions import ConfigError, UnknownNameError
from ob_analytics.protocols import FeedType, Level

_CRYPTOFEED_INSTALLED = importlib.util.find_spec("cryptofeed") is not None


class _FakeExchangeCls:
    """Stand-in for a cryptofeed exchange class (``Feed`` subclass).

    Only the two class attributes the capturer reads are modelled: ``id`` and
    the ``websocket_channels`` mapping it discovers the venue's level from.
    """

    def __init__(self, exchange_id: str, channels: dict[str, str]) -> None:
        self.id = exchange_id
        self.websocket_channels = channels
        self.kwargs: dict = {}

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return self


def _l3_venue(exchange_id: str = "fakel3") -> _FakeExchangeCls:
    return _FakeExchangeCls(
        exchange_id,
        {
            "l3_book": "detail_order_book",
            "l2_book": "diff_order_book",
            "trades": "live_trades",
        },
    )


def _l2_venue(exchange_id: str = "fakel2") -> _FakeExchangeCls:
    return _FakeExchangeCls(exchange_id, {"l2_book": "depth", "trades": "trade"})


# ---------------------------------------------------------------------------
# Level discovery -- the venue's declared channels, not a hardcoded venue list
# ---------------------------------------------------------------------------


class TestLevelDiscovery:
    def test_venue_declaring_l3_book_is_l3(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))
        assert src.level is Level.L3

    def test_venue_without_l3_book_is_l2(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l2_venue()))
        assert src.level is Level.L2

    def test_explicit_l2_on_an_l3_venue_is_honoured(self):
        """An L3-capable venue can still be captured at L2 on request."""
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(
            settings=CryptofeedSettings(exchange=_l3_venue(), level=Level.L2)
        )
        assert src.level is Level.L2

    def test_explicit_l3_on_an_l2_only_venue_errors(self):
        """Coinbase no longer publishes L3 in cryptofeed; asking must not fake it."""
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(
            settings=CryptofeedSettings(exchange=_l2_venue("coinbase"), level=Level.L3)
        )
        with pytest.raises(ConfigError, match="does not publish an L3"):
            _ = src.level

    def test_an_unknown_venue_answers_l2_until_the_capture_starts(self, monkeypatch):
        """An unknown venue id does not break reading ``level`` or the venue."""
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        def unknown(self):
            raise UnknownNameError("cryptofeed exchange", "nope", ["bitstamp"])

        monkeypatch.setattr(CryptofeedSource, "_exchange_class", unknown)
        src = CryptofeedSource(settings=CryptofeedSettings(exchange="nope"))
        assert src.level is Level.L2
        assert src._venue == "nope"


class _FakeBook:
    """Stand-in for ``cryptofeed.types.OrderBook``.

    Models only what the capturer reads: the venue/symbol identity, the
    maintained book (via ``book.to_dict()``), the optional ``delta``, the
    epoch-seconds ``timestamp``, and ``sequence_number``.
    """

    def __init__(
        self,
        levels: dict,
        *,
        delta: dict | None = None,
        exchange: str = "fakel2",
        symbol: str = "BTC-USD",
        timestamp: float | None = 1_700_000_000.0,
        sequence_number: int | None = 7,
        raw: object = None,
    ) -> None:
        self.exchange = exchange
        self.symbol = symbol
        self.book = _FakeInnerBook(levels)
        self.delta = delta
        self.timestamp = timestamp
        self.sequence_number = sequence_number
        self.raw = raw if raw is not None else {"frame": "raw"}


class _FakeInnerBook:
    """The ``order_book.OrderBook`` cryptofeed keeps inside ``OrderBook.book``."""

    def __init__(self, levels: dict) -> None:
        self._levels = levels

    def to_dict(self) -> dict:
        return self._levels


# ---------------------------------------------------------------------------
# L2 translation (pure)
# ---------------------------------------------------------------------------


class TestL2Translation:
    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(settings=CryptofeedSettings(exchange=_l2_venue()))

    def test_delta_becomes_absolute_size_depth_rows(self):
        """cryptofeed L2 deltas already carry the new absolute size; 0 removes."""
        src = self._source()
        book = _FakeBook(
            {"bid": {100.0: 7.0}, "ask": {101.0: 4.0}},
            delta={"bid": [(100.0, 7.0), (99.0, 0.0)], "ask": [(101.0, 4.0)]},
        )
        rows = src._l2_rows(book)
        assert {(r["direction"], r["price"], r["volume"]) for r in rows} == {
            ("bid", 100.0, 7.0),
            ("bid", 99.0, 0.0),
            ("ask", 101.0, 4.0),
        }

    def test_delta_rows_carry_sequence_and_identity(self):
        src = self._source()
        book = _FakeBook(
            {"bid": {}, "ask": {}}, delta={"bid": [(100.0, 1.0)], "ask": []}
        )
        (row,) = src._l2_rows(book)
        assert row["sequence"] == 7
        assert row["venue"] == "fakel2"
        assert row["symbol"] == "BTC-USD"
        assert str(row["timestamp"].tz) == "UTC"

    def test_first_book_without_delta_emits_every_level(self):
        """The opening book arrives with no delta: seed it in full."""
        src = self._source()
        book = _FakeBook({"bid": {100.0: 5.0}, "ask": {101.0: 4.0}}, delta=None)
        rows = src._l2_rows(book)
        assert {(r["direction"], r["price"], r["volume"]) for r in rows} == {
            ("bid", 100.0, 5.0),
            ("ask", 101.0, 4.0),
        }

    def test_later_book_without_delta_emits_only_what_changed(self):
        """A venue that resends the whole L2 book must not re-emit unchanged levels."""
        src = self._source()
        src._l2_rows(_FakeBook({"bid": {100.0: 5.0}, "ask": {101.0: 4.0}}, delta=None))
        rows = src._l2_rows(
            # 100 grows, 101 unchanged, 102 is new, and there is no 99 to remove
            _FakeBook(
                {"bid": {100.0: 6.0}, "ask": {101.0: 4.0, 102.0: 1.0}}, delta=None
            )
        )
        assert {(r["direction"], r["price"], r["volume"]) for r in rows} == {
            ("bid", 100.0, 6.0),
            ("ask", 102.0, 1.0),
        }

    def test_vanished_level_in_a_full_book_emits_a_removal(self):
        src = self._source()
        src._l2_rows(_FakeBook({"bid": {100.0: 5.0, 99.0: 2.0}, "ask": {}}, delta=None))
        rows = src._l2_rows(_FakeBook({"bid": {100.0: 5.0}, "ask": {}}, delta=None))
        assert [(r["direction"], r["price"], r["volume"]) for r in rows] == [
            ("bid", 99.0, 0.0)
        ]


# ---------------------------------------------------------------------------
# L3 translation (pure) -- real order IDs, never synthesised
# ---------------------------------------------------------------------------


def _l3_book(levels, **kw):
    """An L3 book: ``{side: {price: {order_id: size}}}``."""
    return _FakeBook(levels, exchange="fakel3", **kw)


class TestL3Translation:
    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))

    def test_delta_for_an_unseen_order_is_created(self):
        src = self._source()
        book = _l3_book(
            {"bid": {100.0: {11: 2.0}}, "ask": {}},
            delta={"bid": [(11, 100.0, 2.0)], "ask": []},
        )
        (ev,) = src._l3_events(book)
        assert ev["action"] == "created"
        assert ev["id"] == 11
        assert ev["price"] == 100.0
        assert ev["volume"] == 2.0
        assert ev["direction"] == "bid"

    def test_delta_for_a_known_order_is_changed(self):
        src = self._source()
        src._l3_events(
            _l3_book(
                {"bid": {100.0: {11: 2.0}}, "ask": {}},
                delta={"bid": [(11, 100.0, 2.0)], "ask": []},
            )
        )
        (ev,) = src._l3_events(
            _l3_book(
                {"bid": {100.0: {11: 1.5}}, "ask": {}},
                delta={"bid": [(11, 100.0, 1.5)], "ask": []},
            )
        )
        assert ev["action"] == "changed"
        assert ev["volume"] == 1.5

    def test_zero_quantity_delta_is_deleted(self):
        src = self._source()
        src._l3_events(
            _l3_book(
                {"bid": {100.0: {11: 2.0}}, "ask": {}},
                delta={"bid": [(11, 100.0, 2.0)], "ask": []},
            )
        )
        (ev,) = src._l3_events(
            _l3_book({"bid": {}, "ask": {}}, delta={"bid": [(11, 100.0, 0)], "ask": []})
        )
        assert ev["action"] == "deleted"
        assert ev["id"] == 11

    def test_bitfinex_style_move_is_a_delete_then_a_create(self):
        """A price move loses queue priority, so it must not read as one order
        quietly changing price."""
        src = self._source()
        src._l3_events(
            _l3_book(
                {"bid": {100.0: {11: 2.0}}, "ask": {}},
                delta={"bid": [(11, 100.0, 2.0)], "ask": []},
            )
        )
        events = src._l3_events(
            _l3_book(
                {"bid": {99.0: {11: 2.0}}, "ask": {}},
                # cryptofeed's bitfinex feed emits the move as two entries
                delta={"bid": [(11, 100.0, 0), (11, 99.0, 2.0)], "ask": []},
            )
        )
        assert [(e["action"], e["price"]) for e in events] == [
            ("deleted", 100.0),
            ("created", 99.0),
        ]

    def test_opening_book_without_delta_creates_every_resting_order(self):
        """bitstamp and blockchain send the opening book with delta=None."""
        src = self._source()
        events = src._l3_events(
            _l3_book(
                {"bid": {100.0: {11: 2.0, 12: 1.0}}, "ask": {101.0: {21: 3.0}}},
                delta=None,
            )
        )
        assert {(e["id"], e["action"], e["direction"]) for e in events} == {
            (11, "created", "bid"),
            (12, "created", "bid"),
            (21, "created", "ask"),
        }

    def test_empty_delta_falls_back_to_the_full_book(self):
        """bitfinex sends its snapshot with a populated book but an empty delta."""
        src = self._source()
        events = src._l3_events(
            _l3_book(
                {"bid": {100.0: {11: 2.0}}, "ask": {}},
                delta={"bid": [], "ask": []},
            )
        )
        assert [(e["id"], e["action"]) for e in events] == [(11, "created")]

    def test_full_book_resend_reports_only_real_changes(self):
        """bitstamp resends the whole L3 book every message."""
        src = self._source()
        src._l3_events(
            _l3_book(
                {"bid": {100.0: {11: 2.0, 12: 1.0}}, "ask": {101.0: {21: 3.0}}},
                delta=None,
            )
        )
        events = src._l3_events(
            _l3_book(
                # a1 resized, a2 gone, b1 untouched, c1 new
                {"bid": {100.0: {11: 5.0}}, "ask": {101.0: {21: 3.0, 31: 1.0}}},
                delta=None,
            )
        )
        assert {(e["id"], e["action"]) for e in events} == {
            (11, "changed"),
            (12, "deleted"),
            (31, "created"),
        }

    def test_deleted_order_reports_its_last_known_size(self):
        src = self._source()
        src._l3_events(_l3_book({"bid": {100.0: {11: 2.0}}, "ask": {}}, delta=None))
        (ev,) = src._l3_events(_l3_book({"bid": {}, "ask": {}}, delta=None))
        assert (ev["action"], ev["price"], ev["volume"]) == ("deleted", 100.0, 2.0)

    def test_shutdown_closes_out_every_resting_order(self):
        import asyncio

        src = self._source()
        src._l3_events(
            _l3_book({"bid": {100.0: {11: 2.0}}, "ask": {101.0: {21: 3.0}}}, delta=None)
        )

        async def _drain():
            return [ev async for ev in src.shutdown_synthetic_events()]

        events = asyncio.run(_drain())
        assert {e["id"] for e in events} == {11, 21}
        assert {e["action"] for e in events} == {"deleted"}


class TestRepeatedDelta:
    def test_a_delta_that_repeats_an_order_writes_nothing(self):
        """On a venue whose trades name no orders, as on one whose trades do."""
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))
        src._fill_events(_FakeTrade())  # a tape that names no orders
        same = {"bid": [(11, 100.0, 2.0)], "ask": []}
        (created,) = src._l3_events(_l3_book({"bid": {}, "ask": {}}, delta=same))
        assert created["action"] == "created"
        assert src._l3_events(_l3_book({"bid": {}, "ask": {}}, delta=same)) == []


class _FakeTrade:
    """Stand-in for ``cryptofeed.types.Trade``."""

    def __init__(
        self,
        *,
        price="100.5",
        amount="0.25",
        side="buy",
        trade_id="t1",
        timestamp=1_700_000_000.0,
        exchange="fakel3",
        symbol="BTC-USD",
    ) -> None:
        from decimal import Decimal

        self.exchange = exchange
        self.symbol = symbol
        self.side = side
        self.amount = Decimal(amount)
        self.price = Decimal(price)
        self.timestamp = timestamp
        self.id = trade_id
        self.type = None
        self.raw: dict[str, object] = {"frame": "raw"}


class TestTradeTranslation:
    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))

    def test_maps_a_cryptofeed_trade(self):
        ev = self._source()._map_trade(_FakeTrade())
        assert ev["trade_id"] == "t1"
        assert ev["price"] == 100.5
        assert ev["volume"] == 0.25
        assert ev["direction"] == "buy"
        assert ev["venue"] == "fakel3"
        assert ev["symbol"] == "BTC-USD"

    def test_decimals_become_floats(self):
        """cryptofeed hands out Decimals; the schema wants plain floats."""
        ev = self._source()._map_trade(_FakeTrade(price="0.1", amount="0.2"))
        assert isinstance(ev["price"], float)
        assert isinstance(ev["volume"], float)

    def test_public_tape_carries_no_order_ids(self):
        """Public trades have no maker/taker IDs -- they must not be invented."""
        ev = self._source()._map_trade(_FakeTrade())
        assert ev["buy_order_id"] == ""
        assert ev["sell_order_id"] == ""

    def test_exchange_timestamp_is_utc_nanoseconds(self):
        ev = self._source()._map_trade(_FakeTrade(timestamp=1_700_000_000.5))
        ts = ev["exchange_timestamp"]
        assert str(ts.tz) == "UTC"
        assert ts.value == 1_700_000_000_500_000_000


class TestOrderIdsArePassedThrough:
    """The venue's own order id is what lands in ``orders.csv``.

    cryptofeed venues disagree on the type -- bitstamp, bitfinex and blockchain
    publish integers, independent_reserve publishes UUIDs -- and the shared
    schema keys orders by identity rather than by integer, so neither is
    re-labelled."""

    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))

    def test_integer_ids_pass_through(self):
        src = self._source()
        (ev,) = src._l3_events(
            _l3_book({"bid": {100.0: {4213: 2.0}}, "ask": {}}, delta=None)
        )
        assert ev["id"] == 4213

    def test_uuid_ids_pass_through_unchanged(self):
        src = self._source()
        (ev,) = src._l3_events(
            _l3_book({"bid": {100.0: {"3f2b-aa": 2.0}}, "ask": {}}, delta=None)
        )
        assert ev["id"] == "3f2b-aa"

    def test_a_uuid_keeps_its_identity_across_messages(self):
        """Identity must survive across messages or the lifecycle breaks."""
        src = self._source()
        (created,) = src._l3_events(
            _l3_book({"bid": {100.0: {"3f2b-aa": 2.0}}, "ask": {}}, delta=None)
        )
        (deleted,) = src._l3_events(_l3_book({"bid": {}, "ask": {}}, delta=None))
        assert deleted["action"] == "deleted"
        assert deleted["id"] == created["id"] == "3f2b-aa"

    def test_uuid_ids_from_a_delta_pass_through(self):
        src = self._source()
        (ev,) = src._l3_events(
            _l3_book(
                {"bid": {100.0: {"9c1d-bb": 1.0}}, "ask": {}},
                delta={"bid": [("9c1d-bb", 100.0, 1.0)], "ask": []},
            )
        )
        assert ev["id"] == "9c1d-bb"


class _FakeFeedHandler:
    """Stand-in for ``cryptofeed.FeedHandler``.

    Mirrors the contract the capturer relies on: ``add_feed`` collects feeds,
    ``run(start_loop=False)`` starts them as tasks on the running loop and
    returns immediately, and ``stop_async`` shuts them down.  Instead of a
    socket, the scripted ``(channel, object)`` pairs are pushed through the
    callbacks the capturer registered.
    """

    def __init__(self, script: list[tuple], *, idle: bool = False) -> None:
        self._script = script
        # Keep "running" after the script, as a live feed with nothing to say.
        self._idle = idle
        self.feeds: list = []
        self.stopped = False
        self.started = False
        # cryptofeed's FeedHandler sets this in run() and clears it on stop;
        # the capturer watches it so a feed that dies ends the run.
        self.running = False

    def add_feed(self, feed, **kwargs):
        self.feeds.append(feed)

    def run(
        self, start_loop=True, install_signal_handlers=True, exception_handler=None
    ):
        import asyncio

        assert start_loop is False, "the capturer must not take over the event loop"
        assert install_signal_handlers is False, "the runner owns signal handling"
        self.started = True
        self.running = True
        self._task = asyncio.get_running_loop().create_task(self._drive())

    async def _drive(self):
        callbacks = self.feeds[0].kwargs["callbacks"]
        # An item may carry its own receipt time as a third element.
        for channel, obj, *receipt in self._script:
            await callbacks[channel](obj, receipt[0] if receipt else 1_700_000_000.0)
        if not self._idle:
            self.running = False

    async def stop_async(self, loop=None):
        self.stopped = True


def _capture_cfg(tmp_path, **kw):
    from ob_analytics.live import CaptureConfig

    return CaptureConfig(
        pair=kw.pop("pair", "BTC-USD"),
        out_dir=tmp_path / "cap",
        minutes=kw.pop("minutes", 0.02),
        **kw,
    )


def _source_with(exchange, script, **settings_kw):
    from ob_analytics.live import CryptofeedSettings, CryptofeedSource

    return CryptofeedSource(
        settings=CryptofeedSettings(
            exchange=exchange, feed_handler=_FakeFeedHandler(script), **settings_kw
        )
    )


class TestFeedWiring:
    def test_l3_venue_subscribes_to_the_l3_channel(self, tmp_path):
        import asyncio

        from ob_analytics.live._runner import run_capturer

        venue = _l3_venue()
        src = _source_with(venue, [])
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))
        assert set(venue.kwargs["channels"]) == {"l3_book", "trades"}
        assert venue.kwargs["symbols"] == ["BTC-USD"]

    def test_l2_venue_subscribes_to_the_l2_channel(self, tmp_path):
        import asyncio

        from ob_analytics.live._runner import run_capturer

        venue = _l2_venue()
        src = _source_with(venue, [])
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))
        assert set(venue.kwargs["channels"]) == {"l2_book", "trades"}

    def test_the_feed_handler_is_shut_down(self, tmp_path):
        import asyncio

        from ob_analytics.live._runner import run_capturer

        src = _source_with(_l3_venue(), [])
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))
        assert src.settings.feed_handler.stopped is True


class TestFullCapture:
    def test_l3_capture_writes_orders_and_replays_through_the_l3_loader(self, tmp_path):
        import asyncio

        from ob_analytics.bitstamp import BitstampLoader
        from ob_analytics.live._runner import run_capturer

        script = [
            # opening book (no delta), then a resize, then a trade
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 2.0}}, "ask": {101.0: {21: 3.0}}}, delta=None
                ),
            ),
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 1.0}}, "ask": {101.0: {21: 3.0}}},
                    delta={"bid": [(11, 100.0, 1.0)], "ask": []},
                ),
            ),
            ("trades", _FakeTrade()),
        ]
        src = _source_with(_l3_venue(), script)
        out = tmp_path / "cap"
        result = asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))

        assert (out / "orders.csv").exists()
        assert not (out / "depth.csv").exists()
        # 2 creates + 1 change + 2 synthetic deletes at shutdown
        assert result.n_order_events == 5
        assert result.n_trade_events == 1

        events = BitstampLoader().load(out / "orders.csv")
        assert len(events) == 5
        assert set(events["direction"].unique()) == {"bid", "ask"}

    def test_l2_capture_writes_depth_and_replays_through_the_l2_loader(self, tmp_path):
        import asyncio

        from ob_analytics.depth_csv import DepthCsvLoader
        from ob_analytics.live._runner import run_capturer

        script = [
            (
                "l2_book",
                _FakeBook({"bid": {100.0: 5.0}, "ask": {101.0: 4.0}}, delta=None),
            ),
            (
                "l2_book",
                _FakeBook(
                    {"bid": {100.0: 7.0}, "ask": {101.0: 4.0}},
                    delta={"bid": [(100.0, 7.0)], "ask": []},
                ),
            ),
            ("trades", _FakeTrade(exchange="fakel2")),
        ]
        src = _source_with(_l2_venue(), script)
        out = tmp_path / "cap"
        result = asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))

        assert (out / "depth.csv").exists()
        assert not (out / "orders.csv").exists()
        assert result.n_depth_events == 3  # 2 opening levels + 1 change
        assert result.n_trade_events == 1

        depth = DepthCsvLoader().load(out / "depth.csv")
        assert len(depth) == 3

    def test_diagnostics_land_in_meta(self, tmp_path):
        import asyncio
        import json

        from ob_analytics.live._runner import run_capturer

        script = [
            ("l3_book", _l3_book({"bid": {100.0: {11: 2.0}}, "ask": {}}, delta=None)),
        ]
        src = _source_with(_l3_venue(), script)
        out = tmp_path / "cap"
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))
        meta = json.loads((out / "meta.json").read_text())
        assert meta["exchange"] == "fakel3"
        assert meta["level"] == "L3"
        assert meta["book_updates"] == 1

    def test_raw_frames_are_archived(self, tmp_path):
        import asyncio

        from ob_analytics.live._runner import run_capturer

        script = [
            ("l3_book", _l3_book({"bid": {100.0: {11: 2.0}}, "ask": {}}, delta=None)),
        ]
        src = _source_with(_l3_venue(), script)
        out = tmp_path / "cap"
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))
        assert (out / "raw.jsonl").read_text().strip() != ""


class TestRunTermination:
    def test_a_feed_that_stops_ends_the_run_before_the_deadline(self, tmp_path):
        """cryptofeed clears ``running`` when it shuts down; spinning out the
        full duration after that just wastes the capture window."""
        import asyncio
        import time

        from ob_analytics.live._runner import run_capturer

        src = _source_with(
            _l3_venue(),
            [("l3_book", _l3_book({"bid": {100.0: {11: 2.0}}, "ask": {}}, delta=None))],
        )
        started = time.monotonic()
        # A 6-minute window the run must not wait out.
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path, minutes=0.1)))
        assert time.monotonic() - started < 3.0

    def test_a_live_feed_still_runs_to_the_deadline(self, tmp_path):
        """A feed that keeps running is bounded by ``minutes``, not by silence."""
        import asyncio
        import time

        from ob_analytics.live._runner import run_capturer

        class _NeverEnding(_FakeFeedHandler):
            async def _drive(self):
                await asyncio.sleep(3600)

        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(
            settings=CryptofeedSettings(
                exchange=_l3_venue(), feed_handler=_NeverEnding([])
            )
        )
        started = time.monotonic()
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path, minutes=0.02)))
        assert time.monotonic() - started >= 1.0


# ---------------------------------------------------------------------------
# Registration + CLI wiring
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_registered_without_the_extra_installed(self):
        """Importing the module must never require cryptofeed, so the source is
        listed (and discoverable) whether or not the extra is present."""
        from ob_analytics.live import CryptofeedSource
        from ob_analytics.sources import get_source, list_sources

        assert "cryptofeed" in list_sources()
        assert get_source("cryptofeed") is CryptofeedSource

    def test_is_a_livesource(self):
        from ob_analytics.live import CryptofeedSource, LiveSource

        assert isinstance(CryptofeedSource(), LiveSource)

    def test_a_string_venue_needs_the_extra_or_a_clear_error(self):
        """Without cryptofeed installed, a venue id must fail with an install
        hint rather than an obscure ImportError deep in the run."""
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange="bitstamp"))
        if _CRYPTOFEED_INSTALLED:
            assert src._exchange_class() is not None
        else:
            with pytest.raises(ImportError, match=r"ob-analytics\[cryptofeed\]"):
                src._exchange_class()

    def test_empty_venue_errors_clearly(self):
        from ob_analytics.live import CryptofeedSource

        with pytest.raises(ValueError, match="exchange"):
            CryptofeedSource()._exchange_class()

    def test_level_is_reported_once_the_venue_resolves(self):
        """A string venue id needs the exchange map before its channels can be
        read, so the level is discovered on first access."""
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))
        assert src._level is None  # not resolved yet
        assert src.level is Level.L3
        assert src._level is Level.L3  # cached


class TestCliWiring:
    def test_flags_flow_into_typed_settings(self, monkeypatch, tmp_path):
        import pandas as pd

        from ob_analytics import cli
        from ob_analytics.live import (
            CaptureResult,
            CryptofeedSettings,
            CryptofeedSource,
        )

        captured: dict = {}

        async def _fake_run(source, config, sink=None, **_kwargs):
            captured["source"] = source
            captured["config"] = config
            now = pd.Timestamp.now(tz="UTC")
            return CaptureResult(
                out_dir=config.out_dir,
                n_order_events=0,
                n_trade_events=0,
                n_raw_frames=0,
                started=now,
                ended=now,
            )

        monkeypatch.setattr("ob_analytics.live._supervisor.run_capturer", _fake_run)
        # This test checks the flag wiring, not the extra: skip the check for it.
        monkeypatch.setattr(
            "ob_analytics.live.cryptofeed_source.CryptofeedSource.preflight",
            lambda self: None,
        )

        cli.main(
            [
                "capture", "cryptofeed", "--pair", "BTC-USD", "--venue", "bitstamp",
                "--level", "l3", "--minutes", "0.001", "-o", str(tmp_path / "o"),
                "--no-raw",
            ]
        )  # fmt: skip

        source = captured["source"]
        assert isinstance(source, CryptofeedSource)
        assert isinstance(source.settings, CryptofeedSettings)
        assert source.settings.exchange == "bitstamp"
        assert source.settings.level is Level.L3
        assert captured["config"].pair == "BTC-USD"

    def test_level_flag_is_documented(self, cli_runner):
        r = cli_runner("capture", "cryptofeed", "--help")
        assert r.returncode == 0
        assert "--level {L2,L3}" in r.stdout
        assert "--venue" in r.stdout
        # A field the command line cannot read gets no flag.
        assert "--feed-handler" not in r.stdout


# ---------------------------------------------------------------------------
# cryptofeed-dependent (skipped without the extra) -- still no network: these
# read the library's declared capabilities, they do not connect to anything.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _CRYPTOFEED_INSTALLED, reason="cryptofeed extra not installed")
class TestCryptofeedInstalled:
    def test_unknown_venue_raises(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(
            settings=CryptofeedSettings(exchange="not_a_real_venue_xyz")
        )
        with pytest.raises(UnknownNameError, match="Unknown cryptofeed exchange"):
            src._exchange_class()

    def test_a_real_l3_venue_discovers_l3(self):
        """bitstamp publishes a per-order book in cryptofeed."""
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange="bitstamp"))
        assert src.level is Level.L3

    def test_a_real_l2_only_venue_discovers_l2(self):
        """Coinbase publishes price-level data only -- issue #134 assumed
        otherwise, which is why the level is discovered rather than hardcoded."""
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange="coinbase"))
        assert src.level is Level.L2

    def test_cli_reports_an_impossible_level_cleanly(self, monkeypatch, tmp_path):
        """Asking for L3 where there is none is user error, so the CLI should
        exit with the explanation, not a traceback."""
        from ob_analytics import cli

        with pytest.raises(SystemExit) as exc:
            cli.main(
                [
                    "capture", "cryptofeed", "--pair", "BTC-USD", "--venue",
                    "coinbase", "--level", "L3", "--minutes", "0.001",
                    "-o", str(tmp_path / "o"),
                ]
            )  # fmt: skip
        assert exc.value.code == 1

    def test_forcing_l3_on_a_real_l2_only_venue_raises(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(
            settings=CryptofeedSettings(exchange="binance", level=Level.L3)
        )
        with pytest.raises(ConfigError, match="does not publish an L3"):
            _ = src.level

    def test_an_unknown_venue_answers_l2_until_the_capture_starts(self, monkeypatch):
        """An unknown venue id does not break reading ``level`` or the venue."""
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        def unknown(self):
            raise UnknownNameError("cryptofeed exchange", "nope", ["bitstamp"])

        monkeypatch.setattr(CryptofeedSource, "_exchange_class", unknown)
        src = CryptofeedSource(settings=CryptofeedSettings(exchange="nope"))
        assert src.level is Level.L2
        assert src._venue == "nope"


class TestSequenceReachesTheOutput:
    """Issue #134 asks for gap behaviour to be surfaced. cryptofeed carries a
    per-book ``sequence_number``; it has to survive into ``orders.csv`` or gap
    detection is impossible on the L3 path."""

    def test_l3_sequence_is_written_and_read_back(self, tmp_path):
        import asyncio

        from ob_analytics.bitstamp import BitstampLoader
        from ob_analytics.config import PipelineConfig
        from ob_analytics.live._runner import run_capturer

        script = [
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 2.0}}, "ask": {}},
                    delta=None,
                    sequence_number=41,
                ),
            ),
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 1.0}}, "ask": {}},
                    delta={"bid": [(11, 100.0, 1.0)], "ask": []},
                    sequence_number=42,
                ),
            ),
        ]
        src = _source_with(_l3_venue(), script)
        out = tmp_path / "cap"
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))

        assert "sequence" in (out / "orders.csv").read_text().splitlines()[0]
        events = BitstampLoader(config=PipelineConfig(track_sequence=True)).load(
            out / "orders.csv"
        )
        assert set(events["sequence"].dropna().astype(int)) >= {41, 42}

    def test_a_sequence_gap_is_detectable_in_the_captured_output(self, tmp_path):
        import asyncio

        from ob_analytics.bitstamp import BitstampLoader
        from ob_analytics.config import PipelineConfig
        from ob_analytics.live._runner import run_capturer
        from ob_analytics.quality import detect_sequence_gaps

        # 41 then 43: the venue skipped 42.
        script = [
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 2.0}}, "ask": {}},
                    delta=None,
                    sequence_number=41,
                ),
            ),
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 2.0}, 99.0: {12: 1.0}}, "ask": {}},
                    delta={"bid": [(12, 99.0, 1.0)], "ask": []},
                    sequence_number=43,
                ),
            ),
        ]
        src = _source_with(_l3_venue(), script)
        out = tmp_path / "cap"
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))

        events = BitstampLoader(config=PipelineConfig(track_sequence=True)).load(
            out / "orders.csv"
        )
        report = detect_sequence_gaps(events)
        assert report.attrs["n_missing"] == 1  # sequence 42 never arrived


class TestSequenceDiagnostics:
    """cryptofeed's venue numbers only rise: on every venue that sends them the
    book rows skip numbers although no message was lost (#309).  So a skip is
    not counted, and only a number lower than the one before is."""

    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))

    def test_the_source_declares_a_number_that_only_rises(self):
        from ob_analytics.protocols import SequenceKind, sequence_kind_of

        assert sequence_kind_of(self._source()) is SequenceKind.MONOTONIC

    def test_a_skipped_sequence_is_not_counted(self):
        src = self._source()
        for n in (10, 11, 13, 40):
            src.note_sequence(_l3_book({"bid": {}, "ask": {}}, sequence_number=n))
        d = src.diagnostics()
        assert d["sequence_out_of_order"] == 0
        assert "sequence_missing" not in d

    def test_a_step_back_is_counted(self):
        src = self._source()
        for n in (10, 13, 12, 14):
            src.note_sequence(_l3_book({"bid": {}, "ask": {}}, sequence_number=n))
        assert src.diagnostics()["sequence_out_of_order"] == 1
        assert src.diagnostics()["sequence_restarts"] == 0

    def test_a_step_back_at_an_opening_book_is_a_restart(self):
        """Bitfinex and Blockchain.com count again from 1 on a new connection."""
        src = self._source()
        for n in (48211, 48212):
            src.note_sequence(_l3_book({"bid": {}, "ask": {}}, sequence_number=n))
        src.note_sequence(
            _l3_book({"bid": {}, "ask": {}}, sequence_number=1), opening=True
        )
        d = src.diagnostics()
        assert d["sequence_restarts"] == 1
        assert d["sequence_out_of_order"] == 0

    def test_a_venue_without_sequences_reports_none(self):
        src = self._source()
        for _ in range(3):
            src.note_sequence(_l3_book({"bid": {}, "ask": {}}, sequence_number=None))
        assert src.diagnostics()["sequence_out_of_order"] == 0

    def test_each_symbol_is_scored_on_its_own(self):
        """Independent Reserve numbers each instrument separately."""
        src = self._source()
        for symbol, n in (("BTC-AUD", 900), ("ETH-AUD", 12), ("BTC-AUD", 901)):
            book = _l3_book({"bid": {}, "ask": {}}, sequence_number=n)
            book.symbol = symbol
            src.note_sequence(book)
        assert src.diagnostics()["sequence_out_of_order"] == 0

    def _skipping_capture(self, tmp_path):
        """Capture three book messages whose numbers skip 2-4 and 6-9.

        Order sizes only fall, as on Bitstamp, whose loader reads the files.
        """
        import asyncio

        from ob_analytics.live._runner import run_capturer

        script = [
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 3.0}}, "ask": {101.0: {12: 1.0}}},
                    delta=None,
                    sequence_number=1,
                ),
            ),
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 2.0}}, "ask": {101.0: {12: 1.0}}},
                    delta={"bid": [(11, 100.0, 2.0)], "ask": []},
                    sequence_number=5,
                ),
            ),
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 2.0}}, "ask": {101.0: {12: 0.5}}},
                    delta={"bid": [], "ask": [(12, 101.0, 0.5)]},
                    sequence_number=10,
                ),
            ),
        ]
        src = _source_with(_l3_venue(), script)
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))
        return tmp_path / "cap"

    def test_meta_records_the_kind_and_no_missing_numbers(self, tmp_path):
        import json

        meta = json.loads((self._skipping_capture(tmp_path) / "meta.json").read_text())
        assert meta["sequence_kind"] == "monotonic"
        assert meta["sequence_out_of_order"] == 0
        assert "sequence_missing" not in meta

    def test_skipped_numbers_pass_audit(self, tmp_path, cli_runner):
        """The #309 report: ``audit --source bitstamp`` failed with
        ``sequence_gaps`` on a capture that lost nothing."""
        import json

        cap = self._skipping_capture(tmp_path)
        r = cli_runner(
            "audit", str(cap / "orders.csv"), "--source", "bitstamp", "--json"
        )
        assert r.returncode == 0, r.stdout + r.stderr
        payload = json.loads(r.stdout)
        assert payload["ok"] is True
        assert payload["sequence_kind"] == "monotonic"
        assert payload["sequence_gaps"] == 0

    def test_a_capture_that_records_no_kind_is_checked_as_its_source_declares(
        self, tmp_path, cli_runner
    ):
        """A capture made before the source declared its sequence kind."""
        import json

        cap = self._skipping_capture(tmp_path)
        meta_path = cap / "meta.json"
        meta = json.loads(meta_path.read_text())
        del meta["sequence_kind"]
        meta_path.write_text(json.dumps(meta))

        r = cli_runner(
            "audit", str(cap / "orders.csv"), "--source", "bitstamp", "--json"
        )
        assert r.returncode == 0, r.stdout + r.stderr
        assert json.loads(r.stdout)["sequence_kind"] == "monotonic"


class TestResyncDiagnostics:
    """cryptofeed reconnects by itself and starts again from a new opening
    book; the capture counts each one as ``book_resyncs``.

    As in cryptofeed, a change is applied to the book object already held and
    that same object is passed on, while an opening book is a new object.
    """

    _CHANGE = ("change", {"bid": [(11, 100.0, 2.0)], "ask": []})
    _OPEN = ("open", None)

    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))

    def _books(self, steps):
        src = self._source()
        book = _l3_book({"bid": {}, "ask": {}})
        for kind, delta in steps:
            if kind == "open":
                book = _l3_book({"bid": {}, "ask": {}})
            book.delta = delta
            src.note_resync(book)
        return src.diagnostics()["book_resyncs"]

    def test_the_opening_book_is_not_a_resync(self):
        assert self._books([self._OPEN, self._CHANGE, self._CHANGE]) == 0

    def test_a_new_opening_book_after_changes_is_a_resync(self):
        bitfinex_open = ("open", {"bid": [], "ask": []})
        steps = [self._OPEN, self._CHANGE, bitfinex_open, self._CHANGE]
        steps += [self._OPEN, self._CHANGE]
        assert self._books(steps) == 2

    def test_changes_before_the_first_opening_book_are_not_a_resync(self):
        """Bitstamp's L2 channel streams changes for 5 s before its REST book."""
        steps = [self._CHANGE, self._CHANGE, self._OPEN, self._CHANGE]
        assert self._books(steps) == 0

    def test_an_update_whose_changes_were_all_skipped_is_not_a_resync(self):
        """Kraken sends deletions of prices not in the book; cryptofeed skips
        them and passes on the same book with no changes."""
        skipped = ("change", {"bid": [], "ask": []})
        steps = [self._OPEN, self._CHANGE, skipped, self._CHANGE]
        assert self._books(steps) == 0

    def test_a_venue_that_resends_the_whole_book_never_resyncs(self):
        """Bitstamp's L3 channel sends a new whole book every time."""
        assert self._books([self._OPEN, self._OPEN, self._OPEN]) == 0

    def test_a_book_refilled_with_no_delta_is_a_resync(self):
        """cryptofeed's Coinbase L2 refills the book it holds for a new
        opening book, and passes no delta at all."""
        refilled = ("change", None)
        assert self._books([self._OPEN, self._CHANGE, refilled]) == 1

    def test_resyncs_land_in_meta(self, tmp_path):
        import asyncio
        import json

        from ob_analytics.live._runner import run_capturer

        def book(size, delta, n):
            levels = {"bid": {100.0: {11: size}}, "ask": {}}
            return ("l3_book", _l3_book(levels, delta=delta, sequence_number=n))

        script = [
            book(2.0, None, 1),
            book(3.0, {"bid": [(11, 100.0, 3.0)], "ask": []}, 2),
            # A new connection: the count starts again, from a new opening book.
            book(4.0, None, 1),
        ]
        asyncio.run(
            run_capturer(_source_with(_l3_venue(), script), _capture_cfg(tmp_path))
        )
        meta = json.loads((tmp_path / "cap" / "meta.json").read_text())
        assert meta["book_resyncs"] == 1
        assert meta["sequence_restarts"] == 1
        assert meta["sequence_out_of_order"] == 0

    def test_a_restart_at_a_resync_passes_audit(self, tmp_path, cli_runner):
        """The resync is the capture's warning; the sequence check passes."""
        import asyncio
        import json

        from ob_analytics.live._runner import run_capturer

        def book(size, delta, n):
            levels = {"bid": {100.0: {11: size}}, "ask": {}}
            return ("l3_book", _l3_book(levels, delta=delta, sequence_number=n))

        script = [
            book(3.0, None, 40),
            book(2.0, {"bid": [(11, 100.0, 2.0)], "ask": []}, 41),
            book(1.0, None, 1),
            book(0.5, {"bid": [(11, 100.0, 0.5)], "ask": []}, 2),
        ]
        asyncio.run(
            run_capturer(_source_with(_l3_venue(), script), _capture_cfg(tmp_path))
        )
        cap = tmp_path / "cap"
        r = cli_runner(
            "audit", str(cap / "orders.csv"), "--source", "bitstamp", "--json"
        )
        assert r.returncode == 0, r.stdout + r.stderr
        payload = json.loads(r.stdout)
        assert payload["sequence_out_of_order"] == 0
        assert payload["sequence_restarts"] == 1


class TestDeltaFailureLeavesStateIntact:
    """A malformed delta entry must not half-apply: tracked orders and the
    events handed to the sink have to agree, or every later diff is wrong."""

    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))

    def test_a_bad_entry_mid_delta_rolls_the_whole_update_back(self):
        src = self._source()
        src._l3_events(_l3_book({"bid": {100.0: {11: 2.0}}, "ask": {}}, delta=None))
        src._fill_events(_tape_trade(11, 99))
        before = (dict(src._open_orders), dict(src._shown_at), dict(src._filled_at))
        assert all(before)

        # Unpacking a two-field entry into three raises ValueError.
        with pytest.raises(ValueError):
            src._l3_events(
                _l3_book(
                    {"bid": {}, "ask": {}},
                    # second entry is malformed (two fields, not three)
                    delta={"bid": [(11, 100.0, 5.0), (12, 99.0)], "ask": []},
                )
            )

        assert (src._open_orders, src._shown_at, src._filled_at) == before


@pytest.mark.skipif(not _CRYPTOFEED_INSTALLED, reason="cryptofeed extra not installed")
class TestVenueNamingIsConsistent:
    """cryptofeed's own venue id is upper-case ('BITSTAMP') while a user types
    it lower-case. Both must not end up in the same capture, or meta.json and
    the rows disagree about which venue the data came from."""

    def test_diagnostics_use_the_resolved_venue_id(self):
        from cryptofeed.exchanges import EXCHANGE_MAP

        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange="bitstamp"))
        assert src.diagnostics()["exchange"] == EXCHANGE_MAP["BITSTAMP"].id

    def test_event_venue_matches_diagnostics(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange="bitstamp"))
        src._resolve_symbol(
            __import__(
                "ob_analytics.live._base", fromlist=["CaptureConfig"]
            ).CaptureConfig(pair="BTC-USD", out_dir=__import__("pathlib").Path("/tmp"))
        )
        row_venue = src._configured_identity()["venue"]
        assert row_venue == src.diagnostics()["exchange"]


class TestAcceptanceReplay:
    """Issue #134's acceptance criteria: a capture replays through the matching
    pipeline and the validators pass. Coinbase L3 (the issue's own example) no
    longer exists, so the L3 case is exercised on a per-order venue shape."""

    def test_l3_capture_replays_through_the_full_pipeline_and_validates(self, tmp_path):
        import asyncio

        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.live._runner import run_capturer
        from ob_analytics.pipeline import Pipeline
        from ob_analytics.quality import data_quality_summary

        script = [
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 2.0}}, "ask": {101.0: {21: 3.0}}}, delta=None
                ),
            ),
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 1.0}}, "ask": {101.0: {21: 3.0}}},
                    delta={"bid": [(11, 100.0, 1.0)], "ask": []},
                ),
            ),
            ("trades", _FakeTrade(price="100.0", amount="1.0")),
        ]
        src = _source_with(_l3_venue(), script)
        out = tmp_path / "cap"
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))

        # The captured directory replays through the stock L3 pipeline with no
        # bespoke loader, exactly as the issue requires.
        result = Pipeline(source=BitstampSource()).run(out / "orders.csv")
        assert len(result.events) > 0
        summary = data_quality_summary(result.events, result.trades)
        assert summary is not None

    def test_a_uuid_venue_also_replays_through_the_full_pipeline(self, tmp_path):
        """independent_reserve publishes UUID order ids; they must survive the
        capture -> replay round trip without being re-labelled."""
        import asyncio

        import pandas as pd

        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.live._runner import run_capturer
        from ob_analytics.pipeline import Pipeline

        script = [
            (
                "l3_book",
                _l3_book(
                    {
                        "bid": {100.0: {"3f2b-aa": 2.0}},
                        "ask": {101.0: {"9c1d-bb": 3.0}},
                    },
                    delta=None,
                ),
            ),
            ("trades", _FakeTrade(price="100.0", amount="1.0")),
        ]
        src = _source_with(_l3_venue(), script)
        out = tmp_path / "cap"
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))

        written = pd.read_csv(out / "orders.csv")
        assert set(written["id"].astype(str)) == {"3f2b-aa", "9c1d-bb"}

        result = Pipeline(source=BitstampSource()).run(out / "orders.csv")
        assert len(result.events) == 4  # two creates + two synthetic deletes

    def test_l2_capture_replays_through_the_l2_pipeline(self, tmp_path):
        import asyncio

        from ob_analytics.live._runner import run_capturer
        from ob_analytics.pipeline import Pipeline

        script = [
            (
                "l2_book",
                _FakeBook({"bid": {100.0: 5.0}, "ask": {101.0: 4.0}}, delta=None),
            ),
            (
                "l2_book",
                _FakeBook(
                    {"bid": {100.0: 7.0}, "ask": {101.0: 4.0}},
                    delta={"bid": [(100.0, 7.0)], "ask": []},
                ),
            ),
        ]
        src = _source_with(_l2_venue(), script)
        out = tmp_path / "cap"
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))

        result = Pipeline.from_source("depth_csv").run(out / "depth.csv")
        assert len(result.depth) == 3


# ---------------------------------------------------------------------------
# #284: Bitstamp's detail book is a top-100 window, clocks, fills from the tape
# ---------------------------------------------------------------------------


def _bitstamp_venue() -> _FakeExchangeCls:
    """A venue with Bitstamp's id, whose L3 book shows the top 100 a side."""
    return _l3_venue("BITSTAMP")


def _window_book(bids: dict, *, extra_asks: dict | None = None, **kw) -> _FakeBook:
    """A Bitstamp-style book: *bids* plus filler so the bid side is full.

    *bids* maps ``price -> {order_id: size}``.  Filler bids at 50.00 and down
    bring the side to exactly 100 orders, so its worst price is the filler's.
    The ask side is a single order, so it is never cut off.
    """
    shown = sum(len(orders) for orders in bids.values())
    filler = {round(50.0 - i * 0.01, 2): {f"f{i}": 1.0} for i in range(100 - shown)}
    asks = {200.0: {"a1": 1.0}, **(extra_asks or {})}
    return _FakeBook(
        {"bid": {**bids, **filler}, "ask": asks}, exchange="BITSTAMP", **kw
    )


def _cut_book(bids: dict, *, edge: float, **kw) -> _FakeBook:
    """A full bid side whose worst price is *edge*: *bids* plus filler above it."""
    shown = sum(len(orders) for orders in bids.values())
    filler = {round(150.0 - i * 0.01, 2): {f"g{i}": 1.0} for i in range(99 - shown)}
    return _FakeBook(
        {
            "bid": {**filler, **bids, edge: {"edge": 1.0}},
            "ask": {200.0: {"a1": 1.0}},
        },
        exchange="BITSTAMP",
        **kw,
    )


class TestBookWindow:
    """An order that drops out of a cut-off book has left the view, not the book."""

    def _source(self, venue=None):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(
            settings=CryptofeedSettings(exchange=venue or _bitstamp_venue())
        )

    def test_an_order_past_the_edge_is_kept_without_an_event(self):
        src = self._source()
        src._l3_events(_cut_book({40.0: {"low": 2.0}}, edge=45.0))
        events = src._l3_events(_cut_book({}, edge=45.0))
        assert "low" not in {e["id"] for e in events}
        assert "low" in src._open_orders

    def test_an_order_that_comes_back_is_the_same_order(self):
        """No second ``created``: the duplicate the #284 audit reported."""
        src = self._source()
        src._l3_events(_cut_book({40.0: {"low": 2.0}}, edge=45.0))
        src._l3_events(_cut_book({}, edge=45.0))
        events = src._l3_events(_cut_book({40.0: {"low": 2.0}}, edge=39.0))
        assert "low" not in {e["id"] for e in events}

    def test_an_order_at_the_edge_price_is_kept(self):
        """The edge level may be cut in two, so an order missing there is unseen."""
        src = self._source()
        src._l3_events(_cut_book({45.0: {"tie": 2.0}}, edge=45.0))
        events = src._l3_events(_cut_book({}, edge=45.0))
        assert "tie" not in {e["id"] for e in events}

    def test_an_order_missing_inside_the_window_is_deleted(self):
        src = self._source()
        src._l3_events(_cut_book({120.0: {"mid": 2.0}}, edge=45.0))
        events = src._l3_events(_cut_book({}, edge=45.0))
        assert ("mid", "deleted") in {(e["id"], e["action"]) for e in events}

    def test_a_kept_order_is_deleted_once_the_window_covers_its_price(self):
        src = self._source()
        src._l3_events(_cut_book({40.0: {"low": 2.0}}, edge=45.0))
        src._l3_events(_cut_book({}, edge=45.0))
        events = src._l3_events(_cut_book({}, edge=30.0))
        assert ("low", "deleted") in {(e["id"], e["action"]) for e in events}

    def test_a_side_short_of_the_window_is_the_whole_book(self):
        """The ask side shows one order, so an ask it leaves out is gone."""
        src = self._source()
        src._l3_events(_window_book({}, extra_asks={300.0: {"far": 1.0}}))
        events = src._l3_events(_window_book({}))
        assert ("far", "deleted") in {(e["id"], e["action"]) for e in events}

    def test_a_venue_without_a_window_deletes_what_it_leaves_out(self):
        src = self._source(_l3_venue("fakel3"))
        book = _cut_book({40.0: {"low": 2.0}}, edge=45.0)
        book.exchange = "fakel3"
        src._l3_events(book)
        later = _cut_book({}, edge=45.0)
        later.exchange = "fakel3"
        events = src._l3_events(later)
        assert ("low", "deleted") in {(e["id"], e["action"]) for e in events}


class TestReceiptClock:
    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))

    def test_book_rows_carry_receipt_and_venue_time(self):
        """``timestamp`` is receipt, ``exchange_timestamp`` the venue's (#284)."""
        (ev,) = self._source()._l3_events(
            _l3_book({"bid": {100.0: {11: 2.0}}, "ask": {}}, timestamp=1_700_000_000.0),
            1_700_000_000.25,
        )
        assert ev["exchange_timestamp"].value == 1_700_000_000_000_000_000
        assert ev["timestamp"].value == 1_700_000_000_250_000_000

    def test_trades_carry_receipt_time(self):
        ev = self._source()._map_trade(_FakeTrade(), 1_700_000_000.5)
        assert ev["timestamp"].value == 1_700_000_000_500_000_000

    def test_a_book_without_venue_time_copies_the_receipt_time(self):
        """Bitfinex and Blockchain.com send no book time: one clock, not "now" (#310)."""
        (ev,) = self._source()._l3_events(
            _l3_book({"bid": {100.0: {11: 2.0}}, "ask": {}}, timestamp=None),
            1_700_000_000.25,
        )
        assert ev["timestamp"].value == 1_700_000_000_250_000_000
        assert ev["exchange_timestamp"] == ev["timestamp"]

    def test_an_l2_book_without_venue_time_copies_the_receipt_time(self):
        """Kraken's L2 book sends no time either (#310)."""
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l2_venue()))
        rows = src._l2_rows(
            _FakeBook({"bid": {100.0: 1.0}, "ask": {}}, timestamp=None),
            1_700_000_000.25,
        )
        assert rows
        for row in rows:
            assert row["timestamp"].value == 1_700_000_000_250_000_000
            assert row["exchange_timestamp"] == row["timestamp"]

    def test_a_trade_without_venue_time_copies_the_receipt_time(self):
        ev = self._source()._map_trade(_FakeTrade(timestamp=None), 1_700_000_000.5)
        assert ev["exchange_timestamp"] == ev["timestamp"]
        assert ev["timestamp"].value == 1_700_000_000_500_000_000


class TestClocks:
    """A capture records whether the venue's books carried a time (#310)."""

    @staticmethod
    def _capture(tmp_path, book_times: list[float | None]):
        import asyncio
        import json

        from ob_analytics.live._runner import run_capturer

        script = [
            (
                "l3_book",
                _l3_book({"bid": {100.0 + i: {i: 1.0}}, "ask": {}}, timestamp=t),
            )
            for i, t in enumerate(book_times)
        ]
        src = _source_with(_l3_venue(), script)
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))
        cap = tmp_path / "cap"
        return src, cap, json.loads((cap / "meta.json").read_text())

    def test_a_venue_with_no_book_time_records_one_clock(self, tmp_path):
        from ob_analytics.capture_record import read_record
        from ob_analytics.protocols import Clocks

        src, cap, meta = self._capture(tmp_path, [None, None])
        assert src.clocks is Clocks.RECEIVE_ONLY
        assert meta["clocks"] == "receive_only"
        assert meta["books_without_venue_time"] == 2
        assert read_record(cap / "orders.csv").clocks is Clocks.RECEIVE_ONLY
        orders = pd.read_csv(cap / "orders.csv")
        book_rows = orders[orders["origin"] == "stream"]
        assert (book_rows["exchange_timestamp"] == book_rows["timestamp"]).all()

    def test_an_opening_book_without_venue_time_keeps_both_clocks(self, tmp_path):
        """Independent Reserve and Coinbase send no time on the opening book only."""
        from ob_analytics.protocols import Clocks

        src, cap, meta = self._capture(tmp_path, [None, 1_699_999_999.9])
        assert src.clocks is Clocks.BOTH
        assert meta["clocks"] == "both"
        assert meta["books_without_venue_time"] == 1
        orders = pd.read_csv(cap / "orders.csv")
        # The opening book's rows carry the receipt time in both columns, so no
        # row has a venue time later than its receipt.
        assert (orders["exchange_timestamp"] <= orders["timestamp"]).all()

    @staticmethod
    def _held(venue_time):
        """A source holding one book row received at 10.0 s."""
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l2_venue()))
        (row,) = src._l2_rows(
            _FakeBook({"bid": {100.0: 1.0}, "ask": {}}, timestamp=venue_time), 10.0
        )
        src._hold_book("depth", [row], {"frame": "raw"}, 10.0, venue_time)
        return src

    def test_a_book_received_after_the_next_is_placed_before_it(self):
        ((kind, row, raw),) = self._held(None)._release_held_book(9.5)
        assert (kind, raw) == ("depth", {"frame": "raw"})
        assert row["timestamp"] == pd.Timestamp(9.499, unit="s", tz="UTC")
        assert row["exchange_timestamp"] == row["timestamp"]
        assert row["origin"] == "snapshot"

    def test_a_placed_book_keeps_its_venue_time(self):
        ((_, row, _),) = self._held(9.9)._release_held_book(9.5)
        assert row["timestamp"] == pd.Timestamp(9.499, unit="s", tz="UTC")
        assert row["exchange_timestamp"] == pd.Timestamp(9.9, unit="s", tz="UTC")
        assert row["origin"] == "snapshot"

    def test_a_book_in_order_keeps_its_receive_time(self):
        ((_, row, _),) = self._held(9.9)._release_held_book(10.5)
        assert row["timestamp"] == pd.Timestamp(10.0, unit="s", tz="UTC")
        # Both clocks measured: an ordinary row.
        assert "origin" not in row

    def test_a_book_without_venue_time_is_marked_even_in_order(self):
        ((_, row, _),) = self._held(None)._release_held_book(10.5)
        assert row["timestamp"] == pd.Timestamp(10.0, unit="s", tz="UTC")
        assert row["origin"] == "snapshot"

    def test_a_rest_opening_book_replays_before_the_message_that_changed_it(
        self, tmp_path
    ):
        """cryptofeed fetches a REST opening book inside the first message (#310).

        The book is handed over first with a later receipt time; the message's
        change must still replay after it.
        """
        import asyncio

        from ob_analytics.depth_csv import DepthCsvLoader
        from ob_analytics.live._runner import run_capturer

        t0 = 1_700_000_000.0
        script = [
            # The REST book, received after the message that triggered it.
            ("l2_book", _FakeBook({"bid": {100.0: 1.0}, "ask": {}}), t0 + 0.3),
            (
                "l2_book",
                _FakeBook(
                    {"bid": {100.0: 2.0}, "ask": {}},
                    delta={"bid": [(100.0, 2.0)], "ask": []},
                ),
                t0,
            ),
        ]
        asyncio.run(
            run_capturer(_source_with(_l2_venue(), script), _capture_cfg(tmp_path))
        )
        depth = DepthCsvLoader().load(tmp_path / "cap" / "depth.csv")
        # The book's size first, then the message's change to it.
        opening, changed = depth["volume"].tolist()
        assert changed == 2 * opening
        # The message keeps its own receipt time; the book is placed before it.
        t0_ms = pd.Timestamp(t0, unit="s", tz="UTC")
        assert depth["timestamp"].tolist() == [
            t0_ms - pd.Timedelta(milliseconds=1),
            t0_ms,
        ]
        assert depth["origin"].tolist() == ["snapshot", "stream"]

    def test_an_opening_book_sorts_before_its_message_by_every_key(self, tmp_path):
        """With sequences tracked, the unnumbered opening book still comes first.

        Independent Reserve's REST book has no sequence; the message after it
        has one.  A tie on ``timestamp`` would sort the numbered message first.
        """
        import asyncio

        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.config import PipelineConfig
        from ob_analytics.live._runner import run_capturer
        from ob_analytics.pipeline import Pipeline
        from ob_analytics.schemas import time_order_keys

        t0 = 1_700_000_000.0
        script = [
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {"x": 1.0}}, "ask": {}},
                    timestamp=None,
                    sequence_number=None,
                ),
                t0 + 0.3,
            ),
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {"x": 1.0, "y": 2.0}}, "ask": {}},
                    delta={"bid": [("y", 100.0, 2.0)], "ask": []},
                    timestamp=t0 - 0.01,
                    sequence_number=5,
                ),
                t0,
            ),
        ]
        asyncio.run(
            run_capturer(_source_with(_l3_venue(), script), _capture_cfg(tmp_path))
        )
        result = Pipeline(
            PipelineConfig(track_sequence=True), source=BitstampSource()
        ).run(tmp_path / "cap" / "orders.csv")
        ordered = result.events.sort_values(time_order_keys(result.events))
        created = ordered[ordered["action"] == "created"]
        assert created["id"].tolist() == ["x", "y"]

    @staticmethod
    def _idle_source(script):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(
            settings=CryptofeedSettings(
                exchange=_l2_venue(), feed_handler=_FakeFeedHandler(script, idle=True)
            )
        )

    def test_a_held_book_is_written_when_the_feed_goes_quiet(self, tmp_path):
        """A quiet feed must not keep the opening book off disk (#310)."""
        import asyncio

        src = self._idle_source(
            [("l2_book", _FakeBook({"bid": {100.0: 1.0}, "ask": {}}))]
        )

        async def first_item():
            stream = src.stream(_capture_cfg(tmp_path, minutes=1.0))
            try:
                async with asyncio.timeout(3.0):
                    return await anext(stream)
            finally:
                await stream.aclose()

        kind, row, _ = asyncio.run(first_item())
        assert kind == "depth"
        assert row["price"] == 100.0

    def test_what_is_queued_at_the_deadline_is_written_before_the_held_book(
        self, tmp_path, monkeypatch
    ):
        import asyncio
        from types import SimpleNamespace

        from ob_analytics.live import cryptofeed_source
        from ob_analytics.live._runner import run_capturer

        # The clock passes the deadline after the first row has been read, so
        # the rest of the books are still queued.
        calls = iter([0.0, 0.0])
        monkeypatch.setattr(
            cryptofeed_source,
            "time",
            SimpleNamespace(monotonic=lambda: next(calls, 1e9)),
        )
        script = [
            ("l2_book", _FakeBook({"bid": {100.0: 1.0}, "ask": {}})),
            (
                "l2_book",
                _FakeBook(
                    {"bid": {100.0: 2.0}, "ask": {}}, delta={"bid": [(100.0, 2.0)]}
                ),
            ),
            (
                "l2_book",
                _FakeBook(
                    {"bid": {100.0: 3.0}, "ask": {}}, delta={"bid": [(100.0, 3.0)]}
                ),
            ),
            # A whole book again, so it is still held at the deadline.
            ("l2_book", _FakeBook({"bid": {100.0: 3.0}, "ask": {101.0: 1.0}})),
        ]
        asyncio.run(
            run_capturer(_source_with(_l2_venue(), script), _capture_cfg(tmp_path))
        )
        written = pd.read_csv(tmp_path / "cap" / "depth.csv")
        assert list(zip(written["price"], written["volume"])) == [
            (100.0, 1.0),
            (100.0, 2.0),
            (100.0, 3.0),
            (101.0, 1.0),
        ]

    def test_a_held_book_is_written_at_shutdown_as_a_streamed_row(self, tmp_path):
        """Stopped before the feed goes quiet, the held book still lands (#310)."""
        import asyncio

        from ob_analytics.live._runner import run_capturer

        src = self._idle_source(
            [("l2_book", _FakeBook({"bid": {100.0: 1.0}, "ask": {}}, timestamp=1.0))]
        )

        async def capture():
            stop = asyncio.Event()
            asyncio.get_running_loop().call_later(0.1, stop.set)
            await run_capturer(src, _capture_cfg(tmp_path, minutes=1.0), stop=stop)

        asyncio.run(capture())
        written = pd.read_csv(tmp_path / "cap" / "depth.csv")
        assert written["price"].tolist() == [100.0]
        # It came from the stream, and had a venue time: not a shutdown row.
        assert written["origin"].tolist() == ["stream"]

    def test_audit_says_the_clocks_were_not_checked(self, tmp_path, cli_runner):
        _, cap, _ = self._capture(tmp_path, [None, None])
        r = cli_runner("audit", str(cap / "orders.csv"))
        assert r.returncode == 0, r.stderr
        assert "clock order           : not checked" in r.stdout


def _tape_trade(buy, sell, *, amount="0.5", timestamp=1_700_000_010.0, side="buy"):
    """A trade whose raw frame names its orders, as Bitstamp's live_trades does."""
    trade = _FakeTrade(amount=amount, timestamp=timestamp, side=side)
    trade.raw = {"data": {"buy_order_id": buy, "sell_order_id": sell}}
    return trade


class TestTradeOrderIds:
    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))

    def test_ids_are_read_from_the_raw_frame(self):
        ev = self._source()._map_trade(_tape_trade(7, 9))
        assert (ev["buy_order_id"], ev["sell_order_id"]) == (7, 9)

    def test_a_frame_without_ids_leaves_them_empty(self):
        ev = self._source()._map_trade(_FakeTrade())
        assert (ev["buy_order_id"], ev["sell_order_id"]) == ("", "")


class TestFillsFromTheTape:
    """A trade that names a tracked order reports its fill (#284)."""

    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        return CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))

    @staticmethod
    def _book(orders: dict, t: float) -> _FakeBook:
        return _l3_book({"bid": {}, "ask": {101.0: orders}}, timestamp=t)

    def test_a_trade_after_the_book_reports_the_fill(self):
        src = self._source()
        src._l3_events(self._book({"s1": 2.0}, 1_700_000_000.0))
        (fill,) = src._fill_events(_tape_trade(99, 42 if False else "s1"))
        assert (fill["id"], fill["action"], fill["volume"]) == ("s1", "changed", 1.5)
        assert fill["price"] == 101.0

    def test_an_integer_id_on_the_tape_names_a_string_id_in_the_book(self):
        """Bitstamp lists book ids as strings and trade ids as integers."""
        src = self._source()
        src._l3_events(self._book({"12345": 2.0}, 1_700_000_000.0))
        (fill,) = src._fill_events(_tape_trade(99, 12345))
        assert fill["id"] == "12345"

    def test_the_next_book_agreeing_with_the_fill_says_nothing(self):
        src = self._source()
        src._l3_events(self._book({"s1": 2.0}, 1_700_000_000.0))
        src._fill_events(_tape_trade(99, "s1"))
        assert src._l3_events(self._book({"s1": 1.5}, 1_700_000_011.0)) == []

    def test_a_full_fill_is_deleted_at_size_zero(self):
        """How the native Bitstamp feed reports a fill, so the loader reads it."""
        src = self._source()
        src._l3_events(self._book({"s1": 0.5}, 1_700_000_000.0))
        (fill,) = src._fill_events(_tape_trade(99, "s1"))
        assert fill["volume"] == 0.0
        # The tape names orders, so a book's delete waits _FILL_GRACE_S for a
        # late trade before it is reported.
        assert src._l3_events(self._book({}, 1_700_000_011.0)) == []
        (gone,) = src._l3_events(self._book({}, 1_700_000_014.0))
        assert (gone["action"], gone["volume"]) == ("deleted", 0.0)

    def test_a_trade_the_book_already_shows_is_not_applied_twice(self):
        src = self._source()
        src._l3_events(self._book({"s1": 1.5}, 1_700_000_020.0))
        assert src._fill_events(_tape_trade(99, "s1")) == []
        assert src.tape_fills_already_shown == 1
        assert src._open_orders["s1"][2] == 1.5

    def test_a_book_older_than_a_fill_leaves_the_order_alone(self):
        src = self._source()
        src._l3_events(self._book({"s1": 2.0}, 1_700_000_000.0))
        src._fill_events(_tape_trade(99, "s1"))
        # This book predates the trade (t=10), so it still shows 2.0.
        assert src._l3_events(self._book({"s1": 2.0}, 1_700_000_005.0)) == []
        assert src._open_orders["s1"][2] == 1.5

    def test_a_book_older_than_a_fill_does_not_delete_the_order(self):
        src = self._source()
        src._l3_events(self._book({"s1": 0.5}, 1_700_000_000.0))
        src._fill_events(_tape_trade(99, "s1"))
        assert src._l3_events(self._book({}, 1_700_000_005.0)) == []
        assert "s1" in src._open_orders

    def test_a_trade_for_an_unknown_order_reports_nothing(self):
        src = self._source()
        src._l3_events(self._book({"s1": 2.0}, 1_700_000_000.0))
        assert src._fill_events(_tape_trade(98, 99)) == []


class TestHeldDeletes:
    """A book that leaves out a filled order before its trade arrives (#284)."""

    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))
        # Once a trade has named an order, the tape is known to name them.
        src._fill_events(_tape_trade(1, 2))
        return src

    @staticmethod
    def _book(orders: dict, t: float) -> _FakeBook:
        return _l3_book({"bid": {}, "ask": {101.0: orders}}, timestamp=t)

    def test_the_delete_waits_for_a_late_trade(self):
        src = self._source()
        src._l3_events(self._book({"s1": 0.5}, 1_700_000_000.0))
        assert src._l3_events(self._book({}, 1_700_000_001.0)) == []
        (fill,) = src._fill_events(_tape_trade(99, "s1", timestamp=1_700_000_000.5))
        assert (fill["action"], fill["volume"]) == ("changed", 0.0)
        (gone,) = src._l3_events(self._book({}, 1_700_000_004.0))
        assert (gone["id"], gone["action"], gone["volume"]) == ("s1", "deleted", 0.0)

    def test_the_fill_keeps_the_book_receive_time_and_the_trade_venue_time(self):
        src = self._source()
        src._l3_events(self._book({"s1": 0.5}, 1_700_000_000.0))
        src._l3_events(self._book({}, 1_700_000_001.0), 1_700_000_001.1)
        (fill,) = src._fill_events(
            _tape_trade(99, "s1", timestamp=1_700_000_000.5), 1_700_000_001.2
        )
        assert fill["timestamp"].value == pytest.approx(
            1_700_000_001_100_000_000, abs=1_000
        )
        assert fill["exchange_timestamp"].value == 1_700_000_000_500_000_000

    def test_a_late_trade_a_book_already_showed_is_not_counted_twice(self):
        """A partial fill seen in one book, then a cancel before its trade arrives."""
        src = self._source()
        src._l3_events(self._book({"s1": 1.5}, 1_700_000_000.0))
        # The book at t=1.0 already shows the 0.5 filled at t=0.9.
        (shrunk,) = src._l3_events(self._book({"s1": 1.0}, 1_700_000_001.0))
        assert (shrunk["action"], shrunk["volume"]) == ("changed", 1.0)
        # Cancelled: the next book leaves it out, and the delete is held.
        assert src._l3_events(self._book({}, 1_700_000_001.1)) == []
        late = _tape_trade(99, "s1", timestamp=1_700_000_000.9)
        assert src._fill_events(late) == []
        assert src.tape_fills_already_shown == 1
        (gone,) = src._l3_events(self._book({}, 1_700_000_004.0))
        assert (gone["action"], gone["volume"]) == ("deleted", 1.0)

    def test_a_cancel_is_deleted_at_its_size_after_the_wait(self):
        src = self._source()
        src._l3_events(self._book({"s1": 0.5}, 1_700_000_000.0))
        src._l3_events(self._book({}, 1_700_000_001.0))
        (gone,) = src._l3_events(self._book({}, 1_700_000_004.0))
        assert (gone["action"], gone["volume"]) == ("deleted", 0.5)

    def test_an_order_back_in_the_next_book_was_never_gone(self):
        src = self._source()
        src._l3_events(self._book({"s1": 0.5}, 1_700_000_000.0))
        src._l3_events(self._book({}, 1_700_000_001.0))
        assert src._l3_events(self._book({"s1": 0.5}, 1_700_000_001.5)) == []
        assert src._l3_events(self._book({"s1": 0.5}, 1_700_000_004.0)) == []

    def test_shutdown_releases_what_is_held(self):
        import asyncio

        src = self._source()
        src._l3_events(self._book({"s1": 0.5}, 1_700_000_000.0))
        src._l3_events(self._book({}, 1_700_000_001.0))

        async def _drain():
            return [ev async for ev in src.shutdown_synthetic_events()]

        (gone,) = asyncio.run(_drain())
        assert (gone["id"], gone["action"]) == ("s1", "deleted")

    def test_without_order_ids_on_the_tape_the_delete_is_immediate(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))
        src._fill_events(_FakeTrade())  # a tape that names no orders
        src._l3_events(self._book({"s1": 0.5}, 1_700_000_000.0))
        (gone,) = src._l3_events(self._book({}, 1_700_000_001.0))
        assert gone["action"] == "deleted"


# ---------------------------------------------------------------------------
# #311: Independent Reserve's trades name both orders; its book sends deltas
# ---------------------------------------------------------------------------


def _ir_trade(
    bid,
    offer,
    *,
    amount="0.1",
    timestamp=1_700_000_010.0,
    sent=None,
    side="sell",
):
    """A trade whose raw frame is Independent Reserve's ``ticker`` message.

    *timestamp* is the ``TradeDate`` cryptofeed reports, and *sent* the
    message's ``Time``, which by default is 50 ms later, as in a live capture.
    """
    sent = timestamp + 0.05 if sent is None else sent
    trade = _FakeTrade(amount=amount, timestamp=timestamp, side=side)
    trade.raw = {
        "Channel": "ticker-xbt-aud",
        "Data": {
            "TradeGuid": "6d1c2e90-592a-409c-a8d8-58b2d25e0b0b",
            "BidGuid": bid,
            "OfferGuid": offer,
            "Side": "Sell" if side == "sell" else "Buy",
        },
        "Time": round(sent * 1000),
        "Event": "Trade",
    }
    return trade


def _ir_delta(side: str, order_id: str, price: float, size: float, t: float):
    """One Independent Reserve book message, as cryptofeed's delta reports it."""
    return _l3_book(
        {"bid": {}, "ask": {}},
        delta={"bid": [], "ask": [], side: [(order_id, price, size)]},
        timestamp=t,
    )


class TestIndependentReserveTrades:
    """A fill reaches the capture twice: from the tape and from the book.

    The book message that reports a fill carries the same ``Time`` as the
    trade message, 50 ms after the trade's ``TradeDate`` here (#311).
    """

    #: The ``TradeDate`` of the trade in these tests, and the ``Time`` of the
    #: trade message and of the book message that reports its fill.
    TRADED = 1_700_000_010.0
    SENT = 1_700_000_010.05

    def _source(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))
        src._l3_events(_ir_delta("ask", "m1", 101.0, 1.0, 1_700_000_000.0))
        return src

    def test_both_order_ids_are_read_from_the_raw_frame(self):
        ev = self._source()._map_trade(_ir_trade("b-guid", "o-guid"))
        assert (ev["buy_order_id"], ev["sell_order_id"]) == ("b-guid", "o-guid")

    def test_a_trade_before_the_books_change_reports_the_fill_once(self):
        src = self._source()
        (fill,) = src._fill_events(_ir_trade("t1", "m1", amount="0.3"))
        assert (fill["id"], fill["volume"]) == ("m1", 0.7)
        assert fill["exchange_timestamp"].value == 1_700_000_010_000_000_000
        assert src._l3_events(_ir_delta("ask", "m1", 101.0, 0.7, self.SENT)) == []

    def test_a_books_change_before_the_trade_reports_the_fill_once(self):
        src = self._source()
        (shrunk,) = src._l3_events(_ir_delta("ask", "m1", 101.0, 0.7, self.SENT))
        assert (shrunk["action"], shrunk["volume"]) == ("changed", 0.7)
        assert src._fill_events(_ir_trade("t1", "m1", amount="0.3")) == []
        assert src._open_orders["m1"][2] == 0.7

    def test_an_order_shown_after_its_trade_date_still_takes_the_fill(self):
        """A taker's ``NewOrder`` can be sent after the ``TradeDate``."""
        src = self._source()
        src._l3_events(_ir_delta("bid", "t1", 101.0, 0.3, self.TRADED + 0.01))
        fills = src._fill_events(_ir_trade("t1", "m1", amount="0.3"))
        assert {(f["id"], f["volume"]) for f in fills} == {("t1", 0.0), ("m1", 0.7)}

    def test_a_removal_is_written_at_once(self):
        """Holding it for a late trade would put it after later messages' rows.

        So a full fill whose removal comes before its trade reads as a cancel.
        """
        src = self._source()
        src._fill_events(_ir_trade("t0", "x0", timestamp=1_700_000_001.0))
        (gone,) = src._l3_events(_ir_delta("ask", "m1", 101.0, 0, self.SENT))
        assert (gone["action"], gone["volume"]) == ("deleted", 1.0)
        assert src._fill_events(_ir_trade("t1", "m1", amount="1.0")) == []

    def test_a_change_older_than_the_last_fill_is_skipped(self):
        """Two trades reach one order before the book reports either fill."""
        src = self._source()
        src._fill_events(_ir_trade("t1", "m1", amount="0.3"))
        src._fill_events(
            _ir_trade("t2", "m1", amount="0.2", timestamp=self.TRADED + 0.01)
        )
        assert src._l3_events(_ir_delta("ask", "m1", 101.0, 0.7, self.SENT)) == []
        assert (
            src._l3_events(_ir_delta("ask", "m1", 101.0, 0.5, self.SENT + 0.01)) == []
        )
        assert src._open_orders["m1"][2] == 0.5

    def test_a_full_fill_the_tape_reports_first_is_deleted_at_size_zero(self):
        src = self._source()
        src._fill_events(_ir_trade("t1", "m1", amount="1.0"))
        (gone,) = src._l3_events(_ir_delta("ask", "m1", 101.0, 0, self.SENT))
        assert (gone["action"], gone["volume"]) == ("deleted", 0.0)

    def test_both_orders_of_a_trade_match_orders_in_the_book(self, tmp_path):
        """The maker always links, and the taker when the book shows it (#311)."""
        import asyncio

        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.config import PipelineConfig
        from ob_analytics.live._runner import run_capturer
        from ob_analytics.pipeline import Pipeline

        t0 = 1_700_000_000.0
        maker_bid = "8cac7755-5dce-46fd-9af9-19ca2d89e681"
        taker_offer = "8dead502-9f3c-45ea-8a92-1702a382be0d"
        maker_offer = "1aee63b1-9673-4241-9c0a-9681ebaf4788"
        taker_bid = "b45d594f-b02a-40e3-a5a1-6836e8c191ca"
        script = [
            # The opening book, from Independent Reserve's REST snapshot.
            (
                "l3_book",
                _l3_book(
                    {
                        "bid": {100.5: {maker_bid: 1.0}},
                        "ask": {101.0: {maker_offer: 1.0}},
                    },
                    timestamp=t0,
                ),
            ),
            # A sell order arrives below the bid and takes 0.1 of it, then
            # rests until it is cancelled.  Its NewOrder is sent after the
            # TradeDate, and the trade comes before the book's changes, as in
            # a live capture.
            ("l3_book", _ir_delta("ask", taker_offer, 100.0, 0.5, t0 + 1.01)),
            ("trades", _ir_trade(maker_bid, taker_offer, timestamp=t0 + 1.0)),
            ("l3_book", _ir_delta("bid", maker_bid, 100.5, 0.9, t0 + 1.05)),
            ("l3_book", _ir_delta("ask", taker_offer, 100.0, 0.4, t0 + 1.05)),
            ("l3_book", _ir_delta("ask", taker_offer, 100.0, 0, t0 + 1.1)),
            # A buy order the book never shows takes part of the resting
            # offer.  Here the book's change comes before the trade.
            ("l3_book", _ir_delta("ask", maker_offer, 101.0, 0.7, t0 + 2.05)),
            (
                "trades",
                _ir_trade(
                    taker_bid, maker_offer, amount="0.3", side="buy", timestamp=t0 + 2.0
                ),
            ),
            # A second sell order takes the rest of the bid and is filled in
            # full itself.
            ("l3_book", _ir_delta("ask", "taker-2", 100.0, 0.9, t0 + 3.01)),
            (
                "trades",
                _ir_trade(maker_bid, "taker-2", amount="0.9", timestamp=t0 + 3.0),
            ),
            ("l3_book", _ir_delta("bid", maker_bid, 100.5, 0, t0 + 3.05)),
            ("l3_book", _ir_delta("ask", "taker-2", 100.0, 0, t0 + 3.05)),
        ]
        src = _source_with(_l3_venue(), script)
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))

        result = Pipeline(PipelineConfig(), source=BitstampSource()).run(
            tmp_path / "cap" / "orders.csv"
        )
        trades = result.trades.set_index("taker")
        for taker in (taker_offer, "taker-2"):
            assert trades.loc[taker, "maker"] == maker_bid
            assert trades["maker_event_id"].notna()[taker]
            assert trades["taker_event_id"].notna()[taker]
        assert trades.loc[taker_bid, "maker"] == maker_offer
        assert trades["maker_event_id"].notna()[taker_bid]
        assert trades["taker_event_id"].isna()[taker_bid]

        # The result holds the capture to what its own source declared.
        summary = result.audit()
        assert summary.trade_attribution is src.trade_attribution
        assert summary.unmatched_trades_pct == 0.0


class TestTradeAttribution:
    def test_an_l3_capture_names_the_maker_only(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource
        from ob_analytics.protocols import TradeAttribution

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))
        assert src.trade_attribution is TradeAttribution.MAKER_ONLY

    def test_an_l2_capture_names_neither(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource
        from ob_analytics.protocols import TradeAttribution

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l2_venue()))
        assert src.trade_attribution is TradeAttribution.NONE
        forced = CryptofeedSource(
            settings=CryptofeedSettings(exchange=_l3_venue(), level=Level.L2)
        )
        assert forced.trade_attribution is TradeAttribution.NONE


class TestFeedType:
    def test_an_l3_capture_is_a_matched_book(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))
        assert src.feed_type is FeedType.MATCHED_BOOK

    def test_an_l2_capture_is_price_levels(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l2_venue()))
        assert src.feed_type is FeedType.PRICE_LEVELS
        forced = CryptofeedSource(
            settings=CryptofeedSettings(exchange=_l3_venue(), level=Level.L2)
        )
        assert forced.feed_type is FeedType.PRICE_LEVELS


class TestCaptureToAudit:
    """A windowed capture with fills on the tape replays and passes ``audit``."""

    def test_the_capture_records_its_declarations_and_passes_audit(self, tmp_path):
        import asyncio
        import json

        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.capture_record import read_record
        from ob_analytics.config import PipelineConfig
        from ob_analytics.live._runner import run_capturer
        from ob_analytics.pipeline import Pipeline

        t0 = 1_700_000_000.0
        script = [
            # An earlier trade between orders never in view: from here on the
            # tape is known to name orders, so a book's delete waits for it.
            ("trades", _tape_trade(1, 2, amount="0.1", timestamp=t0 - 1)),
            # "low" rests past the edge, drops out of view, and comes back.
            (
                "l3_book",
                _cut_book(
                    {40.0: {"low": 2.0}, 120.0: {"9001": 0.5}}, edge=45.0, timestamp=t0
                ),
            ),
            ("l3_book", _cut_book({120.0: {"9001": 0.5}}, edge=45.0, timestamp=t0 + 1)),
            # A seller takes all of the resting bid 9001; the book shows it
            # gone before the trade arrives.
            ("l3_book", _cut_book({}, edge=45.0, timestamp=t0 + 2)),
            (
                "trades",
                _tape_trade(9001, 5555, amount="0.5", side="sell", timestamp=t0 + 1.5),
            ),
            ("l3_book", _cut_book({40.0: {"low": 2.0}}, edge=39.0, timestamp=t0 + 5)),
        ]
        src = _source_with(_bitstamp_venue(), script)
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))
        cap = tmp_path / "cap"

        meta = json.loads((cap / "meta.json").read_text())
        assert meta["source"] == "cryptofeed"
        assert meta["trade_attribution"] == "maker_only"
        assert read_record(cap).trade_attribution == "maker_only"

        result = Pipeline(PipelineConfig(), source=BitstampSource()).run(
            cap / "orders.csv"
        )
        created = result.events[result.events["action"] == "created"]
        assert not created["id"].duplicated().any()
        # The trade against 9001 links to its maker; the earlier one names
        # orders the capture never saw.
        linked = result.trades.set_index("maker")["maker_event_id"]
        assert pd.notna(linked[9001])

        # The result holds the capture to what its own source declared.
        summary = result.audit()
        assert summary.trade_attribution is src.trade_attribution
        # The fake feed handler hands every message the same receipt time, so
        # the clock checks are covered by TestReceiptClock instead.
        assert summary.duplicate_created_ids == 0
        assert summary.unmatched_trades_pct == 50.0


@pytest.mark.skipif(not _CRYPTOFEED_INSTALLED, reason="cryptofeed extra not installed")
class TestIndependentReserveKeepsChangedOrders:
    """Before 3.0, cryptofeed forgets an Independent Reserve order after its
    first ``OrderChanged``, so a later cancel is skipped and the order stays in
    the book (issue #313).  These replay the venue's own messages through the
    feed class the source uses, with no network."""

    _ORDER = "0b7f1c2e-aaaa-4bbb-8ccc-000000000001"

    def _feed(self, monkeypatch):
        """Return (feed, connection, book callbacks) for BTC-AUD."""
        from cryptofeed.symbols import Symbols

        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        feed_cls = CryptofeedSource(
            CryptofeedSettings(exchange="independent_reserve")
        )._exchange_class()
        monkeypatch.setitem(
            Symbols.data,
            feed_cls.id,
            dict(
                zip(
                    ("normalized", "info"),
                    feed_cls._parse_symbol_data([["Xbt"], ["Aud"]]),
                )
            ),
        )
        books = []

        async def on_book(book, receipt_timestamp):
            books.append(book.delta)

        feed = feed_cls(
            symbols=["BTC-AUD"], channels=["l3_book"], callbacks={"l3_book": on_book}
        )
        # The opening book comes from REST: an empty one, served locally.
        monkeypatch.setattr(feed, "request_limit", 1000)

        async def opening_book(url, **kwargs):
            return '{"BuyOrders": [], "SellOrders": []}'

        monkeypatch.setattr(feed.http_conn, "read", opening_book)

        class _Conn:
            subscription = feed.subscription

            async def write(self, message):
                pass

        return feed, _Conn(), books

    def _replay(self, feed, conn, events):
        import asyncio
        import json

        async def run():
            await feed.subscribe(conn)
            for nonce, (event, data) in enumerate(events, start=1):
                frame = {
                    "Channel": "orderbook-xbt",
                    "Nonce": nonce,
                    "Data": {"OrderType": "LimitBid", "OrderGuid": self._ORDER, **data},
                    "Time": 1_759_300_000_000 + nonce,
                    "Event": event,
                }
                await feed.message_handler(json.dumps(frame), conn, 1_759_300_000.0)

        asyncio.run(run())

    def test_venue_id_resolves_to_the_fixed_feed(self):
        from cryptofeed.exchanges import EXCHANGE_MAP

        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        stock = EXCHANGE_MAP["INDEPENDENT_RESERVE"]
        feed_cls = CryptofeedSource(
            CryptofeedSettings(exchange="independent_reserve")
        )._exchange_class()
        assert feed_cls is not stock
        assert issubclass(feed_cls, stock)
        assert feed_cls.id == stock.id

    def test_cryptofeed_class_also_gets_the_fixed_feed(self):
        from cryptofeed.exchanges import EXCHANGE_MAP

        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        stock = EXCHANGE_MAP["INDEPENDENT_RESERVE"]
        by_class = CryptofeedSource(CryptofeedSettings(exchange=stock))
        by_name = CryptofeedSource(CryptofeedSettings(exchange="independent_reserve"))
        assert by_class._exchange_class() is by_name._exchange_class()

    def test_cancel_after_a_partial_fill_deletes_the_order(self, monkeypatch):
        from decimal import Decimal

        feed, conn, books = self._feed(monkeypatch)
        self._replay(
            feed,
            conn,
            [
                ("NewOrder", {"Price": {"aud": 100000.0}, "Volume": 0.5}),
                ("OrderChanged", {"Volume": 0.2}),
                ("OrderCanceled", {}),
            ],
        )
        # The opening book, then one delta per message: none is skipped.
        assert books[1:] == [
            {"bid": [(self._ORDER, 100000, Decimal("0.5"))], "ask": []},
            {"bid": [(self._ORDER, 100000, Decimal("0.2"))], "ask": []},
            {"bid": [(self._ORDER, 100000, 0)], "ask": []},
        ]
        assert len(feed._l3_book["BTC-AUD"].book.bids) == 0

    def test_a_second_change_is_passed_on(self, monkeypatch):
        feed, conn, books = self._feed(monkeypatch)
        self._replay(
            feed,
            conn,
            [
                ("NewOrder", {"Price": {"aud": 100000.0}, "Volume": 0.5}),
                ("OrderChanged", {"Volume": 0.2}),
                ("OrderChanged", {"Volume": 0.0}),
            ],
        )
        assert books[-1] == {"bid": [(self._ORDER, 100000, 0)], "ask": []}
        assert len(feed._l3_book["BTC-AUD"].book.bids) == 0


class TestOtherMarketTrades:
    """A trade from another of the venue's markets stays out of trades.csv (#316).

    Independent Reserve's BTC-AUD trade channel also carries its BTC-NZD and
    BTC-SGD trades, priced in NZD and SGD.  The venue keeps one book for all
    its markets, so such a trade still fills an order in the BTC-AUD book.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def capture(cls, tmp_path_factory):
        import asyncio
        import json
        from decimal import Decimal

        from ob_analytics.live._runner import run_capturer

        aud = _tape_trade(99, "s1", timestamp=1_700_000_010.0)
        aud.symbol, aud.id, aud.price = "BTC-AUD", "aud-1", Decimal("120217.99")
        sgd = _tape_trade(98, "s1", timestamp=1_700_000_011.0)
        sgd.symbol, sgd.id, sgd.price = "BTC-SGD", "sgd-1", Decimal("107241.74")
        sgd.raw = {**sgd.raw, "market": "xbt-sgd"}
        script = [
            (
                "l3_book",
                _l3_book(
                    {"bid": {}, "ask": {120217.99: {"s1": 2.0}}},
                    symbol="BTC-AUD",
                    delta=None,
                ),
            ),
            ("trades", aud),
            ("trades", sgd),
        ]
        src = _source_with(_l3_venue(), script)
        tmp_path = tmp_path_factory.mktemp("other_market")
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path, pair="BTC-AUD")))
        cap = tmp_path / "cap"
        return cap, json.loads((cap / "meta.json").read_text())

    def test_trades_csv_leaves_the_other_market_out(self, capture):
        cap, _ = capture
        trades = pd.read_csv(cap / "trades.csv")
        assert trades["trade_id"].tolist() == ["aud-1"]
        assert trades["price"].tolist() == [120217.99]

    def test_its_fill_is_still_recorded(self, capture):
        cap, _ = capture
        orders = pd.read_csv(cap / "orders.csv")
        fills = orders[orders["action"] == "changed"]
        assert fills["volume"].tolist() == [1.5, 1.0]
        # The fill is of an order in the BTC-AUD book, at its AUD price.
        assert fills["price"].unique().tolist() == [120217.99]

    def test_meta_counts_it(self, capture):
        _, meta = capture
        assert meta["trade_events"] == 1
        assert meta["other_market_trades"] == 1
        assert meta["tape_fills"] == 2

    def test_its_raw_frame_is_kept(self, capture):
        cap, _ = capture
        assert "xbt-sgd" in (cap / "raw.jsonl").read_text()

    def test_an_l2_capture_leaves_it_out_too(self, tmp_path):
        import asyncio
        import json

        from ob_analytics.live._runner import run_capturer

        script = [
            ("l2_book", _FakeBook({"bid": {100.0: 1.0}, "ask": {}}, symbol="BTC-AUD")),
            ("trades", _FakeTrade(symbol="BTC-AUD", trade_id="aud-1")),
            ("trades", _FakeTrade(symbol="BTC-SGD", trade_id="sgd-1")),
        ]
        src = _source_with(_l2_venue(), script)
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path, pair="BTC-AUD")))
        cap = tmp_path / "cap"
        trades = pd.read_csv(cap / "trades.csv")
        assert trades["trade_id"].tolist() == ["aud-1"]
        meta = json.loads((cap / "meta.json").read_text())
        assert (meta["trade_events"], meta["other_market_trades"]) == (1, 1)

    def test_its_fill_carries_the_capture_symbol(self, tmp_path):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))
        src._resolve_symbol(_capture_cfg(tmp_path, pair="BTC-AUD"))
        src._l3_events(
            _l3_book({"bid": {}, "ask": {101.0: {"s1": 2.0}}}, symbol="BTC-AUD")
        )
        trade = _tape_trade(99, "s1")
        trade.symbol = "BTC-SGD"
        (fill,) = src._fill_events(trade)
        assert fill["symbol"] == "BTC-AUD"

    def test_an_independent_reserve_sgd_trade_on_an_aud_capture(self, tmp_path):
        """The venue's own frames: a BTC-SGD trade names an order in the AUD book."""
        import asyncio
        import json
        from decimal import Decimal

        from ob_analytics.live._runner import run_capturer

        sent = 1_700_000_010.05
        sgd = _ir_trade("t1", "m1", amount="0.3")
        sgd.symbol, sgd.price = "BTC-SGD", Decimal("107241.74")
        sgd.raw["Channel"] = "ticker-xbt-aud"
        sgd.raw["Data"]["Pair"] = "xbt-sgd"
        book = _ir_delta("ask", "m1", 120217.99, 1.0, 1_700_000_000.0)
        filled = _ir_delta("ask", "m1", 120217.99, 0.7, sent)
        for message in (book, filled):
            message.symbol = "BTC-AUD"
        script = [("l3_book", book), ("trades", sgd), ("l3_book", filled)]
        src = _source_with(_l3_venue(), script)
        asyncio.run(run_capturer(src, _capture_cfg(tmp_path, pair="BTC-AUD")))
        cap = tmp_path / "cap"

        assert pd.read_csv(cap / "trades.csv").empty
        orders = pd.read_csv(cap / "orders.csv")
        # The trade reports the fill once; the book's matching change adds none.
        fills = orders[orders["action"] == "changed"]
        assert (fills["id"].tolist(), fills["volume"].tolist()) == (["m1"], [0.7])
        assert fills["price"].tolist() == [120217.99]
        meta = json.loads((cap / "meta.json").read_text())
        assert (meta["trade_events"], meta["other_market_trades"]) == (0, 1)

    def test_without_a_run_symbol_every_trade_is_kept(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        src = CryptofeedSource(settings=CryptofeedSettings(exchange=_l3_venue()))
        assert not src._other_market(_FakeTrade(symbol="BTC-SGD"))


class TestNoVenue:
    """A source with no venue yet declares one level everywhere (#398)."""

    def test_level_feed_type_and_attribution_all_say_l2(self):
        from ob_analytics.capture_record import source_declarations
        from ob_analytics.live import CryptofeedSource
        from ob_analytics.protocols import TradeAttribution

        src = CryptofeedSource()
        assert src.level is Level.L2
        assert src.feed_type is FeedType.PRICE_LEVELS
        assert src.trade_attribution is TradeAttribution.NONE
        declared = source_declarations(src)
        assert declared["feed_type"] == FeedType.PRICE_LEVELS.value
        assert declared["trade_attribution"] == TradeAttribution.NONE.value

    def test_a_requested_l3_stands_for_all_three(self):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource
        from ob_analytics.protocols import TradeAttribution

        src = CryptofeedSource(settings=CryptofeedSettings(level=Level.L3))
        assert src.level is Level.L3
        assert src.feed_type is FeedType.MATCHED_BOOK
        assert src.trade_attribution is TradeAttribution.MAKER_ONLY


class TestUnmappableMessages:
    """An L3 message that cannot be mapped ends the stream; at L2 it is counted."""

    # Two fields where an L3 delta entry has three: _l3_events raises.
    _BAD_L3 = _l3_book({"bid": {}, "ask": {}}, delta={"bid": [(12, 99.0)], "ask": []})

    def test_an_l3_book_update_ends_the_stream_after_the_rows_before_it(self, tmp_path):
        import asyncio
        import json

        from ob_analytics.live._runner import run_capturer

        script = [
            ("l3_book", _l3_book({"bid": {100.0: {11: 2.0}}, "ask": {}}, delta=None)),
            ("l3_book", self._BAD_L3),
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 1.0}}, "ask": {}},
                    delta={"bid": [(11, 100.0, 1.0)], "ask": []},
                ),
            ),
        ]
        src = _source_with(_l3_venue(), script)
        out = tmp_path / "cap"
        result = asyncio.run(run_capturer(src, _capture_cfg(tmp_path, minutes=1.0)))

        assert result.capture_error_phase == "stream"
        assert "UnmappedMessageError" in (result.capture_error or "")
        assert "cannot map an L3 book update" in (result.capture_error or "")
        orders = pd.read_csv(out / "orders.csv")
        # The opening order is written and closed; the update after the bad
        # one is not applied.
        assert list(orders["action"]) == ["created", "deleted"]
        meta = json.loads((out / "meta.json").read_text())
        assert meta["dropped"] == 0
        assert src.settings.feed_handler.stopped is True

    def test_an_l3_trade_that_cannot_be_mapped_ends_the_stream(self, tmp_path):
        import asyncio

        from ob_analytics.live._runner import run_capturer

        bad_trade = _FakeTrade()
        bad_trade.price = None  # ty: ignore[invalid-assignment]
        script = [
            ("l3_book", _l3_book({"bid": {100.0: {11: 2.0}}, "ask": {}}, delta=None)),
            ("trades", bad_trade),
        ]
        src = _source_with(_l3_venue(), script)
        result = asyncio.run(run_capturer(src, _capture_cfg(tmp_path, minutes=1.0)))
        assert "cannot map an L3 trade" in (result.capture_error or "")

    def test_an_l2_book_update_is_left_out_and_counted(self, tmp_path):
        import asyncio
        import json

        from ob_analytics.live._runner import run_capturer

        bad = _FakeBook(
            {"bid": {}, "ask": {}}, delta={"bid": [("not a price", 1.0)], "ask": []}
        )
        script = [
            ("l2_book", _FakeBook({"bid": {100.0: 5.0}, "ask": {}}, delta=None)),
            ("l2_book", bad),
            (
                "l2_book",
                _FakeBook(
                    {"bid": {100.0: 7.0}, "ask": {}},
                    delta={"bid": [(100.0, 7.0)], "ask": []},
                ),
            ),
        ]
        src = _source_with(_l2_venue(), script)
        out = tmp_path / "cap"
        result = asyncio.run(run_capturer(src, _capture_cfg(tmp_path)))

        assert result.capture_error is None
        assert result.n_depth_events == 2
        assert json.loads((out / "meta.json").read_text())["dropped"] == 1


class _VenueWithInfo(_FakeExchangeCls):
    """An L2 venue whose ``info()`` (cryptofeed's venue data) is *info*."""

    def __init__(self, info: Callable[[], dict]) -> None:
        super().__init__("fakel2", {"l2_book": "depth", "trades": "trade"})
        self._info = info

    def info(self) -> dict:
        return self._info()


class TestRecordedGrid:
    """cryptofeed gives no tick or lot size, so a capture records the grid
    every written price and size sits on, and the replay reads it (#500)."""

    @staticmethod
    def _capture(tmp_path, venue, script) -> tuple[dict, Path]:
        import asyncio
        import json

        from ob_analytics.live._runner import run_capturer

        asyncio.run(run_capturer(_source_with(venue, script), _capture_cfg(tmp_path)))
        out = tmp_path / "cap"
        return json.loads((out / "meta.json").read_text()), out

    def test_prices_on_the_default_grid_record_it(self, tmp_path):
        script = [
            ("l3_book", _l3_book({"bid": {100.0: {11: 2.0}}, "ask": {}}, delta=None)),
        ]
        meta, _ = self._capture(tmp_path, _l3_venue(), script)
        assert meta["tick_size"] == 0.01
        assert meta["lot_size"] == 1e-8
        assert meta["tick_size_changes"] == 0
        assert meta["lot_size_changes"] == 0

    def test_a_tick_cryptofeed_knows_is_stated(self, tmp_path):
        # Issue #578: cryptofeed keeps some venues' ticks, from their symbol
        # lists (Coinbase's quote_increment, say).
        venue = _VenueWithInfo(
            lambda: {"tick_size": {"BTC-USD": "0.1", "ETH-USD": "0.01"}}
        )
        script = [
            ("l2_book", _FakeBook({"bid": {100.5: 5.0}, "ask": {}}, delta=None)),
        ]
        meta, _ = self._capture(tmp_path, venue, script)
        assert (meta["tick_size"], meta["tick_size_stated"]) == (0.1, True)
        assert meta["lot_size_stated"] is False

    def test_a_venue_with_no_tick_is_fitted(self, tmp_path):
        venue = _VenueWithInfo(lambda: {"instrument_type": {}})
        script = [
            ("l2_book", _FakeBook({"bid": {100.5: 5.0}, "ask": {}}, delta=None)),
        ]
        meta, _ = self._capture(tmp_path, venue, script)
        assert (meta["tick_size"], meta["tick_size_stated"]) == (0.01, False)

    def test_a_tick_that_cannot_be_read_is_fitted(self, tmp_path):
        def broken():
            raise RuntimeError("no symbols")

        venue = _VenueWithInfo(broken)
        script = [
            ("l2_book", _FakeBook({"bid": {100.5: 5.0}, "ask": {}}, delta=None)),
        ]
        meta, _ = self._capture(tmp_path, venue, script)
        assert meta["tick_size_stated"] is False

    def test_a_finer_trade_price_makes_the_l3_tick_finer(self, tmp_path):
        from ob_analytics.pipeline import Pipeline

        script = [
            (
                "l3_book",
                _l3_book(
                    {"bid": {100.0: {11: 2.0}}, "ask": {101.0: {21: 3.0}}}, delta=None
                ),
            ),
            ("trades", _FakeTrade(price="100.005")),
        ]
        meta, out = self._capture(tmp_path, _l3_venue(), script)
        assert meta["tick_size"] == 0.001
        assert meta["tick_size_changes"] == 1

        # On the default cent grid the trade would be refused.
        result = Pipeline().run(out / "orders.csv")
        assert result.config.tick_size == 0.001
        assert result.trades["price"].tolist() == [100_005]

    def test_a_finer_l2_price_makes_the_tick_finer(self, tmp_path):
        from ob_analytics.pipeline import Pipeline

        script = [
            (
                "l2_book",
                _FakeBook({"bid": {0.1234: 5.0}, "ask": {0.1236: 4.0}}, delta=None),
            ),
        ]
        meta, out = self._capture(tmp_path, _l2_venue(), script)
        assert meta["tick_size"] == 0.0001

        result = Pipeline.from_source("depth_csv").run(out)
        assert result.config.tick_size == 0.0001
        assert sorted(result.depth["price"].unique().tolist()) == [1234, 1236]
