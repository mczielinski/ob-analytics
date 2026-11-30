"""Tests for the live-capture protocol and runner -- no network."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

import pandas as pd
import pytest

from ob_analytics.capture_files import FileCaptureSink
from ob_analytics.config import SourceSettings
from ob_analytics.live import (
    CaptureConfig,
    CaptureResult,
    EventDict,
    LiveSource,
    SupportsDiagnostics,
)
from ob_analytics.live._runner import run_capturer
from ob_analytics.protocols import FeedType, Level
from ob_analytics.sources import get_source, list_sources, register_source
from tests._logging import warnings_logged

# ---------------------------------------------------------------------------
# A deterministic, no-network capturer
# ---------------------------------------------------------------------------


class _FakeCapturer:
    name = "fake"
    level = Level.L3
    feed_type = FeedType.DIFF_FEED
    settings = SourceSettings()

    def __init__(self) -> None:
        self._open: dict[int, dict[str, Any]] = {}

    async def snapshot(self, config: CaptureConfig) -> AsyncIterator[EventDict]:
        ts = pd.Timestamp("2025-01-01", tz="UTC")
        for i, (price, side) in enumerate([(100.0, "bid"), (101.0, "ask")], start=1):
            ev: EventDict = {
                "id": i,
                "timestamp": ts,
                "exchange_timestamp": ts,
                "price": price,
                "volume": 1.0,
                "action": "created",
                "direction": side,
            }
            self._open[i] = {"price": price, "direction": side}
            yield ev

    async def stream(
        self, config: CaptureConfig
    ) -> AsyncIterator[tuple[str, EventDict, Any]]:
        ts = pd.Timestamp("2025-01-01 00:00:01", tz="UTC")
        yield (
            "order",
            {
                "id": 3,
                "timestamp": ts,
                "exchange_timestamp": ts,
                "price": 100.5,
                "volume": 0.5,
                "action": "created",
                "direction": "bid",
            },
            {"raw": "frame-1"},
        )
        self._open[3] = {"price": 100.5, "direction": "bid"}
        yield (
            "trade",
            {
                "trade_id": 1,
                "timestamp": ts,
                "exchange_timestamp": ts,
                "price": 100.5,
                "volume": 0.5,
                "buy_order_id": 3,
                "sell_order_id": 4,
                "direction": "buy",
            },
            {"raw": "frame-2"},
        )

    async def shutdown_synthetic_events(self) -> AsyncIterator[EventDict]:
        ts = pd.Timestamp("2025-01-01 00:00:02", tz="UTC")
        for oid, last in self._open.items():
            yield {
                "id": oid,
                "timestamp": ts,
                "exchange_timestamp": ts,
                "price": last["price"],
                "volume": 0.0,
                "action": "deleted",
                "direction": last["direction"],
            }


class _DiagCapturer(_FakeCapturer):
    """A capturer that also implements the optional diagnostics() hook."""

    name = "diag"

    def diagnostics(self) -> dict[str, Any]:
        return {"dropped": 7, "reconnects": 2}


class _FakeL2Capturer:
    """A deterministic L2 (price-level) capturer -- no network, no order IDs."""

    name = "fake-l2"
    level = Level.L2
    feed_type = FeedType.MATCHED_BOOK
    settings = SourceSettings()

    async def snapshot(self, config: CaptureConfig) -> AsyncIterator[EventDict]:
        ts = pd.Timestamp("2025-01-01", tz="UTC")
        for price, side, volume in [(100.0, "bid", 5.0), (101.0, "ask", 3.0)]:
            yield {
                "timestamp": ts,
                "exchange_timestamp": ts,
                "direction": side,
                "price": price,
                "volume": volume,
            }

    async def stream(
        self, config: CaptureConfig
    ) -> AsyncIterator[tuple[str, EventDict, Any]]:
        ts = pd.Timestamp("2025-01-01 00:00:01", tz="UTC")
        # bid 100.0 grows 5 -> 7 (absolute size)
        yield (
            "depth",
            {
                "timestamp": ts,
                "exchange_timestamp": ts,
                "direction": "bid",
                "price": 100.0,
                "volume": 7.0,
            },
            {"raw": "d1"},
        )
        yield (
            "trade",
            {
                "trade_id": 1,
                "timestamp": ts,
                "exchange_timestamp": ts,
                "price": 101.0,
                "volume": 1.0,
                "buy_order_id": 0,
                "sell_order_id": 0,
                "direction": "buy",
            },
            {"raw": "t1"},
        )
        # ask 101.0 emptied -> 0 (level removed)
        yield (
            "depth",
            {
                "timestamp": ts,
                "exchange_timestamp": ts,
                "direction": "ask",
                "price": 101.0,
                "volume": 0.0,
            },
            {"raw": "d2"},
        )

    async def shutdown_synthetic_events(self) -> AsyncIterator[EventDict]:
        # L2 price levels have no lifecycle to close: emit nothing.
        for _ in ():
            yield {}


def _close(sink: FileCaptureSink, out: Path) -> tuple[list[Any], dict[str, Any]]:
    """Close *sink*; return its raw.jsonl frames and its meta.json."""
    now = pd.Timestamp.now(tz="UTC")
    sink.finalize(
        CaptureResult(
            out_dir=out,
            n_order_events=0,
            n_trade_events=0,
            n_raw_frames=0,
            started=now,
            ended=now,
        )
    )
    raw = out / "raw.jsonl"
    frames = (
        [json.loads(line) for line in raw.read_text().splitlines()]
        if raw.exists()
        else []
    )
    return frames, json.loads((out / "meta.json").read_text())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_register_and_get(self):
        register_source("fake", _FakeCapturer)
        assert "fake" in list_sources()
        assert get_source("fake") is _FakeCapturer

    def test_case_insensitive_lookup(self):
        register_source("Fake2", _FakeCapturer)
        assert get_source("fake2") is _FakeCapturer
        assert get_source("FAKE2") is _FakeCapturer

    def test_unknown_raises(self):
        with pytest.raises(KeyError, match="Unknown source"):
            get_source("nonexistent-venue")


class TestProtocolConformance:
    def test_fake_is_a_livesource(self):
        # runtime_checkable Protocol check
        assert isinstance(_FakeCapturer(), LiveSource)


class TestDiagnosticsProtocol:
    """diagnostics() is an *optional* capability, not part of LiveSource."""

    def test_diagnostics_is_optional_for_livesource(self):
        # A plain live source with no diagnostics() still conforms to
        # LiveSource but is NOT a SupportsDiagnostics.
        cap = _FakeCapturer()
        assert isinstance(cap, LiveSource)
        assert not isinstance(cap, SupportsDiagnostics)

    def test_source_with_diagnostics_conforms(self):
        cap = _DiagCapturer()
        assert isinstance(cap, LiveSource)
        assert isinstance(cap, SupportsDiagnostics)

    def test_runner_merges_diagnostics_into_extras(self, tmp_path):
        cfg = CaptureConfig(pair="btcusd", out_dir=tmp_path / "cap", minutes=0.001)
        result = asyncio.run(run_capturer(_DiagCapturer(), cfg))
        assert result.extras["dropped"] == 7
        assert result.extras["reconnects"] == 2

    def test_an_unreadable_declaration_never_stops_the_capture_finishing(
        self, tmp_path
    ):
        """A plug-in's value outside the enums is logged, not raised (#284)."""

        class _OddCapturer(_FakeCapturer):
            feed_type = "l2_snapshot"
            trade_attribution = "taker"
            clocks = "sundial"

        cfg = CaptureConfig(pair="btcusd", out_dir=tmp_path / "cap", minutes=0.001)
        # Deliberately off the protocol: that is the case under test.
        odd = _OddCapturer()
        result = asyncio.run(run_capturer(odd, cfg))  # ty: ignore[invalid-argument-type]
        meta = json.loads((tmp_path / "cap" / "meta.json").read_text())
        assert meta["feed_type"] == "unknown"
        assert "trade_attribution" not in meta
        assert "clocks" not in meta
        assert result.n_order_events > 0

    def test_runner_no_diagnostics_records_only_the_declarations(self, tmp_path):
        """Without diagnostics, extras hold only what the source declares (#284)."""
        cfg = CaptureConfig(pair="btcusd", out_dir=tmp_path / "cap", minutes=0.001)
        result = asyncio.run(run_capturer(_FakeCapturer(), cfg))
        assert result.extras == {
            "source": "fake",
            "level": "L3",
            "replay_source": "bitstamp",
            "feed_type": "diff_feed",
            "trade_attribution": "both",
            "clocks": "both",
        }


class TestRunner:
    def test_runs_and_writes_files(self, tmp_path):
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001, keep_raw=True)
        cap = _FakeCapturer()
        result = asyncio.run(run_capturer(cap, cfg))

        assert (out / "orders.csv").exists()
        assert (out / "trades.csv").exists()
        assert (out / "raw.jsonl").exists()
        assert (out / "meta.json").exists()

        # Snapshot (2) + stream-order (1) + shutdown-delete (3) = 6 orders
        assert result.n_order_events == 6
        assert result.n_trade_events == 1
        assert result.n_raw_frames == 2

    def test_disables_raw(self, tmp_path):
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001, keep_raw=False)
        asyncio.run(run_capturer(_FakeCapturer(), cfg))
        assert not (out / "raw.jsonl").exists()

    def test_raw_frame_with_decimal_keeps_every_digit(self, tmp_path):
        # cryptofeed hands over Bitstamp trade payloads holding Decimal values.
        sink = FileCaptureSink(tmp_path, keep_raw=True)
        sink.write_raw(
            {"price": Decimal("65432.123456789012345"), "n": [Decimal("0.00010000")]}
        )
        frames, _ = _close(sink, tmp_path)
        assert frames == [{"price": "65432.123456789012345", "n": ["0.00010000"]}]

    def test_raw_frame_with_datetime_is_written_as_iso_string(self, tmp_path):
        # cryptofeed parses most venues' frames with yapic json, which turns
        # ISO date and time strings into date, datetime and time objects
        # (independent_reserve's Data.TradeDate, blockchain). A string with no
        # offset becomes a naive datetime, and stays without one.
        sink = FileCaptureSink(tmp_path, keep_raw=True)
        sink.write_raw(
            {
                "Data": {
                    "TradeDate": datetime(2026, 9, 28, 8, 30, 15, 123456, tzinfo=UTC),
                    "LocalDate": datetime.fromisoformat("2026-09-28T18:30:15"),
                    "SettleDate": date(2026, 9, 28),
                    "Cutoff": time(12, 30),
                    "Price": Decimal("98765.43"),
                }
            }
        )
        frames, meta = _close(sink, tmp_path)
        assert frames == [
            {
                "Data": {
                    "TradeDate": "2026-09-28T08:30:15.123456+00:00",
                    "LocalDate": "2026-09-28T18:30:15",
                    "SettleDate": "2026-09-28",
                    "Cutoff": "12:30:00",
                    "Price": "98765.43",
                }
            }
        ]
        # Dates, times and Decimals are expected: none is reported as text.
        assert meta["raw_text_types"] == []

    def test_raw_frame_with_other_unknown_type_is_written_as_text(self, tmp_path):
        # raw.jsonl is a record for debugging: a value the encoder does not
        # know must never stop the capture. It is written as str(value), the
        # type is logged once and meta.json names it.
        guid = UUID("b3cb9a0f-8db9-4965-ba74-9400530797a8")
        with warnings_logged() as logged:
            sink = FileCaptureSink(tmp_path, keep_raw=True)
            sink.write_raw({"Guid": guid})
            sink.write_raw({"Guid": guid})
        frames, meta = _close(sink, tmp_path)
        assert frames == [{"Guid": "b3cb9a0f-8db9-4965-ba74-9400530797a8"}] * 2
        assert meta["raw_text_types"] == ["uuid.UUID"]
        assert logged == [
            "raw.jsonl: writing uuid.UUID values or keys as text (str(value))"
        ]

    def test_raw_text_types_are_told_apart_by_module_and_qualname(self, tmp_path):
        class _A:
            class Tag:
                pass

        class _B:
            class Tag:
                pass

        with warnings_logged() as logged:
            sink = FileCaptureSink(tmp_path, keep_raw=True)
            sink.write_raw({"a": _A.Tag(), "b": _B.Tag()})
        _, meta = _close(sink, tmp_path)
        assert len(meta["raw_text_types"]) == 2
        assert len(logged) == 2

    def test_raw_frame_keys_json_cannot_hold_are_written_as_text(self, tmp_path):
        # json.dumps never passes a dict key to default=, so a book keyed by
        # Decimal price would fail. Keys are written as text, like values, and
        # the rest of the frame is kept.
        guid = UUID("b3cb9a0f-8db9-4965-ba74-9400530797a8")
        with warnings_logged() as logged:
            sink = FileCaptureSink(tmp_path, keep_raw=True)
            sink.write_raw(
                {
                    "seq": 7,
                    "bids": {Decimal("99.50"): Decimal("0.5"), 98: "1"},
                    "by_id": [{guid: date(2026, 9, 28)}],
                }
            )
        frames, meta = _close(sink, tmp_path)
        assert frames == [
            {
                "seq": 7,
                "bids": {"99.50": "0.5", "98": "1"},
                "by_id": [{"b3cb9a0f-8db9-4965-ba74-9400530797a8": "2026-09-28"}],
            }
        ]
        assert meta["n_raw_frames_skipped"] == 0
        # A Decimal key is expected, a UUID key is not.
        assert meta["raw_text_types"] == ["uuid.UUID"]
        assert logged == [
            "raw.jsonl: writing uuid.UUID values or keys as text (str(value))"
        ]

    def test_raw_frame_keys_that_turn_into_the_same_text_are_all_kept(self, tmp_path):
        # json.dumps keeps both 1 and "1"; writing keys as text must not merge
        # Decimal("1.0") and "1.0" into one.
        sink = FileCaptureSink(tmp_path, keep_raw=True)
        sink.write_raw({Decimal("1.0"): "a", "1.0": "b", "seq": 3})
        _close(sink, tmp_path)
        line = (tmp_path / "raw.jsonl").read_text().strip()
        assert line == '{"1.0":"a","1.0":"b","seq":3}'

    def test_frames_after_one_with_text_keys_are_written_the_same(self, tmp_path):
        # Once a frame had a key JSON cannot hold, later frames skip the
        # json.dumps attempt; what they write must not change.
        frame = {
            "a": [1, 2.5, None, True, "x", {"b": float("inf")}],
            "price": Decimal("1.10"),
            "day": date(2026, 1, 2),
            3: "n",
            1.5: "f",
            None: "z",
            False: "q",
            "\u00e9": "\u00fc\n",
            "empty": [[], {}],
        }
        sink = FileCaptureSink(tmp_path, keep_raw=True)
        sink.write_raw(frame)
        sink.write_raw({Decimal("99.5"): "1"})
        sink.write_raw(frame)
        _close(sink, tmp_path)
        lines = (tmp_path / "raw.jsonl").read_text().splitlines()
        assert lines[1] == '{"99.5":"1"}'
        assert lines[2] == lines[0]

    def test_the_slower_key_encoder_is_used_only_while_frames_need_it(
        self, tmp_path, monkeypatch
    ):
        # After a frame with a key JSON cannot hold, the next frame goes
        # straight to the key encoder; a frame without one turns that off.
        sink = FileCaptureSink(tmp_path, keep_raw=True)
        encode = sink._encode
        frames_encoded: list[Any] = []

        def spy(value: Any, path: set[int]) -> str:
            if not path:
                frames_encoded.append(value)
            return encode(value, path)

        monkeypatch.setattr(sink, "_encode", spy)
        by_price = {Decimal("99.5"): "1"}
        first_plain, second_plain = {"plain": 1}, {"plain": 2}
        for frame in (by_price, first_plain, second_plain):
            sink.write_raw(frame)
        frames, _ = _close(sink, tmp_path)
        assert frames == [{"99.5": "1"}, {"plain": 1}, {"plain": 2}]
        assert frames_encoded == [by_price, first_plain]

    def test_raw_frame_json_cannot_hold_is_skipped_and_counted(self, tmp_path):
        # A circular reference, or a value whose str() raises, cannot be
        # written at all: the frame is skipped, the capture goes on.
        class _Unprintable:
            def __init__(self, n: int) -> None:
                self.n = n

            def __str__(self) -> str:
                raise ValueError(f"cannot print tick {self.n}")

        loop: list[Any] = []
        loop.append(loop)
        with warnings_logged() as logged:
            sink = FileCaptureSink(tmp_path, keep_raw=True)
            sink.write_raw({"tick": _Unprintable(1)})
            sink.write_raw({"tick": _Unprintable(2)})
            sink.write_raw({Decimal(1): loop})
            sink.write_raw({"ok": 1})
        frames, meta = _close(sink, tmp_path)
        assert frames == [{"ok": 1}]
        assert meta["n_raw_frames_skipped"] == 3
        # The warning is keyed on the kind of error, not its text, so errors
        # whose text changes from frame to frame still log once.
        assert logged == [
            (
                "raw.jsonl: skipping frames JSON cannot hold "
                "(ValueError: cannot print tick 1)"
            )
        ]
        # The skipped frames wrote nothing as text.
        assert meta["raw_text_types"] == []

    def test_raw_warnings_are_logged_once_across_segments(self, tmp_path):
        # The supervisor hands every segment's sink the same set, so a long
        # rolled capture logs each warning once, while every segment's
        # meta.json still names the types it wrote as text.
        warned: set[str] = set()
        guid = UUID("b3cb9a0f-8db9-4965-ba74-9400530797a8")
        with warnings_logged() as logged:
            for name in ("seg-0001", "seg-0002"):
                sink = FileCaptureSink(
                    tmp_path / name, keep_raw=True, raw_warned=warned
                )
                sink.write_raw({"Guid": guid})
                _, meta = _close(sink, tmp_path / name)
                assert meta["raw_text_types"] == ["uuid.UUID"]
        assert len(logged) == 1

    def test_no_raw_fields_in_meta_without_raw(self, tmp_path):
        sink = FileCaptureSink(tmp_path, keep_raw=False)
        _close(sink, tmp_path)
        meta = json.loads((tmp_path / "meta.json").read_text())
        assert "raw_text_types" not in meta
        assert "n_raw_frames_skipped" not in meta

    def test_output_is_loader_compatible(self, tmp_path):
        """The captured orders.csv must be loadable by BitstampLoader."""
        from ob_analytics.bitstamp import BitstampLoader

        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        asyncio.run(run_capturer(_FakeCapturer(), cfg))

        events = BitstampLoader().load(out / "orders.csv")
        # Loader applied without error and returned a non-empty frame
        assert len(events) > 0
        assert "direction" in events.columns
        assert "action" in events.columns


class _ConfirmingCapturer(_FakeCapturer):
    """The stream mentions both opening orders: 1 by a change, 2 by a trade."""

    name = "confirming"

    async def stream(
        self, config: CaptureConfig
    ) -> AsyncIterator[tuple[str, EventDict, Any]]:
        ts = pd.Timestamp("2025-01-01 00:00:01", tz="UTC")
        yield (
            "order",
            {
                "id": 1,
                "timestamp": ts,
                "exchange_timestamp": ts,
                "price": 100.0,
                "volume": 0.5,
                "action": "changed",
                "direction": "bid",
            },
            None,
        )
        yield (
            "trade",
            {
                "trade_id": 1,
                "timestamp": ts,
                "exchange_timestamp": ts,
                "price": 101.0,
                "volume": 1.0,
                "buy_order_id": 9,
                "sell_order_id": 2,
                "direction": "buy",
            },
            None,
        )


class TestSnapshotProvenance:
    """Every book row says which part of the capture wrote it, and a capture
    counts the opening orders the stream never confirmed (issue #237)."""

    def test_order_rows_carry_their_origin(self, tmp_path):
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        asyncio.run(run_capturer(_FakeCapturer(), cfg))

        orders = pd.read_csv(out / "orders.csv")
        by_origin = orders.groupby("origin")["id"].apply(sorted).to_dict()
        assert by_origin == {
            "snapshot": [1, 2],
            "stream": [3],
            "shutdown": [1, 2, 3],
        }
        assert set(orders.loc[orders["origin"] == "snapshot", "action"]) == {"created"}

    def test_depth_rows_carry_their_origin(self, tmp_path):
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="x", out_dir=out, minutes=0.001)
        asyncio.run(run_capturer(_FakeL2Capturer(), cfg))

        depth = pd.read_csv(out / "depth.csv")
        assert depth["origin"].tolist() == [
            "snapshot",
            "snapshot",
            "stream",
            "stream",
        ]

    def test_counts_opening_orders_the_stream_never_mentions(self, tmp_path):
        # The fake stream only touches order 3 and trade ids 3 / 4, so
        # neither opening order (1, 2) is ever confirmed.
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        result = asyncio.run(run_capturer(_FakeCapturer(), cfg))

        assert result.n_snapshot_unconfirmed == 2
        meta = json.loads((out / "meta.json").read_text())
        assert meta["n_snapshot_unconfirmed"] == 2

    def test_an_order_event_or_a_trade_confirms_an_opening_order(self, tmp_path):
        cfg = CaptureConfig(pair="btcusd", out_dir=tmp_path / "cap", minutes=0.001)
        result = asyncio.run(run_capturer(_ConfirmingCapturer(), cfg))
        assert result.n_snapshot_unconfirmed == 0

    def test_l2_capture_reports_no_unconfirmed_count(self, tmp_path):
        # A price level has no id for the stream to confirm.
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="x", out_dir=out, minutes=0.001)
        result = asyncio.run(run_capturer(_FakeL2Capturer(), cfg))

        assert result.n_snapshot_unconfirmed is None
        meta = json.loads((out / "meta.json").read_text())
        assert meta["n_snapshot_unconfirmed"] is None


class TestL2Runner:
    """An L2 capturer writes depth.csv (not orders.csv) and replays through
    the L2 depth path -- no faked per-order IDs."""

    def test_l2_capturer_conforms(self):
        cap = _FakeL2Capturer()
        assert isinstance(cap, LiveSource)
        assert cap.level is Level.L2

    def test_l2_writes_depth_not_orders(self, tmp_path):
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="x", out_dir=out, minutes=0.001, keep_raw=True)
        result = asyncio.run(run_capturer(_FakeL2Capturer(), cfg))

        assert (out / "depth.csv").exists()
        assert (out / "trades.csv").exists()
        assert not (out / "orders.csv").exists()

        # snapshot (2) + stream depth (2) = 4 depth events; 1 trade; 0 orders
        assert result.n_depth_events == 4
        assert result.n_trade_events == 1
        assert result.n_order_events == 0

    def test_l2_meta_reports_depth(self, tmp_path):
        import json

        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="x", out_dir=out, minutes=0.001)
        asyncio.run(run_capturer(_FakeL2Capturer(), cfg))

        meta = json.loads((out / "meta.json").read_text())
        assert meta["n_depth_events"] == 4
        assert meta["n_order_events"] == 0

    def test_l2_output_replays_through_depth_path(self, tmp_path):
        """The captured depth.csv must load via the L2 depth path."""
        from ob_analytics.depth_csv import DepthCsvLoader

        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="x", out_dir=out, minutes=0.001)
        asyncio.run(run_capturer(_FakeL2Capturer(), cfg))

        depth = DepthCsvLoader().load(out / "depth.csv")
        # 4 absolute-size price-level rows (the 0-size removal is kept)
        assert len(depth) == 4
        assert set(depth["direction"].dropna().unique()) <= {"bid", "ask"}


# ---------------------------------------------------------------------------
# A capture that fails reports it (#283)
# ---------------------------------------------------------------------------


class _CrashingCapturer(_FakeCapturer):
    """Streams one order, then raises part way through."""

    name = "crashing"

    async def stream(
        self, config: CaptureConfig
    ) -> AsyncIterator[tuple[str, EventDict, Any]]:
        async for item in super().stream(config):
            yield item
            raise ValueError("stream broke")


class _SnapshotCrashingCapturer(_FakeCapturer):
    """Writes one opening order, then raises; the stream must not run."""

    name = "snapshot-crashing"

    async def snapshot(self, config: CaptureConfig) -> AsyncIterator[EventDict]:
        async for ev in super().snapshot(config):
            yield ev
            raise ConnectionError("snapshot fetch failed")

    async def stream(
        self, config: CaptureConfig
    ) -> AsyncIterator[tuple[str, EventDict, Any]]:
        raise AssertionError("the stream ran after a failed snapshot")
        yield  # pragma: no cover - makes this an async generator


class _ShutdownCrashingCapturer(_FakeCapturer):
    """Streams normally, then fails while closing out the book."""

    name = "shutdown-crashing"

    async def shutdown_synthetic_events(self) -> AsyncIterator[EventDict]:
        raise RuntimeError("close-out failed")
        yield  # pragma: no cover - makes this an async generator


class _MissingExtraCapturer(_FakeCapturer):
    """A source whose optional extra is not installed."""

    name = "missing-extra"

    def preflight(self) -> None:
        raise ImportError('pip install "ob-analytics[missing]"')


class TestFailedCapture:
    def test_stream_error_is_recorded_and_rows_kept(self, tmp_path):
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        result = asyncio.run(run_capturer(_CrashingCapturer(), cfg))

        assert result.capture_error == repr(ValueError("stream broke"))
        assert result.capture_error_phase == "stream"
        meta = json.loads((out / "meta.json").read_text())
        assert meta["capture_error"] == result.capture_error
        assert meta["capture_error_phase"] == "stream"
        # The error is recorded once, as capture_error, not in a counter.
        assert "errors" not in meta
        # The order streamed before the error is still on disk.
        orders = pd.read_csv(out / "orders.csv")
        assert 3 in set(orders["id"])

    def test_a_stream_error_is_not_counted_as_a_dropped_message(self, tmp_path):
        class _CountingCrasher(_CrashingCapturer):
            def diagnostics(self) -> dict[str, Any]:
                return {"dropped": 2}

        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        asyncio.run(run_capturer(_CountingCrasher(), cfg))
        meta = json.loads((out / "meta.json").read_text())
        assert meta["dropped"] == 2
        assert meta["capture_error_phase"] == "stream"

    def test_snapshot_error_is_recorded_and_stream_skipped(self, tmp_path):
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        result = asyncio.run(run_capturer(_SnapshotCrashingCapturer(), cfg))

        assert result.capture_error_phase == "snapshot"
        assert "snapshot fetch failed" in (result.capture_error or "")
        meta = json.loads((out / "meta.json").read_text())
        assert meta["capture_error_phase"] == "snapshot"
        # The opening order written before the error is kept, and the
        # shutdown events still close it out.
        orders = pd.read_csv(out / "orders.csv")
        assert list(orders["origin"]) == ["snapshot", "shutdown"]

    def test_shutdown_error_is_recorded(self, tmp_path):
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        result = asyncio.run(run_capturer(_ShutdownCrashingCapturer(), cfg))

        assert result.capture_error_phase == "shutdown"
        assert result.n_trade_events == 1  # the stream ran to its end
        meta = json.loads((out / "meta.json").read_text())
        assert meta["capture_error_phase"] == "shutdown"

    def test_clean_run_has_no_capture_error(self, tmp_path):
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        result = asyncio.run(run_capturer(_FakeCapturer(), cfg))
        assert result.capture_error is None
        assert result.capture_error_phase is None
        meta = json.loads((out / "meta.json").read_text())
        assert "capture_error" not in meta

    def test_failed_preflight_creates_no_output(self, tmp_path):
        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        with pytest.raises(ImportError, match="ob-analytics"):
            asyncio.run(run_capturer(_MissingExtraCapturer(), cfg))
        assert not out.exists()


# ---------------------------------------------------------------------------
# What a capture lost: counters, files, signals (#398)
# ---------------------------------------------------------------------------


class _BrokenDiagnostics(_FakeCapturer):
    def diagnostics(self) -> dict[str, Any]:
        raise RuntimeError("counter state broken")


class TestLostCounters:
    def test_meta_records_diagnostics_error_and_the_run_warns(self, tmp_path):
        from ob_analytics.live._manifest import record_checks

        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        with pytest.warns(UserWarning, match="diagnostics"):
            asyncio.run(run_capturer(_BrokenDiagnostics(), cfg))
        meta = json.loads((out / "meta.json").read_text())
        assert "counter state broken" in meta["diagnostics_error"]
        # The declarations are still there.
        assert meta["source"] == "fake"
        # The dropped count is not known, so the check does not pass.
        checks = {c.name: c for c in record_checks(out)}
        assert not checks["dropped_messages"].passed
        assert "counters of this capture were lost" in checks["dropped_messages"].detail


class TestRecordChecks:
    def test_a_clean_capture_passes(self, tmp_path):
        from ob_analytics.live._manifest import record_checks

        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        asyncio.run(run_capturer(_FakeCapturer(), cfg))
        checks = record_checks(out)
        assert {c.name for c in checks} == {"dropped_messages", "capture_errors"}
        assert all(c.passed for c in checks)

    def test_dropped_messages_and_an_error_fail(self, tmp_path):
        from ob_analytics.live._manifest import record_checks

        class _Lossy(_CrashingCapturer):
            def diagnostics(self) -> dict[str, Any]:
                return {"dropped": 3}

        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        asyncio.run(run_capturer(_Lossy(), cfg))
        checks = {c.name: c for c in record_checks(out)}
        assert not checks["dropped_messages"].passed
        assert checks["dropped_messages"].detail.startswith("3 message(s)")
        assert not checks["capture_errors"].passed
        assert "stream broke" in checks["capture_errors"].detail

    def test_input_that_is_not_a_capture_has_no_checks(self, tmp_path):
        from ob_analytics.live._manifest import record_checks

        assert record_checks(tmp_path) == ()


class _FailingFlush:
    """Wraps a file whose flush fails, as on a full disk."""

    def __init__(self, fp: Any) -> None:
        self._fp = fp
        self.name = getattr(fp, "name", "?")

    def write(self, text: str) -> int:
        return self._fp.write(text)

    def tell(self) -> int:
        return self._fp.tell()

    def flush(self) -> None:
        raise OSError(28, "No space left on device")

    def close(self) -> None:
        self._fp.close()

    @property
    def closed(self) -> bool:
        return self._fp.closed


class TestFinalize:
    def test_every_file_closes_and_meta_is_written_when_one_flush_fails(self, tmp_path):
        out = tmp_path / "cap"
        sink = FileCaptureSink(out, keep_raw=True)
        files = [sink._orders_fp, sink._trades_fp, sink._raw_fp]
        sink._orders_fp = _FailingFlush(sink._orders_fp)
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        result = asyncio.run(run_capturer(_FakeCapturer(), cfg, sink))

        assert all(fp is not None and fp.closed for fp in files)
        assert result.capture_error_phase == "close"
        assert "No space left on device" in (result.capture_error or "")
        meta = json.loads((out / "meta.json").read_text())
        assert meta["capture_error_phase"] == "close"
        assert meta["n_order_events"] == result.n_order_events

    def test_an_earlier_error_is_kept(self, tmp_path):
        out = tmp_path / "cap"
        sink = FileCaptureSink(out, keep_raw=False)
        sink._trades_fp = _FailingFlush(sink._trades_fp)
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=0.001)
        result = asyncio.run(run_capturer(_CrashingCapturer(), cfg, sink))
        assert result.capture_error_phase == "stream"
        assert sink.close_error is not None


class _HangsOnClose(_FakeCapturer):
    """Streams one order, then hangs while it closes its connection."""

    name = "hangs"

    async def stream(
        self, config: CaptureConfig
    ) -> AsyncIterator[tuple[str, EventDict, Any]]:
        ts = pd.Timestamp("2025-01-01 00:00:01", tz="UTC")
        try:
            yield (
                "order",
                {
                    "id": 3,
                    "timestamp": ts,
                    "exchange_timestamp": ts,
                    "price": 100.5,
                    "volume": 0.5,
                    "action": "created",
                    "direction": "bid",
                },
                None,
            )
            await asyncio.sleep(3600)
        finally:
            # Closing the connection waits until it is cancelled again.
            await asyncio.sleep(3600)


class TestSecondSignal:
    def test_a_second_signal_stops_the_run_at_once(self, tmp_path):
        import os
        import signal
        import time as clock

        out = tmp_path / "cap"
        cfg = CaptureConfig(pair="btcusd", out_dir=out, minutes=10.0)
        streaming = asyncio.Event()

        async def main() -> Any:
            async def signal_twice() -> None:
                await streaming.wait()
                os.kill(os.getpid(), signal.SIGINT)
                await asyncio.sleep(0.3)
                os.kill(os.getpid(), signal.SIGINT)

            sender = asyncio.create_task(signal_twice())
            result = await run_capturer(_HangsOnClose(), cfg, streaming=streaming)
            await sender
            return result

        started = clock.monotonic()
        result = asyncio.run(main())

        assert clock.monotonic() - started < 5
        assert "second signal" in (result.capture_error or "")
        assert result.capture_error_phase == "stream"
        # The streamed row is counted, though the stream never returned.
        assert result.n_order_events == 3
        meta = json.loads((out / "meta.json").read_text())
        assert meta["capture_error"] == result.capture_error
        assert meta["n_order_events"] == 3


# ---------------------------------------------------------------------------
# What every registered source declares (issue #578)
# ---------------------------------------------------------------------------

#: The live sources that ship with ob-analytics, and the offline source that
#: reads each one's capture.
_BUILT_IN_LIVE = {
    "bitstamp": "bitstamp",
    "ccxt": "depth_csv",
    "kalshi": "depth_csv",
    "kraken": "bitstamp",
}


class TestDeclaredBySource:
    @pytest.mark.parametrize("name", list_sources())
    def test_grid_of_reads_every_registered_source(self, name):
        from ob_analytics.config import InstrumentGrid
        from ob_analytics.protocols import grid_of

        assert isinstance(grid_of(get_source(name)()), InstrumentGrid)

    @pytest.mark.parametrize(("name", "reader"), sorted(_BUILT_IN_LIVE.items()))
    def test_each_built_in_live_source_names_its_reader(self, name, reader):
        from ob_analytics.capture_record import replay_source_of

        source = get_source(name)()
        assert isinstance(source, LiveSource)
        assert replay_source_of(source) == reader

    @pytest.mark.parametrize(
        ("level", "reader"), [(Level.L3, "bitstamp"), (Level.L2, "depth_csv")]
    )
    def test_a_cryptofeed_capture_names_the_reader_of_its_level(self, level, reader):
        from ob_analytics.live import CryptofeedSettings, CryptofeedSource

        source = CryptofeedSource(CryptofeedSettings(exchange="bitstamp"))
        source.level = level
        assert source.replay_source == reader


class TestRecordedGrid:
    """A stated step is kept while every value sits on it."""

    def _grid(self):
        from ob_analytics.live._base import RecordedGrid

        return RecordedGrid()

    def test_a_step_not_stated_is_fitted(self):
        grid = self._grid()
        grid.fit({"price": 100.5, "volume": 1.0})
        assert grid.fields()["tick_size_stated"] is False
        assert grid.tick_size == 0.01

    def test_a_stated_step_the_values_sit_on_stays_stated(self):
        grid = self._grid()
        grid.state(tick_size=0.1, lot_size=0.001)
        grid.fit({"price": 100.5, "volume": 1.25})
        fields = grid.fields()
        assert (fields["tick_size"], fields["tick_size_stated"]) == (0.1, True)
        assert (fields["lot_size"], fields["lot_size_stated"]) == (0.001, True)

    def test_a_value_off_the_stated_step_makes_it_fitted(self):
        grid = self._grid()
        grid.state(tick_size=1.0)
        grid.fit({"price": 100.5})
        assert (grid.tick_size, grid.tick_size_changes) == (0.1, 1)
        assert grid.tick_size_stated is False

    def test_a_lot_finer_than_the_finest_step_is_the_finest_and_fitted(self):
        grid = self._grid()
        grid.state(lot_size=1e-18)
        assert grid.lot_size == 1e-8
        assert grid.lot_size_stated is False

    @pytest.mark.parametrize("step", [0, -0.1, float("nan"), float("inf")])
    def test_a_value_that_is_not_a_step_is_not_stated(self, step):
        grid = self._grid()
        grid.state(tick_size=step, lot_size=step)
        assert (grid.tick_size, grid.tick_size_stated) == (0.01, False)
        assert (grid.lot_size, grid.lot_size_stated) == (1e-8, False)

    def test_a_step_stated_after_a_value_is_refused(self):
        grid = self._grid()
        grid.fit({"price": 100.5})
        with pytest.raises(RuntimeError, match="before fit"):
            grid.state(tick_size=0.1)

    def test_a_raw_frame_does_not_count_as_a_value(self):
        grid = self._grid()
        grid.fit({})
        grid.state(tick_size=0.1)
        assert grid.tick_size_stated is True
