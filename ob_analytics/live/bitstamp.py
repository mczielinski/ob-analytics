"""Bitstamp BTC/USD live capturer.

Subscribes to ``wss://ws.bitstamp.net`` channels ``live_orders_<pair>``
and ``live_trades_<pair>`` and yields universal-schema events.
``ob-analytics capture bitstamp`` runs it.

Requires the ``websockets`` package (install via the ``[live]`` extra).

What the capturer does:

* Pulls a REST order-book snapshot concurrently with WS reads so no
  pre-snapshot frames are lost during the HTTP round-trip.
* Fetches the snapshot again until it overlaps the stream: a buffered live
  order event must be at or before the snapshot's ``microtimestamp``, so
  nothing that changed between the two is missed.
* Drops live ``order_*`` events whose ``microtimestamp`` is older than
  the snapshot (already reflected in the synthetic ``created`` rows).
* Emits a synthetic ``deleted`` event at shutdown for every order still
  resting (full ``created -> ... -> deleted`` lifecycle).
* Records in ``meta.json`` the ``tick_size`` and ``lot_size`` every price
  and size it wrote sits on, since the feed gives neither.
* Raises :class:`~ob_analytics.live.UnmappedMessageError` on an order
  message (a snapshot row or a live event) it cannot parse, since the book
  would be wrong from then on.  A trade it cannot parse is left out and
  counted in ``dropped``: the order events carry the fills.
* Raises on ``ConnectionClosed`` instead of reconnecting.  The feed has no
  sequence numbers, so nothing could tell which orders changed while the
  connection was down, and an order deleted then would rest in the capture
  until the end.  :func:`~ob_analytics.live.run_capture` starts a new segment
  from a fresh snapshot instead, and records the gap.
"""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from typing import Any

import websockets
from loguru import logger
from websockets.exceptions import ConnectionClosed

from ob_analytics.live._base import (
    CaptureConfig,
    EventDict,
    OpenOrders,
    RecordedGrid,
    UnmappedMessageError,
    epoch_ms_to_ts,
    epoch_us_to_ts,
)

__all__ = [
    "BitstampCapturer",
]

WS_URL = "wss://ws.bitstamp.net"
REST_BOOK_URL = "https://www.bitstamp.net/api/v2/order_book/{pair}/?group=2"

# Bitstamp ``live_orders_<pair>`` event names -> ob-analytics action label.
_ACTION_MAP = {
    "order_created": "created",
    "order_changed": "changed",
    "order_deleted": "deleted",
}

# Bitstamp ``order_type``: 0 = buy (bid), 1 = sell (ask).
_DIRECTION_MAP = {0: "bid", 1: "ask"}

# A snapshot is only usable if the stream already covers its moment: then every
# change after the snapshot arrives on the stream. Bitstamp's REST book can
# describe a moment before the subscription delivers anything -- a live
# measurement for issue #237 put the first order event 0.7 s after the
# snapshot -- and an order deleted inside that gap rests in the capture for the
# whole run. So the snapshot is fetched again, waiting this long in between,
# until a buffered order event is at or before its microtimestamp.
SNAPSHOT_MAX_FETCHES = 10
SNAPSHOT_RETRY_SECONDS = 1.0


def _fetch_book_snapshot(pair: str) -> dict[str, Any]:
    """Synchronously GET the full Bitstamp order book (group=2 -> with IDs).

    Returned dict has ``microtimestamp`` (str, us-since-epoch), ``timestamp``
    (str, s-since-epoch) and ``bids`` / ``asks`` lists of
    ``[price, amount, order_id]`` triples.
    """
    url = REST_BOOK_URL.format(pair=pair)
    req = urllib.request.Request(
        url, headers={"User-Agent": "ob-analytics-collector/1"}
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


class BitstampCapturer:
    """The Bitstamp WebSocket capture engine, driven by
    :class:`~ob_analytics.bitstamp.BitstampSource`.

    Holds the live connection and resting-order state across
    ``snapshot`` → ``stream`` → ``shutdown_synthetic_events``; the public
    ``bitstamp`` live source delegates those three calls (and
    ``diagnostics``) here.  Instances are not reusable across runs --
    ``BitstampSource`` builds a fresh one per capture.
    """

    def __init__(self) -> None:
        # order_id -> (last_price, direction, last_volume). Tracks resting
        # orders so we can emit synthetic deletes at shutdown and recover
        # price/direction when a ``deleted`` event arrives with missing
        # fields.
        self._open_orders = OpenOrders()
        self._snapshot_us: int = 0
        # The instrument put on every event: set from the pair in ``snapshot``.
        self._identity: dict[str, str] = {"venue": "bitstamp"}

        # WebSocket state -- opened in ``snapshot``, used in ``stream``.
        # The live connection is entered through an ``AsyncExitStack`` so it
        # can be opened in one coroutine and closed deterministically from
        # another (``stream``'s ``finally``).
        self._ws: Any = None
        self._ws_stack: AsyncExitStack | None = None
        # Buffered WS frames received during the REST snapshot fetch.
        self._buffered: list[tuple[dict[str, Any], int]] = []

        # Diagnostic counters, written to meta.json.  ``dropped`` counts the
        # trades that could not be parsed; an order message that cannot be
        # parsed ends the stream instead.
        self.dropped = 0
        self.pre_snapshot_skipped = 0
        self.pre_snapshot_trades_skipped = 0
        self.synthetic_created = 0
        self.synthetic_deleted = 0
        # How many REST fetches the opening snapshot took, and whether the one
        # used overlapped the stream (see SNAPSHOT_MAX_FETCHES).
        self.snapshot_fetches = 0
        self.snapshot_overlap = False
        # The tick and lot size every written price and size sits on, for
        # meta.json: the feed gives neither.
        self.recorded_grid = RecordedGrid()

    # ---------------------------------------------------------------
    # snapshot
    # ---------------------------------------------------------------

    async def snapshot(self, config: CaptureConfig) -> AsyncIterator[EventDict]:
        """Open the WS, subscribe, fetch REST snapshot, yield created events.

        While the REST round-trip is in flight, WS frames are buffered so
        no live events are lost. :meth:`stream` drains that buffer before
        entering the long ``recv`` loop.

        The snapshot is fetched again until it overlaps the stream: some
        buffered live order event must be at or before its
        ``microtimestamp``. A snapshot older than everything the stream has
        delivered leaves a gap, and an order deleted inside it would rest in
        the capture until the synthetic ``deleted`` at shutdown. After
        :data:`SNAPSHOT_MAX_FETCHES` tries the last snapshot is used anyway,
        with a warning, and ``diagnostics()`` reports
        ``snapshot_overlap: False``.
        """
        self._identity = {"venue": "bitstamp", "symbol": config.pair}
        orders_channel = f"live_orders_{config.pair}"
        trades_channel = f"live_trades_{config.pair}"

        # Open the websocket connection and subscribe. The connection is held
        # open via ``self._ws_stack`` so it survives across
        # ``snapshot`` -> ``stream`` -> ``shutdown_synthetic_events`` and is
        # closed deterministically in ``stream``'s ``finally``.
        await self._open_ws([orders_channel, trades_channel])

        snap: dict[str, Any] | None = None
        for attempt in range(1, SNAPSHOT_MAX_FETCHES + 1):
            if attempt > 1:
                await self._buffer_for(SNAPSHOT_RETRY_SECONDS)
            try:
                fetched = await self._fetch_while_buffering(config.pair)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                if snap is None:
                    logger.warning(
                        "[bitstamp] snapshot fetch failed ({!r}); continuing "
                        "without seed (incomplete order lifecycles likely)",
                        exc,
                    )
                    self._snapshot_us = 0
                    return
                logger.warning(
                    "[bitstamp] snapshot refetch failed ({!r}); keeping the "
                    "previous snapshot",
                    exc,
                )
                break
            snap = fetched
            self.snapshot_fetches = attempt
            self._snapshot_us = int(snap.get("microtimestamp", "0"))
            first_us = self._first_buffered_order_us(orders_channel)
            if first_us is not None and 0 < first_us <= self._snapshot_us:
                self.snapshot_overlap = True
                break
            logger.info(
                "[bitstamp] snapshot (microtimestamp={}) does not overlap the "
                "stream (first order event: {}); fetching again",
                self._snapshot_us,
                first_us,
            )
        if not self.snapshot_overlap:
            logger.warning(
                "[bitstamp] no snapshot overlapped the stream after {} fetches; "
                "orders removed just before the stream started may stay on "
                "the book until shutdown",
                self.snapshot_fetches,
            )

        # Bitstamp sends microseconds; keep them.
        snap_us = self._snapshot_us or int(time.time() * 1_000_000)
        ts = epoch_us_to_ts(snap_us)
        for direction, side_key in (("bid", "bids"), ("ask", "asks")):
            for row in snap.get(side_key, ()):
                try:
                    price = float(row[0])
                    volume = float(row[1])
                    order_id = int(row[2])
                except (IndexError, TypeError, ValueError) as exc:
                    # The stream will not run, so its close never comes.
                    await self._close_ws()
                    raise UnmappedMessageError(
                        f"cannot parse a snapshot {direction}: {row!r} ({exc!r})"
                    ) from exc
                if volume <= 0:
                    continue
                self._open_orders[order_id] = (price, direction, volume)
                self.synthetic_created += 1
                created: EventDict = {
                    "id": order_id,
                    "timestamp": ts,
                    "exchange_timestamp": ts,
                    "price": price,
                    "volume": volume,
                    "action": "created",
                    "direction": direction,
                    **self._identity,
                }
                self.recorded_grid.fit(created)
                yield created

        logger.info(
            "[bitstamp] snapshot: {} resting orders (microtimestamp={})",
            self.synthetic_created,
            self._snapshot_us,
        )

    # ---------------------------------------------------------------
    # stream
    # ---------------------------------------------------------------

    async def stream(
        self, config: CaptureConfig
    ) -> AsyncIterator[tuple[str, EventDict, Any]]:
        """Drain the snapshot buffer, then recv frames until the deadline.

        A closed connection before the deadline raises
        :class:`~websockets.exceptions.ConnectionClosed`: this capture cannot
        continue past a disconnect (see the module notes).
        """
        self._identity = {"venue": "bitstamp", "symbol": config.pair}
        orders_channel = f"live_orders_{config.pair}"
        trades_channel = f"live_trades_{config.pair}"
        deadline = time.monotonic() + config.minutes * 60.0

        # 1. Replay buffered frames captured during the REST snapshot fetch.
        try:
            for msg, recv_ms in self._buffered:
                parsed = self._parse_buffered(
                    msg, recv_ms, orders_channel, trades_channel
                )
                if parsed is not None:
                    yield parsed
        except BaseException:
            # A frame that cannot be parsed, or a stop: the loop below, whose
            # ``finally`` closes the connection, never runs.
            await self._close_ws()
            raise
        self._buffered.clear()

        if self._ws is None:
            return

        # 2. Main recv loop; a closed connection ends the stream.
        last_progress = time.monotonic()
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                # asyncio.timeout, not wait_for: on Python 3.11 wait_for can drop the
                # cancel that stops this segment (see _runner._cancel_until_done).
                try:
                    async with asyncio.timeout(min(remaining, 5.0)):
                        raw = await self._ws.recv()
                except TimeoutError:
                    continue
                except ConnectionClosed as exc:
                    if time.monotonic() >= deadline:
                        return
                    logger.warning("[bitstamp] connection closed: {}", exc)
                    raise

                recv_ms = int(time.time() * 1000)
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                parsed = self._parse_buffered(
                    msg, recv_ms, orders_channel, trades_channel
                )
                if parsed is not None:
                    yield parsed

                now = time.monotonic()
                if now - last_progress >= 15.0:
                    mins_left = max(0.0, (deadline - now) / 60.0)
                    logger.info(
                        "[bitstamp] open={} dropped={} ~{:.1f} min remaining",
                        len(self._open_orders),
                        self.dropped,
                        mins_left,
                    )
                    last_progress = now
        finally:
            # Close WS cleanly. ``shutdown_synthetic_events`` does not need
            # the websocket -- the synthetic deletes come from local state.
            await self._close_ws()

    # ---------------------------------------------------------------
    # shutdown
    # ---------------------------------------------------------------

    async def shutdown_synthetic_events(self) -> AsyncIterator[EventDict]:
        """Yield synthetic ``deleted`` events for every still-resting order."""
        at = epoch_ms_to_ts(int(time.time() * 1000))
        for event in self._open_orders.close(at, **self._identity):
            self.synthetic_deleted += 1
            yield event

    # ---------------------------------------------------------------
    # internals
    # ---------------------------------------------------------------

    async def _buffer_one(self, timeout: float) -> None:
        """Receive one WS frame into the snapshot buffer, if one arrives."""
        try:
            async with asyncio.timeout(timeout):
                raw = await self._ws.recv()
        except TimeoutError:
            return
        recv_ms = int(time.time() * 1000)
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        self._buffered.append((msg, recv_ms))

    async def _buffer_for(self, seconds: float) -> None:
        """Buffer WS frames for *seconds* of wall-clock time."""
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            await self._buffer_one(timeout=min(remaining, 0.5))

    async def _fetch_while_buffering(self, pair: str) -> dict[str, Any]:
        """GET the REST book, buffering WS frames while it is in flight."""
        task = asyncio.create_task(asyncio.to_thread(_fetch_book_snapshot, pair))
        while not task.done():
            await self._buffer_one(timeout=0.5)
        return await task

    def _first_buffered_order_us(self, orders_channel: str) -> int | None:
        """The earliest ``microtimestamp`` among buffered live order events."""
        stamps = []
        for msg, _recv_ms in self._buffered:
            if msg.get("channel") != orders_channel:
                continue
            if msg.get("event") not in _ACTION_MAP:
                continue
            try:
                stamps.append(int((msg.get("data") or {})["microtimestamp"]))
            except (KeyError, TypeError, ValueError):
                continue
        return min(stamps, default=None)

    @staticmethod
    async def _subscribe(ws: Any, channels: list[str]) -> None:
        for ch in channels:
            await ws.send(
                json.dumps({"event": "bts:subscribe", "data": {"channel": ch}})
            )

    async def _open_ws(self, channels: list[str]) -> None:
        """Open a fresh WS connection and subscribe to *channels*.

        The connection is entered through a per-connection
        :class:`~contextlib.AsyncExitStack` stored on ``self`` so it can be
        closed later from a different coroutine via :meth:`_close_ws`. On any
        failure during connect/subscribe the partially-opened connection is
        closed before the exception propagates (no socket is leaked).
        """
        stack = AsyncExitStack()
        try:
            ws = await stack.enter_async_context(
                websockets.connect(
                    WS_URL,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=2**22,
                    close_timeout=2,
                )
            )
            await self._subscribe(ws, channels)
        except BaseException:
            await stack.aclose()
            raise
        self._ws_stack = stack
        self._ws = ws

    async def _close_ws(self) -> None:
        """Close the live WS connection if one is open. Idempotent."""
        if self._ws_stack is not None:
            try:
                await self._ws_stack.aclose()
            except Exception as exc:  # noqa: BLE001
                logger.debug("[bitstamp] ws close raised: {!r}", exc)
            self._ws_stack = None
            self._ws = None

    def _parse_buffered(
        self,
        msg: dict[str, Any],
        recv_ms: int,
        orders_channel: str,
        trades_channel: str,
    ) -> tuple[str, EventDict, Any] | None:
        channel = msg.get("channel", "")
        if channel == orders_channel:
            ev = self._normalise_order_event(msg, recv_ms)
            if ev is None:
                return None
            return ("order", ev, msg)
        if channel == trades_channel:
            ev = self._normalise_trade_event(msg, recv_ms)
            if ev is None:
                return None
            return ("trade", ev, msg)
        # Subscription_succeeded / heartbeats / etc. We still want them
        # archived in raw.jsonl, so return them as an ignored "raw" record.
        return ("raw", {}, msg)

    def _normalise_order_event(
        self, msg: dict[str, Any], recv_ms: int
    ) -> EventDict | None:
        action = _ACTION_MAP.get(msg.get("event", ""))
        if action is None:
            return None
        d = msg.get("data") or {}
        try:
            order_id = int(d["id"])
            price = float(d["price"])
            volume = float(d["amount"])
            order_type = int(d["order_type"])
            ex_us = int(d["microtimestamp"])
        except (KeyError, TypeError, ValueError) as exc:
            raise UnmappedMessageError(
                f"cannot parse an order event: {d!r} ({exc!r})"
            ) from exc
        direction = _DIRECTION_MAP.get(order_type)
        if direction is None:
            raise UnmappedMessageError(
                f"order event with unknown order_type {order_type!r}: {d!r}"
            )

        # Pre-snapshot frame: already reflected in synthetic creates.
        if self._snapshot_us and ex_us <= self._snapshot_us:
            self.pre_snapshot_skipped += 1
            return None

        ev: EventDict = {
            "id": order_id,
            "timestamp": epoch_ms_to_ts(recv_ms),
            "exchange_timestamp": epoch_us_to_ts(ex_us),
            "price": price,
            "volume": volume,
            "action": action,
            "direction": direction,
            **self._identity,
        }
        self.recorded_grid.fit(ev)

        if action == "deleted":
            self._open_orders.pop(order_id, None)
        else:
            # ``created`` and ``changed`` both refresh our book state.
            self._open_orders[order_id] = (price, direction, volume)
        return ev

    def _normalise_trade_event(
        self, msg: dict[str, Any], recv_ms: int
    ) -> EventDict | None:
        if msg.get("event") != "trade":
            return None
        d = msg.get("data") or {}
        try:
            trade_id = int(d["id"])
            price = float(d["price"])
            amount = float(d["amount"])
            buy_id = int(d["buy_order_id"])
            sell_id = int(d["sell_order_id"])
            side = "buy" if int(d["type"]) == 0 else "sell"
            ex_us = int(d["microtimestamp"])
        except (KeyError, TypeError, ValueError):
            self.dropped += 1
            return None

        # Pre-snapshot trade: it happened before the book the snapshot
        # describes, so an order it filled completely is not in the capture.
        # Keep the same boundary as ``_normalise_order_event``.
        if self._snapshot_us and ex_us <= self._snapshot_us:
            self.pre_snapshot_trades_skipped += 1
            return None

        trade: EventDict = {
            "trade_id": trade_id,
            "timestamp": epoch_ms_to_ts(recv_ms),
            "exchange_timestamp": epoch_us_to_ts(ex_us),
            "price": price,
            "volume": amount,
            "buy_order_id": buy_id,
            "sell_order_id": sell_id,
            "direction": side,
            **self._identity,
        }
        self.recorded_grid.fit(trade)
        return trade

    # ---------------------------------------------------------------
    # diagnostics
    # ---------------------------------------------------------------

    def diagnostics(self) -> dict[str, Any]:
        """Return per-capturer counters for inclusion in meta.json.

        With the ``tick_size`` and ``lot_size`` every written price and size
        sits on, so the replay reads them on that grid.
        """
        return {
            "snapshot_microtimestamp": self._snapshot_us,
            "snapshot_fetches": self.snapshot_fetches,
            "snapshot_overlap": self.snapshot_overlap,
            "synthetic_created": self.synthetic_created,
            "synthetic_deleted": self.synthetic_deleted,
            "pre_snapshot_skipped": self.pre_snapshot_skipped,
            "pre_snapshot_trades_skipped": self.pre_snapshot_trades_skipped,
            "dropped": self.dropped,
            **self.recorded_grid.fields(),
        }
