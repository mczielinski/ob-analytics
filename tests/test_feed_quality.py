"""Tests for WS-6.0: feed classification, crossed-book handling, and the
per-run data-quality summary.

Three concerns, kept together because they share the matched-book /
diff-feed distinction:

* **Classification** — each format declares a :class:`FeedType`.
* **Uncrossing** — ``order_book(uncross=True)`` evicts crossed resting
  orders for display, mirroring the depth engine; the default stays
  faithful.
* **Data quality** — :func:`data_quality_summary` measures crossing,
  unmatched trades, duplicate ids, and pre-existing orders, with a
  ``_faithful_best_series`` that (unlike ``depth_summary``) does not
  pre-uncross.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from ob_analytics import (
    BitstampSource,
    Clocks,
    ConfigError,
    DataQualitySummary,
    FeedType,
    LobsterSource,
    Severity,
    TradeAttribution,
    TradeOrder,
    data_quality_summary,
    detect_stale_orders,
    quality,
)
from ob_analytics._utils import empty_events
from ob_analytics.analytics import set_order_types
from ob_analytics.book import order_book
from ob_analytics.datasets import toy_events, toy_trades
from ob_analytics.depth import price_level_volume
from ob_analytics.engine import crossed_prefix_counts
from ob_analytics.protocols import clocks_of, trade_attribution_of, trade_order_of
from ob_analytics.quality import _faithful_best_series
from tests import _lobster_few_levels as few

_BASE = pd.Timestamp("2026-01-05 10:00:00")


def _canonical_events(rows: list[tuple]) -> pd.DataFrame:
    """Build a canonical (untyped) events frame.

    Each row is ``(event_id, id, t_seconds, price, volume, direction,
    action, fill)``.
    """
    ts = pd.Series([_BASE + pd.Timedelta(seconds=r[2]) for r in rows]).astype(
        "datetime64[ns]"
    )
    return pd.DataFrame(
        {
            "event_id": np.array([r[0] for r in rows], dtype=np.int64),
            "id": np.array([r[1] for r in rows], dtype=np.int64),
            "timestamp": ts,
            "exchange_timestamp": ts.copy(),
            "price": np.array([r[3] for r in rows], dtype=np.float64),
            "volume": np.array([r[4] for r in rows], dtype=np.float64),
            "direction": pd.Categorical(
                [r[5] for r in rows], categories=["bid", "ask"], ordered=True
            ),
            "action": pd.Categorical(
                [r[6] for r in rows],
                categories=["created", "changed", "deleted"],
                ordered=True,
            ),
            "fill": np.array([r[7] for r in rows], dtype=np.float64),
        }
    )


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "maker_event_id": pd.array([], dtype=object),
            "taker_event_id": pd.array([], dtype=object),
        }
    )


def _classified(rows: list[tuple], trades: pd.DataFrame | None = None) -> pd.DataFrame:
    """Canonical events with the ``type`` column from ``set_order_types``."""
    trades = _empty_trades() if trades is None else trades
    return set_order_types(_canonical_events(rows), trades)


def crossed_events() -> pd.DataFrame:
    """A bid (100) resting above an ask (99), neither filling — the diff-feed
    pathology.  A third, non-crossing bid at t=60 gives the crossed state a
    measurable duration."""
    return _classified(
        [
            (1, 1, 0.0, 100.0, 2.0, "bid", "created", 0.0),
            (2, 2, 10.0, 99.0, 2.0, "ask", "created", 0.0),
            (3, 3, 60.0, 97.0, 1.0, "bid", "created", 0.0),
        ]
    )


class TestClassification:
    def test_bitstamp_is_diff_feed(self):
        assert BitstampSource().feed_type is FeedType.DIFF_FEED

    def test_lobster_is_matched_book(self):
        assert LobsterSource().feed_type is FeedType.MATCHED_BOOK

    def test_feed_type_is_str_comparable(self):
        # The str mixin keeps CLI/JSON output and equality checks ergonomic.
        assert FeedType.DIFF_FEED == "diff_feed"
        assert FeedType.MATCHED_BOOK.value == "matched_book"

    def test_missing_feed_type_defaults_unknown(self):
        # Third-party formats predating the attribute read back as UNKNOWN,
        # so consumers never special-case format names.
        class _LegacyFormat:
            name = "legacy"

        assert getattr(_LegacyFormat(), "feed_type", FeedType.UNKNOWN) is (
            FeedType.UNKNOWN
        )


class TestUncrossOrderBook:
    def test_uncross_is_noop_on_matched_book(self):
        # The toy book is never crossed, so uncrossing must not change it.
        te = _classified_toy()
        faithful = order_book(te, uncross=False)
        display = order_book(te, uncross=True)
        assert faithful.bids.equals(display.bids)
        assert faithful.asks.equals(display.asks)

    def test_default_is_faithfully_crossed(self):
        book = order_book(crossed_events(), uncross=False)
        assert book.bids["price"].max() > book.asks["price"].min()

    def test_uncross_yields_uncrossed(self):
        book = order_book(crossed_events(), uncross=True)
        bids, asks = book.bids, book.asks
        # The non-crossing bid and the fresh ask survive the uncross.
        assert not bids.empty and not asks.empty
        assert bids["price"].max() < asks["price"].min()

    def test_uncross_evicts_the_stale_side(self):
        # The bid@100 (t=0) is older than the ask@99 (t=10); the fresher ask
        # wins, so the stale crossing bid is evicted while the ask survives.
        book = order_book(crossed_events(), uncross=True)
        assert 1 not in set(book.bids["id"])
        assert 2 in set(book.asks["id"])
        assert 3 in set(book.bids["id"])

    def test_uncross_is_a_subset(self):
        faithful = order_book(crossed_events(), uncross=False)
        display = order_book(crossed_events(), uncross=True)
        for side in ("bids", "asks"):
            assert set(getattr(display, side)["id"]) <= set(
                getattr(faithful, side)["id"]
            )

    def test_uncross_recomputes_liquidity(self):
        # After eviction, liquidity is the cumulative volume of the survivors.
        book = order_book(crossed_events(), uncross=True)
        for side in ("bids", "asks"):
            frame = getattr(book, side)
            if not frame.empty:
                np.testing.assert_allclose(
                    frame["liquidity"].to_numpy(),
                    frame["volume"].cumsum().to_numpy(),
                )

    def test_toy_touch_regression(self):
        # Concrete anchor that the faithful default is unchanged by the param.
        book = order_book(_classified_toy(), uncross=False)
        assert book.bids["price"].max() == 99.0
        assert book.asks["price"].min() == 102.0


class TestCrossedPrefixCounts:
    def test_no_cross(self):
        # best bid 99 < best ask 101 -> nothing evicted.
        nb, na = crossed_prefix_counts(
            np.array([99.0]),
            np.array([_BASE.to_datetime64()]),
            np.array([101.0]),
            np.array([_BASE.to_datetime64()]),
        )
        assert (nb, na) == (0, 0)

    def test_evicts_older_side(self):
        older = _BASE.to_datetime64()
        newer = (_BASE + pd.Timedelta(seconds=5)).to_datetime64()
        # Fresh ask, stale bid -> evict the bid.
        nb, na = crossed_prefix_counts(
            np.array([100.0]),
            np.array([older]),
            np.array([99.0]),
            np.array([newer]),
        )
        assert (nb, na) == (1, 0)
        # Fresh bid, stale ask -> evict the ask.
        nb, na = crossed_prefix_counts(
            np.array([100.0]),
            np.array([newer]),
            np.array([99.0]),
            np.array([older]),
        )
        assert (nb, na) == (0, 1)


class TestFaithfulBestSeries:
    def _assert_matches_order_book(self, events: pd.DataFrame) -> None:
        depth = price_level_volume(events)
        series = _faithful_best_series(depth).sort_values("timestamp")
        for tp in sorted(events["timestamp"].unique()):
            book = order_book(events, at=pd.Timestamp(tp), uncross=False)
            exp_bid = book.bids["price"].max() if not book.bids.empty else np.nan
            exp_ask = book.asks["price"].min() if not book.asks.empty else np.nan
            at_tp = series[series["timestamp"] <= tp]
            got_bid = at_tp["best_bid"].iloc[-1]
            got_ask = at_tp["best_ask"].iloc[-1]
            np.testing.assert_allclose(np.nan_to_num(got_bid), np.nan_to_num(exp_bid))
            np.testing.assert_allclose(np.nan_to_num(got_ask), np.nan_to_num(exp_ask))

    def test_matches_order_book_on_toy(self):
        self._assert_matches_order_book(_classified_toy())

    def test_matches_order_book_on_crossed(self):
        self._assert_matches_order_book(crossed_events())

    def test_matches_order_book_with_float_sizes(self):
        self._assert_matches_order_book(_classified(_FLOAT_SIZE_ROWS))


class TestDataQualitySummary:
    def test_toy_is_clean(self):
        te = _classified_toy()
        s = data_quality_summary(te, toy_trades(), feed_type=FeedType.MATCHED_BOOK)
        assert isinstance(s, DataQualitySummary)
        assert s.feed_type is FeedType.MATCHED_BOOK
        assert s.crossed_pct == 0.0
        assert s.crossed_episodes == 0
        assert s.unmatched_trades_pct == 0.0
        assert s.duplicate_event_ids == 0
        assert s.duplicate_created_ids == 0
        assert s.pre_existing_orders == 0
        assert s.n_events == 24
        assert s.n_orders == 12
        assert s.n_trades == 5

    def test_crossed_fixture_reports_high_crossing(self):
        ev = crossed_events()
        s = data_quality_summary(ev, _empty_trades(), feed_type=FeedType.DIFF_FEED)
        # Crossed from t=10 to t=60 out of a 60 s span -> ~83%.
        assert s.crossed_pct > 50.0
        assert s.crossed_episodes >= 1

    def test_unmatched_trades_counted(self):
        ev = crossed_events()
        trades = pd.DataFrame(
            {
                "maker_event_id": np.array([1, np.nan, 3], dtype=object),
                "taker_event_id": np.array([9, 9, np.nan], dtype=object),
            }
        )
        s = data_quality_summary(ev, trades)
        # 2 of 3 trades miss a maker or taker.
        assert s.unmatched_trades_pct == pytest.approx(200.0 / 3.0)

    @staticmethod
    def _no_takers() -> pd.DataFrame:
        """Three trades: makers resolved on two, takers resolved on none."""
        return pd.DataFrame(
            {
                "maker_event_id": np.array([1, 2, np.nan], dtype=object),
                "taker_event_id": np.array([np.nan, np.nan, np.nan], dtype=object),
            }
        )

    def test_maker_only_feed_counts_makers_only(self):
        """A feed that shows resting orders only is not faulted for takers."""
        s = data_quality_summary(
            crossed_events(),
            self._no_takers(),
            trade_attribution=TradeAttribution.MAKER_ONLY,
        )
        assert s.unmatched_trades_pct == pytest.approx(100.0 / 3.0)
        assert s.trade_attribution is TradeAttribution.MAKER_ONLY

    def test_both_sides_feed_still_counts_takers(self):
        s = data_quality_summary(crossed_events(), self._no_takers())
        assert s.unmatched_trades_pct == 100.0
        assert s.trade_attribution is TradeAttribution.BOTH

    def test_feed_naming_no_orders_is_not_checked(self):
        s = data_quality_summary(
            crossed_events(),
            self._no_takers(),
            trade_attribution=TradeAttribution.NONE,
        )
        assert s.unmatched_trades_pct == 0.0

    @staticmethod
    def _matched_by_order() -> tuple[pd.DataFrame, pd.DataFrame]:
        """Ask 1 rests 10 and fills 4 (row 2).  Bid 3 is an instant order:
        created with size 0, and no row shows a fill (rows 3 and 4).  The one
        trade of 4 names row 2 as maker, which shows its size, and row 4 as
        taker, which does not."""
        events = _classified(
            [
                (1, 1, 0.0, 101.0, 10.0, "ask", "created", 0.0),
                (2, 1, 5.0, 101.0, 6.0, "ask", "changed", 4.0),
                (3, 3, 5.0, 101.0, 0.0, "bid", "created", 0.0),
                (4, 3, 5.0, 101.0, 0.0, "bid", "deleted", 0.0),
            ]
        )
        trades = pd.DataFrame(
            {
                "volume": [4.0],
                "maker_event_id": np.array([2], dtype=object),
                "taker_event_id": np.array([4], dtype=object),
            }
        )
        return events, trades

    def test_a_taker_created_with_size_0_is_counted(self):
        s = data_quality_summary(*self._matched_by_order())
        assert s.trades_matched_by_order == 1
        assert s.to_dict()["trades_matched_by_order"] == 1
        assert "matched by order      : 1 trade(s)" in s.render()
        check = next(c for c in s.checks if c.name == "trades_matched_by_order")
        assert check.severity is Severity.INFO
        assert "by its id" in check.detail
        assert s.ok

    def test_a_maker_only_feed_does_not_count_the_taker(self):
        """The taker columns of such a feed are a guess, not the venue's."""
        s = data_quality_summary(
            *self._matched_by_order(), trade_attribution=TradeAttribution.MAKER_ONLY
        )
        assert s.trades_matched_by_order == 0

    def test_toy_trades_all_show_their_size(self):
        s = data_quality_summary(_classified_toy(), toy_trades())
        assert s.trades_matched_by_order == 0
        check = next(c for c in s.checks if c.name == "trades_matched_by_order")
        assert "by its id" not in check.detail

    def test_a_maker_is_not_counted(self):
        """No reader matches a maker by order id: a resting order reports
        its fills."""
        events, _ = self._matched_by_order()
        trades = pd.DataFrame(
            {
                "volume": [4.0],
                "maker_event_id": np.array([4], dtype=object),
                "taker_event_id": np.array([2], dtype=object),
            }
        )
        assert data_quality_summary(events, trades).trades_matched_by_order == 0

    def test_a_taker_not_created_with_size_0_is_not_counted(self):
        """Bid 5 has no ``created`` row (a lost message), so nothing says it
        is an instant order."""
        events = _classified(
            [
                (1, 1, 0.0, 101.0, 10.0, "ask", "created", 0.0),
                (2, 1, 5.0, 101.0, 6.0, "ask", "changed", 4.0),
                (3, 5, 5.0, 101.0, 3.0, "bid", "changed", 0.0),
                (4, 5, 6.0, 101.0, 3.0, "bid", "deleted", 0.0),
            ]
        )
        trades = pd.DataFrame(
            {
                "volume": [4.0],
                "maker_event_id": np.array([2], dtype=object),
                "taker_event_id": np.array([4], dtype=object),
            }
        )
        assert data_quality_summary(events, trades).trades_matched_by_order == 0

    def test_a_feed_naming_no_orders_says_not_checked(self):
        s = data_quality_summary(
            *self._matched_by_order(), trade_attribution=TradeAttribution.NONE
        )
        assert s.trades_matched_by_order == 0
        assert "matched by order      : not checked" in s.render()
        check = next(c for c in s.checks if c.name == "trades_matched_by_order")
        assert "not checked" in check.detail
        assert "by its id" not in check.detail

    def test_the_check_says_which_orders_it_looked_for(self):
        s = data_quality_summary(
            crossed_events(),
            self._no_takers(),
            trade_attribution=TradeAttribution.MAKER_ONLY,
        )
        (check,) = [c for c in s.checks if c.name == "unmatched_trades"]
        assert "no resolvable maker order" in check.detail
        assert "does not show takers" in check.detail
        assert "maker only" in s.render()
        assert s.to_dict()["trade_attribution"] == "maker_only"


class TestTradeAttributionDeclarations:
    """Each source says which orders of a trade its order events can name."""

    def test_native_bitstamp_names_both(self):
        assert BitstampSource().trade_attribution is TradeAttribution.BOTH

    def test_lobster_names_the_maker_only(self):
        """ITCH does not identify the aggressor; the taker columns are a guess."""
        assert LobsterSource().trade_attribution is TradeAttribution.MAKER_ONLY

    def test_databento_names_the_maker_only(self):
        from ob_analytics.databento import DatabentoSource

        assert DatabentoSource().trade_attribution is TradeAttribution.MAKER_ONLY

    def test_price_level_sources_name_neither(self):
        from ob_analytics.depth_csv import DepthCsvSource
        from ob_analytics.live import CcxtSource

        assert DepthCsvSource().trade_attribution is TradeAttribution.NONE
        assert CcxtSource().trade_attribution is TradeAttribution.NONE

    def test_an_undeclared_source_is_read_as_both(self):
        """A plug-in written before the declaration keeps today's check."""

        class _OldPlugin:
            name = "old"

        assert trade_attribution_of(_OldPlugin()) is TradeAttribution.BOTH

    def test_duplicate_event_ids_counted(self):
        # Two rows share event_id 2 (event_id must be globally unique).
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 2, 1.0, 101.0, 2.0, "ask", "created", 0.0),
                (2, 3, 2.0, 98.0, 1.0, "bid", "created", 0.0),
            ]
        )
        s = data_quality_summary(ev, _empty_trades())
        assert s.duplicate_event_ids == 1

    def test_duplicate_created_ids_counted(self):
        # Order id 1 is created twice.
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 1, 1.0, 99.0, 2.0, "bid", "created", 0.0),
                (3, 2, 2.0, 101.0, 2.0, "ask", "created", 0.0),
            ]
        )
        s = data_quality_summary(ev, _empty_trades())
        assert s.duplicate_created_ids == 1

    def test_pre_existing_orders_counted(self):
        # Order id 5 is only ever *changed* (no created row) -> pre-existing.
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 2, 1.0, 101.0, 2.0, "ask", "created", 0.0),
                (3, 5, 2.0, 98.0, 1.0, "bid", "changed", 0.0),
            ]
        )
        assert "pre-existing" in set(ev["type"].astype(str))
        s = data_quality_summary(ev, _empty_trades())
        assert s.pre_existing_orders == 1

    def test_depth_argument_matches_internal(self):
        ev = crossed_events()
        internal = data_quality_summary(ev, _empty_trades())
        explicit = data_quality_summary(
            ev, _empty_trades(), depth=price_level_volume(ev)
        )
        assert internal.to_dict() == explicit.to_dict()

    def test_to_dict_is_json_serialisable(self):
        s = data_quality_summary(crossed_events(), _empty_trades())
        payload = json.dumps(s.to_dict())
        assert json.loads(payload)["feed_type"] == "unknown"

    def test_render_reports_each_metric(self):
        s = data_quality_summary(
            crossed_events(), _empty_trades(), feed_type=FeedType.DIFF_FEED
        )
        text = s.render()
        assert "feed type" in text
        assert "crossed resting book" in text
        assert "diff feed" in text  # the interpretation note
        assert "pre-existing orders" in text


class TestQualityChecks:
    """The pass/fail verdicts ``ob-analytics audit`` exits on."""

    def test_clean_run_passes_every_check(self):
        s = data_quality_summary(
            _classified_toy(), toy_trades(), feed_type=FeedType.MATCHED_BOOK
        )
        assert s.ok
        assert s.errors == ()
        assert s.warnings == ()
        assert "all passed" in s.render()

    def test_checks_are_ordered_errors_first(self):
        s = data_quality_summary(crossed_events(), _empty_trades())
        severities = [c.severity for c in s.checks]
        assert severities == sorted(
            severities, key=[Severity.ERROR, Severity.WARNING, Severity.INFO].index
        )

    def test_orphan_orders_counted(self):
        # Order 5 is changed and deleted with no created row.
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 5, 1.0, 98.0, 2.0, "bid", "changed", 0.0),
                (3, 5, 2.0, 98.0, 0.0, "bid", "deleted", 2.0),
            ]
        )
        s = data_quality_summary(ev, _empty_trades())
        assert s.orphan_orders == 1
        assert s.orphan_events == 2
        # Soft: an order resting before the capture began looks the same.
        assert s.ok
        assert [c.name for c in s.warnings] == ["orphan_orders"]

    def test_negative_volume_is_an_error(self):
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 2, 1.0, 101.0, -1.0, "ask", "created", 0.0),
            ]
        )
        s = data_quality_summary(ev, _empty_trades())
        assert s.negative_volume_rows == 1
        assert not s.ok
        assert "negative_volume" in {c.name for c in s.errors}

    @pytest.mark.parametrize("pass_depth", [False, True])
    def test_a_level_below_zero_is_counted(self, pass_depth):
        # The delete reports its 2 as both removed and filled, so the bid
        # level at 99 loses 4 of the 2 it had.  The depth table holds it at
        # zero, so the count comes from the events.
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 1, 1.0, 99.0, 2.0, "bid", "deleted", 2.0),
                (3, 2, 2.0, 101.0, 1.0, "ask", "created", 0.0),
            ]
        )
        depth = None
        if pass_depth:
            with pytest.warns(UserWarning, match="below zero"):
                depth = price_level_volume(ev)
            assert (depth["volume"] >= 0).all()
        s = data_quality_summary(ev, _empty_trades(), depth=depth)
        assert s.negative_level_rows == 1
        assert s.to_dict()["negative_level_rows"] == 1
        assert s.ok
        assert "negative_level" in {c.name for c in s.warnings}
        assert "1 level row(s) below zero" in s.render()

    def test_a_crossed_per_order_book_is_scored_beside_a_clean_depth(self, tmp_path):
        files = few.write_files(tmp_path, few.CROSSING_MESSAGES, few.CROSSING_ORDERBOOK)
        with pytest.warns(UserWarning, match="crossed"):
            result = few.run(files)

        s = data_quality_summary(
            result.events,
            result.trades,
            feed_type=FeedType.MATCHED_BOOK,
            depth=result.depth,
        )

        assert s.crossed_pct == 0.0
        assert s.per_order_crossed_pct == pytest.approx(60.0)
        assert s.per_order_crossed_episodes == 1
        assert s.to_dict()["per_order_crossed_pct"] == pytest.approx(60.0)
        # The depth table is sound, so this warns rather than fails the run.
        assert s.ok
        assert "per_order_book_crossed" in {c.name for c in s.warnings}

    @pytest.mark.parametrize("feed_type", [FeedType.MATCHED_BOOK, FeedType.DIFF_FEED])
    def test_a_depth_rebuilt_from_the_events_leaves_it_to_crossed_book(self, feed_type):
        # Without a depth table, the depth is the per-order book: the same
        # crossing, which crossed_book already scores.
        s = data_quality_summary(crossed_events(), _empty_trades(), feed_type=feed_type)
        check = next(c for c in s.checks if c.name == "per_order_book_crossed")
        assert s.crossed_pct > 0
        assert s.per_order_crossed_pct == s.crossed_pct
        assert s.per_order_crossed_episodes == s.crossed_episodes
        assert check.passed
        assert "no more than the depth table" in check.detail

    def test_a_given_depth_equal_to_the_rebuilt_book_is_read_once(self, monkeypatch):
        ev = crossed_events()
        depth = price_level_volume(ev)
        depth.index = depth.index + 1000
        calls = []

        def counting(frame):
            calls.append(len(frame))
            return _faithful_best_series(frame)

        monkeypatch.setattr(quality, "_faithful_best_series", counting)
        s = data_quality_summary(ev, _empty_trades(), depth=depth)

        assert calls == [len(depth)]
        assert s.crossed_pct > 0
        assert s.per_order_crossed_pct == s.crossed_pct
        assert s.per_order_crossed_episodes == s.crossed_episodes

    def test_a_price_level_run_has_no_per_order_book(self):
        s = data_quality_summary(
            empty_events().assign(type=pd.Series(dtype=object)),
            _empty_trades(),
            feed_type=FeedType.PRICE_LEVELS,
        )
        check = next(c for c in s.checks if c.name == "per_order_book_crossed")
        assert s.per_order_crossed_pct == 0.0
        assert check.passed
        assert "no per-order events" in check.detail

    def test_events_without_fill_still_score_against_a_given_depth(self):
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 2, 1.0, 101.0, 1.0, "ask", "created", 0.0),
            ]
        )
        depth = price_level_volume(ev)
        s = data_quality_summary(ev.drop(columns="fill"), _empty_trades(), depth=depth)
        assert s.negative_level_rows == 0

    def test_a_feed_that_cannot_flag_a_gap_is_not_checked(self):
        # Only a source that flags records after a gap puts the count on the
        # events; without it the check is a note, not a pass.
        ev = _classified([(1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0)])
        s = data_quality_summary(ev, _empty_trades())
        assert s.maybe_bad_book_records is None
        assert s.to_dict()["maybe_bad_book_records"] is None
        check = next(c for c in s.checks if c.name == "maybe_bad_book")
        assert check.skipped
        assert not check.passed
        assert check.severity == Severity.INFO

    def test_a_feed_that_cannot_set_orders_aside_is_not_checked(self):
        # Only a source that sets orders aside puts the count on the events
        # (#562); without it the check is a note, not a pass.
        ev = _classified([(1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0)])
        s = data_quality_summary(ev, _empty_trades())
        assert s.set_aside_orders is None
        assert s.to_dict()["set_aside_orders"] is None
        check = next(c for c in s.checks if c.name == "set_aside_orders")
        assert check.skipped
        assert not check.passed
        assert check.severity == Severity.INFO
        assert "orders set aside      : not checked" in s.render()
        assert check.detail.startswith("not checked")
        assert "records after a gap   : not checked" in s.render()

    def test_nonpositive_price_is_a_warning(self):
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 2, 1.0, 0.0, 2.0, "bid", "created", 0.0),
            ]
        )
        s = data_quality_summary(ev, _empty_trades())
        assert s.nonpositive_price_rows == 1
        assert s.ok  # reported, but not a failure
        assert "nonpositive_price" in {c.name for c in s.warnings}

    def test_venue_clock_after_receive_is_an_error(self):
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 2, 1.0, 101.0, 2.0, "ask", "created", 0.0),
            ]
        )
        # The venue stamped the second event a second after we received it.
        ev.loc[ev.index[1], "exchange_timestamp"] += pd.Timedelta(seconds=1)
        s = data_quality_summary(ev, _empty_trades())
        assert s.exchange_time_after_receive == 1
        assert not s.ok
        assert "exchange_time_after_receive" in {c.name for c in s.errors}

    def test_reordered_venue_clock_is_a_warning(self):
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 2, 1.0, 101.0, 2.0, "ask", "created", 0.0),
                (3, 3, 2.0, 98.0, 2.0, "bid", "created", 0.0),
            ]
        )
        # Each event reaches the capture 0.1 s after the venue stamped it,
        # except the middle one, stamped by the venue before the first one:
        # the two reached the capture out of order.
        ev["exchange_timestamp"] -= pd.Timedelta(seconds=0.1)
        ev.loc[ev.index[1], "exchange_timestamp"] -= pd.Timedelta(seconds=10)
        s = data_quality_summary(ev, _empty_trades())
        assert s.exchange_time_reordered == 1
        assert s.exchange_time_after_receive == 0
        assert s.ok
        assert "exchange_time_reordered" in {c.name for c in s.warnings}

    @pytest.mark.parametrize(
        ("clocks", "why"),
        [
            (Clocks.RECEIVE_ONLY, "exchange_timestamp copies the receive time"),
            (Clocks.VENUE_ONLY, "timestamp copies the venue time"),
        ],
    )
    def test_one_clock_skips_the_clock_checks_and_says_why(self, clocks, why):
        """With one clock the columns are copies: the checks say so, not pass (#310)."""
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 2, 1.0, 101.0, 2.0, "ask", "created", 0.0),
            ]
        )
        ev.loc[ev.index[1], "exchange_timestamp"] += pd.Timedelta(seconds=1)
        s = data_quality_summary(ev, _empty_trades(), clocks=clocks)
        assert s.exchange_time_after_receive == 0
        assert s.ok
        names = {c.name for c in s.checks}
        assert "exchange_time_after_receive" not in names
        assert "exchange_time_reordered" not in names
        (note,) = [c for c in s.checks if c.name == "clocks"]
        assert note.severity is Severity.INFO
        assert note.skipped
        assert not note.passed
        assert why in note.detail
        assert f"clock order           : {note.detail}" in s.render()
        assert s.to_dict()["clocks"] == clocks.value

    @staticmethod
    def _opening_book_then_messages() -> pd.DataFrame:
        """Row 1 is an opening book with a copied clock; rows 2 and 3 are
        messages stamped by the venue 0.5 s before receipt."""
        ev = _classified(
            [
                (1, 1, 1.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 2, 1.2, 101.0, 2.0, "ask", "created", 0.0),
                (3, 3, 2.0, 98.0, 2.0, "bid", "created", 0.0),
            ]
        )
        venue = ev["exchange_timestamp"] - pd.Timedelta(seconds=0.5)
        ev["exchange_timestamp"] = venue.where(ev["id"] != 1, ev["timestamp"])
        ev["origin"] = ["snapshot", "stream", "stream"]
        return ev

    def test_the_opening_books_clocks_are_not_checked(self):
        """Its venue time is a copy, later than the next message's (#310)."""
        s = data_quality_summary(self._opening_book_then_messages(), _empty_trades())
        assert s.exchange_time_reordered == 0

    def test_a_row_with_no_origin_is_still_checked(self):
        """Only rows marked as the opening book are left out."""
        ev = self._opening_book_then_messages()
        ev["origin"] = pd.array(["snapshot", None, None], dtype="string")
        ev.loc[ev.index[2], "exchange_timestamp"] += pd.Timedelta(seconds=1)
        s = data_quality_summary(ev, _empty_trades())
        assert s.exchange_time_after_receive == 1

    def test_equal_clocks_on_a_message_are_still_checked(self):
        """Only the opening book is left out, not every row whose clocks match."""
        ev = self._opening_book_then_messages()
        ev["origin"] = "stream"
        s = data_quality_summary(ev, _empty_trades())
        assert s.exchange_time_reordered == 1

    def test_an_empty_frame_keeps_the_declared_clocks(self):
        from ob_analytics._utils import empty_events

        s = data_quality_summary(
            empty_events().assign(type=pd.Series(dtype=object)),
            _empty_trades(),
            depth=pd.DataFrame(
                {
                    "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
                    "price": pd.Series(dtype="int64"),
                    "volume": pd.Series(dtype="int64"),
                    "direction": pd.Series(dtype=object),
                }
            ),
        )
        assert s.clocks is Clocks.BOTH
        assert "clock order           : not checked" not in s.render()

    def test_two_clocks_are_checked(self):
        s = data_quality_summary(crossed_events(), _empty_trades())
        assert s.clocks is Clocks.BOTH
        names = {c.name for c in s.checks}
        assert {"exchange_time_after_receive", "exchange_time_reordered"} <= names
        assert "clocks" not in names

    def test_sequence_gap_is_an_error(self):
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 2, 1.0, 101.0, 2.0, "ask", "created", 0.0),
                (3, 3, 2.0, 98.0, 2.0, "bid", "created", 0.0),
            ]
        )
        ev["sequence"] = pd.array([1, 2, 7], dtype="Int64")  # 3-6 never arrived
        s = data_quality_summary(ev, _empty_trades())
        assert s.sequence_gaps == 4
        assert not s.ok
        assert "sequence_gaps" in {c.name for c in s.errors}

    @pytest.mark.parametrize(
        ("feed_type", "severity", "ok"),
        [
            (FeedType.MATCHED_BOOK, Severity.ERROR, False),
            (FeedType.PRICE_LEVELS, Severity.ERROR, False),
            (FeedType.DIFF_FEED, Severity.INFO, True),
            (FeedType.UNKNOWN, Severity.WARNING, True),
        ],
    )
    def test_crossing_severity_follows_the_feed_type(self, feed_type, severity, ok):
        """The same crossed book is a defect or a faithful replay by feed type."""
        s = data_quality_summary(crossed_events(), _empty_trades(), feed_type=feed_type)
        crossed = next(c for c in s.checks if c.name == "crossed_book")
        assert not crossed.passed
        assert crossed.severity is severity
        assert s.ok is ok

    def test_a_crossed_price_level_book_names_the_cause(self):
        """A price-level book should not cross; the note says what went wrong."""
        s = data_quality_summary(
            crossed_events(), _empty_trades(), feed_type=FeedType.PRICE_LEVELS
        )
        crossed = next(c for c in s.checks if c.name == "crossed_book")
        assert "kept a level the venue removed" in crossed.detail

    def test_to_dict_carries_the_verdict(self):
        s = data_quality_summary(crossed_events(), _empty_trades())
        payload = json.loads(json.dumps(s.to_dict()))
        assert payload["ok"] is True
        assert {"name", "passed", "skipped", "severity", "detail"} == set(
            payload["checks"][0]
        )
        assert "orphan_orders" in {c["name"] for c in payload["checks"]}

    def test_render_lists_failed_checks_only(self):
        ev = _classified(
            [
                (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
                (2, 2, 1.0, 101.0, -1.0, "ask", "created", 0.0),
            ]
        )
        text = data_quality_summary(ev, _empty_trades()).render()
        assert "ERROR   negative_volume" in text
        # INFO checks are context, not findings: they stay out of the verdict.
        assert "INFO" not in text


class TestClocksDeclarations:
    """Each source says which clocks its book rows carry (#310)."""

    def test_lobster_has_the_venue_time_only(self):
        assert clocks_of(LobsterSource()) is Clocks.VENUE_ONLY

    def test_sources_with_two_clocks(self):
        from ob_analytics.databento import DatabentoSource
        from ob_analytics.depth_csv import DepthCsvSource

        for source in (BitstampSource(), DatabentoSource(), DepthCsvSource()):
            assert clocks_of(source) is Clocks.BOTH

    def test_an_undeclared_source_is_read_as_both(self):
        class _OldPlugin:
            name = "old"

        assert clocks_of(_OldPlugin()) is Clocks.BOTH


def _trades(rows: list[tuple[float, float]]) -> pd.DataFrame:
    """Trades at ``(t_seconds, price)``, with the id columns the summary needs."""
    ts = pd.Series([_BASE + pd.Timedelta(seconds=t) for t, _ in rows]).astype(
        "datetime64[ns]"
    )
    return pd.DataFrame(
        {
            "timestamp": ts,
            "price": np.array([p for _, p in rows], dtype=np.float64),
            "maker_event_id": np.arange(len(rows), dtype=np.int64),
            "taker_event_id": np.arange(len(rows), dtype=np.int64) + 100,
        }
    )


def _book_with_stale_ask(delete_ask_at: float | None = None) -> pd.DataFrame:
    """A bid at 99, an ask at 101, and an ask at 103, all from t=0.

    A trade prints at 102 at t=10 (see :func:`_through_trade`), which the
    ask at 101 cannot survive.  By default the venue never reports that ask
    again; *delete_ask_at* reports its delete at that time instead.  A bid
    at t=100 marks the end of the capture.
    """
    rows = [
        (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
        (2, 2, 0.0, 101.0, 2.0, "ask", "created", 0.0),
        (3, 3, 0.0, 103.0, 2.0, "ask", "created", 0.0),
        (5, 4, 100.0, 98.0, 1.0, "bid", "created", 0.0),
    ]
    if delete_ask_at is not None:
        rows.append((4, 2, delete_ask_at, 101.0, 2.0, "ask", "deleted", 0.0))
    return _classified(sorted(rows, key=lambda r: r[2]))


def _through_trade() -> pd.DataFrame:
    return _trades([(10.0, 102.0)])


# The book of :func:`_book_with_stale_ask` plus two asks of 0.1 and 0.02 at
# 100 that leave at t=5, before the trade.  Summed in floats, even with
# pandas' compensated cumsum, 0.1 + 0.02 - 0.1 - 0.02 is 3.5e-18, not 0, so
# the level would stay live at 100 and hold the ask touch in place of the stale
# ask at 101.
_FLOAT_SIZE_ROWS = [
    (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
    (2, 2, 0.0, 101.0, 2.0, "ask", "created", 0.0),
    (3, 3, 0.0, 103.0, 2.0, "ask", "created", 0.0),
    (4, 5, 0.0, 100.0, 0.1, "ask", "created", 0.0),
    (5, 6, 0.0, 100.0, 0.02, "ask", "created", 0.0),
    (6, 5, 5.0, 100.0, 0.1, "ask", "deleted", 0.0),
    (7, 6, 5.0, 100.0, 0.02, "ask", "deleted", 0.0),
    (8, 4, 100.0, 98.0, 1.0, "bid", "created", 0.0),
]


class TestStaleOrders:
    def test_finds_an_ask_a_trade_printed_through(self):
        (stale,) = detect_stale_orders(
            _book_with_stale_ask(), _through_trade()
        ).itertuples(index=False)
        assert stale.id == 2
        assert stale.direction == "ask"
        assert stale.price == 101.0
        assert stale.disproved_at == (_BASE + pd.Timedelta(seconds=10)).tz_localize(
            "UTC"
        )
        # From the trade at t=10 to the end of the capture at t=100, all of it
        # as the best ask.
        assert stale.stale_seconds == pytest.approx(90.0)
        assert stale.touch_seconds == pytest.approx(90.0)

    def test_finds_a_bid_a_trade_printed_through(self):
        events = _classified(
            [
                (1, 1, 0.0, 100.0, 2.0, "bid", "created", 0.0),
                (2, 2, 0.0, 102.0, 2.0, "ask", "created", 0.0),
                (3, 3, 60.0, 97.0, 1.0, "bid", "created", 0.0),
            ]
        )
        (stale,) = detect_stale_orders(events, _trades([(5.0, 98.0)])).itertuples(
            index=False
        )
        assert (stale.id, stale.direction) == (1, "bid")
        assert stale.stale_seconds == pytest.approx(55.0)
        assert stale.touch_seconds == pytest.approx(55.0)

    def test_a_prompt_report_is_not_stale(self):
        # The venue reports the ask 200 ms after the trade: the normal lag of
        # a diff feed, well inside the one-second grace.
        events = _book_with_stale_ask(delete_ask_at=10.2)
        assert detect_stale_orders(events, _through_trade()).empty

    def test_grace_sets_how_late_is_stale(self):
        events = _book_with_stale_ask(delete_ask_at=10.2)
        (stale,) = detect_stale_orders(
            events, _through_trade(), grace=pd.Timedelta(milliseconds=100)
        ).itertuples(index=False)
        assert stale.id == 2
        assert stale.stale_seconds == pytest.approx(0.2)

    def test_a_trade_at_the_same_instant_does_not_count(self):
        # A trade stamped in the same instant as the order's row cannot be
        # put before or after it, so it proves nothing.
        assert detect_stale_orders(
            _book_with_stale_ask(), _trades([(0.0, 102.0)])
        ).empty

    def test_a_trade_at_the_resting_price_does_not_count(self):
        # A print at the ask's own price is the ask trading, not a trade
        # through it.
        assert detect_stale_orders(
            _book_with_stale_ask(), _trades([(10.0, 101.0)])
        ).empty

    def test_the_worst_is_the_longest_at_the_touch(self):
        # Both asks sit below the trade at 104; only the one at 101 is the
        # best ask, so it comes first.
        stale = detect_stale_orders(_book_with_stale_ask(), _trades([(10.0, 104.0)]))
        assert stale["id"].tolist() == [2, 3]
        assert stale.iloc[1].touch_seconds == 0.0

    def test_tick_size_reports_quote_prices(self):
        (stale,) = detect_stale_orders(
            _book_with_stale_ask(), _through_trade(), tick_size=0.01
        ).itertuples(index=False)
        assert stale.price == pytest.approx(1.01)

    def test_integer_prices_read_the_tick_from_attrs(self):
        events = _book_with_stale_ask()
        events["price"] = events["price"].astype(np.int64)
        events.attrs["tick_size"] = 0.01
        (stale,) = detect_stale_orders(events, _through_trade()).itertuples(index=False)
        assert stale.price == pytest.approx(1.01)

    def test_an_explicit_tick_size_wins_over_attrs(self):
        events = _book_with_stale_ask()
        events["price"] = events["price"].astype(np.int64)
        events.attrs["tick_size"] = 0.01
        (stale,) = detect_stale_orders(
            events, _through_trade(), tick_size=0.5
        ).itertuples(index=False)
        assert stale.price == pytest.approx(50.5)

    def test_integer_prices_with_no_tick_stay_in_ticks(self):
        events = _book_with_stale_ask()
        events["price"] = events["price"].astype(np.int64)
        (stale,) = detect_stale_orders(events, _through_trade()).itertuples(index=False)
        assert stale.price == 101.0

    def test_float_prices_ignore_a_tick_in_attrs(self):
        events = _book_with_stale_ask()
        events.attrs["tick_size"] = 0.01
        (stale,) = detect_stale_orders(events, _through_trade()).itertuples(index=False)
        assert stale.price == 101.0

    def test_toy_feed_has_none(self):
        assert detect_stale_orders(_classified_toy(), toy_trades()).empty

    def test_float_sizes_empty_a_level_exactly(self):
        depth = price_level_volume(_classified(_FLOAT_SIZE_ROWS))
        at_100 = depth[depth["price"] == 100.0]
        assert at_100["volume"].iloc[-1] == 0.0

    def test_float_sizes_on_no_grid_warn(self):
        rows = [list(r) for r in _FLOAT_SIZE_ROWS]
        rows[3][4] = rows[5][4] = 1 / 3
        with pytest.warns(UserWarning, match="no common decimal grid"):
            price_level_volume(_classified([tuple(r) for r in rows]))

    def test_an_emptied_float_level_does_not_hold_the_touch(self):
        (stale,) = detect_stale_orders(
            _classified(_FLOAT_SIZE_ROWS), _through_trade()
        ).itertuples(index=False)
        assert stale.id == 2
        assert stale.touch_seconds == pytest.approx(90.0)

    def test_does_not_change_the_book(self):
        events = _book_with_stale_ask()
        before = order_book(events)
        detect_stale_orders(events, _through_trade())
        after = order_book(events)
        assert 2 in set(after.asks["id"])
        assert before.asks.equals(after.asks)


def _sweep_then_rest() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A taker bid that sweeps the ask at 101 and rests its remainder at 102.

    The venue makes the trade at 101 at t=10.000 and the resting bid at
    t=10.001.  The capture receives the book on one connection at t=10.002
    and the trade on another at t=10.150, after the bid.  By receive time a
    trade printed below a resting bid; by venue time the bid rested after the
    trade.  The bid rests until the capture ends at t=100.
    """
    rows = [
        # (event_id, id, receive s, price, volume, direction, action, fill)
        (1, 1, 0.0, 99.0, 2.0, "bid", "created", 0.0),
        (2, 2, 0.0, 101.0, 1.0, "ask", "created", 0.0),
        (3, 3, 0.0, 103.0, 2.0, "ask", "created", 0.0),
        (4, 2, 10.002, 101.0, 0.0, "ask", "deleted", 1.0),
        (5, 10, 10.002, 102.0, 1.0, "bid", "created", 0.0),
        (6, 4, 100.0, 98.0, 1.0, "bid", "created", 0.0),
    ]
    venue_seconds = [0.0, 0.0, 0.0, 10.001, 10.001, 100.0]
    events = _classified(rows)
    events["exchange_timestamp"] = pd.Series(
        [_BASE + pd.Timedelta(seconds=t) for t in venue_seconds]
    ).astype("datetime64[ns]")
    trades = _trades([(10.150, 101.0)])
    trades["exchange_timestamp"] = pd.Series(
        [_BASE + pd.Timedelta(seconds=10.000)]
    ).astype("datetime64[ns]")
    return events, trades


class TestStaleOrdersOnTheVenueClock:
    def test_receive_order_reads_the_rested_remainder_as_stale(self):
        events, trades = _sweep_then_rest()
        stale = detect_stale_orders(events, trades)
        assert stale["id"].tolist() == [10]
        assert stale.attrs["clock"] == "timestamp"

    def test_venue_order_finds_no_stale_order(self):
        events, trades = _sweep_then_rest()
        stale = detect_stale_orders(events, trades, trade_order=TradeOrder.VENUE)
        assert stale.empty
        assert stale.attrs["clock"] == "exchange_timestamp"

    def test_venue_order_still_finds_a_real_stale_order(self):
        (stale,) = detect_stale_orders(
            _book_with_stale_ask(),
            _through_trade().assign(exchange_timestamp=lambda t: t["timestamp"]),
            trade_order=TradeOrder.VENUE,
        ).itertuples(index=False)
        assert stale.id == 2
        assert stale.touch_seconds == pytest.approx(90.0)

    def test_a_row_without_venue_time_keeps_its_receive_time(self):
        events, trades = _sweep_then_rest()
        events.loc[events["id"] == 10, "exchange_timestamp"] = pd.NaT
        # The bid now rests at its receive time, 10.002, after the trade's
        # venue time of 10.000, so it is still not stale.
        stale = detect_stale_orders(events, trades, trade_order=TradeOrder.VENUE)
        assert stale.empty

    def test_trades_with_no_venue_time_fall_back_to_receive_order(self):
        events, trades = _sweep_then_rest()
        trades["exchange_timestamp"] = pd.NaT
        stale = detect_stale_orders(events, trades, trade_order=TradeOrder.VENUE)
        assert stale["id"].tolist() == [10]
        assert stale.attrs["clock"] == "timestamp"

    def test_venue_order_needs_venue_time_on_the_trades(self):
        events, trades = _sweep_then_rest()
        with pytest.raises(ConfigError, match="exchange_timestamp"):
            detect_stale_orders(
                events,
                trades.drop(columns="exchange_timestamp"),
                trade_order=TradeOrder.VENUE,
            )

    def test_summary_uses_the_declared_order(self):
        events, trades = _sweep_then_rest()
        s = data_quality_summary(
            events,
            trades,
            feed_type=FeedType.DIFF_FEED,
            trade_order=TradeOrder.VENUE,
        )
        assert s.stale_orders.empty
        assert s.to_dict()["stale_orders_clock"] == "exchange_timestamp"

    def test_summary_defaults_to_receive_order(self):
        events, trades = _sweep_then_rest()
        s = data_quality_summary(events, trades, feed_type=FeedType.DIFF_FEED)
        assert s.stale_orders["id"].tolist() == [10]
        assert s.to_dict()["stale_orders_clock"] == "timestamp"
        check = next(c for c in s.checks if c.name == "stale_orders")
        assert "venue's time" not in check.detail

    def test_summary_keeps_receive_order_with_one_clock(self):
        events, trades = _sweep_then_rest()
        s = data_quality_summary(
            events,
            trades,
            feed_type=FeedType.DIFF_FEED,
            clocks=Clocks.RECEIVE_ONLY,
            trade_order=TradeOrder.VENUE,
        )
        assert s.stale_orders["id"].tolist() == [10]

    def test_the_check_says_which_clock_ordered_the_trades(self):
        events, trades = _book_with_stale_ask(), _through_trade()
        trades["exchange_timestamp"] = trades["timestamp"]
        s = data_quality_summary(
            events,
            trades,
            feed_type=FeedType.DIFF_FEED,
            trade_order=TradeOrder.VENUE,
        )
        check = next(c for c in s.checks if c.name == "stale_orders")
        assert "trades ordered by the venue's time" in check.detail

    @staticmethod
    def _capture(tmp_path, record):
        """:func:`_sweep_then_rest` as a capture folder, times in ms."""
        t0 = 1_777_691_156_000
        orders = tmp_path / "orders.csv"
        pd.DataFrame(
            [
                {
                    "id": i,
                    "timestamp": t0 + t,
                    "exchange_timestamp": t0 + venue,
                    "price": p,
                    "volume": v,
                    "action": a,
                    "direction": d,
                }
                for i, t, venue, p, v, a, d in (
                    (1, 0, 0, 99.0, 2.0, "created", "bid"),
                    (2, 0, 0, 101.0, 1.0, "created", "ask"),
                    (3, 0, 0, 103.0, 2.0, "created", "ask"),
                    (2, 10_002, 10_001, 101.0, 1.0, "deleted", "ask"),
                    (10, 10_002, 10_001, 102.0, 1.0, "created", "bid"),
                    (4, 100_000, 100_000, 98.0, 1.0, "created", "bid"),
                )
            ]
        ).to_csv(orders, index=False)
        pd.DataFrame(
            [
                {
                    "trade_id": 1,
                    "timestamp": t0 + 10_150,
                    "exchange_timestamp": t0 + 10_000,
                    "price": 101.0,
                    "amount": 1.0,
                    "buy_order_id": 10,
                    "sell_order_id": 2,
                    "side": "buy",
                }
            ]
        ).to_csv(tmp_path / "trades.csv", index=False)
        if record:
            (tmp_path / "meta.json").write_text(json.dumps(record))
        return orders

    @pytest.mark.parametrize(
        ("record", "stale_ids"),
        [({}, [10]), ({"source": "kraken", "trade_order": "venue"}, [])],
        ids=["receive", "venue"],
    )
    def test_audit_reads_the_order_from_the_capture(self, tmp_path, record, stale_ids):
        from ob_analytics import Pipeline

        orders = self._capture(tmp_path, record)
        result = Pipeline(source=BitstampSource()).run(orders)
        assert result.trades["exchange_timestamp"].notna().all()
        assert result.audit().stale_orders["id"].tolist() == stale_ids

    def test_offline_sources_order_by_receive_time(self):
        from ob_analytics.databento import DatabentoSource

        for source in (BitstampSource(), LobsterSource(), DatabentoSource()):
            assert trade_order_of(source) is TradeOrder.RECEIVE


@pytest.fixture(scope="module")
def bitstamp_sample_result(bundled_sample_result):
    """The bundled Bitstamp sample through the pipeline, once per module."""
    return bundled_sample_result


class TestStaleOrdersInSummary:
    def test_summary_names_the_worst(self):
        s = data_quality_summary(
            _book_with_stale_ask(), _through_trade(), feed_type=FeedType.DIFF_FEED
        )
        assert s.stale_orders["id"].tolist() == [2]
        check = next(c for c in s.checks if c.name == "stale_orders")
        assert not check.passed
        assert check.severity is Severity.WARNING
        assert s.ok  # a warning: reported, but it does not fail the run
        text = s.render()
        assert "stale resting orders  : 1 (worst: ask 2 at 101" in text
        assert "for 1.5 min" in text

    def test_crossing_note_stops_saying_not_a_bug(self):
        s = data_quality_summary(
            _book_with_stale_ask(), _through_trade(), feed_type=FeedType.DIFF_FEED
        )
        crossed = next(c for c in s.checks if c.name == "crossed_book")
        assert "not a bug" not in crossed.detail
        assert "stale resting order" in crossed.detail

    def test_clean_diff_feed_keeps_the_note(self):
        s = data_quality_summary(
            crossed_events(), _empty_trades(), feed_type=FeedType.DIFF_FEED
        )
        assert s.stale_orders.empty
        assert "not a bug" in s.render()
        assert "stale resting orders  : 0" in s.render()
        assert next(c for c in s.checks if c.name == "stale_orders").passed

    def test_to_dict_carries_the_orders(self):
        s = data_quality_summary(
            _book_with_stale_ask(), _through_trade(), feed_type=FeedType.DIFF_FEED
        )
        (payload,) = json.loads(json.dumps(s.to_dict()))["stale_orders"]
        assert payload["id"] == 2
        assert payload["direction"] == "ask"
        assert payload["touch_seconds"] == pytest.approx(90.0)

    def test_reports_a_uuid_order_id_as_written(self):
        """Independent Reserve's order ids are UUID strings (#311)."""
        uuids = {
            1: "0430e003-c35e-410e-85f5-f0bb5c40193b",
            2: "559c1dd2-e681-4efc-b49b-14a07c069de4",
            3: "6d1c2e90-592a-409c-a8d8-58b2d25e0b0b",
            4: "fee7094c-1921-44b7-8d8d-8b6e1cedb270",
        }
        events = _book_with_stale_ask()
        events["id"] = events["id"].map(uuids).astype(object)
        s = data_quality_summary(
            events, _through_trade(), feed_type=FeedType.MATCHED_BOOK
        )
        assert s.stale_orders["id"].tolist() == [uuids[2]]
        assert f"worst: ask {uuids[2]} at 101" in s.render()
        (payload,) = json.loads(json.dumps(s.to_dict()))["stale_orders"]
        assert payload["id"] == uuids[2]

    def test_an_integer_id_stays_a_plain_int(self):
        (stale,) = detect_stale_orders(
            _book_with_stale_ask(), _through_trade()
        ).itertuples(index=False)
        assert type(stale.id) is int

    def test_names_the_opening_snapshot_ask_on_the_bitstamp_sample(
        self, bitstamp_sample_result
    ):
        """The two orders the opening snapshot reported and the venue never
        mentioned again, and nothing else (#234)."""
        result = bitstamp_sample_result
        s = data_quality_summary(
            result.events,
            result.trades,
            feed_type=FeedType.DIFF_FEED,
            depth=result.depth,
            tick_size=result.config.tick_size,
        )
        assert s.stale_orders["id"].tolist() == [
            2002347646152704,
            2002347642003458,
        ]
        worst = s.stale_orders.iloc[0]
        assert (worst.direction, worst.price) == ("ask", pytest.approx(78333.0))
        # It holds the ask touch for about 27 minutes after the first trade
        # that printed above it.
        assert worst.touch_seconds == pytest.approx(1645.7, abs=1.0)
        assert "ask 2002347646152704 at 78,333 held the ask touch for 27.4 min" in (
            s.render()
        )

    def test_no_level_goes_below_zero_on_the_bitstamp_sample(
        self, bitstamp_sample_result
    ):
        result = bitstamp_sample_result
        s = data_quality_summary(
            result.events,
            result.trades,
            feed_type=FeedType.DIFF_FEED,
            depth=result.depth,
        )
        assert s.negative_level_rows == 0
        assert (result.depth["volume"] >= 0).all()

    def test_two_takers_are_matched_by_order_on_the_bitstamp_sample(
        self, bitstamp_sample_result
    ):
        """Trades 136 and 279 name instant orders bought by quote amount,
        whose rows never show the size they executed (#352)."""
        result = bitstamp_sample_result
        s = data_quality_summary(
            result.events,
            result.trades,
            feed_type=FeedType.DIFF_FEED,
            depth=result.depth,
        )
        assert s.unmatched_trades_pct == 0.0
        assert s.trades_matched_by_order == 2
        events = result.events
        for order in (2002354918830080, 2002351232385027):
            types = set(events.loc[events["id"] == order, "type"].astype(str))
            assert types == {"market"}

    def test_display_tables_give_the_same_report_on_the_bitstamp_sample(
        self, bitstamp_sample_result
    ):
        """Prices in the quote currency and sizes in the base asset, as
        ``display_result`` converts them, measure what the pipeline's own
        integer tables do."""
        from ob_analytics import display_result

        result = bitstamp_sample_result
        shown = display_result(result)
        expected = data_quality_summary(
            result.events,
            result.trades,
            feed_type=FeedType.DIFF_FEED,
            tick_size=result.config.tick_size,
        )
        got = data_quality_summary(
            shown.events, shown.trades, feed_type=FeedType.DIFF_FEED
        )
        assert got.crossed_pct == expected.crossed_pct
        assert got.crossed_episodes == expected.crossed_episodes
        pd.testing.assert_frame_equal(got.stale_orders, expected.stale_orders)
        pd.testing.assert_frame_equal(
            detect_stale_orders(shown.events, shown.trades),
            got.stale_orders,
        )

    def test_raw_tables_report_quote_prices_with_no_tick_on_the_bitstamp_sample(
        self, bitstamp_sample_result
    ):
        """#606: the pipeline's own tables carry their tick in ``attrs``, so
        neither function needs ``tick_size`` to report quote prices."""
        result = bitstamp_sample_result
        expected = data_quality_summary(
            result.events,
            result.trades,
            feed_type=FeedType.DIFF_FEED,
            tick_size=result.config.tick_size,
        )
        got = data_quality_summary(
            result.events, result.trades, feed_type=FeedType.DIFF_FEED
        )
        pd.testing.assert_frame_equal(got.stale_orders, expected.stale_orders)
        pd.testing.assert_frame_equal(
            detect_stale_orders(result.events, result.trades),
            expected.stale_orders,
        )
        assert expected.stale_orders.iloc[0].price == pytest.approx(78333.0)

    def test_a_displayed_result_audits_to_the_same_prices_on_the_bitstamp_sample(
        self, bitstamp_sample_result
    ):
        """The audit of display tables does not apply the tick a second time."""
        raw = bitstamp_sample_result.audit().stale_orders
        shown = bitstamp_sample_result.display().audit().stale_orders
        assert raw["price"].tolist() == pytest.approx(shown["price"].tolist())
        assert raw.iloc[0].price == pytest.approx(78333.0)


class TestPrepareDrawsTheGivenBook:
    def test_prepare_keeps_an_uncrossed_book_uncrossed(self):
        from ob_analytics.visualization import prepare

        faithful = prepare.book_snapshot(
            order_book(crossed_events(), uncross=False), level="L2"
        )
        display = prepare.book_snapshot(
            order_book(crossed_events(), uncross=True), level="L2"
        )
        # Faithful stays crossed; the uncrossed view does not.
        assert faithful["bids"]["price"].max() > faithful["asks"]["price"].min()
        if not display["bids"].empty and not display["asks"].empty:
            assert display["bids"]["price"].max() < display["asks"]["price"].min()


def _book(bids: list[float], asks: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.DataFrame({"price": bids}), pd.DataFrame({"price": asks})


def _crossing_later_events() -> pd.DataFrame:
    """A book at 100 / 101 until t=10, when a stale bid at 101.5 crosses it."""
    return _classified(
        [
            (1, 1, 0.0, 100.0, 2.0, "bid", "created", 0.0),
            (2, 2, 0.0, 99.0, 2.0, "bid", "created", 0.0),
            (3, 3, 0.0, 101.0, 2.0, "ask", "created", 0.0),
            (4, 4, 0.0, 102.0, 2.0, "ask", "created", 0.0),
            (5, 5, 10.0, 101.5, 1.0, "bid", "created", 0.0),
        ]
    )


def _crossing_later_replay() -> dict:
    """A faithful replay of :func:`_crossing_later_events`, one frame per 5s."""
    from ob_analytics.visualization import prepare

    return prepare.book_replay(
        events=_crossing_later_events(),
        level="L3",
        uncross=False,
        start_time=_BASE,
        end_time=_BASE + pd.Timedelta(seconds=20),
        interval="5s",
        price_levels=2,
    )


class TestCrossedBookHasNoMid:
    def test_book_mid_of_a_crossed_book_is_none(self):
        from ob_analytics.visualization._data import book_mid

        assert book_mid(*_book([100.0, 98.0], [99.0, 101.0])) is None

    def test_book_mid_of_a_locked_book_is_its_price(self):
        from ob_analytics.visualization._data import book_mid

        assert book_mid(*_book([100.0, 98.0], [100.0, 101.0])) == 100.0

    def test_book_mid_of_a_one_sided_book_is_none(self):
        from ob_analytics.visualization._data import book_mid

        assert book_mid(*_book([], [99.0, 101.0])) is None
        assert book_mid(*_book([100.0], [])) is None

    def test_book_mid_of_a_good_book(self):
        from ob_analytics.visualization._data import book_mid

        assert book_mid(*_book([98.0, 100.0], [102.0, 101.0])) == 100.5

    def test_faithful_replay_draws_no_mid_in_a_crossed_frame(self):
        from ob_analytics.visualization._data import book_mid

        data = _crossing_later_replay()
        mids = [book_mid(s["bids"], s["asks"]) for s in data["snapshots"]]
        # Frames at 0s and 5s show the 100 / 101 book; from 10s the bid at
        # 101.5 crosses it, and it is still inside the replay's range.
        assert all(s["bids"]["price"].max() == 101.5 for s in data["snapshots"][2:])
        assert mids == [100.5, 100.5, None, None, None]

    def test_faithful_replay_range_covers_the_crossed_touch(self):
        data = _crossing_later_replay()
        # The 100 / 101 frames add their mid, 100.5, with the second level of
        # each side 1.5 away.  The crossed frames add no mid: they add their
        # touch, 101 and 101.5, and the second level of each side is 1.0 and
        # 1.5 from it.  So the range runs from 100.5 - 1.5 to 101.5 + 1.5.
        # Taking the crossed frames' mid of 101.25 would give (99.25, 102.5).
        assert data["price_range"] == (99.0, 103.0)

    def test_faithful_replay_of_an_always_crossed_book_keeps_a_range(self):
        from ob_analytics.visualization import prepare
        from ob_analytics.visualization._data import book_mid

        # From t=10 the bid at 100 rests above the ask at 99, and a bid at 97
        # joins at t=60.  No frame has a mid.
        data = prepare.book_replay(
            events=crossed_events(),
            level="L3",
            uncross=False,
            start_time=_BASE + pd.Timedelta(seconds=10),
            end_time=_BASE + pd.Timedelta(seconds=70),
            interval="30s",
            price_levels=2,
        )
        assert [book_mid(s["bids"], s["asks"]) for s in data["snapshots"]] == [
            None,
            None,
            None,
        ]
        # The range covers the crossed touch, 99 to 100.  The median reach is
        # 0: the first two frames have one price level per side.
        assert data["price_range"] == (99.0, 100.0)
        for snapshot in data["snapshots"]:
            assert snapshot["bids"]["price"].max() == 100.0
            assert snapshot["asks"]["price"].min() == 99.0


def _resting_book_events(orders: list[tuple[int, float, int, str]]) -> pd.DataFrame:
    """Events frame of all-created resting-limit orders.

    Each order is ``(t_seconds, price, volume, direction)``.
    """
    rows = [
        (i + 1, i + 1, t, float(price), float(vol), direction, "created", 0.0)
        for i, (t, price, vol, direction) in enumerate(orders)
    ]
    ev = _canonical_events(rows)
    ev["type"] = pd.Categorical(
        ["resting-limit"] * len(rows),
        categories=[
            "unknown",
            "pre-existing",
            "cancelled-limit",
            "resting-limit",
            "market-limit",
            "market",
        ],
        ordered=True,
    )
    return ev


_orders = st.lists(
    st.tuples(
        st.integers(min_value=0, max_value=30),
        st.integers(min_value=95, max_value=105),
        st.integers(min_value=1, max_value=5),
        st.sampled_from(["bid", "ask"]),
    ),
    min_size=1,
    max_size=12,
)


class TestUncrossProperties:
    @settings(max_examples=200, deadline=None)
    @given(orders=_orders)
    def test_uncross_never_leaves_a_cross(self, orders):
        ev = _resting_book_events(orders)
        book = order_book(ev, uncross=True)
        bids, asks = book.bids, book.asks
        if not bids.empty and not asks.empty:
            assert bids["price"].max() < asks["price"].min()

    @settings(max_examples=200, deadline=None)
    @given(orders=_orders)
    def test_uncross_is_a_subset_of_faithful(self, orders):
        ev = _resting_book_events(orders)
        faithful = order_book(ev, uncross=False)
        display = order_book(ev, uncross=True)
        for side in ("bids", "asks"):
            assert set(getattr(display, side)["id"]) <= set(
                getattr(faithful, side)["id"]
            )

    @settings(max_examples=200, deadline=None)
    @given(orders=_orders)
    def test_uncross_is_idempotent_when_already_uncrossed(self, orders):
        ev = _resting_book_events(orders)
        faithful = order_book(ev, uncross=False)
        if faithful.bids.empty or faithful.asks.empty:
            return
        if faithful.bids["price"].max() < faithful.asks["price"].min():
            # An already-uncrossed book must be returned untouched.
            display = order_book(ev, uncross=True)
            assert faithful.bids.equals(display.bids)
            assert faithful.asks.equals(display.asks)


def _classified_toy() -> pd.DataFrame:
    return set_order_types(toy_events(), toy_trades())


def _audit_against_venue_book(directory) -> DataQualitySummary:
    """Run LOBSTER on *directory* and compare the rebuilt book with its file."""
    result = few.run(directory)
    return data_quality_summary(
        result.events,
        result.trades,
        feed_type=FeedType.MATCHED_BOOK,
        depth=result.depth,
        tick_size=result.config.tick_size,
        venue_book=LobsterSource().venue_book(directory, result.config),
    )


def _change_orderbook_row(directory, row: int, new: str) -> None:
    """Replace row *row* (1-based) of the orderbook file in *directory*."""
    (path,) = directory.glob("*_orderbook_*.csv")
    lines = path.read_text().splitlines()
    lines[row - 1] = new
    path.write_text("\n".join(lines) + "\n")


class TestVenueBook:
    """``venue_book`` compares the book rebuilt from the messages with the
    book the venue states after every message: LOBSTER's orderbook file."""

    def test_the_lobster_sample_matches_its_orderbook_file(self, lobster_day_dir):
        s = _audit_against_venue_book(lobster_day_dir)

        assert s.venue_book_price_levels == 1
        assert s.venue_book_rows == 5
        assert s.venue_book_differing_rows == 0
        assert s.venue_book_first_difference is None
        check = next(c for c in s.checks if c.name == "venue_book")
        assert check.passed
        assert not check.skipped
        assert "rebuilt book matches the venue's book in all 5 row(s)" in s.render()

    def test_one_changed_level_fails_the_check(self, lobster_day_dir):
        # Row 3 is the book after the first trade: bid 100 @ 100.00 becomes 90.
        _change_orderbook_row(lobster_day_dir, 3, "1010000,160,1000000,90")

        s = _audit_against_venue_book(lobster_day_dir)

        assert s.venue_book_rows == 5
        assert s.venue_book_differing_rows == 1
        assert s.venue_book_differing_pct == pytest.approx(20.0)
        assert s.to_dict()["venue_book_differing_pct"] == pytest.approx(20.0)
        first = s.venue_book_first_difference
        assert first is not None
        assert (first.message_row, first.direction, first.price_level) == (3, "bid", 1)
        assert (first.price, first.volume) == (100.0, 100)
        assert (first.venue_price, first.venue_volume) == (100.0, 90)
        check = next(c for c in s.warnings if c.name == "venue_book")
        assert "1 of 5 row(s) (20.00%)" in check.detail
        assert (
            "after message row 3: bid price level 1 is 100 lot(s) at 100"
            in check.detail
        )
        # The depth table, read from the file, is not at fault: a warning.
        assert s.ok

    def test_a_changed_price_is_found_too(self, lobster_day_dir):
        # The ask of row 2 moves from 101.00 to 101.01.
        _change_orderbook_row(lobster_day_dir, 2, "1010100,200,1000000,100")

        s = _audit_against_venue_book(lobster_day_dir)

        first = s.venue_book_first_difference
        assert first is not None
        assert (first.message_row, first.direction) == (2, "ask")
        assert (first.price, first.venue_price) == (101.0, 101.01)

    def test_rows_are_matched_by_message_row(self, tmp_path):
        # A cross trade (type 6) and a halt (type 7) have orderbook rows but
        # no events: matched by position, every later event would differ.
        messages = (
            "34200.0,1,1,100,1000000,1\n"
            "34201.0,6,0,50,1005000,-1\n"
            "34202.0,1,2,200,1010000,-1\n"
            "34202.5,7,0,0,-1,-1\n"
            "34203.0,3,1,100,1000000,1\n"
        )
        orderbook = (
            "9999999999,0,1000000,100\n"
            "9999999999,0,1000000,100\n"
            "1010000,200,1000000,100\n"
            "1010000,200,1000000,100\n"
            "1010000,200,-9999999999,0\n"
        )
        directory = few.write_files(tmp_path, messages, orderbook)

        s = _audit_against_venue_book(directory)

        assert s.venue_book_rows == 3
        assert s.venue_book_differing_rows == 0

    def test_an_order_cancelled_outside_the_levels_is_found(self, tmp_path):
        files = few.write_files(tmp_path, few.CROSSING_MESSAGES, few.CROSSING_ORDERBOOK)
        with pytest.warns(UserWarning, match="crossed"):
            s = _audit_against_venue_book(files)

        # After message 4 the file's best ask is 102.00, which the messages
        # never named; the rebuilt book still holds the cancelled ask A.
        first = s.venue_book_first_difference
        assert first is not None
        assert (first.message_row, first.direction, first.price_level) == (4, "ask", 1)
        assert (first.price, first.venue_price) == (101.0, 102.0)
        assert s.venue_book_differing_rows == 3

    def test_without_a_venue_book_the_check_is_skipped(self):
        s = data_quality_summary(crossed_events(), _empty_trades())

        check = next(c for c in s.checks if c.name == "venue_book")
        assert check.skipped
        assert not check.passed
        assert check.severity is Severity.INFO
        assert "no venue book to compare with" in check.detail
        assert check not in s.warnings + s.errors
        assert s.venue_book_price_levels == 0
        assert s.to_dict()["venue_book_first_difference"] is None
        assert "venue book            : not checked" in s.render()

    def test_a_price_level_run_skips_it(self, lobster_day_dir):
        result = few.run(lobster_day_dir)
        s = data_quality_summary(
            empty_events().assign(type=pd.Series(dtype=object)),
            _empty_trades(),
            feed_type=FeedType.PRICE_LEVELS,
            depth=result.depth,
            venue_book=LobsterSource().venue_book(lobster_day_dir, result.config),
        )

        check = next(c for c in s.checks if c.name == "venue_book")
        assert check.skipped
        assert "no per-order events" in check.detail

    def test_a_folder_without_an_orderbook_file_has_no_venue_book(self, tmp_path):
        directory = few.write_files(tmp_path, few.CLEAN_MESSAGES, None)

        assert LobsterSource().venue_book(directory, few.run(directory).config) is None

    def test_events_without_their_message_row_are_refused(self, lobster_day_dir):
        result = few.run(lobster_day_dir)
        book = LobsterSource().venue_book(lobster_day_dir, result.config)

        with pytest.raises(ConfigError, match="original_number"):
            data_quality_summary(
                result.events.drop(columns="original_number"),
                result.trades,
                depth=result.depth,
                venue_book=book,
            )

    def test_the_json_names_the_first_difference(self, lobster_day_dir):
        _change_orderbook_row(lobster_day_dir, 3, "1010000,160,1000000,90")

        payload = json.loads(
            json.dumps(_audit_against_venue_book(lobster_day_dir).to_dict())
        )

        assert payload["venue_book_rows"] == 5
        assert payload["venue_book_differing_rows"] == 1
        assert payload["venue_book_first_difference"] == {
            "message_row": 3,
            "direction": "bid",
            "price_level": 1,
            "price": 100.0,
            "volume": 100,
            "venue_price": 100.0,
            "venue_volume": 90,
        }
