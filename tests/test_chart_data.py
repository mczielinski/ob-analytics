"""Tests for ob_analytics._chart_data – backend-agnostic data preparation."""

import numpy as np
import pandas as pd
import pytest

from ob_analytics.book import BookSnapshot
from ob_analytics.flow_toxicity import KyleLambdaResult, VpinResult
from ob_analytics.visualization import prepare
from ob_analytics.visualization._data import (
    _default_start_end,
    _price_axis_breaks,
    normalized_marker_areas,
)


class TestDefaultStartEnd:
    def test_fills_none_from_df(self, plot_trades: pd.DataFrame) -> None:
        start, end = _default_start_end(plot_trades, None, None)
        assert start == plot_trades["timestamp"].min()
        assert end == plot_trades["timestamp"].max()

    def test_preserves_explicit_values(self, plot_trades: pd.DataFrame) -> None:
        explicit_start = pd.Timestamp("2015-05-01 00:00:00")
        explicit_end = pd.Timestamp("2015-05-01 02:00:00")
        start, end = _default_start_end(plot_trades, explicit_start, explicit_end)
        assert start == explicit_start
        assert end == explicit_end


class TestNormalizedMarkerAreas:
    def test_empty_input_returns_empty(self) -> None:
        out = normalized_marker_areas(np.array([]))
        assert out.shape == (0,)

    def test_bounded_within_lo_hi(self) -> None:
        vols = np.array([0.0, 1.0, 5.0, 50.0, 1000.0])
        out = normalized_marker_areas(vols, lo=10.0, hi=120.0)
        assert out.min() >= 10.0
        assert out.max() <= 120.0

    def test_zero_maps_to_lo(self) -> None:
        out = normalized_marker_areas(np.array([0.0, 100.0]), lo=8.0, hi=90.0)
        assert out[0] == pytest.approx(8.0)

    def test_saturates_above_reference(self) -> None:
        # Values at/above the reference quantile clamp to ``hi``.
        vols = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
        out = normalized_marker_areas(vols, lo=10.0, hi=120.0, ref_quantile=0.8)
        assert out[-1] == pytest.approx(120.0)

    def test_degenerate_all_zero_returns_lo(self) -> None:
        out = normalized_marker_areas(np.zeros(5), lo=12.0, hi=180.0)
        assert np.all(out == 12.0)

    def test_monotonic_in_volume(self) -> None:
        vols = np.array([1.0, 2.0, 4.0, 8.0])
        out = normalized_marker_areas(vols)
        assert np.all(np.diff(out) >= 0)


class TestPriceAxisBreaks:
    def test_positive_range(self) -> None:
        step, breaks = _price_axis_breaks(236.0, 237.0)
        assert step > 0
        assert len(breaks) > 0

    def test_zero_range(self) -> None:
        step, breaks = _price_axis_breaks(236.0, 236.0)
        assert step == 1.0
        assert len(breaks) == 1


class TestPrepareTimeSeries:
    def test_returns_dict(self) -> None:
        ts = pd.Series(pd.date_range("2015-01-01", periods=5, freq="s"))
        vals = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        data = prepare.time_series(ts, vals, title="test", y_label="val")
        assert isinstance(data, dict)
        assert "df" in data
        assert data["title"] == "test"
        assert len(data["df"]) == 5

    def test_filters_by_time(self) -> None:
        ts = pd.Series(pd.date_range("2015-01-01", periods=10, freq="s"))
        vals = pd.Series(range(10), dtype=float)
        start = ts.iloc[3]
        end = ts.iloc[7]
        data = prepare.time_series(ts, vals, start_time=start, end_time=end)
        assert len(data["df"]) == 5  # indices 3..7

    def test_length_mismatch_raises(self) -> None:
        ts = pd.Series(pd.date_range("2015-01-01", periods=5, freq="s"))
        vals = pd.Series([1.0, 2.0])
        with pytest.raises(ValueError, match="Length"):
            prepare.time_series(ts, vals)


class TestPrepareTrades:
    def test_returns_dict_with_required_keys(self, plot_trades: pd.DataFrame) -> None:
        data = prepare.trade_tape(plot_trades, level="L2")
        assert "filtered_trades" in data
        assert "y_breaks" in data
        assert len(data["filtered_trades"]) == 5

    def test_filters_by_time(self, plot_trades: pd.DataFrame) -> None:
        start = plot_trades["timestamp"].iloc[1]
        end = plot_trades["timestamp"].iloc[3]
        data = prepare.trade_tape(
            plot_trades, start_time=start, end_time=end, level="L2"
        )
        assert len(data["filtered_trades"]) == 3


class TestPrepareEventMap:
    def test_counts_the_changes_per_cell(self, plot_churn_depth: pd.DataFrame) -> None:
        data = prepare.order_activity(
            plot_churn_depth, level="L2", time_bins=4, price_bins=3
        )
        assert data["counts"].shape == (3, 4)
        assert len(data["time_edges"]) == 5 and len(data["price_edges"]) == 4
        assert np.nansum(data["counts"]) == data["n_changes"] > 0
        assert data["count_range"][1] == np.nanmax(data["counts"])
        assert not data["too_few"]

    def test_no_change_says_so(self, plot_churn_depth: pd.DataFrame) -> None:
        data = prepare.order_activity(
            plot_churn_depth, level="L2", price_from=1e9, price_to=2e9
        )
        assert data["counts"] is None
        assert data["too_few"].startswith("No changes to draw.")


class TestPriceLevelChanges:
    """The L2 order activity reads the depth table, not per-order events (#492)."""

    @staticmethod
    def _depth(rows):
        t0 = pd.Timestamp("2026-01-01", tz="UTC")
        return pd.DataFrame(
            [(t0 + pd.Timedelta(seconds=s), p, v, d) for s, p, v, d in rows],
            columns=["timestamp", "price", "volume", "direction"],
        )

    def test_each_change_is_the_size_added_or_removed(self) -> None:
        from ob_analytics.depth import price_level_changes

        depth = self._depth(
            [
                (0, 10.0, 5.0, "bid"),  # the opening book: not a change
                (0, 11.0, 4.0, "ask"),
                (1, 10.0, 8.0, "bid"),  # +3
                (2, 11.0, 1.0, "ask"),  # -3
                (3, 10.0, 8.0, "bid"),  # no change: left out
                (4, 12.0, 2.0, "ask"),  # a new level: +2
                (5, 10.0, 0.0, "bid"),  # the level empties: -8
            ]
        )
        changes = price_level_changes(depth)
        assert changes[["price", "volume", "action"]].values.tolist() == [
            [10.0, 3.0, "created"],
            [11.0, 3.0, "deleted"],
            [12.0, 2.0, "created"],
            [10.0, 8.0, "deleted"],
        ]

    def test_the_same_price_on_both_sides_is_two_levels(self) -> None:
        from ob_analytics.depth import price_level_changes

        depth = self._depth(
            [(0, 10.0, 5.0, "bid"), (1, 10.0, 2.0, "ask"), (2, 10.0, 1.0, "bid")]
        )
        changes = price_level_changes(depth)
        assert changes[["direction", "volume", "action"]].values.tolist() == [
            ["ask", 2.0, "created"],
            ["bid", 4.0, "deleted"],
        ]

    def test_an_empty_depth_table_has_no_changes(self) -> None:
        from ob_analytics.depth import price_level_changes

        changes = price_level_changes(self._depth([]))
        assert changes.empty
        assert list(changes.columns) == [
            "timestamp",
            "price",
            "volume",
            "direction",
            "action",
        ]


class TestPrepareCancellationsL3:
    def test_returns_sided_frames(
        self, sample_cancellation_events: pd.DataFrame
    ) -> None:
        data = prepare.cancellations(sample_cancellation_events, level="L3")
        assert {"bids", "asks"} <= set(data)
        for side in (data["bids"], data["asks"]):
            assert isinstance(side, pd.DataFrame)
            assert {"age_s", "distance_from_touch"} <= set(side.columns)

    def test_density_counts_every_order_on_one_grid(
        self, sample_cancellation_events: pd.DataFrame
    ) -> None:
        # Both backends draw these counts, so neither bins the orders itself.
        data = prepare.cancellations(sample_cancellation_events, level="L3", bins=12)
        rows, columns = len(data["distance_edges"]) - 1, len(data["age_edges"]) - 1
        assert columns <= 12 + 2
        for side, counts in (
            (data["bids"], "bid_counts"),
            (data["asks"], "ask_counts"),
        ):
            assert data[counts].shape == (rows, columns)
            assert np.nansum(data[counts]) == len(side)
        assert np.nansum(data["counts"]) == len(data["bids"]) + len(data["asks"])
        # The colours span the combined grid too, which one axes draws.
        assert data["count_range"] == (1.0, np.nanmax(data["counts"]))

    def test_age_and_distance_floored_for_log(
        self, sample_cancellation_events: pd.DataFrame
    ) -> None:
        data = prepare.cancellations(sample_cancellation_events, level="L3")
        both = pd.concat([data["bids"], data["asks"]])
        assert not both.empty
        assert (both["age_s"] >= 1e-3).all()
        assert (both["distance_from_touch"] >= 0.05).all()

    def test_drops_unmatched_and_uncreated(
        self, sample_cancellation_events: pd.DataFrame
    ) -> None:
        # A deleted order whose creation we never saw has no distance_bps and
        # must be dropped (the inner merge + dropna handles it).
        extra = sample_cancellation_events.copy()
        orphan = extra.iloc[[1]].copy()  # a 'deleted' row...
        orphan["id"] = 999  # ...with no matching 'created'
        extra = pd.concat([extra, orphan], ignore_index=True)
        data = prepare.cancellations(extra, level="L3")
        both = pd.concat([data["bids"], data["asks"]])
        assert (both["age_s"].notna()).all()
        assert 999 not in both["id"].to_numpy()

    def test_window_keeps_orders_cancelled_inside_it(
        self, sample_cancellation_events: pd.DataFrame
    ) -> None:
        events = sample_cancellation_events
        deleted = events[events["action"] == "deleted"]
        start = events["timestamp"].min() + pd.Timedelta(seconds=5)
        end = deleted["timestamp"].max()
        data = prepare.cancellations(events, level="L3", start_time=start, end_time=end)
        both = pd.concat([data["bids"], data["asks"]])
        expected = deleted.loc[deleted["timestamp"] >= start, "id"]
        # Orders placed before the window but cancelled in it are kept.
        assert sorted(both["id"]) == sorted(expected)

    def test_drops_an_order_cancelled_before_it_was_placed(
        self, sample_cancellation_events: pd.DataFrame
    ) -> None:
        events = sample_cancellation_events.copy()
        # A clock error puts order 1's delete a minute before its creation.
        late = (events["id"] == 1) & (events["action"] == "deleted")
        events.loc[late, "timestamp"] -= pd.Timedelta(minutes=1)
        data = prepare.cancellations(
            events,
            level="L3",
            start_time=events["timestamp"].min(),
            end_time=events["timestamp"].max(),
        )
        both = pd.concat([data["bids"], data["asks"]])
        assert 1 not in both["id"].to_numpy()
        assert len(both) == 7


class TestPrepareOrderActivityL3:
    def test_returns_fate_frames(
        self, sample_order_lifecycle_events: pd.DataFrame
    ) -> None:
        data = prepare.order_activity(sample_order_lifecycle_events, level="L3")
        assert set(data) == {
            "filled",
            "cancelled",
            "resting",
            "price_by",
            "price_ticks",
            "y_range",
            "shown_of",
            "thinned",
            "show_markers",
            "iceberg_lines",
            "iceberg_chains",
            "iceberg_refills",
            "hidden_trades",
        }
        for fate in (data["filled"], data["cancelled"], data["resting"]):
            assert isinstance(fate, pd.DataFrame)
            assert {"start_ts", "end_ts", "price", "linewidth"} <= set(fate.columns)
        assert not data["filled"].empty
        assert not data["cancelled"].empty
        assert not data["resting"].empty

    def test_spans_split_by_outcome(
        self, sample_order_lifecycle_events: pd.DataFrame
    ) -> None:
        data = prepare.order_activity(sample_order_lifecycle_events, level="L3")
        assert (data["cancelled"]["outcome"] == "cancelled").all()
        assert data["filled"]["outcome"].isin(["filled", "partial"]).all()
        assert (data["resting"]["outcome"] == "resting").all()
        # One span per surviving order id, never per raw event.
        for fate in (data["filled"], data["cancelled"], data["resting"]):
            assert fate["id"].is_unique

    def test_cancelled_span_ends_at_delete(
        self, sample_order_lifecycle_events: pd.DataFrame
    ) -> None:
        data = prepare.order_activity(sample_order_lifecycle_events, level="L3")
        cancelled = data["cancelled"]
        # Each cancelled order ran 3s from create to delete (< the window), so
        # its span must terminate before the window end.
        assert (cancelled["end_ts"] > cancelled["start_ts"]).all()
        assert (
            cancelled["end_ts"] < sample_order_lifecycle_events["timestamp"].max()
        ).all()

    def test_forever_resting_span_extends_to_end(
        self, sample_order_lifecycle_events: pd.DataFrame
    ) -> None:
        # The created-only order (id 300) never terminates, so its span runs to
        # the window end rather than collapsing to its single event.
        end_time = sample_order_lifecycle_events["timestamp"].max()
        data = prepare.order_activity(sample_order_lifecycle_events, level="L3")
        forever = data["resting"].set_index("id").loc[300]
        assert forever["end_ts"] == end_time
        assert forever["end_ts"] > forever["start_ts"]

    def test_of_copies_on_the_same_spots_the_largest_is_kept(
        self, sample_order_lifecycle_events: pd.DataFrame
    ) -> None:
        events = sample_order_lifecycle_events
        copies = pd.concat(
            [
                events.assign(id=events["id"] + 1000 * k, volume=events["volume"] + k)
                for k in range(5)
            ],
            ignore_index=True,
        )
        data = prepare.order_activity(
            copies, time_bins=1, price_from=0.0, price_to=1e9, level="L3"
        )
        assert data["thinned"] is not None
        assert data["shown_of"] == (7, 35)
        assert "7 of 35 orders" in data["thinned"].note
        for fate in ("filled", "cancelled", "resting"):
            assert (data[fate]["id"] // 1000 == 4).all()

    def test_linewidth_encodes_size(
        self, sample_order_lifecycle_events: pd.DataFrame
    ) -> None:
        data = prepare.order_activity(sample_order_lifecycle_events, level="L3")
        allspans = pd.concat(
            [data["filled"], data["cancelled"], data["resting"]], ignore_index=True
        )
        assert allspans["linewidth"].min() >= 0.5
        assert allspans["linewidth"].max() <= 4.5 + 1e-9
        # The largest order draws the widest line.
        widest = allspans.loc[allspans["volume"].idxmax(), "linewidth"]
        assert widest == allspans["linewidth"].max()


class TestPrepareLiquidityAtTouch:
    def test_returns_paired_series(self, plot_depth_summary: pd.DataFrame) -> None:
        data = prepare.liquidity_at_touch(plot_depth_summary, level="L2")
        assert set(data) == {
            "rug",
            "timestamp",
            "bid_vol",
            "ask_vol",
            "thinned",
            "notice",
            "y_range",
            "y_ticks",
            "y_tick_text",
        }
        assert len(data["timestamp"]) == len(plot_depth_summary)
        assert len(data["bid_vol"]) == len(data["ask_vol"]) == len(data["timestamp"])

    def test_rug_none_without_events(self, plot_depth_summary: pd.DataFrame) -> None:
        data = prepare.liquidity_at_touch(plot_depth_summary, level="L2")
        assert data["rug"] is None

    def test_rug_classes_from_events(
        self, plot_depth_summary: pd.DataFrame, plot_events: pd.DataFrame
    ) -> None:
        data = prepare.liquidity_at_touch(
            plot_depth_summary, events=plot_events, level="L2"
        )
        rug = data["rug"]
        assert set(rug) == {"created", "cancelled", "filled"}
        # The fixture alternates created/deleted, so both rows are populated.
        assert len(rug["created"]) > 0
        assert len(rug["cancelled"]) > 0
        # No fill column in the fixture -> nothing in the filled row.
        assert len(rug["filled"]) == 0

    def test_sizes_are_the_summary_sizes(
        self, plot_depth_summary: pd.DataFrame
    ) -> None:
        # Issue #487: the series is drawn in the instrument's units, unscaled.
        data = prepare.liquidity_at_touch(plot_depth_summary, level="L2")
        assert np.array_equal(
            data["bid_vol"].to_numpy(), plot_depth_summary["best_bid_vol"].to_numpy()
        )
        assert np.array_equal(
            data["ask_vol"].to_numpy(), plot_depth_summary["best_ask_vol"].to_numpy()
        )

    def test_window_filters_by_time(self, plot_depth_summary: pd.DataFrame) -> None:
        mid = plot_depth_summary["timestamp"].iloc[15]
        data = prepare.liquidity_at_touch(
            plot_depth_summary, start_time=mid, level="L2"
        )
        assert (data["timestamp"] >= mid).all()


class TestPrepareOrderOutcomeL3:
    # The fixture has five ended orders (ids 1, 5, 6 filled; 2 partial; 3
    # cancelled) and one still resting (id 4), placed at -3 to +3 bps.

    def test_too_few_orders_says_so(
        self, sample_executed_orders: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        events, _trades = sample_executed_orders
        data = prepare.order_outcome(events)
        assert data["bins"] is None
        assert "Too few orders" in data["too_few"]

    def test_counts_each_ended_order_once(
        self, sample_executed_orders: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        events, _trades = sample_executed_orders
        data = prepare.order_outcome(events, min_bin_orders=1, distance_bins=[0.0])
        bins = data["bins"]
        assert not data["too_few"]
        # The resting order (id 4) is left out.
        assert bins["n_orders"].sum() == 5
        assert bins["n_filled"].sum() == 3
        assert bins["n_partial"].sum() == 1
        assert bins["n_cancelled"].sum() == 1
        assert list(bins["label"]) == ["< 0", "\u2265 0"]
        # Above the touch: ids 1, 3 and 5, of which 1 and 5 filled.
        above = bins.iloc[1]
        assert above["n_orders"] == 3
        assert above["filled_pct"] == pytest.approx(200 / 3)
        assert data["touch_at"] == 0.5

    def test_thin_bins_are_marked(
        self, sample_executed_orders: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        events, _trades = sample_executed_orders
        data = prepare.order_outcome(events, min_bin_orders=3, distance_bins=[0.0])
        # Two orders below the touch, three above.
        assert list(data["bins"]["thin"]) == [True, False]
        assert "fewer than 3 orders" in data["notice"]

    def test_drops_non_finite_distance(
        self, sample_executed_orders: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        # A near-zero touch reference can yield an inf placement distance; it
        # has no bin.
        events, _ = sample_executed_orders
        events = events.copy()
        events.loc[events["id"] == 1, "aggressiveness_bps"] = np.inf
        data = prepare.order_outcome(events, min_bin_orders=1)
        assert data["bins"]["n_orders"].sum() == 4


class TestPrepareTradeTapeL3:
    def test_returns_sided_frames(
        self, sample_executed_orders: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        events, trades = sample_executed_orders
        data = prepare.trade_tape(
            events, trades, price_from=0.0, price_to=1e9, level="L3"
        )
        assert set(data) == {
            "buys",
            "sells",
            "lolli_buys",
            "lolli_sells",
            "mid_line",
            "dense",
            "y_range",
            "size_key",
            "mid_label",
            "thinned",
        }
        for side in (data["buys"], data["sells"]):
            assert {"created_ts", "timestamp", "price", "marker_area", "mid"} <= set(
                side.columns
            )

    def test_maker_bars_precede_executions(
        self, sample_executed_orders: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        events, trades = sample_executed_orders
        data = prepare.trade_tape(
            events, trades, price_from=0.0, price_to=1e9, level="L3"
        )
        both = pd.concat([data["buys"], data["sells"]])
        # Each maker order was created before the trade that consumed it.
        assert (both["created_ts"] <= both["timestamp"]).all()

    def test_split_by_aggressor_side(
        self, sample_executed_orders: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        events, trades = sample_executed_orders
        data = prepare.trade_tape(
            events, trades, price_from=0.0, price_to=1e9, level="L3"
        )
        # T2 (buy) -> maker id 2; T1+T4 (sell) -> maker ids 1, 6. The un-tracked
        # maker in T3 (sentinel event) is dropped by the inner merge.
        assert set(data["buys"]["id"]) == {2}
        assert set(data["sells"]["id"]) == {1, 6}

    def test_y_range_spans_prices(
        self, sample_executed_orders: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        events, trades = sample_executed_orders
        data = prepare.trade_tape(
            events, trades, price_from=0.0, price_to=1e9, level="L3"
        )
        lo, hi = data["y_range"]
        assert lo <= hi


class TestPrepareBookSnapshot:
    def test_returns_book_sides(self, plot_order_book: BookSnapshot) -> None:
        data = prepare.book_snapshot(plot_order_book, level="L2")
        assert "bids" in data
        assert "asks" in data
        assert "timestamp" in data
        assert data["per_order"] is False
        for side in (data["bids"], data["asks"]):
            assert isinstance(side, pd.DataFrame)
            assert {"price", "volume", "liquidity", "seg_lo", "seg_hi"} <= set(
                side.columns
            )

    def test_sizes_are_not_rescaled(self, plot_order_book: BookSnapshot) -> None:
        # Issue #487: the bars carry the book's own sizes, with no hidden factor.
        data = prepare.book_snapshot(plot_order_book, level="L2")
        assert data["asks"]["volume"].tolist() == [150, 250]
        assert data["asks"]["liquidity"].tolist() == [150, 400]
        assert "volume_scale" not in data

    def test_aggregate_zeroes_segment_floor(
        self, plot_order_book: BookSnapshot
    ) -> None:
        # L2 bars sit on the axis: each level is one segment from 0.
        data = prepare.book_snapshot(plot_order_book, level="L2")
        assert (data["bids"]["seg_lo"] == 0).all()
        assert (data["asks"]["seg_lo"] == 0).all()

    def test_per_order_stacks_within_level(self) -> None:
        # Two orders at one price stack: seg_lo of the second == seg_hi of first.
        book = BookSnapshot(
            timestamp=pd.Timestamp(1430445600, unit="s"),
            bids=pd.DataFrame(
                [[236.0, 100, 100], [236.0, 50, 150]],
                columns=["price", "volume", "liquidity"],
            ),
            asks=pd.DataFrame(
                np.empty((0, 3)), columns=["price", "volume", "liquidity"]
            ),
        )
        data = prepare.book_snapshot(book, level="L3")
        bids = data["bids"]
        assert data["per_order"] is True
        assert len(bids) == 2
        assert bids["seg_lo"].tolist() == [0.0, 100.0]
        assert bids["seg_hi"].tolist() == [100.0, 150.0]


class TestPrepareVolumePercentiles:
    def test_returns_cumsum_data(self, plot_depth_summary: pd.DataFrame) -> None:
        data = prepare.depth_bands(plot_depth_summary)
        assert "asks_cumsum" in data
        assert "bids_cumsum_neg" in data
        assert "colors_dict" in data
        assert "legend_entries" in data
        assert len(data["asks_cols"]) == 20
        assert len(data["bids_cols"]) == 20

    def test_empty_window_keeps_the_bin_columns(
        self, plot_depth_summary: pd.DataFrame
    ) -> None:
        # A window before the data: pivoting the empty frame used to drop the
        # bin columns, so selecting them raised KeyError.
        t0 = plot_depth_summary["timestamp"].min()
        data = prepare.depth_bands(
            plot_depth_summary,
            start_time=t0 - pd.Timedelta(hours=2),
            end_time=t0 - pd.Timedelta(hours=1),
        )
        assert data["asks_cumsum"].empty
        assert data["bids_cumsum_neg"].empty
        assert data["asks_cumsum"].columns.tolist() == data["asks_cols"]
        assert len(data["asks_cols"]) == 20

    def test_palette_is_sequential_luminance(self) -> None:
        from ob_analytics.visualization._data import _depth_band_palette

        for n in (2, 10, 20, 40):
            pal = np.array([c[:3] for c in _depth_band_palette(n)])
            lum = pal @ np.array([0.2126, 0.7152, 0.0722])
            diffs = np.diff(lum)
            # Monotonic luminance => ordered ramp, not a rainbow (jet zig-zags).
            assert np.all(diffs < 0) or np.all(diffs > 0)

    def test_any_depth_bps_configuration_works(self) -> None:
        # Regression: the prepare hardcoded 25-500bps columns and raised
        # KeyError for any other depth_bps/depth_bins (the documented
        # PipelineConfig(depth_bps=50) example broke the face).
        ts = pd.date_range("2024-01-01", periods=10, freq="s")
        cols: dict = {"timestamp": ts}
        for b in range(50, 1001, 50):  # depth_bps=50, depth_bins=20
            cols[f"bid_vol{b}bps"] = np.ones(10)
            cols[f"ask_vol{b}bps"] = np.ones(10)
        data = prepare.depth_bands(pd.DataFrame(cols))
        assert len(data["asks_cols"]) == 20
        assert len(data["colors_dict"]) == 40
        # The legend lists five bands a side, from the farthest ask band to
        # the farthest bid band.
        assert len(data["legend_entries"]) == 10
        assert data["legend_entries"][0][0] == "ask, 950–1000 bps"

    def test_ramp_is_dark_at_touch(self) -> None:
        # Importance ↦ salience: the near-touch band (index 0) is the
        # darkest and fades outward to the far-depth band.
        from ob_analytics.visualization._data import _depth_band_palette

        w = np.array([0.2126, 0.7152, 0.0722])
        lum = np.array([c[:3] for c in _depth_band_palette(10, hue="blue")]) @ w
        assert lum[0] < lum[-1]

    def test_two_hue_families_share_luminance(self) -> None:
        # Bids (blue) and asks (orange) share a luminance ramp so they
        # stay distinguishable in grayscale, but differ in hue in colour.
        from ob_analytics.visualization._data import _depth_band_palette

        w = np.array([0.2126, 0.7152, 0.0722])
        blue = np.array([c[:3] for c in _depth_band_palette(10, "blue")]) @ w
        orange = np.array([c[:3] for c in _depth_band_palette(10, "orange")]) @ w
        assert np.allclose(blue, orange, atol=0.08)  # grayscale-equivalent
        b0 = _depth_band_palette(2, "blue")[0]
        o0 = _depth_band_palette(2, "orange")[0]
        assert b0[2] > o0[2]  # blue family is bluer
        assert o0[0] > b0[0]  # orange family is redder


class TestPrepareEventsHistogram:
    def test_returns_filtered_events(self, plot_events: pd.DataFrame) -> None:
        data = prepare.events_histogram(plot_events, val="price")
        assert "events" in data
        assert data["val"] == "price"

    def test_invalid_val_raises(self, plot_events: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="val must be"):
            prepare.events_histogram(plot_events, val="invalid")

    def test_clips_price_to_focus_window(self, plot_events: pd.DataFrame) -> None:
        # The price face was a single 1px spike because q01-q99 of a heavy-tailed
        # book still spans far-from-touch cancelled orders.  A caller-supplied
        # focus window must clip the events to the near-touch band.
        data = prepare.events_histogram(
            plot_events, val="price", price_from=236.4, price_to=236.7
        )
        prices = data["events"]["price"]
        assert prices.min() >= 236.4
        assert prices.max() <= 236.7
        assert len(prices) < len(plot_events)  # outliers were clipped


def _fit(table: pd.DataFrame) -> VpinResult:
    """A :func:`vpin` result holding *table*, with a given bucket size."""
    return VpinResult(
        table=table, bucket_volume=1.0, bucket_volume_rule="given", n_buckets=50
    )


class TestPrepareVpin:
    def test_returns_vpin_data(self) -> None:
        ts = pd.date_range("2015-01-01", periods=5, freq="min")
        vpin_df = pd.DataFrame(
            {
                "timestamp_start": ts - pd.Timedelta("50s"),
                "timestamp_end": ts,
                "vpin": [0.3, 0.5, 0.7, 0.4, 0.6],
                "vpin_avg": [0.3, 0.4, 0.5, 0.45, 0.5],
            }
        )
        data = prepare.vpin(_fit(vpin_df), threshold=0.7)
        assert data["threshold"] == 0.7
        assert data["threshold_label"] == "Alert level 0.7 (rule of thumb)"
        assert len(data["vpin_df"]) == 5


class TestPrepareTradeImbalance:
    def test_leaves_colours_to_the_renderer(self) -> None:
        ts = pd.date_range("2015-01-01", periods=5, freq="min")
        imbalance_df = pd.DataFrame(
            {
                "timestamp": ts,
                "trade_imbalance": [0.3, -0.5, 0.7, -0.4, 0.6],
            }
        )
        data = prepare.trade_imbalance(imbalance_df)
        # Bar colours come from the theme's palette at render time.
        assert "colors" not in data
        assert data["imbalance_df"] is imbalance_df


class TestPrepareTradeImbalanceByWindow:
    @staticmethod
    def _trades() -> pd.DataFrame:
        ts = pd.Timestamp("2015-05-01 01:00:00")
        n = 120  # 10 minutes at 5s spacing
        rng = np.random.default_rng(0)
        return pd.DataFrame(
            {
                "timestamp": [ts + pd.Timedelta(seconds=5 * i) for i in range(n)],
                "price": 236.0 + rng.normal(0, 0.05, n),
                "volume": rng.uniform(100, 1000, n),
                "direction": pd.Categorical(
                    rng.choice(["buy", "sell"], n), categories=["buy", "sell"]
                ),
            }
        )

    def test_grid_shape(self) -> None:
        windows = ("5s", "15s", "60s", "300s")
        data = prepare.trade_imbalance_by_window(
            self._trades(), windows=windows, grid="5s"
        )
        assert set(data) == {
            "trade_imbalance",
            "times",
            "windows",
            "band_alphas",
            "buy_bands",
            "sell_bands",
            "thinned",
            "notice",
            "band_key",
            "too_few",
        }
        assert list(data["windows"]) == list(windows)
        assert data["trade_imbalance"].shape[0] == len(windows)
        assert data["trade_imbalance"].shape[1] == len(data["times"])

    def test_values_bounded(self) -> None:
        data = prepare.trade_imbalance_by_window(self._trades())
        finite = data["trade_imbalance"][np.isfinite(data["trade_imbalance"])]
        assert finite.size > 0
        assert finite.min() >= -1.0 - 1e-9
        assert finite.max() <= 1.0 + 1e-9

    def test_empty_window_returns_empty(self) -> None:
        trades = self._trades()
        after = trades["timestamp"].max() + pd.Timedelta(hours=1)
        data = prepare.trade_imbalance_by_window(trades, start_time=after)
        assert data["trade_imbalance"].size == 0
        assert len(data["times"]) == 0
        assert data["windows"]


class TestPrepareKyleLambda:
    def test_extracts_fields(self) -> None:
        fit = KyleLambdaResult(
            lambda_=0.01,
            t_stat=2.1,
            r_squared=0.5,
            n_windows=3,
            table=pd.DataFrame(
                {
                    "signed_volume": [1.0, -2.0, 3.0],
                    "delta_price": [0.01, -0.02, 0.03],
                }
            ),
        )
        data = prepare.kyle_lambda(fit)
        assert data["lambda_"] == 0.01
        assert data["r_squared"] == 0.5
        assert len(data["reg_df"]) == 3


class TestPrepareHiddenExecutions:
    @staticmethod
    def _frames(with_hidden: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
        ts = pd.Timestamp("2015-05-01 01:00:00")
        trades = pd.DataFrame(
            {
                "timestamp": [ts + pd.Timedelta(seconds=i) for i in range(4)],
                "price": [100.0, 100.1, 100.0, 99.9],
                "volume": [10.0, 20.0, 15.0, 25.0],
                "direction": ["buy", "sell", "buy", "sell"],
            }
        )
        cols = ["timestamp", "price", "volume", "direction", "raw_event_type"]
        if with_hidden:
            # Heavy-tailed volume: one whale print dwarfs the rest.
            events = pd.DataFrame(
                {
                    "timestamp": [ts + pd.Timedelta(seconds=i) for i in range(4)],
                    "price": [100.05, 100.0, 99.95, 100.02],
                    "volume": [5.0, 50.0, 100.0, 5000.0],
                    "direction": ["ask", "bid", "ask", "bid"],
                    "raw_event_type": [5, 5, 5, 5],
                }
            )
        else:
            events = pd.DataFrame({c: [] for c in cols})
        return events, trades

    def test_marker_area_is_bounded(self) -> None:
        # Heavy-tailed volume must map to bounded
        # marker areas (not raw ``volume * 2`` blobs).
        events, trades = self._frames(with_hidden=True)
        data = prepare.hidden_executions(events, trades)
        assert data["has_hidden"]
        areas = data["marker_area"]
        assert areas.size == 4
        assert areas.min() >= 10.0
        assert areas.max() <= 120.0
        # The 5000-volume whale must not produce a >120 pt² blob.
        assert float(areas.max()) <= 120.0

    def test_exposes_direction(self) -> None:
        events, trades = self._frames(with_hidden=True)
        data = prepare.hidden_executions(events, trades)
        assert data["direction"] is not None
        assert set(data["direction"].unique()) <= {"bid", "ask"}
        # Aligned 1:1 with the hidden rows so renderers can hue per marker.
        assert len(data["direction"]) == len(data["hidden"])

    def test_no_hidden_returns_empty_markers(self) -> None:
        events, trades = self._frames(with_hidden=False)
        data = prepare.hidden_executions(events, trades)
        assert not data["has_hidden"]
        assert data["marker_area"].size == 0
        assert data["direction"] is None


class TestPreparePriceView:
    @staticmethod
    def _ds() -> pd.DataFrame:
        ts = pd.date_range("2015-05-01", periods=3, freq="s")
        return pd.DataFrame(
            {
                "timestamp": ts,
                "best_bid_price": [100.0, 100.0, 100.0],
                "best_ask_price": [102.0, 102.0, 102.0],
                "best_bid_vol": [10.0, 0.0, 5.0],
                "best_ask_vol": [30.0, 0.0, 5.0],
            }
        )

    def test_microprice_formula(self) -> None:
        data = prepare.price_view(self._ds())
        # (bid*ask_vol + ask*bid_vol)/(bid_vol+ask_vol) = (100*30+102*10)/40 = 100.5
        assert data["microprice"][0] == pytest.approx(100.5)
        # balanced book (5/5) -> microprice == mid (101.0)
        assert data["microprice"][2] == pytest.approx(101.0)

    def test_zero_volume_falls_back_to_mid(self) -> None:
        data = prepare.price_view(self._ds())
        assert data["microprice"][1] == pytest.approx(101.0)  # mid, not NaN/inf

    def test_keys_and_optional_trades(self) -> None:
        data = prepare.price_view(self._ds())
        assert {
            "timestamp",
            "best_bid_price",
            "best_ask_price",
            "mid",
            "microprice",
            "trades",
        } <= set(data)
        assert data["trades"] is None
        trades = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2015-05-01 00:00:01")],
                "price": [101.0],
                "direction": ["buy"],
            }
        )
        assert len(prepare.price_view(self._ds(), trades)["trades"]) == 1


class TestPrepareTradeSize:
    @staticmethod
    def _trades() -> pd.DataFrame:
        ts = pd.date_range("2015-05-01", periods=4, freq="s")
        return pd.DataFrame(
            {
                "timestamp": ts,
                "price": [100.0, 100.1, 99.9, 100.0],
                "volume": [10.0, 0.0, 5.0, 20.0],  # one zero -> dropped (log axis)
                "direction": ["buy", "sell", "sell", "buy"],
            }
        )

    def test_too_few_trades_says_so(self) -> None:
        data = prepare.trade_size(self._trades())
        assert data["size_edges"] is None
        assert "Too few trades" in data["too_few"]

    def test_counts_by_side_and_drops_nonpositive(self) -> None:
        data = prepare.trade_size(self._trades(), min_trades=1)
        assert not data["too_few"]
        # The zero-size sell has no logarithm and is dropped.  With three
        # trades the 1% floor is the smallest one, so none is left out.
        assert data["buy_counts"].sum() == 2
        assert data["sell_counts"].sum() == 1
        assert data["notice"] is None
        edges = data["size_edges"]
        # Edges in the instrument's units, of equal width in log size.
        assert (edges[0], edges[-1]) == pytest.approx((5.0, 20.0))
        assert np.allclose(np.diff(np.log10(edges)), np.diff(np.log10(edges))[0])

    def test_tick_labels_are_plain_numbers(self) -> None:
        trades = self._trades()
        trades["volume"] = [0.0001, 0.001, 0.01, 1.0]
        data = prepare.trade_size(trades, min_trades=1)
        assert data["x_tick_labels"] == ["0.0001", "0.001", "0.01", "0.1", "1"]
        assert all("e" not in label for label in data["y_tick_labels"])


class TestTradingHaltPeriods:
    @staticmethod
    def _trades() -> pd.DataFrame:
        stamps = pd.date_range("2024-01-02 10:00", periods=3, freq="h", tz="UTC")
        return pd.DataFrame({"timestamp": stamps, "price": [1, 2, 3]})

    @staticmethod
    def _halts(codes: list[int], minutes: list[int]) -> pd.DataFrame:
        base = pd.Timestamp("2024-01-02 10:00", tz="UTC")
        return pd.DataFrame(
            {
                "timestamp": [base + pd.Timedelta(minutes=m) for m in minutes],
                "halt_code": codes,
            }
        )

    def test_a_start_is_paired_with_its_end(self) -> None:
        halts = self._halts([-1, 0, 1], [10, 15, 40])
        data = prepare.trading_halts(self._trades(), halts)
        base = pd.Timestamp("2024-01-02 10:00", tz="UTC")
        assert data["halt_periods"] == [
            (base + pd.Timedelta(minutes=10), base + pd.Timedelta(minutes=40))
        ]

    def test_a_start_with_no_end_runs_to_the_end_of_the_window(self) -> None:
        trades = self._trades()
        data = prepare.trading_halts(trades, self._halts([-1], [10]))
        ((_start, end),) = data["halt_periods"]
        assert end == trades["timestamp"].max()

    def test_an_end_with_no_start_covers_the_window_from_its_start(self) -> None:
        trades = self._trades()
        data = prepare.trading_halts(trades, self._halts([1], [30]))
        ((start, _),) = data["halt_periods"]
        assert start == trades["timestamp"].min()

    def test_rows_without_codes_keep_the_fixed_band(self) -> None:
        halts = self._halts([1], [30]).drop(columns="halt_code")
        data = prepare.trading_halts(self._trades(), halts)
        ((start, end),) = data["halt_periods"]
        assert end - start == pd.Timedelta(minutes=1)

    def test_a_halt_is_cut_to_the_window(self) -> None:
        trades = self._trades()
        start = trades["timestamp"].iloc[0] + pd.Timedelta(minutes=20)
        end = trades["timestamp"].iloc[0] + pd.Timedelta(minutes=30)
        halts = self._halts([-1, 1], [10, 40])
        data = prepare.trading_halts(trades, halts, start_time=start, end_time=end)
        assert data["halt_periods"] == [(start, end)]
