"""Long series are thinned to what a screen can show (#491).

The Plotly gallery of the bundled sample was 231 MiB, because every step line
carried every row of ``depth_summary``.  The data functions now thin each
series, keeping the lowest and highest value in each time bin, and the Plotly
heatmap is one image.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ob_analytics.visualization._data import (
    _strongest_per_step,
    depth_raster,
    prepare_order_activity_l2_data,
    prepare_order_outcome_data,
    prepare_queue_position_data,
)
from ob_analytics.visualization._thinning import (
    Thinned,
    join_thinned,
    thin_payload,
    thin_points,
    thin_positions,
)


def _times(n: int) -> pd.Series:
    rng = np.random.default_rng(0)
    gaps = rng.exponential(1.0, n).cumsum()
    return pd.Series(pd.to_datetime(gaps, unit="s", utc=True))


def _bins(ts: pd.Series, bins: int) -> np.ndarray:
    t = pd.DatetimeIndex(ts).asi8
    return np.minimum(((t - t[0]) / (t[-1] - t[0]) * bins).astype(int), bins - 1)


class TestThinPositions:
    def test_keeps_the_extremes_of_every_bin(self) -> None:
        n, bins = 50_000, 200
        ts = _times(n)
        rng = np.random.default_rng(1)
        walk = rng.normal(size=n).cumsum()
        walk[rng.integers(0, n, 30)] += 500  # single-row spikes
        noise = rng.normal(size=n)

        keep = thin_positions(ts, walk, noise, bins=bins)

        assert keep is not None
        assert len(keep) <= 6 * bins  # first, last and two extremes per series
        full = pd.DataFrame({"bin": _bins(ts, bins), "walk": walk, "noise": noise})
        thin = full.iloc[keep]
        for column in ("walk", "noise"):
            pd.testing.assert_frame_equal(
                thin.groupby("bin")[column].agg(["min", "max", "first", "last"]),
                full.groupby("bin")[column].agg(["min", "max", "first", "last"]),
            )

    def test_keeps_the_edges_of_a_gap(self) -> None:
        n = 10_000
        ts = _times(n)
        values = np.arange(n, dtype=float)
        values[4_000:4_500] = np.nan
        keep = thin_positions(ts, values, bins=10)
        assert keep is not None
        assert {3_999, 4_000, 4_499, 4_500} <= set(keep)

    def test_a_short_series_is_not_thinned(self) -> None:
        ts = _times(400)
        assert thin_positions(ts, np.ones(400), bins=100) is None
        assert thin_positions(_times(5_000), np.ones(5_000), bins=None) is None

    def test_times_out_of_order_are_not_thinned(self) -> None:
        ts = _times(5_000).iloc[::-1].reset_index(drop=True)
        assert thin_positions(ts, np.ones(5_000), bins=100) is None


class TestThinPayload:
    def test_series_stay_aligned_and_say_so(self) -> None:
        n = 20_000
        ts = _times(n)
        a = np.sin(np.arange(n) / 50.0)
        payload = {
            "timestamp": ts,
            "a": a,
            "b": pd.Series(np.arange(n, dtype=float)),
            "y_range": (0.0, 1.0),
            "levels": 5,
        }
        out = thin_payload(payload, 100)
        thinned = out["thinned"]
        assert isinstance(thinned, Thinned)
        assert (thinned.total, thinned.bins) == (n, 100)
        assert len(out["timestamp"]) == len(out["a"]) == len(out["b"])
        assert len(out["a"]) == thinned.shown < n
        # b is the row number, so it says which rows a kept.
        np.testing.assert_array_equal(out["a"], a[out["b"].to_numpy(dtype=int)])
        assert out["y_range"] == (0.0, 1.0) and out["levels"] == 5
        assert f"{n:,}" in thinned.note

    def test_nothing_thinned_is_none(self) -> None:
        payload = {"timestamp": _times(10), "a": np.zeros(10)}
        assert thin_payload(payload, 100)["thinned"] is None
        assert thin_payload(payload, None)["thinned"] is None


class TestThinPoints:
    def test_keeps_the_largest_event_on_each_spot(self) -> None:
        n = 5_000
        df = pd.DataFrame(
            {
                "timestamp": _times(n),
                "price": np.tile([100.0, 101.0], n // 2),
                "volume": np.arange(n, dtype=float),
                "direction": "bid",
            }
        )
        out, thinned = thin_points(
            df, y="price", by=["direction"], size="volume", bins=10, rows=2
        )
        assert thinned is not None and thinned.kind == "points"
        assert len(out) == thinned.shown == 20  # 10 columns x 2 rows
        cols = _bins(df["timestamp"], 10)
        expected = df.groupby([cols, df["price"]])["volume"].max().sort_values()
        np.testing.assert_array_equal(out["volume"].sort_values(), expected)

    def test_a_repeated_index_label_keeps_one_point(self) -> None:
        n = 2_000
        df = pd.DataFrame(
            {
                "timestamp": _times(n).to_numpy(),
                "price": 100.0,
                "volume": np.arange(n, dtype=float),
            },
            index=np.zeros(n, dtype=int),  # every row has label 0
        )
        out, thinned = thin_points(df, y="price", by=[], size="volume", bins=10)
        assert thinned is not None
        assert len(out) == thinned.shown == 10

    def test_any_x_column_and_a_log_y_axis(self) -> None:
        # Volumes 1, 2, ..., 9 and 10, 20, ..., 90 on two log rows: a linear
        # cut would put all of 1..9 into the first of two rows with 10..40.
        size = np.r_[np.arange(1.0, 10.0), np.arange(10.0, 100.0, 10.0)]
        n = 40 * len(size)
        df = pd.DataFrame(
            {
                "distance": np.repeat(np.linspace(-1.0, 1.0, 40), len(size)),
                "size": np.tile(size, 40),
            }
        )
        out, thinned = thin_points(
            df, x="distance", y="size", by=[], size="size", bins=4, rows=2, log_y=True
        )
        assert thinned is not None and thinned.total == n
        cols = _cells(df["distance"].to_numpy(), 4)
        rows = _cells(np.log10(df["size"].to_numpy()), 2)
        expected = df.groupby([cols, rows])["size"].max().sort_values()
        np.testing.assert_array_equal(out["size"].sort_values(), expected)
        assert sorted(out["size"].unique()) == [9.0, 90.0]

    def test_spans_on_the_same_spots_keep_the_largest(self) -> None:
        n = 4_000
        start = _times(n)
        end = start + pd.to_timedelta(np.where(np.arange(n) % 2, 0, 3_000), unit="s")
        df = pd.DataFrame(
            {"start": start, "end": end, "price": 100.0, "volume": np.arange(n)}
        )
        out, thinned = thin_points(
            df, x="start", x_end="end", y="price", by=[], size="volume", bins=10
        )
        assert thinned is not None and thinned.what == "events"
        times = np.r_[_axis_ns(df["start"]), _axis_ns(df["end"])]
        cols = _cells(times, 10).reshape(2, n)
        expected = df.groupby([cols[0], cols[1]])["volume"].max().sort_values()
        np.testing.assert_array_equal(out["volume"].sort_values(), expected)

    def test_a_span_with_no_start_keeps_its_own_spot(self) -> None:
        n = 2_000
        df = pd.DataFrame(
            {
                "start": pd.Series(_times(n)).where(np.arange(n) % 2 == 0),
                "end": _times(n),
                "price": 100.0,
                "volume": np.arange(n),
            }
        )
        out, _ = thin_points(
            df, x="start", x_end="end", y="price", by=[], size="volume", bins=5
        )
        assert out["start"].isna().sum() == 5
        assert out["start"].notna().sum() == 5

    def test_the_note_names_the_rows(self) -> None:
        df = pd.DataFrame({"timestamp": _times(2_000), "price": 100.0, "volume": 1.0})
        _, thinned = thin_points(
            df, y="price", by=[], size="volume", bins=10, what="trades"
        )
        assert thinned is not None
        assert thinned.note.startswith("The plot shows 10 of 2,000 trades.")


def _axis_ns(times: pd.Series) -> np.ndarray:
    return pd.DatetimeIndex(times).asi8.astype(float)


def _cells(values: np.ndarray, count: int) -> np.ndarray:
    lo, hi = values.min(), values.max()
    return np.minimum(((values - lo) / (hi - lo) * count).astype(int), count - 1)


class TestFacesKeepTheLargestPoints:
    """Each face keeps the largest point in every cell, or draws a fixed number of marks."""

    def test_order_activity_l2(self, bundled_sample_result) -> None:
        """The sample's 300,000 changes make one count per cell of a fixed grid."""
        data = prepare_order_activity_l2_data(bundled_sample_result.depth)
        assert data["counts"].shape == (80, 240)
        assert np.nansum(data["counts"]) == data["n_changes"] > 100_000

    def test_order_outcome(self, bundled_sample_result) -> None:
        # The face draws one bar per distance bin, however many orders: the
        # sample's 156,000 orders make at most ten bars.
        events = bundled_sample_result.events
        bins = prepare_order_outcome_data(events)["bins"]
        assert 1 < len(bins) <= 10
        assert bins["n_orders"].sum() > 100_000

    def test_queue_position(self, bundled_sample_result) -> None:
        """The sample's orders that waited at the touch make at most twenty boxes."""
        data = prepare_queue_position_data(bundled_sample_result.events)
        assert len(data["boxes"]) <= 20
        assert data["boxes"]["n_orders"].sum() + len(data["dots"]) > 20_000


class TestDepthRaster:
    def test_a_cell_holds_the_largest_volume_in_it(self) -> None:
        t = pd.Timestamp("2026-01-01", tz="UTC")
        s = pd.Timedelta(seconds=1)
        depth = pd.DataFrame(
            {
                # Level 100 holds 1, spikes to 9 for one second, then holds 2.
                # Level 101 holds 5 for the whole span.
                "timestamp": [t, t + 10 * s, t + 11 * s, t + 100 * s, t, t + 100 * s],
                "price": [100.0, 100.0, 100.0, 100.0, 101.0, 101.0],
                "volume": [1.0, 9.0, 2.0, 2.0, 5.0, 5.0],
            }
        )
        raster = depth_raster(depth, width=10)
        assert raster is not None
        grid = raster["volume"]
        assert grid.shape == (2, 10)
        assert (raster["price0"], raster["price_step"]) == (100.0, 1.0)
        assert (raster["t0"], raster["t1"]) == (t, t + 100 * s)
        # The one-second spike sits in column 1 and is not lost.
        np.testing.assert_array_equal(grid[0], [1, 9, 2, 2, 2, 2, 2, 2, 2, 2])
        np.testing.assert_array_equal(grid[1], [5] * 10)

    def test_rows_are_capped(self) -> None:
        t = pd.Timestamp("2026-01-01", tz="UTC")
        prices = np.arange(5_000, dtype=float)
        depth = pd.DataFrame(
            {
                "timestamp": [t] * 5_000 + [t + pd.Timedelta(seconds=1)] * 5_000,
                "price": np.r_[prices, prices],
                "volume": 1.0,
            }
        )
        raster = depth_raster(depth, width=10, max_rows=100)
        assert raster is not None
        assert raster["volume"].shape[0] <= 100
        assert not np.isnan(raster["volume"]).any()


_DEFAULT_PAGE_MIB = 2.5
_PAGE_MIB = {"order_activity.L2": 4.0, "order_activity.L3": 3.0}


@pytest.fixture(scope="module")
def gallery(bundled_sample_result, tmp_path_factory) -> Path:
    """The Plotly gallery of the bundled sample, built once."""
    pytest.importorskip("plotly")
    from ob_analytics.visualization.gallery import generate_gallery

    out = tmp_path_factory.mktemp("gallery")
    return generate_gallery(bundled_sample_result, out, backends=["plotly"])


class TestGalleryPageSizes:
    def test_every_page_is_within_its_budget(self, gallery: Path) -> None:
        pages = sorted((gallery.parent / "plotly").glob("*.html"))
        assert pages
        over = {}
        for page in pages:
            budget = _PAGE_MIB.get(page.stem, _DEFAULT_PAGE_MIB)
            mib = page.stat().st_size / 2**20
            if mib > budget:
                over[page.stem] = f"{mib:.1f} MiB > {budget} MiB"
        assert not over

    def test_cards_say_when_a_face_shows_thinned_data(self, gallery: Path) -> None:
        html = gallery.read_text(encoding="utf-8")
        # book signals, price view, liquidity, L1 lines and heatmap quote line
        assert html.count("time steps keeps its first, last, lowest") >= 5
        assert "it shows the largest one." in html


class TestJoinThinned:
    def test_the_note_says_every_part(self) -> None:
        lines = Thinned(10, 100, 5)
        points = Thinned(3, 30, 5, kind="points", what="trades")
        joined = join_thinned(None, lines, None, points)
        assert joined is not None and (joined.shown, joined.total) == (10, 100)
        assert joined.note == f"{lines.note} {points.note}"

    def test_nothing_thinned_is_none(self) -> None:
        assert join_thinned(None, None) is None


class TestStrongestPerStep:
    def test_each_group_shows_its_value_furthest_from_zero(self) -> None:
        values = np.array([[0.1, -0.9, 0.2, np.nan, 0.5], [np.nan] * 5])
        times = np.arange(5)
        out, kept_times, thinned = _strongest_per_step(values, times, 3)
        np.testing.assert_array_equal(out[0], [-0.9, 0.2, 0.5])
        assert np.isnan(out[1]).all()
        np.testing.assert_array_equal(kept_times, [0, 2, 4])
        assert thinned is not None and (thinned.shown, thinned.total) == (3, 5)
        assert "furthest from zero" in thinned.note

    def test_a_short_grid_is_kept(self) -> None:
        values = np.zeros((2, 3))
        out, _, thinned = _strongest_per_step(values, np.arange(3), 3)
        assert out is values and thinned is None


class TestQueueAgeRanks:
    def test_a_deep_queue_keeps_the_ranks_nearest_the_front(self, monkeypatch) -> None:
        from ob_analytics import queue
        from ob_analytics.visualization._data import prepare_liquidity_at_touch_l3_data

        grid = pd.DataFrame(
            np.arange(40.0).reshape(10, 4),
            index=pd.Index(range(1, 11), name="rank"),
            columns=pd.date_range("2026-01-01", periods=4, freq="s", tz="UTC"),
        )
        monkeypatch.setattr(queue, "queue_age_grid", lambda *a, **k: grid)
        events = pd.DataFrame(
            {"timestamp": grid.columns, "id": [1, 2, 3, 4], "action": "created"}
        )
        monkeypatch.setattr(
            "ob_analytics.visualization._data_quotes.require_per_order_events",
            lambda *a: None,
        )
        data = prepare_liquidity_at_touch_l3_data(events, max_ranks=3)
        assert data["max_rank"] == 3
        np.testing.assert_array_equal(data["ages"], grid.to_numpy()[:3])
        assert data["thinned"].note.startswith("The plot shows 3 of 10 ranks.")
        assert prepare_liquidity_at_touch_l3_data(events)["thinned"] is None
