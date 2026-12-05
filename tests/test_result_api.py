"""The shapes of the result's public surface (#577)."""

from __future__ import annotations

from typing import Any

import ob_analytics
from ob_analytics import BookSnapshot, PipelineResult, display_result
from ob_analytics.book import BookSnapshot as BookSnapshotInBook
from ob_analytics.display import display_result as display_result_in_display
from ob_analytics.engine import BookSides
from ob_analytics.visualization import PlotTheme


def test_the_root_exports_the_book_snapshot_and_the_converter() -> None:
    assert BookSnapshot is BookSnapshotInBook
    assert display_result is display_result_in_display
    assert {"BookSnapshot", "display_result"} <= set(ob_analytics.__all__)


def test_the_engine_book_has_its_own_name() -> None:
    from ob_analytics import engine

    assert BookSides is not BookSnapshot
    assert "BookSnapshot" not in engine.__all__


def test_display_has_one_public_home() -> None:
    from ob_analytics import visualization

    assert "display_result" not in visualization.__all__


def test_result_book_returns_the_exported_snapshot(bundled_sample_result) -> None:
    assert isinstance(bundled_sample_result.book(), BookSnapshot)


def test_result_plot_passes_the_theme(bundled_sample_result, monkeypatch) -> None:
    from ob_analytics import visualization

    seen: dict[str, Any] = {}

    def capture(result: PipelineResult, concept: str, level: Any, **kwargs: Any):
        seen.update(kwargs)

    monkeypatch.setattr(visualization, "plot_result", capture)
    theme = PlotTheme()
    bundled_sample_result.plot("trade_tape", theme=theme)
    assert seen["theme"] is theme


def test_asking_for_many_instants_keeps_only_the_recent_books(
    bundled_sample_result,
) -> None:
    from ob_analytics.pipeline import _BOOKS_KEPT, _is_book_key

    result = bundled_sample_result
    asked = result.events["timestamp"].drop_duplicates().iloc[: _BOOKS_KEPT + 12]
    assert len(asked) == _BOOKS_KEPT + 12
    for stamp in asked:
        result.book(at=stamp)
    kept = [key[1] for key in result._kept if _is_book_key(key)]
    assert kept == list(asked.iloc[-_BOOKS_KEPT:])


def test_a_repeated_instant_is_served_from_the_kept_book(
    bundled_sample_result,
) -> None:
    result = bundled_sample_result
    stamps = result.events["timestamp"].drop_duplicates().iloc[:4]
    first = result.book(at=stamps.iloc[0])
    for stamp in stamps.iloc[1:]:
        result.book(at=stamp)
    assert result.book(at=stamps.iloc[0]) is first
