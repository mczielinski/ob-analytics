"""Tests for ``ob_analytics.visualization.gallery``.

The gallery is driven by a :class:`GalleryModel` (leveled
:class:`PlotConcept` objects + level-less :class:`PlotSpec` cards).
A *view* projects that model into cards; :func:`generate_gallery` renders and
saves them.  These tests build hand-made models + stub renderers so they don't
need a full pipeline (one test runs the tiny pipeline to check the real
inventory from :func:`build_gallery_model`).
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from ob_analytics import display_result
from ob_analytics.exceptions import UnknownNameError
from ob_analytics.visualization import (
    RENDERERS,
    Level,
    register_plot_backend,
)
from ob_analytics.visualization._renderers import _load_backend
from ob_analytics.visualization.gallery import (
    VIEWS,
    GalleryModel,
    PlotConcept,
    PlotSpec,
    _Card,
    _misplaced,
    _Panel,
    _project,
    _render_panel,
    _write_gallery_html,
    build_gallery_model,
    generate_gallery,
    kyle_lambda_card,
    trade_imbalance_by_window_card,
    trading_halts_card,
)
from tests import _lobster_few_levels as few
from tests._drawn import drawn
from tests._logging import warnings_logged

# Stub renderers
#
# The gallery dispatches through ``plot(concept, level, backend=...)``, which
# resolves a renderer from ``RENDERERS`` by the coordinate
# ``(concept, level, backend)``.  These stubs cover an L2 face, an L3 face (so
# ``"stub"`` can be made comparable), a deliberately-failing face, and a
# level-less analytic -- all without running a pipeline.  Matplotlib renderers
# take ``(data, ax)``; plotly renderers take ``(data,)``.


def _stub_mpl(data, ax=None):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    return fig


def _stub_plotly(data):
    import plotly.graph_objects as go

    return go.Figure(data=go.Scatter(x=[0, 1], y=[0, 1]))


def _stub_fail_mpl(data, ax=None):
    raise RuntimeError("deliberate matplotlib failure")


def _stub_fail_plotly(data):
    raise RuntimeError("deliberate plotly failure")


def _stub_bokeh(data):
    from bokeh.plotting import figure

    fig = figure()
    fig.scatter(x=[0, 1], y=[0, 1])
    return fig


def _stub_fail_bokeh(data):
    raise RuntimeError("deliberate bokeh failure")


_STUB_RENDERERS = {
    ("stub", Level.L2, "matplotlib"): _stub_mpl,
    ("stub", Level.L2, "plotly"): _stub_plotly,
    ("stub", Level.L2, "bokeh"): _stub_bokeh,
    ("stub", Level.L3, "matplotlib"): _stub_mpl,
    ("stub", Level.L3, "plotly"): _stub_plotly,
    ("stub", Level.L3, "bokeh"): _stub_bokeh,
    ("stubfail", Level.L2, "matplotlib"): _stub_fail_mpl,
    ("stubfail", Level.L2, "plotly"): _stub_fail_plotly,
    ("stubfail", Level.L2, "bokeh"): _stub_fail_bokeh,
    ("stubmetric", None, "matplotlib"): _stub_mpl,
    ("stubmetric", None, "plotly"): _stub_plotly,
    ("stubmetric", None, "bokeh"): _stub_bokeh,
}


@pytest.fixture(autouse=True)
def _register_stub_renderers(restore_registries):
    """Register stub renderers for gallery dispatch; put the registry back after."""
    for key, fn in _STUB_RENDERERS.items():
        RENDERERS.register(key, fn)


def _spec(name="stub", title="Stub", plot_name="stub", **kw) -> PlotSpec:
    return PlotSpec(name, title, plot_name, dict, kw)


def _l2_concept(key="stub", title="Stub") -> PlotConcept:
    return PlotConcept(key, title, {Level.L2: _spec(plot_name=key)})


def _comparable_concept(key="stub", title="Stub") -> PlotConcept:
    return PlotConcept(
        key,
        title,
        {Level.L2: _spec(plot_name=key), Level.L3: _spec(plot_name=key)},
    )


def _overlay(result) -> dict[str, pd.DataFrame]:
    """The hidden-liquidity overlay of *result*'s gallery scene, built on demand."""
    build_gallery_model(result)
    return result._kept["gallery_scene"].overlay


def _metric_spec() -> PlotSpec:
    return PlotSpec("stubmetric", "Stub Metric", "stubmetric", dict, {})


class TestPlotConcept:
    def test_at_returns_variant(self) -> None:
        c = _l2_concept()
        assert c.at(Level.L2) is not None
        assert c.at(Level.L3) is None

    def test_comparable_requires_both_faces(self) -> None:
        assert not _l2_concept().comparable
        assert _comparable_concept().comparable

    def test_frozen(self) -> None:
        c = _l2_concept()
        with pytest.raises(dataclasses.FrozenInstanceError):
            c.key = "other"  # ty: ignore[invalid-assignment]


class TestGalleryModel:
    def test_analytics_defaults_empty(self) -> None:
        m = GalleryModel(concepts=[_l2_concept()])
        assert m.analytics == []


class TestProject:
    def test_l2_renders_l2_face_across_backends(self) -> None:
        model = GalleryModel(concepts=[_l2_concept()])
        cards = _project(model, "l2", ["plotly", "matplotlib"])
        assert len(cards) == 1
        card = cards[0]
        assert card.title == "Stub -- L2"
        assert [p.backend for p in card.panels] == ["plotly", "matplotlib"]
        assert all(p.stem == "stub.L2" for p in card.panels)
        assert [p.role for p in card.panels] == ["primary", "secondary"]

    def test_l2_includes_analytics(self) -> None:
        model = GalleryModel(concepts=[_l2_concept()], analytics=[_metric_spec()])
        cards = _project(model, "l2", ["matplotlib"])
        titles = [c.title for c in cards]
        assert "Stub Metric" in titles
        metric_card = next(c for c in cards if c.title == "Stub Metric")
        assert metric_card.panels[0].level is None
        assert metric_card.panels[0].stem == "stubmetric"

    def test_l3_skips_l2_only_concepts_but_keeps_analytics(self) -> None:
        # Analytics are level-less; every leveled view includes them.
        model = GalleryModel(concepts=[_l2_concept()], analytics=[_metric_spec()])
        cards = _project(model, "l3", ["matplotlib"])
        assert [c.title for c in cards] == ["Stub Metric"]

    def test_l3_renders_l3_face_plus_analytics(self) -> None:
        model = GalleryModel(
            concepts=[_comparable_concept()], analytics=[_metric_spec()]
        )
        cards = _project(model, "l3", ["matplotlib"])
        assert [c.title for c in cards] == ["Stub -- L3", "Stub Metric"]
        assert cards[0].panels[0].stem == "stub.L3"

    def test_both_renders_each_face_plus_analytics(self) -> None:
        model = GalleryModel(
            concepts=[_comparable_concept()], analytics=[_metric_spec()]
        )
        cards = _project(model, "both", ["matplotlib"])
        assert [c.title for c in cards] == ["Stub -- L2", "Stub -- L3", "Stub Metric"]

    def test_comparison_pairs_l2_l3_in_one_card(self) -> None:
        model = GalleryModel(
            concepts=[_comparable_concept(), _l2_concept("only", "OnlyL2")],
            analytics=[_metric_spec()],
        )
        cards = _project(model, "comparison", ["plotly", "matplotlib"])
        # The comparable concept + the single-variant concept both appear;
        # only the level-less analytics are excluded from the comparison view.
        assert len(cards) == 2
        card = next(c for c in cards if c.title == "Stub")
        assert [p.level for p in card.panels] == [Level.L2, Level.L3]
        assert [p.stem for p in card.panels] == ["stub.L2", "stub.L3"]
        assert all(p.role == "equal" for p in card.panels)
        # Single backend axis -> plotly when available.
        assert {p.backend for p in card.panels} == {"plotly"}

    def test_comparison_keeps_single_variant_as_one_column(self) -> None:
        model = GalleryModel(
            concepts=[_comparable_concept(), _l2_concept("only", "OnlyL2")]
        )
        cards = _project(model, "comparison", ["matplotlib"])
        only = next(c for c in cards if c.title == "OnlyL2")
        assert len(only.panels) == 1
        assert only.panels[0].level == Level.L2
        assert "L2-only" in only.panels[0].label

    def test_comparison_falls_back_to_matplotlib(self) -> None:
        model = GalleryModel(concepts=[_comparable_concept()])
        cards = _project(model, "comparison", ["matplotlib"])
        assert {p.backend for p in cards[0].panels} == {"matplotlib"}

    def test_unknown_view_raises(self) -> None:
        with pytest.raises(UnknownNameError, match="Unknown gallery view"):
            _project(GalleryModel(concepts=[]), "nope", ["matplotlib"])


def _panel(backend="plotly", stem="stub.L2", rendered=True, role="primary") -> _Panel:
    return _Panel(
        concept="stub",
        level=Level.L2,
        prepare=dict,
        prep_kwargs={},
        backend=backend,
        stem=stem,
        label=backend.capitalize(),
        panel_cls=f"{backend}-panel" if backend != "matplotlib" else "mpl-panel",
        role=role,
        rendered=rendered,
    )


class TestRenderPanel:
    def test_plotly_rendered_uses_iframe(self) -> None:
        html = _render_panel(_panel("plotly", "01.L2"), "Demo")
        assert "<iframe" in html
        assert 'src="plotly/01.L2.html"' in html
        assert "panel-primary" in html

    def test_matplotlib_rendered_uses_img(self) -> None:
        html = _render_panel(_panel("matplotlib", "01.L2", role="secondary"), "Demo")
        assert "<img" in html
        assert 'src="matplotlib/01.L2.png"' in html
        assert "mpl-panel" in html
        assert "panel-secondary" in html

    def test_bokeh_rendered_uses_iframe(self) -> None:
        html = _render_panel(_panel("bokeh", "01.L2"), "Demo")
        assert "<iframe" in html
        assert 'src="bokeh/01.L2.html"' in html
        assert "bokeh-panel" in html

    def test_reason_is_shown_and_escaped(self) -> None:
        panel = _panel("matplotlib", "x", rendered=False)
        panel.reason = "<b>moved</b>"
        html = _render_panel(panel, "x")
        assert "Not available" in html
        assert '<p class="na-reason">&lt;b&gt;moved&lt;/b&gt;</p>' in html

    def test_not_rendered_shows_na(self) -> None:
        html = _render_panel(_panel("plotly", "x", rendered=False), "x")
        assert "Not available" in html
        assert "<iframe" not in html
        assert "<img" not in html


class TestWriteGalleryHtml:
    def test_renders_card_with_panels(self, tmp_path: Path) -> None:
        out = tmp_path / "g.html"
        card = _Card("Demo", [_panel("plotly"), _panel("matplotlib", role="secondary")])
        _write_gallery_html(out, [card], "Title")
        body = out.read_text(encoding="utf-8").split("<body>", 1)[1]
        assert body.index("plotly-panel") < body.index("mpl-panel")
        assert "panel-primary" in body
        assert "panel-secondary" in body

    def test_empty_cards_show_placeholder(self, tmp_path: Path) -> None:
        out = tmp_path / "g.html"
        _write_gallery_html(out, [], "Title")
        assert "No plots for this view." in out.read_text(encoding="utf-8")

    def test_failed_panel_renders_na(self, tmp_path: Path) -> None:
        out = tmp_path / "g.html"
        card = _Card("Demo", [_panel("plotly", rendered=False)])
        _write_gallery_html(out, [card], "Title")
        assert "Not available" in out.read_text(encoding="utf-8")

    def test_html_escapes_card_titles(self, tmp_path: Path) -> None:
        out = tmp_path / "g.html"
        card = _Card("<script>X</script>", [_panel("matplotlib")])
        _write_gallery_html(out, [card], "Page")
        html = out.read_text(encoding="utf-8")
        assert "<script>X</script>" not in html
        assert "&lt;script&gt;X&lt;/script&gt;" in html


class TestGenerateGallery:
    def _model(self) -> GalleryModel:
        return GalleryModel(concepts=[_l2_concept()])

    def test_writes_concept_level_file_stems(self, tmp_path: Path) -> None:
        path = generate_gallery(result=None, output_dir=tmp_path, model=self._model())
        assert path.exists()
        assert (tmp_path / "plotly" / "stub.L2.html").exists()
        assert (tmp_path / "matplotlib" / "stub.L2.png").exists()

    def test_result_gallery_passes_its_settings_on(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ob_analytics import PipelineConfig
        from ob_analytics.pipeline import PipelineResult
        from ob_analytics.visualization import gallery

        calls: list[tuple] = []

        def fake(result, output_dir, **settings):
            calls.append((result, output_dir, settings))
            return Path(output_dir) / "index.html"

        monkeypatch.setattr(gallery, "generate_gallery", fake)
        result = PipelineResult(
            events=pd.DataFrame(),
            trades=pd.DataFrame(),
            depth=pd.DataFrame(),
            depth_summary=pd.DataFrame(),
            config=PipelineConfig(),
        )
        path = result.gallery(tmp_path, view="l3", backends=["matplotlib"])
        assert path == tmp_path / "index.html"
        ((got, out, settings),) = calls
        assert got is result and out == tmp_path
        assert settings == {
            "view": "l3",
            "backends": ["matplotlib"],
            "title": "ob-analytics Plot Gallery",
        }

    def test_default_backends_prefer_plotly(self, tmp_path: Path) -> None:
        path = generate_gallery(result=None, output_dir=tmp_path, model=self._model())
        body = path.read_text(encoding="utf-8").split("<body>", 1)[1]
        assert body.index("plotly-panel") < body.index("mpl-panel")

    def test_explicit_backends_order(self, tmp_path: Path) -> None:
        path = generate_gallery(
            result=None,
            output_dir=tmp_path,
            model=self._model(),
            backends=["matplotlib", "plotly"],
        )
        body = path.read_text(encoding="utf-8").split("<body>", 1)[1]
        assert body.index("mpl-panel") < body.index("plotly-panel")

    def test_bokeh_backend_writes_standalone_html(self, tmp_path: Path) -> None:
        # Bokeh figures have no matplotlib-style .savefig(); this exercises the
        # real persist path (not the "custom backend: best-effort PNG"
        # fallback, which raises AttributeError for a bokeh figure).
        path = generate_gallery(
            result=None,
            output_dir=tmp_path,
            model=self._model(),
            backends=["bokeh"],
        )
        bokeh_html = tmp_path / "bokeh" / "stub.L2.html"
        assert bokeh_html.exists()
        assert "bokeh" in bokeh_html.read_text(encoding="utf-8").lower()
        body = path.read_text(encoding="utf-8").split("<body>", 1)[1]
        assert "bokeh-panel" in body
        assert "Not available" not in body

    def test_backend_columns_share_one_prepare(self, tmp_path: Path) -> None:
        # One prepare per face, not per backend: it runs (and logs) once.
        calls: list[dict] = []

        def prepare(**kw):
            calls.append(kw)
            return {}

        spec = PlotSpec("stub", "Stub", "stub", prepare, {"x": 1})
        model = GalleryModel(concepts=[PlotConcept("stub", "Stub", {Level.L2: spec})])
        generate_gallery(
            result=None,
            output_dir=tmp_path,
            model=model,
            view="l2",
            backends=["matplotlib", "plotly"],
        )
        assert (tmp_path / "matplotlib" / "stub.L2.png").exists()
        assert (tmp_path / "plotly" / "stub.L2.html").exists()
        assert calls == [{"x": 1}]

    def test_view_comparison_single_backend_both_faces(self, tmp_path: Path) -> None:
        model = GalleryModel(concepts=[_comparable_concept()])
        path = generate_gallery(
            result=None, output_dir=tmp_path, model=model, view="comparison"
        )
        # Comparison collapses to plotly; both L2 and L3 land under plotly/.
        assert (tmp_path / "plotly" / "stub.L2.html").exists()
        assert (tmp_path / "plotly" / "stub.L3.html").exists()
        assert not (tmp_path / "matplotlib").exists()
        html = path.read_text(encoding="utf-8")
        assert "L2 -- MBP" in html
        assert "L3 -- MBO" in html

    def test_view_l2_includes_analytics(self, tmp_path: Path) -> None:
        model = GalleryModel(concepts=[_l2_concept()], analytics=[_metric_spec()])
        path = generate_gallery(
            result=None,
            output_dir=tmp_path,
            model=model,
            view="l2",
            backends=["matplotlib"],
        )
        assert (tmp_path / "matplotlib" / "stubmetric.png").exists()
        assert "Stub Metric" in path.read_text(encoding="utf-8")

    def test_renderer_failure_yields_na_card(self, tmp_path: Path) -> None:
        model = GalleryModel(concepts=[_l2_concept("stubfail", "Fails")])
        with pytest.warns(UserWarning, match="failed") as caught:
            path = generate_gallery(
                result=None,
                output_dir=tmp_path,
                model=model,
                backends=["plotly", "matplotlib"],
            )
        html = path.read_text(encoding="utf-8")
        assert "Fails -- L2" in html
        assert html.count("Not available") == 2  # one per backend
        # A real failure warns and the card says why it has no plot.
        messages = [str(w.message) for w in caught]
        assert len(messages) == 2
        assert "deliberate plotly failure" in messages[0]
        assert "Drawing the plot failed: deliberate plotly failure" in html
        assert "Drawing the plot failed: deliberate matplotlib failure" in html

    def test_requires_result_or_model(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="requires either"):
            generate_gallery(result=None, output_dir=tmp_path)


class TestMisplacedCard:
    """A card that does not match its renderers says how to fix it (#312)."""

    def test_levelless_plot_added_as_concept(self, tmp_path: Path) -> None:
        model = GalleryModel(concepts=[_l2_concept("stubmetric", "Metric")])
        path = generate_gallery(
            result=None, output_dir=tmp_path, model=model, backends=["matplotlib"]
        )
        html = path.read_text(encoding="utf-8")
        assert "Metric -- L2" in html
        assert "Not available" in html
        assert (
            "&#x27;stubmetric&#x27; is registered level-less, but the gallery "
            "model has it in concepts, which is drawn at a level. Add it to "
            "GalleryModel.analytics as a PlotSpec instead."
        ) in html
        assert not (tmp_path / "matplotlib" / "stubmetric.L2.png").exists()

    def test_leveled_plot_added_to_analytics(self, tmp_path: Path) -> None:
        model = GalleryModel(concepts=[], analytics=[_spec("stub", "Leveled", "stub")])
        path = generate_gallery(
            result=None, output_dir=tmp_path, model=model, backends=["matplotlib"]
        )
        html = path.read_text(encoding="utf-8")
        assert "Not available" in html
        assert (
            "&#x27;stub&#x27; is registered at L2 and L3, but the gallery model "
            "has it in analytics, which is drawn level-less. Add it to "
            "GalleryModel.concepts as a PlotConcept instead."
        ) in html

    def test_single_level_plot_added_to_analytics(self, tmp_path: Path) -> None:
        model = GalleryModel(
            concepts=[], analytics=[_spec("stubfail", "One Level", "stubfail")]
        )
        path = generate_gallery(
            result=None, output_dir=tmp_path, model=model, backends=["matplotlib"]
        )
        assert (
            "&#x27;stubfail&#x27; is registered at L2, but the gallery model has "
            "it in analytics"
        ) in path.read_text(encoding="utf-8")

    def test_variant_at_an_unregistered_level(self, tmp_path: Path) -> None:
        concept = PlotConcept("stubfail", "Wrong Level", {Level.L3: _spec()})
        path = generate_gallery(
            result=None,
            output_dir=tmp_path,
            model=GalleryModel(concepts=[concept]),
            backends=["matplotlib"],
        )
        assert (
            "&#x27;stubfail&#x27; is registered at L2, but its PlotConcept has a "
            "variant at L3. Remove that variant, or register a renderer at L3."
        ) in path.read_text(encoding="utf-8")

    def test_reason_on_every_backend(self, tmp_path: Path) -> None:
        model = GalleryModel(concepts=[_l2_concept("stubmetric", "Metric")])
        path = generate_gallery(
            result=None,
            output_dir=tmp_path,
            model=model,
            backends=["plotly", "matplotlib"],
        )
        html = path.read_text(encoding="utf-8")
        assert html.count("Not available") == 2
        assert html.count('class="na-reason"') == 2

    def test_comparison_view_shows_the_reason(self, tmp_path: Path) -> None:
        model = GalleryModel(concepts=[_comparable_concept("stubmetric", "Metric")])
        path = generate_gallery(
            result=None, output_dir=tmp_path, model=model, view="comparison"
        )
        html = path.read_text(encoding="utf-8")
        assert html.count('class="na-reason"') == 2  # the L2 and L3 columns
        assert "Add it to GalleryModel.analytics as a PlotSpec instead." in html

    def test_one_mistake_logs_one_warning(self, tmp_path: Path) -> None:
        model = GalleryModel(concepts=[_comparable_concept("stubmetric", "Metric")])
        with warnings_logged() as messages:
            generate_gallery(
                result=None,
                output_dir=tmp_path,
                model=model,
                view="both",
                backends=["plotly", "matplotlib"],
            )
        assert len(messages) == 1  # four panels, one reason
        assert "is registered level-less" in messages[0]

    def test_unloadable_backend_says_so_once(self, tmp_path: Path) -> None:
        register_plot_backend("nosuch", "ob_analytics_no_such_backend_module")
        model = GalleryModel(concepts=[_comparable_concept()])
        with warnings_logged() as messages:
            path = generate_gallery(
                result=None,
                output_dir=tmp_path,
                model=model,
                view="both",
                backends=["matplotlib", "nosuch"],
            )
        html = path.read_text(encoding="utf-8")
        assert html.count("The &#x27;nosuch&#x27; backend could not be loaded") == 2
        assert (tmp_path / "matplotlib" / "stub.L2.png").exists()
        assert not (tmp_path / "nosuch").exists()
        assert len(messages) == 1
        assert "'nosuch' backend could not be loaded" in messages[0]

    def test_unknown_backend_names_the_typo(self, tmp_path: Path) -> None:
        path = generate_gallery(
            result=None,
            output_dir=tmp_path,
            model=GalleryModel(concepts=[_l2_concept()]),
            backends=["matplotib"],
        )
        html = path.read_text(encoding="utf-8")
        assert (
            "Unknown plot backend &#x27;matplotib&#x27;. "
            "Did you mean &#x27;matplotlib&#x27;?"
        ) in html
        assert "could not be loaded" not in html

    def test_value_error_on_import_names_the_backend(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A registered backend whose import raises ValueError (as a numpy
        # binary mismatch does) is a load failure, not an unknown name.
        (tmp_path / "ob_bad_backend.py").write_text("raise ValueError('bad build')\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        register_plot_backend("badbuild", "ob_bad_backend")
        path = generate_gallery(
            result=None,
            output_dir=tmp_path / "out",
            model=GalleryModel(concepts=[_l2_concept()]),
            backends=["badbuild"],
        )
        assert (
            "The &#x27;badbuild&#x27; backend could not be loaded: bad build"
        ) in path.read_text(encoding="utf-8")

    def test_comparison_view_loads_only_its_backend(self, tmp_path: Path) -> None:
        # The comparison view draws plotly alone, so a broken second backend
        # is never loaded and never reported.
        register_plot_backend("nosuch", "ob_analytics_no_such_backend_module")
        with warnings_logged() as messages:
            generate_gallery(
                result=None,
                output_dir=tmp_path,
                model=GalleryModel(concepts=[_comparable_concept()]),
                view="comparison",
                backends=["plotly", "nosuch"],
            )
        assert messages == []

    def test_other_backends_do_not_change_the_answer(self, tmp_path: Path) -> None:
        # bokeh draws the plot at L3, but the gallery draws matplotlib only,
        # which has no L3 renderer: the L3 variant is reported either way.
        RENDERERS.register(("stubfail", Level.L3, "bokeh"), _stub_bokeh)
        concept = PlotConcept("stubfail", "Wrong Level", {Level.L3: _spec()})
        path = generate_gallery(
            result=None,
            output_dir=tmp_path,
            model=GalleryModel(concepts=[concept]),
            backends=["matplotlib"],
        )
        assert "its PlotConcept has a variant at L3" in path.read_text(encoding="utf-8")

    def test_missing_backend_shows_bare_na(self, tmp_path: Path) -> None:
        # A plot with no renderer on one backend is not a mismatch: that
        # backend shows a bare "Not available", the other draws.
        RENDERERS.register(("stubmplonly", Level.L2, "matplotlib"), _stub_mpl)
        model = GalleryModel(concepts=[_l2_concept("stubmplonly", "Mpl Only")])
        path = generate_gallery(
            result=None,
            output_dir=tmp_path,
            model=model,
            backends=["plotly", "matplotlib"],
        )
        html = path.read_text(encoding="utf-8")
        assert html.count("Not available") == 1
        assert "na-reason" not in html.split("<body>", 1)[1]
        assert (tmp_path / "matplotlib" / "stubmplonly.L2.png").exists()

    def test_backend_not_asked_for_a_plot_it_does_not_draw(
        self, tmp_path: Path
    ) -> None:
        # The book replay is Plotly only.  A Matplotlib-only gallery (a plain
        # install without plotly) does not ask Matplotlib for it: no warning,
        # and the card says which backend draws it.
        def prepare() -> dict:
            raise AssertionError("prepared a panel no backend in the gallery draws")

        spec = PlotSpec("book_replay", "Replay", "book_replay", prepare)
        concept = PlotConcept("book_replay", "Replay", {Level.L2: spec})
        with warnings_logged() as messages:
            path = generate_gallery(
                result=None,
                output_dir=tmp_path,
                model=GalleryModel(concepts=[concept]),
                backends=["matplotlib"],
            )
        assert messages == []
        html = path.read_text(encoding="utf-8")
        assert html.count("Not available") == 1
        assert (
            "Only Plotly draws this plot, and this gallery does not use it."
        ) in html

    def test_drawing_backend_failed_to_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The gallery asked for the backend that draws the plot, but it failed
        # to load: its column says so, and the other column does not claim the
        # gallery does not use it.
        (tmp_path / "ob_bad_backend.py").write_text("raise ValueError('bad build')\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        register_plot_backend("badbuild", "ob_bad_backend")
        RENDERERS.register(("stubbadonly", Level.L2, "badbuild"), _stub_mpl)
        path = generate_gallery(
            result=None,
            output_dir=tmp_path / "out",
            model=GalleryModel(concepts=[_l2_concept("stubbadonly", "Bad")]),
            backends=["badbuild", "matplotlib"],
        )
        html = path.read_text(encoding="utf-8")
        assert "backend could not be loaded: bad build" in html
        assert "does not use" not in html
        assert html.count('class="na-reason"') == 1

    def test_a_failed_save_warns_and_the_card_says_why(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*args: object, **kwargs: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr("ob_analytics.visualization.gallery.save_figure", boom)
        with pytest.warns(UserWarning, match="persisting matplotlib") as caught:
            path = generate_gallery(
                result=None,
                output_dir=tmp_path,
                model=GalleryModel(concepts=[_l2_concept()]),
                backends=["matplotlib"],
            )
        assert len(caught) == 1
        assert "Saving the plot failed: disk full" in path.read_text(encoding="utf-8")

    def test_plot_no_backend_draws_still_warns(self, tmp_path: Path) -> None:
        # A plot that no backend draws at all is a mistake in the model.
        with pytest.warns(UserWarning, match="nosuchplot") as caught:
            path = generate_gallery(
                result=None,
                output_dir=tmp_path,
                model=GalleryModel(concepts=[_l2_concept("nosuchplot", "Nothing")]),
                backends=["matplotlib"],
            )
        assert len(caught) == 1
        assert "Drawing the plot failed" in path.read_text(encoding="utf-8")

    def test_matching_kinds_have_no_reason(self, tmp_path: Path) -> None:
        model = GalleryModel(concepts=[_l2_concept()], analytics=[_metric_spec()])
        path = generate_gallery(
            result=None, output_dir=tmp_path, model=model, backends=["matplotlib"]
        )
        assert "Not available" not in path.read_text(encoding="utf-8")


class TestBuildGalleryModel:
    def test_inventory_levels(self, tiny_bitstamp_orders_csv) -> None:
        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.pipeline import Pipeline

        result = Pipeline(source=BitstampSource()).run(str(tiny_bitstamp_orders_csv))
        model = build_gallery_model(result)

        keys = {c.key for c in model.concepts}
        # The unconditional order-book concepts are always present.  order_outcome
        # rides along because the pipeline emits aggressiveness_bps (it gates on
        # that column).
        assert {
            "trade_tape",
            "depth_heatmap",
            "order_activity",
            "cancellations",
            "events_histogram",
            "order_outcome",
            "queue_position",
        } <= keys
        # The concepts that ship both an aggregate (L2/MBP) and a per-order
        # (L3/MBO) face are the comparable ones: book_snapshot, depth_chart and
        # book_replay (aggregate vs per-order), order_activity (level changes
        # vs lifecycle Gantt), liquidity_at_touch (best size vs queue ages)
        # and trade_tape (price tape vs executions + maker lifecycles).
        # Cancellations is L3-only since #492: a price level cannot tell a
        # cancel from a fill.
        comparable = {c.key for c in model.concepts if c.comparable}
        assert comparable == {
            "book_snapshot",
            "depth_chart",
            "book_replay",
            "order_activity",
            "liquidity_at_touch",
            "trade_tape",
            "event_rate",
            "data_quality",
        }
        # The hidden-execution face needs LOBSTER's raw event type, so a
        # Bitstamp run keeps its card with that reason and no face.
        hidden = next(c for c in model.concepts if c.key == "hidden_executions")
        assert not hidden.variants
        assert "raw_event_type" in hidden.unavailable[Level.L3]
        # Every other concept exposes at least one face; comparable concepts
        # expose both, single-level concepts exactly one.  order_outcome is
        # L3-only.
        for c in model.concepts:
            if c is hidden:
                continue
            faces = {lvl for lvl in (Level.L2, Level.L3) if c.at(lvl) is not None}
            assert faces, f"{c.key} has no faces"
            if c.comparable:
                assert faces == {Level.L2, Level.L3}
            else:
                assert len(faces) == 1
        order_outcome = next(c for c in model.concepts if c.key == "order_outcome")
        assert order_outcome.at(Level.L2) is None
        assert order_outcome.at(Level.L3) is not None
        # The level-less analytics are the registered metrics; callers
        # append any other panel themselves.
        from ob_analytics.metrics import list_metrics

        assert sorted(p.name for p in model.analytics) == list_metrics()

    def test_no_built_in_card_is_misplaced(self, tiny_bitstamp_orders_csv) -> None:
        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.pipeline import Pipeline

        result = Pipeline(source=BitstampSource()).run(str(tiny_bitstamp_orders_csv))
        model = build_gallery_model(result)
        backends = ["plotly", "matplotlib", "bokeh"]
        for backend in backends:
            _load_backend(backend)
        for view in VIEWS:
            for card in _project(model, view, backends):
                for panel in card.panels:
                    assert _misplaced(panel, frozenset(backends)) == "", (
                        view,
                        card.title,
                    )

    def test_order_activity_l3_shares_depth_heatmap_window(
        self, tiny_bitstamp_orders_csv
    ) -> None:
        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.pipeline import Pipeline

        result = Pipeline(source=BitstampSource()).run(str(tiny_bitstamp_orders_csv))
        model = build_gallery_model(result)

        heatmap = next(c for c in model.concepts if c.key == "depth_heatmap").at(
            Level.L2
        )
        activity_l3 = next(c for c in model.concepts if c.key == "order_activity").at(
            Level.L3
        )
        assert heatmap is not None and activity_l3 is not None
        # order_activity.L3 reuses the same mid-anchored window as the depth
        # heatmap, so the per-order Gantt clips around the touch rather than its
        # own raw-price percentile (the cause of the solid-colour flood).
        assert (
            activity_l3.prep_kwargs["price_from"] == heatmap.prep_kwargs["price_from"]
        )
        assert activity_l3.prep_kwargs["price_to"] == heatmap.prep_kwargs["price_to"]

    def test_events_histogram_shares_depth_heatmap_window(
        self, tiny_bitstamp_orders_csv
    ) -> None:
        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.pipeline import Pipeline

        result = Pipeline(source=BitstampSource()).run(str(tiny_bitstamp_orders_csv))
        model = build_gallery_model(result)

        heatmap = next(c for c in model.concepts if c.key == "depth_heatmap").at(
            Level.L2
        )
        histogram = next(c for c in model.concepts if c.key == "events_histogram").at(
            Level.L2
        )
        assert heatmap is not None and histogram is not None
        # The price histogram clips to the same mid-anchored window as the depth
        # heatmap, so it shows the near-touch distribution instead of a single
        # 1px spike (q01-q99 of a heavy-tailed book still spans cancelled orders).
        assert histogram.prep_kwargs["price_from"] == heatmap.prep_kwargs["price_from"]
        assert histogram.prep_kwargs["price_to"] == heatmap.prep_kwargs["price_to"]

    def test_order_activity_l2_shares_depth_heatmap_window(
        self, tiny_bitstamp_orders_csv
    ) -> None:
        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.pipeline import Pipeline

        result = Pipeline(source=BitstampSource()).run(str(tiny_bitstamp_orders_csv))
        model = build_gallery_model(result)

        heatmap = next(c for c in model.concepts if c.key == "depth_heatmap").at(
            Level.L2
        )
        activity_l2 = next(c for c in model.concepts if c.key == "order_activity").at(
            Level.L2
        )
        assert heatmap is not None and activity_l2 is not None
        # The L2 map clips to the same mid-anchored window as the depth
        # heatmap so near-touch changes are not squished by far levels.
        assert (
            activity_l2.prep_kwargs["price_from"] == heatmap.prep_kwargs["price_from"]
        )
        assert activity_l2.prep_kwargs["price_to"] == heatmap.prep_kwargs["price_to"]

    def test_depth_heatmap_and_order_activity_carry_hidden_liquidity_overlay(
        self, tiny_bitstamp_orders_csv
    ) -> None:
        # #272: the depth heatmap and the L3 order-activity Gantt both receive
        # the (possibly empty) iceberg/hidden-trade overlay -- this tiny fixture
        # is too small to contain either, so this checks the wiring, not the
        # detection.
        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.pipeline import Pipeline
        from ob_analytics.visualization import plot_result

        result = Pipeline(source=BitstampSource()).run(str(tiny_bitstamp_orders_csv))
        model = build_gallery_model(result)

        heatmap = next(c for c in model.concepts if c.key == "depth_heatmap").at(
            Level.L2
        )
        activity_l3 = next(c for c in model.concepts if c.key == "order_activity").at(
            Level.L3
        )
        assert heatmap is not None and activity_l3 is not None
        # #580: the overlay is handed over when the face is drawn, not bound.
        for spec in (heatmap, activity_l3):
            data = spec.prepare(**spec.prep_kwargs)
            for key in ("iceberg_lines", "iceberg_refills", "hidden_trades"):
                assert data[key] is not None

        # No icebergs / no hidden trades on this fixture -- draws without error
        # (#272 acceptance: a run with neither must not raise).
        plot_result(result, "depth_heatmap", backend="matplotlib")
        plot_result(result, "order_activity", level="L3", backend="matplotlib")

    def test_gallery_settings_go_only_to_a_compute_that_takes_them(self) -> None:
        from typing import Any, cast

        from ob_analytics.metrics import METRICS
        from ob_analytics.visualization.gallery import _gallery_settings

        class OwnVpin:
            name = "vpin"

            def compute(self, result):
                return result

        run = cast("Any", None)
        assert _gallery_settings(METRICS.get("vpin"), run) == {"bucket_volume": "fit"}
        assert _gallery_settings(OwnVpin(), run) == {}

    def test_vpin_card_fits_its_buckets_and_says_so(
        self, bundled_sample_result, tmp_path: Path
    ) -> None:
        # A day's volume ÷ 50 fills one bucket on the half-hour sample.  The
        # gallery fits the buckets to the capture, raises no warning, and
        # says on the card how it sized them.
        model = build_gallery_model(bundled_sample_result)
        model = GalleryModel(
            concepts=[], analytics=[s for s in model.analytics if s.name == "vpin"]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            path = generate_gallery(
                None, tmp_path, model=model, backends=["matplotlib"]
            )
        html = path.read_text(encoding="utf-8")
        assert (tmp_path / "matplotlib" / "vpin.png").exists()
        assert "the capture&#x27;s total ÷ 100" in html
        assert 'class="card-note"' in html

    def test_hidden_liquidity_overlay_is_cut_to_the_price_band_of_its_face(
        self, bundled_sample_result
    ) -> None:
        # #640: the scene keeps the overlay of the whole run, and each face
        # gets the part inside the times and prices it draws.
        # The depth heatmap draws the whole run, so only the price band
        # cuts it.
        from ob_analytics.hidden_liquidity import (
            hidden_trades as find_hidden_trades,
            iceberg_slices,
        )
        from ob_analytics.schemas import HIDDEN_ORDER_ID

        result = bundled_sample_result
        model = build_gallery_model(result)
        heatmap = next(c for c in model.concepts if c.key == "depth_heatmap").at(
            Level.L2
        )
        assert heatmap is not None

        # #343: every maker on the bundled Bitstamp sample is a visible order,
        # so once the depth summary keeps crossed levels no trade prints
        # inside its spread.  Before, the summary dropped levels a stale quote
        # had crossed and 29 such trades were flagged.
        makers = result.trades["maker_event_id"].map(
            result.events.drop_duplicates("event_id").set_index("event_id")["id"]
        )
        assert makers.notna().all() and (makers != HIDDEN_ORDER_ID).all()
        full_hidden = find_hidden_trades(
            result.events, result.trades, result.depth_summary
        ).table
        assert full_hidden.empty
        overlay = _overlay(result)
        assert overlay["hidden_trades"].empty

        slices = iceberg_slices(result.events, result.trades)
        refills = overlay["iceberg_refills"]
        assert len(refills) == int((slices["slice"] > 1).sum())

        drawn = heatmap.prepare(**heatmap.prep_kwargs)
        low, high = heatmap.prep_kwargs["price_from"], heatmap.prep_kwargs["price_to"]
        in_band = refills[refills["price"].between(low, high)]
        assert not drawn["iceberg_refills"].empty
        assert set(drawn["iceberg_refills"].index) <= set(in_band.index)
        assert drawn["iceberg_refills"]["timestamp"].min() >= in_band["timestamp"].min()

    def test_a_failed_hidden_liquidity_overlay_warns_and_is_left_out(
        self, tiny_bitstamp_orders_csv, monkeypatch
    ) -> None:
        # #510: a UserWarning, since the package's logger is off by default.
        from ob_analytics import hidden_liquidity
        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.pipeline import Pipeline

        result = Pipeline(source=BitstampSource()).run(str(tiny_bitstamp_orders_csv))

        def broken(*args, **kwargs):
            raise RuntimeError("detector broke")

        monkeypatch.setattr(hidden_liquidity, "iceberg_slices", broken)
        model = build_gallery_model(result)
        heatmap = next(c for c in model.concepts if c.key == "depth_heatmap").at(
            Level.L2
        )
        assert heatmap is not None
        # #580: the detectors run when the face is drawn.
        with pytest.warns(UserWarning, match="hidden-liquidity overlay.*detector"):
            data = heatmap.prepare(**heatmap.prep_kwargs)
        assert data["iceberg_lines"] is None

    def test_hidden_liquidity_overlay_is_not_rescaled_on_a_legacy_float_result(
        self,
    ) -> None:
        # #272: display_result() only scales an *integer* price column, so a
        # pre-tick result already carrying display-unit floats is returned
        # unchanged (see its own "legacy-safe" docstring). The hidden-liquidity
        # overlay must honour the same rule -- applying ticks_to_price to an
        # already-float price would land icebergs/hidden trades off the axes
        # they are drawn on (236.50 -> 2.3650 at the default tick_size=0.01).
        from ob_analytics.config import PipelineConfig
        from ob_analytics.pipeline import PipelineResult
        from ob_analytics.schemas import HIDDEN_ORDER_ID

        ts = pd.Timestamp("2015-05-01 01:00:00", tz="UTC")

        def _at(**offset):
            return ts + pd.Timedelta(**offset)

        events = pd.DataFrame(
            [
                # Padding events set a 100s span, so the zoom window is the
                # busiest 50s of trading, which holds the two trades at ~50s
                # and not the one at the start.
                {
                    "event_id": 900,
                    "id": 900,
                    "timestamp": ts,
                    "price": 300.0,
                    "volume": 1.0,
                    "action": "created",
                    "direction": "ask",
                    "fill": 0.0,
                },
                {
                    "event_id": 901,
                    "id": 901,
                    "timestamp": _at(seconds=100),
                    "price": 300.0,
                    "volume": 1.0,
                    "action": "created",
                    "direction": "ask",
                    "fill": 0.0,
                },
                # A 2-slice iceberg (bid @236.50) at ~50s.
                {
                    "event_id": 1,
                    "id": 10,
                    "timestamp": _at(seconds=50),
                    "price": 236.50,
                    "volume": 100.0,
                    "action": "created",
                    "direction": "bid",
                    "fill": 0.0,
                },
                {
                    "event_id": 2,
                    "id": 10,
                    "timestamp": _at(seconds=50, milliseconds=100),
                    "price": 236.50,
                    "volume": 0.0,
                    "action": "changed",
                    "direction": "bid",
                    "fill": 100.0,
                },
                {
                    "event_id": 3,
                    "id": 11,
                    "timestamp": _at(seconds=50, milliseconds=100, microseconds=200),
                    "price": 236.50,
                    "volume": 100.0,
                    "action": "created",
                    "direction": "bid",
                    "fill": 0.0,
                },
                # A hidden maker fill at 0.05s, outside the zoom window.
                {
                    "event_id": 101,
                    "id": HIDDEN_ORDER_ID,
                    "timestamp": _at(milliseconds=50),
                    "price": 236.70,
                    "volume": 0.0,
                    "action": "changed",
                    "direction": "ask",
                    "fill": 5.0,
                },
                # A hidden maker fill at ~51s.
                {
                    "event_id": 100,
                    "id": HIDDEN_ORDER_ID,
                    "timestamp": _at(seconds=51),
                    "price": 236.60,
                    "volume": 0.0,
                    "action": "changed",
                    "direction": "ask",
                    "fill": 5.0,
                },
            ]
        )
        events["action"] = pd.Categorical(
            events["action"], categories=["created", "changed", "deleted"], ordered=True
        )
        events["direction"] = pd.Categorical(
            events["direction"], categories=["bid", "ask"]
        )

        trades = pd.DataFrame(
            {
                "timestamp": [
                    _at(milliseconds=50),
                    _at(seconds=50, milliseconds=100),
                    _at(seconds=51),
                ],
                "price": [236.70, 236.50, 236.60],
                "volume": [5.0, 100.0, 5.0],
                "direction": pd.Categorical(
                    ["buy", "sell", "buy"], categories=["buy", "sell"]
                ),
                "maker_event_id": [101, 2, 100],
                "taker_event_id": [49, 50, 51],
            }
        )
        depth_summary = pd.DataFrame(
            {
                "timestamp": [ts],
                "best_bid_price": [236.50],
                "best_bid_vol": [100.0],
                "best_ask_price": [237.00],
                "best_ask_vol": [50.0],
            }
        )
        # One depth row: the depth heatmap needs a depth table to draw.
        depth = pd.DataFrame(
            {
                "timestamp": [ts],
                "price": [236.50],
                "volume": [100.0],
                "direction": pd.Categorical(["bid"], categories=["bid", "ask"]),
            }
        )

        result = PipelineResult(
            events=events,
            trades=trades,
            depth=depth,
            depth_summary=depth_summary,
            config=PipelineConfig(),  # tick_size=0.01: any re-scaling is obvious
            level=Level.L3,
        )

        model = build_gallery_model(result)
        heatmap = next(c for c in model.concepts if c.key == "depth_heatmap").at(
            Level.L2
        )
        assert heatmap is not None
        refills = _overlay(result)["iceberg_refills"]
        hidden = _overlay(result)["hidden_trades"]

        assert not refills.empty
        assert refills["price"].iloc[0] == pytest.approx(236.50)
        # #640: the overlay covers the whole run, so the trade at 0.05s,
        # outside the zoom window, is kept too.
        assert hidden["price"].tolist() == pytest.approx([236.70, 236.60])
        assert hidden["best_bid_price"].tolist() == pytest.approx([236.50, 236.50])


def _draw(card: PlotSpec):
    from ob_analytics.visualization import plot

    return plot(card.plot_name, **card.prepare(**card.prep_kwargs))


class TestCardBuilders:
    def test_trade_imbalance_by_window_card_draws_a_band_for_each_window(
        self, result
    ) -> None:
        card = trade_imbalance_by_window_card(
            display_result(result).trades, windows=("5s", "15s")
        )
        assert card.title == "Trade Imbalance by Window"
        from ob_analytics.visualization import plot

        fig = plot(card.plot_name, **card.prepare(**card.prep_kwargs, min_trades=1))
        assert {t.get_text().strip() for t in fig.axes[0].texts} >= {"5s", "15s"}
        assert drawn(fig)["fillbetweenpolycollection"] > 0

    def test_trade_imbalance_by_window_card_says_when_every_window_is_thin(
        self, result
    ) -> None:
        card = trade_imbalance_by_window_card(
            display_result(result).trades, windows=("5s",)
        )
        fig = _draw(card)
        assert not drawn(fig)
        assert "Too few" in " ".join(t.get_text() for t in fig.axes[0].texts)

    def test_kyle_lambda_card_names_lambda_in_its_title(
        self, bundled_sample_result
    ) -> None:
        from ob_analytics.flow_toxicity import kyle_lambda

        shown = display_result(bundled_sample_result)
        fit = kyle_lambda(shown.trades, quotes=shown.depth_summary, window="30s")
        assert fit.n_windows >= 30
        card = kyle_lambda_card(fit)
        assert card.title == f"Kyle's Lambda (lambda={fit.lambda_:.4f})"
        # A point for each window in the regression.
        fig = _draw(card)
        assert drawn(fig)["pathcollection"] == len(fit.table)
        assert fig.axes[0].get_legend() is not None

    def test_kyle_lambda_card_with_too_few_windows_has_no_fit_line(
        self, bundled_sample_result
    ) -> None:
        from ob_analytics.flow_toxicity import KYLE_MIN_WINDOWS, kyle_lambda

        shown = display_result(bundled_sample_result)
        fit = kyle_lambda(shown.trades, quotes=shown.depth_summary)
        assert fit.n_windows < KYLE_MIN_WINDOWS
        card = kyle_lambda_card(fit)
        assert card.title == "Kyle's Lambda"
        fig = _draw(card)
        assert drawn(fig)["pathcollection"] == len(fit.table)
        assert not fig.axes[0].get_legend()
        assert "No fit line" in " ".join(t.get_text() for t in fig.axes[0].texts)

    def test_trading_halts_card_shades_each_halt(self, result) -> None:
        trades = display_result(result).trades
        halts = pd.DataFrame({"timestamp": trades["timestamp"].iloc[[2]]})
        card = trading_halts_card(trades, halts)
        assert card.title == "Trading Halts"
        assert drawn(_draw(card)) == {"line": len(trades), "rectangle": 1}


class TestBookFacesReadTheirOwnLevel:
    """The L2 book snapshot and depth chart read the depth table; the L3 faces
    read the per-order book.  On a LOBSTER file with too few levels the
    per-order book keeps orders that were cancelled outside those levels and
    crosses, while the depth table, read from the orderbook file, does not.
    The L3 faces draw the uncrossed per-order book, and their card says what
    it left out (#585)."""

    @staticmethod
    def _crossing_lobster_result(tmp_path):
        files = few.write_files(tmp_path, few.CROSSING_MESSAGES, few.CROSSING_ORDERBOOK)
        with pytest.warns(UserWarning, match="crossed"):
            return few.run(files)

    @staticmethod
    def _face(model, key, level):
        concept = next(c for c in model.concepts if c.key == key)
        spec = concept.at(level)
        assert spec is not None, f"{key} has no {level} face"
        return spec.prepare(**spec.prep_kwargs)

    @pytest.mark.parametrize("key", ["book_snapshot", "depth_chart"])
    def test_the_l2_face_of_a_few_level_lobster_run_is_not_crossed(
        self, tmp_path, key
    ) -> None:
        model = build_gallery_model(self._crossing_lobster_result(tmp_path))

        data = self._face(model, key, Level.L2)

        # At the snapshot the orderbook file shows bid 101.50 and ask 102.00.
        assert list(data["bids"]["price"]) == [pytest.approx(101.50)]
        assert list(data["asks"]["price"]) == [pytest.approx(102.00)]

    @pytest.mark.parametrize("key", ["book_snapshot", "depth_chart"])
    def test_the_l3_face_leaves_out_the_stale_order(self, tmp_path, key) -> None:
        model = build_gallery_model(self._crossing_lobster_result(tmp_path))

        data = self._face(model, key, Level.L3)

        # The ask at 101.00 was cancelled outside the one requested level, so
        # the per-order book still holds it, under the bid at 101.50.  The
        # face leaves it out, older than the bid, and the card says so.
        assert pytest.approx(101.00) not in list(data["asks"]["price"])
        assert pytest.approx(101.50) in list(data["bids"]["price"])
        assert (
            data["note"]
            == "The L3 book leaves out 1 ask order priced below the best bid."
        )

    def test_the_card_says_what_the_l3_faces_left_out(self, tmp_path) -> None:
        result = self._crossing_lobster_result(tmp_path)

        page = generate_gallery(result, tmp_path / "g", backends=["matplotlib"])

        # Once on the book snapshot card and once on the depth chart card.
        text = page.read_text()
        assert text.count("The L3 book leaves out 1 ask order priced below") == 2


class TestDisplayUnitsPreserveFaces:
    """``display_result`` changes units, and must change nothing else.

    ``build_gallery_model`` converts a whole result to display units once, so
    every face sees base-asset floats rather than the canonical integer lots.
    An analytic that reads sizes therefore has to give the same answer in both
    unit systems.  ``order_activity``'s L3 face is the one that failed: a
    lifecycle total cast to ``int64`` sent every sub-unit fill to zero, so the
    face drew a book of nothing but cancellations.
    """

    @staticmethod
    def _result(orders_csv):
        from ob_analytics.bitstamp import BitstampSource
        from ob_analytics.pipeline import Pipeline

        return Pipeline(source=BitstampSource()).run(str(orders_csv))

    def test_lifecycle_outcomes_survive_the_conversion(
        self, fractional_bitstamp_orders_csv
    ) -> None:
        from ob_analytics.book import order_lifecycles
        from ob_analytics.display import display_result

        result = self._result(fractional_bitstamp_orders_csv)
        canonical = order_lifecycles(result.events)
        displayed = order_lifecycles(display_result(result).events)

        # The fixture has to contain the outcome the bug erased, or this
        # passes for the wrong reason.
        assert (canonical["outcome"] == "filled").any()
        assert list(displayed["id"]) == list(canonical["id"])
        assert list(displayed["outcome"]) == list(canonical["outcome"])

    def test_order_activity_l3_draws_the_same_spans(
        self, fractional_bitstamp_orders_csv
    ) -> None:
        from ob_analytics.display import display_result
        from ob_analytics.visualization import prepare

        result = self._result(fractional_bitstamp_orders_csv)
        canonical = prepare.order_activity(result.events, level="L3")
        displayed = prepare.order_activity(display_result(result).events, level="L3")

        assert len(canonical["filled"]) > 0
        for fate in ("filled", "cancelled", "resting"):
            assert list(displayed[fate]["id"]) == list(canonical[fate]["id"]), (
                f"{fate} spans differ between canonical and display units"
            )
