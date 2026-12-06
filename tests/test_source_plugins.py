"""Entry-point plug-in discovery for data sources (issue #137).

The headline acceptance: a source that lives outside the core package is
discovered and registered through the ``ob_analytics.sources`` entry-point
group, with **no edit to ob-analytics**, and then drives the pipeline like any
built-in.  The "third-party package" is stood up here by monkeypatching
``importlib.metadata.entry_points`` so the test stays offline and needs no real
install.  The loader every registry shares is tested in ``test_plugins.py``.
"""

from __future__ import annotations

from typing import ClassVar

import pandas as pd
import pytest

from ob_analytics import _registry, sources
from ob_analytics.config import PipelineConfig, SourceSettings
from ob_analytics.pipeline import Pipeline
from ob_analytics.protocols import FeedType, Level, OfflineSource, RunContext, Source


class FakeSource:
    """A stand-in third-party L2 source, defined entirely outside the core.

    Reuses the shared L2 loader / trade reader (issue #98) — exactly how a real
    plug-in would — so a full ``Pipeline`` run proves the source is usable, not
    just registered.
    """

    name = "faketest"
    level = Level.L2
    feed_type = FeedType.MATCHED_BOOK
    settings_class: ClassVar[type[SourceSettings]] = SourceSettings

    def __init__(self, *, settings: SourceSettings | None = None) -> None:
        self.settings = SourceSettings.resolve(settings, source=self.name)

    def create_loader(self, config: PipelineConfig, ctx: RunContext):
        from ob_analytics.depth_csv import DepthCsvLoader

        return DepthCsvLoader(config)

    def create_trade_reader(self, config: PipelineConfig, ctx: RunContext, loader):
        from ob_analytics.depth_csv import DepthCsvTradeReader

        return DepthCsvTradeReader(config)


class OldSource:
    """A plug-in written before sources declared their settings class."""

    name = "oldtest"
    level = Level.L2
    feed_type = FeedType.MATCHED_BOOK
    settings = SourceSettings()


class _FakeEntryPoint:
    """Minimal stand-in for ``importlib.metadata.EntryPoint``."""

    def __init__(self, name: str, source_cls: type) -> None:
        self.name = name
        self.value = f"tests.test_source_plugins:{source_cls.__name__}"
        self._source_cls = source_cls

    def load(self):
        return self._source_cls


def _fake_entry_points(*, group: str | None = None):
    if group == sources.ENTRY_POINT_GROUP:
        return [_FakeEntryPoint("faketest", FakeSource)]
    return []


@pytest.fixture
def discovered_plugin(monkeypatch, restore_registries):
    """Discover the fake plug-in through the (monkeypatched) entry points."""
    monkeypatch.setattr(_registry, "entry_points", _fake_entry_points)
    registered = sources.load_source_plugins(force=True)
    assert "faketest" in registered
    return registered


class TestEntryPointDiscovery:
    def test_registers_without_editing_core(self, discovered_plugin):
        # The plug-in is now in the one shared registry, found by name.
        assert "faketest" in sources.list_sources()
        assert sources.get_source("faketest") is FakeSource

    def test_registered_source_satisfies_the_protocols(self, discovered_plugin):
        src = sources.get_source("faketest")()
        assert isinstance(src, Source)
        assert isinstance(src, OfflineSource)
        assert src.level is Level.L2
        assert src.feed_type is FeedType.MATCHED_BOOK

    def test_plugin_source_drives_the_pipeline(self, discovered_plugin, tmp_path):
        # Prove usability end-to-end: a Pipeline built from the plug-in name
        # runs the L2 path on a tiny depth CSV.
        pd.DataFrame(
            {
                "timestamp": [1_700_000_000_000, 1_700_000_000_001],
                "side": ["bid", "ask"],
                "price": [100.0, 101.0],
                "volume": [5.0, 3.0],
            }
        ).to_csv(tmp_path / "depth.csv", index=False)

        result = Pipeline.from_source("faketest").run(tmp_path)
        assert result.level is Level.L2
        assert len(result.depth) == 2


class TestTheSourceShapeIsChecked:
    def test_an_old_plug_in_is_skipped_with_the_fix(
        self, monkeypatch, restore_registries
    ):
        def entry_points(*, group: str | None = None):
            if group == sources.ENTRY_POINT_GROUP:
                return [
                    _FakeEntryPoint("oldtest", OldSource),
                    _FakeEntryPoint("faketest", FakeSource),
                ]
            return []

        monkeypatch.setattr(_registry, "entry_points", entry_points)
        with pytest.warns(UserWarning, match="oldtest") as caught:
            registered = sources.load_source_plugins(force=True)
        assert registered == ["faketest"]
        assert "settings_class: ClassVar[type[SourceSettings]]" in str(
            caught[0].message
        )
        assert "oldtest" not in sources.list_sources()

    def test_a_settings_class_that_is_not_source_settings_is_refused(
        self, restore_registries
    ):
        class NotSettings(FakeSource):
            settings_class = dict  # ty: ignore[invalid-assignment]

        with pytest.raises(TypeError, match="must declare the class of its settings"):
            sources.register_source("notsettings", NotSettings)

    def test_a_constructor_without_settings_is_refused(self, restore_registries):
        class NoSettingsArgument(FakeSource):
            def __init__(self) -> None:
                super().__init__()

        with pytest.raises(TypeError, match="must take its settings as a keyword"):
            sources.register_source("noarg", NoSettingsArgument)

    def test_a_constructor_whose_settings_have_no_default_is_refused(
        self, restore_registries
    ):
        class SettingsRequired(FakeSource):
            def __init__(self, settings: SourceSettings) -> None:
                super().__init__(settings=settings)

        with pytest.raises(TypeError, match="as a keyword with a default"):
            sources.register_source("required", SettingsRequired)

    def test_an_old_source_object_given_to_the_pipeline_names_the_fix(self):
        class OldOffline(OldSource):
            def create_loader(self, config, ctx):
                raise NotImplementedError

            def create_trade_reader(self, config, ctx, loader):
                raise NotImplementedError

        with pytest.raises(TypeError, match="must declare the class of its settings"):
            Pipeline(source=OldOffline())  # ty: ignore[invalid-argument-type]
