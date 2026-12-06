"""A live source of the kind a third-party package ships, for the CLI tests.

It is never streamed: the tests replace the capture loop.  What matters is its
settings class, whose fields cover each kind of flag ``capture`` builds.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import Field, SecretStr

from ob_analytics.config import Credential, SourceSettings
from ob_analytics.protocols import FeedType, Level
from ob_analytics.sources import CliOption

TOKEN_ENV = "OB_ANALYTICS_FAKE_PLUGIN_TOKEN"


class FakePluginSettings(SourceSettings):
    market: Annotated[str, CliOption(help="The market to follow")]
    depth: Annotated[
        int, CliOption(help="Levels a side", flag="levels"), Field(gt=0)
    ] = 10
    speed: float = 1.0
    book_side: Literal["bid", "ask"] = "bid"
    resolution: Level | None = None
    fast: bool = False
    where: Path | None = None
    token: Annotated[
        SecretStr | None, Credential(env=TOKEN_ENV, issued_at="https://example.test")
    ] = None
    handle: Any = None


class FakePluginSource:
    name = "fakeplugin"
    level = Level.L3
    feed_type = FeedType.MATCHED_BOOK
    settings_class: ClassVar[type[SourceSettings]] = FakePluginSettings

    def __init__(self, *, settings: FakePluginSettings | None = None) -> None:
        self.settings = FakePluginSettings.resolve(settings, source=self.name)

    async def snapshot(self, config: Any) -> AsyncIterator[dict[str, Any]]:
        return
        yield {}  # pragma: no cover - makes this an async generator

    async def stream(self, config: Any) -> AsyncIterator[tuple[str, Any, Any]]:
        await asyncio.sleep(3600)
        yield ("order", {}, None)  # pragma: no cover

    async def shutdown_synthetic_events(self) -> AsyncIterator[dict[str, Any]]:
        return
        yield {}  # pragma: no cover


class ClashingSettings(SourceSettings):
    minutes: int = 3


class ClashingSource(FakePluginSource):
    """Its settings have a field named like one of the capture's own flags."""

    name = "clashing"
    settings_class: ClassVar[type[SourceSettings]] = ClashingSettings

    def __init__(self, *, settings: ClashingSettings | None = None) -> None:
        self.settings = ClashingSettings.resolve(settings, source=self.name)
