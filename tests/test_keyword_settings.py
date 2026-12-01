"""Every setting after the input tables is keyword-only (#577).

A function takes its input tables by position and everything else by keyword:
``bars(trades, rule="volume", threshold=0.5)``, never
``bars(trades, "volume", 0.5)``.  A setting that can be passed by position
makes a call site hard to read, and makes adding or reordering a setting a
silent break.

The check walks the functions the package root exports, the functions of the
analysis modules, and the public methods of ``PipelineResult``.  A parameter
may be taken by position when its annotation is a table or an array, or when
it is listed in ``POSITIONAL_INPUTS`` with the reason it is an input rather
than a setting.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Iterator

import pytest

import ob_analytics
from ob_analytics.depth import book_imbalance, summarize_depth
from ob_analytics.pipeline import PipelineResult

#: The analysis modules whose ``__all__`` functions are checked, beside the
#: package root.
ANALYSIS_MODULES = (
    "ob_analytics.analytics",
    "ob_analytics.bars",
    "ob_analytics.book",
    "ob_analytics.cost",
    "ob_analytics.depth",
    "ob_analytics.display",
    "ob_analytics.features",
    "ob_analytics.flow_toxicity",
    "ob_analytics.hidden_liquidity",
    "ob_analytics.metrics",
    "ob_analytics.quality",
    "ob_analytics.queue",
    "ob_analytics.scan",
    "ob_analytics.trade_sign",
)

#: Annotations that mark a parameter as an input table or array.
TABLE_TYPES = ("DataFrame", "Series", "ArrayLike", "ndarray")

#: Parameters that are inputs although their annotation is not a table, by
#: ``(function qualname, parameter)``.
POSITIONAL_INPUTS: dict[tuple[str, str], str] = {
    # The name a registry looks up, or the object it registers.
    ("get_bar_rule", "name"): "registry name",
    ("get_feature", "name"): "registry name",
    ("get_metric", "name"): "registry name",
    ("get_source", "name"): "registry name",
    ("register_bar_rule", "rule"): "the object registered",
    ("register_feature", "feature"): "the object registered",
    ("register_metric", "metric"): "the object registered",
    ("register_source", "name"): "registry name",
    ("register_source", "source_cls"): "the object registered",
    ("register_writer", "name"): "registry name",
    ("register_writer", "factory"): "the object registered",
    ("skip_reason", "metric"): "the metric checked",
    ("skip_reason", "result"): "the run checked",
    ("applicable_metrics", "result"): "the run checked",
    # The thing read, written or converted.
    ("load_data", "path"): "the file read",
    ("load_result", "path"): "the file read",
    ("save_data", "data"): "the tables written",
    ("save_data", "path"): "the file written",
    ("scan_table", "path"): "the folder read",
    ("scan_table", "table"): "the table read",
    ("read_table", "path"): "the folder read",
    ("read_table", "table"): "the table read",
    ("aggregate_by_time", "path"): "the folder read",
    ("aggregate_by_time", "table"): "the table read",
    ("summarize_depth_file", "path"): "the folder read",
    ("summarize_depth_file", "dest"): "the folder written",
    ("match_toy_orders", "orders"): "the toy orders matched",
    ("display_result", "result"): "the result converted",
    # Which measure or picture: the subject of the call, as a registry name.
    # A plot is registered under (concept, level), so level is half of the
    # key that names the picture, not a setting of it.
    ("PipelineResult.metric", "name"): "registry name",
    ("PipelineResult.plot", "concept"): "registry key, with level",
    ("PipelineResult.plot", "level"): "registry key, with concept",
}


def _checked() -> Iterator[tuple[str, Callable]]:
    seen: set[int] = set()
    modules = [ob_analytics] + [importlib.import_module(m) for m in ANALYSIS_MODULES]
    for module in modules:
        for name in module.__all__:
            func = getattr(module, name)
            if inspect.isfunction(func) and id(func) not in seen:
                seen.add(id(func))
                yield func.__qualname__, func
    for name, func in inspect.getmembers(PipelineResult, inspect.isfunction):
        if not name.startswith("_"):
            yield func.__qualname__, func


CHECKED = sorted(_checked(), key=lambda item: item[0])


def _positional(func: Callable) -> list[inspect.Parameter]:
    parameters = list(inspect.signature(func).parameters.values())
    if parameters and parameters[0].name == "self":
        parameters = parameters[1:]
    return [
        p
        for p in parameters
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
    ]


def _is_table(annotation: object) -> bool:
    """Whether every part of *annotation* but ``None`` is a table or an array.

    ``pd.DataFrame | None`` is a table; ``pd.Series | float`` is not, since
    the float makes it a setting that may also take a series.
    """
    parts = [part.strip() for part in str(annotation).split("|")]
    parts = [part for part in parts if part != "None"]
    return bool(parts) and all(
        any(kind in part for kind in TABLE_TYPES) for part in parts
    )


def test_a_table_annotation_must_be_a_table_throughout() -> None:
    assert _is_table("pd.DataFrame | None")
    assert _is_table("npt.ArrayLike")
    assert not _is_table("pd.Series | float | None")
    assert not _is_table("int")


@pytest.mark.parametrize(("qualname", "func"), CHECKED, ids=[q for q, _ in CHECKED])
def test_settings_are_keyword_only(qualname: str, func: Callable) -> None:
    settings = [
        p.name
        for p in _positional(func)
        if not _is_table(p.annotation) and (qualname, p.name) not in POSITIONAL_INPUTS
    ]
    assert not settings, (
        f"{qualname} takes {settings} by position; make every setting after "
        "the input tables keyword-only, or list a true input in "
        "POSITIONAL_INPUTS with the reason."
    )


def test_every_listed_input_exists() -> None:
    # A rename must not leave a stale entry that would excuse a new setting.
    found = {(q, p.name) for q, func in CHECKED for p in _positional(func)}
    assert set(POSITIONAL_INPUTS) <= found


@pytest.mark.parametrize(
    ("call", "names"),
    [
        (ob_analytics.bars, ("rule", "threshold")),
        (ob_analytics.features, ("rule", "threshold")),
        (PipelineResult.bars, ("rule", "threshold")),
        (PipelineResult.features, ("rule", "threshold")),
        (PipelineResult.book, ("at",)),
        (summarize_depth, ("depth_bps", "depth_bins")),
        (book_imbalance, ("levels",)),
        (ob_analytics.classify_trade_sign, ("sign_method", "quotes")),
        (ob_analytics.bulk_volume_classification, ("bucket_volume",)),
    ],
    ids=lambda value: getattr(value, "__qualname__", None),
)
def test_the_settings_the_issue_names_are_keyword_only(call, names) -> None:
    parameters = inspect.signature(call).parameters
    for name in names:
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY, name
