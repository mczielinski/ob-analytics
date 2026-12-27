# Contributing

Thanks for your interest in `ob-analytics`. This document covers the
day-to-day mechanics of working on the package.

## Project layout

```
ob_analytics/        # the package (flat layout)
tests/               # pytest suite
docs/                # zensical site sources (rendered to site/)
scripts/             # CI checks, docs builders, the speed check, maintenance tools
ARCHITECTURE.md      # design decisions, class diagram, module map
CHANGELOG.md         # Keep-a-Changelog format
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the pipeline stages, protocol
interfaces, and per-module responsibilities.

### What is in `scripts/`

| Script | What it does |
|---|---|
| `check_comments.py` | fails when a Python file gains a comment (see [Code style](#code-style)) |
| `check_doc_examples.py` | runs the Python code blocks on each docs page and reports failures |
| `check_links.py` | fails if the built site has broken internal links or anchors |
| `check_wheel_contents.py` | checks that a wheel holds only the package and its metadata |
| `smoke_wheel.py` | checks that a core-only install of the package works |
| `cli_reference.py` | writes `docs/api/cli-flags.md` from the command's own parser; `--check` fails if it is stale |
| `build_tutorial.py` | executes the tutorial chapters and renders them into `docs/tutorial/` |
| `build_gallery.py` | renders the example gallery into `docs/gallery/` |
| `make_hero.py` | regenerates the hero image in `README.md` and on the docs home page |
| `render_face_images.py` | writes a screenshot of each Plotly and Bokeh plot of the sample gallery, for a person to look at |
| `bench_scale.py` | [the speed check](#the-speed-check) |
| `roadmap.py` | writes the roadmap views in epic #124 and in each goal issue from GitHub's issue graph and `roadmap-groups.toml`; the `roadmap` workflow runs it |
| `databento_bbo_check.py` | checks the book rebuilt from a Databento MBO file against Databento's own best bid and offer |
| `databento_window.py` | sizes a Databento MBO query, downloads one window, and replays it |

## Environment

The project uses [`uv`](https://github.com/astral-sh/uv) for dependency
management and Python 3.11+. `uv.lock` is committed for reproducible installs.

```bash
git clone https://github.com/mczielinski/ob-analytics.git
cd ob-analytics
uv sync --group dev --extra interactive
uv run pre-commit install
```

`--extra interactive` pulls Plotly (only needed if you touch the Plotly
backend or run the interactive parts of the test suite).

## Tests, lint, type check

The commands the `lint`, `typecheck` and `test` jobs of CI run:

```bash
uv run pytest tests/ -v -m "not long_day"
uv run ruff check ob_analytics/ tests/ scripts/
uv run ruff format --check ob_analytics/ tests/ scripts/
uv run python scripts/check_comments.py
uv run ty check ob_analytics/ tests/ scripts/
```

`-m "not long_day"` leaves out `tests/test_plot_budgets.py`, which draws every
plot on a generated day of about 500,000 trades and needs about 5 GB and two
minutes. CI runs it: there the command is `pytest tests/ -q --durations=15 -n
auto --dist loadfile` with every extra but `bokeh` installed (Bokeh comes with
the `dev` group), and with coverage on Python 3.11. `-n auto --dist loadfile` spreads the tests over the runner's cores and
keeps each module on one worker. Add `-n auto --dist
loadfile` locally for the same.

Coverage:

```bash
uv run pytest tests/ --cov=ob_analytics --cov-report=term-missing
```

Pre-commit (`ruff-check --fix`, `ruff-format`, `no-comments`, `ty check`, and
the standard file checks such as trailing whitespace and large files) runs
automatically on `git commit` once `pre-commit install` has been run.

### Correctness gates

Three kinds of test hold the numbers steady while the engine, the dataframe
library, and the schema change underneath them (issue #143). All run under
`pytest tests/` in CI, so a mismatch fails the run.

- **Golden output.** `tests/test_golden_synth.py`,
  `tests/test_regression_snapshot.py` and `tests/test_golden_sources.py` hash
  fixed pipeline runs — a seeded synthetic L3 session, the bundled Bitstamp
  sample, a five-message LOBSTER day and a toy price-level (L2) session — and
  compare against a recorded baseline. `order_book`, `order_lifecycles`,
  `queue_positions`, and depth are covered. A changed number fails the test;
  re-record the baseline only when the change is intended, in its own
  labelled commit.
- **Property.** `tests/test_properties_schema.py` and
  `tests/test_properties_lobster.py` use Hypothesis to hold the schema rules
  over many generated inputs: time goes forward, the book does not cross after
  an uncross, and volume adds up.
- **Boundary.** `tests/test_engine_boundary.py` parses the engine's own sources
  to prove it imports no pandas and nothing from the layers above it, and that
  only `_engine_frames.py` converts frames to engine arrays (issue #136).
  `tests/test_layer_imports.py` holds every other layer to the import rule of
  `adr/0001` the same way: a layer imports from the layers below it, never
  from one above. A new module must be given a layer in its `LAYER_OF` table,
  or the test fails.

### The speed check

`scripts/bench_scale.py` times each stage of a run — load, order types, price
level volume, depth metrics, aggressiveness, queue positions — over the bundled
sample and a seeded synthetic session of about the same size, and compares the
result with `bench-baseline.json` (issue #144). CI runs it on every pull
request. It fails when a stage takes more than one and a half times its
baseline time, or more than 15% more peak memory than its baseline.

Each stage is timed three times, and the fastest time is kept, because other
work on the machine only adds time. Runners also differ in speed, so each run
also times a small fixed numpy and pandas workload, the reference. A stage's
seconds are scaled by the baseline's reference time over this run's before
they are compared. A runner that is twice as slow takes twice as long at the
reference too, so it does not read as a slow-down. A baseline recorded before
the reference existed has no reference time. Its seconds are compared as they
are, at twice the baseline, and the script asks for a new baseline.

A stage that runs for under a second is not judged on time: at that length the
spread between two runs of identical code is wider than any slow-down worth
finding. Each run is measured in its own process, because peak RSS only rises,
so two runs in one process would report the larger one's peak for both.

Time on a shared runner is noisy, so the speed check need not pass before a
merge (see [CI checks](#ci-checks)). A failure on time alone is often noise:
run the job again before you look for a cause. A failure on peak memory is
usually real.

```bash
uv run python scripts/bench_scale.py                    # check the baseline
uv run python scripts/bench_scale.py --runs synth       # one workload only
uv run python scripts/bench_scale.py --envelope         # the scale table
```

Seconds belong to the machine that measured them, so the committed baseline is
recorded on the CI runner, not on a laptop: run the `bench` workflow by hand
with `record` set, download the `bench-baseline` artifact, and commit it in its
own labelled commit. Any run will do: the reference time scales the seconds
to the runner's speed, so a baseline from a fast runner no longer fails on a
slow one. Locally the script says which machine the baseline came from when
it is not the one in front of you, so a failure there is a hint, not a
verdict.

### CI checks

These are the checks a pull request can run. All of them except the speed
check should pass before a merge. Nothing enforces that: `main` has no branch
protection and no required checks, so the maintainer reads the checks before
merging. The names are the check names GitHub shows.

A pull request does not run all of them:

- The CI workflow is skipped for a pull request that changes only prose or
  only another workflow. Prose is the root Markdown files, `adr/` and `docs/`,
  except the files the tests read: `ARCHITECTURE.md`, `docs/notebooks/`,
  `docs/extending.md`, `docs/schema.md` and `docs/api/`. A change to one of
  those runs CI.
- The `scope` job then decides how much of CI runs. The **full** set runs on a
  push to `main`, on a Dependabot pull request, and on a pull request that
  changes `pyproject.toml`, `uv.lock` or `.github/workflows/ci.yml`. Any other
  pull request leaves out the jobs marked *full only* below; they run on
  `main` after the merge.
- The Docs `build` and `examples` jobs run on a pull request only when its
  `changes` job finds a change to something the site is built from: `docs/`,
  `ob_analytics/`, the four scripts the build uses, `zensical.toml`,
  `pyproject.toml`, `uv.lock`, `CHANGELOG.md`, `ARCHITECTURE.md` or
  `docs.yml`. Otherwise they are skipped, which GitHub counts as passed.

| Check | Workflow | Runs when | What it does |
|---|---|---|---|
| `scope` | CI | every CI run | decides whether this run is full |
| `lint` | CI | every CI run | `ruff check`, `ruff format --check` and `scripts/check_comments.py` |
| `typecheck` | CI | every CI run | `ty check` with every extra but `bokeh` installed; Bokeh comes with the `dev` group |
| `test (3.11)`, `test (3.14)` | CI | every CI run | the test suite with the same extras, from `uv.lock` |
| `test (3.12)`, `test (3.13)` | CI | full only | the same, on the two middle Pythons |
| `macos-smoke` | CI | full only | the test suite on macOS, Python 3.12, with the `interactive` and `live` extras only |
| `windows` | CI | full only | the core and offline tests on Windows; live capture is Linux and macOS only |
| `lowest-deps` | CI | full only | the test suite with every extra, each direct dependency at its lowest allowed version, on Python 3.11 |
| `wheel` | CI | every CI run | builds the wheel, checks its contents with `scripts/check_wheel_contents.py`, installs it with no extras and runs `scripts/smoke_wheel.py` |
| `backtest-parity` | CI | every CI run | the hftbacktest and Nautilus Trader parity tests, with the `backtest-engines` group |
| `notebooks` | CI | every CI run | runs the tutorial notebooks |
| `changes` | Docs | every pull request | finds whether the pull request changes anything the site is built from |
| `build` | Docs | when `changes` says so; every push to `main` that changes a site input | builds the tutorial, the gallery and the site, and checks the site's links with `scripts/check_links.py` |
| `examples` | Docs | the same as `build` | runs the Python code blocks of the docs pages with `scripts/check_doc_examples.py` |
| `speed` | bench | every pull request and push to `main` | the speed check; fails on a slow-down or a rise in peak memory, and is not needed for a merge |

A release runs the same smoke script on the wheel it publishes, and refuses a
commit whose CI run did not pass (see [Releasing](#releasing)).

The weekly pre-commit autoupdate pull request is opened with `GITHUB_TOKEN`,
and GitHub does not start workflows for such a pull request, so it shows no
checks. Close and reopen it to start them.

On Windows, `tests/conftest.py` leaves out the live-capture test modules and
the speed check's tests, which need the POSIX `resource` module. Add a new
live-capture test module to its `LIVE_CAPTURE_TESTS` list, and a new test that
needs a POSIX-only module to `POSIX_ONLY_TESTS`.

## Code style

- **Ruff** for both lint and format — no black, no isort.
- **`ty`** (Astral) for type checking, not mypy. The package ships `py.typed`;
  please keep public signatures fully typed.
- **NumPy-style docstrings**. The API site is generated by `mkdocstrings`
  with `docstring_style = "numpy"` (see `zensical.toml`).
- Public symbols belong in `ob_analytics.__all__`. Private helpers go into
  modules prefixed with `_` (e.g. `_utils.py`).
- **No comments** in `ob_analytics/`, `scripts/` and `tests/`. Say it with a
  name, a docstring or a test, and record a decision in `adr/`. Tool
  directives (`noqa`, `type:`, `ty:`, `pragma:`, `fmt:`, `ruff:`) pass.
  `scripts/check_comments.py` enforces it, in the `lint` job and as the
  `no-comments` pre-commit hook: comments written before the rule are counted
  per file in `scripts/comment_baseline.json`, and the check fails when a file
  holds more than its count, or fewer. After removing comments, run
  `uv run python scripts/check_comments.py --update` to lower the counts;
  `--list <file>` prints the comments it finds in a file.

## Architectural conventions

- **DataFrames end to end — except inside the engine.** New stages should
  accept and return DataFrames; the column-list constants + validators in
  `schemas.py` document the column contract. The one exception is
  `ob_analytics/engine/`, the order-book rebuild: it takes and returns NumPy
  arrays and imports no pandas, so it can be replaced with a faster
  implementation without the rest moving (issue #136, `adr/0001`).
  `_engine_frames.py` converts between the two; put nothing else there and add
  no pandas import under `engine/` — `tests/test_engine_boundary.py` enforces
  both.
- **Protocols, not inheritance.** New extension points should be declared as
  `typing.Protocol` in `protocols.py`. What belongs to one venue goes in a
  `<Venue>Source` class that satisfies the `Source` protocol; nothing is
  subclassed.
- **File sources share one shape.** `bitstamp.py`, `lobster.py`,
  `databento.py` and `depth_csv.py` each hold a `<Venue>Loader`, a
  `<Venue>TradeReader`, a `<Venue>Writer` and a `<Venue>Source`
  (`BitstampLoader`, `LobsterLoader`, `DatabentoLoader`, `DepthCsvLoader`,
  and so on). A new file source should follow the same pattern.
- **`PipelineConfig` is the single source of tuning.** New numeric thresholds
  go on `PipelineConfig`, not as bare module-level literals. The engine cannot
  import `config.py`, so its thresholds are keyword arguments on the engine
  function instead, with the default named and documented next to it (see
  `order_lifecycles`'s `fill_tolerance`).
- **No `print`, no `plt.show`, no `assert`.** Use `loguru` for logging,
  return figures from plot functions, and raise from `exceptions.py`.

## Adding a new source

For the full, copy-pasteable walkthrough of every extension point — a new
source, export format, plot, metric, bar rule, or feature — see
[docs/extending.md](docs/extending.md). The summary below covers a new
built-in file source.

1. Create `ob_analytics/<venue>.py` with `<Venue>Loader`, `<Venue>TradeReader`
   (or another type satisfying `TradeReader`), and a `<Venue>Source` class
   with `name = "<venue>"`. There is no base class: `Source` and
   `OfflineSource` are structural `Protocol`s in `protocols.py`. The source:
   - declares `settings_class` (a `SourceSettings` subclass) and is built as
     `<Venue>Source(settings=...)`, from settings of that class or `None` for
     the defaults; `register_source` refuses a class without either;
   - states `level` (`Level.L2` / `Level.L3`) and `feed_type` (`FeedType`);
   - implements the two `OfflineSource` factories, which take
     `(config: PipelineConfig, ctx: RunContext)`:
     `create_loader(config, ctx)` returns an `EventLoader` (L3) or a
     `DepthLoader` (L2), and `create_trade_reader(config, ctx, loader)`
     returns a `TradeReader` (`loader` is the run's loader, for trades that
     come off the same read).

   Two more protocols are optional, and a source leaves out the ones it does
   not use:
   - `SupportsWriter`: `create_writer(config, ctx) -> DataWriter`, for a
     source that writes its own format (add a `<Venue>Writer`; the writer
     declares a `target`, a folder or a file);
   - `SupportsComputeDepth`:
     `compute_depth(events, config, path, ctx, loader) -> tuple[depth, depth_summary] | None`,
     for a venue that ships its own depth; return `None` to fall back to the
     standard `price_level_volume` → `summarize_depth` path.

   A source that captures a live feed implements `LiveSource` as well; see
   "The live capability" in `docs/extending.md`.

   Auxiliary per-source tables (e.g. LOBSTER trading halts / cross trades /
   hidden executions) ride on the loader itself — expose them as an attribute
   such as `loader.trading_halts` and feed them to the gallery as a card
   (`trading_halts_card` in `visualization/gallery.py` is the example); they
   are not attached to `PipelineResult`.

   Per-run parameters that vary across runs of the same source (e.g. LOBSTER
   `trading_date`) belong on `RunContext`, not on the source's constructor.
2. Register at the bottom of the module:
   `register_source("<venue>", <Venue>Source)`, as `bitstamp.py` and
   `lobster.py` do. Registration runs on import, so import the module from
   `ob_analytics/__init__.py`.
3. Add `docs/api/<venue>.md` and an entry in `zensical.toml` nav.
4. Add a row to the data-formats table and the module map in
   `ARCHITECTURE.md`, and give the module a layer in
   `tests/test_layer_imports.py`.
5. Add tests under `tests/test_<venue>*.py`.

## Commit messages

Follow the existing log style: one plain sentence in the imperative that says
what the change does, with a capital first letter, no type or scope prefix and
no full stop.

```
Break plot lines at long gaps and draw hidden-liquidity marks over the whole axis
Colour the depth bands from the theme's side colours
Split the plot data module by plot family
Hold the last readable mid on the trade tape line
```

## Changelog

User-visible changes go under `## [Unreleased]` in `CHANGELOG.md` in the
appropriate section (`Breaking` / `Added` / `Changed` / `Removed` / `Fixed`).
Keep entries short.

No alias is kept for an old name before 1.0. A change that renames or removes
a public name, a column, a CLI flag or a file therefore also adds a row to
the tables under `### Moving from 0.1`, at the top of `[Unreleased]`, which
give each old name and what replaces it.

## Releasing

Versioning follows [semantic versioning](https://semver.org). The version is
single-sourced in `pyproject.toml` (`[project].version`) and exposed at runtime
as `ob_analytics.__version__`.

To cut a release:

1. Move the `## [Unreleased]` entries in `CHANGELOG.md` under a new
   `## [X.Y.Z] - YYYY-MM-DD` heading.
2. Bump `version` in `pyproject.toml` to `X.Y.Z`.
3. Commit, then tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`.

`.github/workflows/release.yml` then checks that the CI run on the tagged
commit passed (it waits while that run is still going), builds the sdist +
wheel, runs `scripts/smoke_wheel.py` on the wheel installed with no extras,
checks the tag matches the package version, publishes to **PyPI via trusted
publishing** (OIDC — no stored token), and creates a GitHub Release from the
changelog section. A manual **workflow_dispatch** run publishes to **TestPyPI**
as a dry run, after the same checks.

**One-time setup (repo owner):** register trusted publishers at
<https://pypi.org/manage/account/publishing/> and
<https://test.pypi.org/manage/account/publishing/> — project `ob-analytics`,
owner `mczielinski`, repo `ob-analytics`, workflow `release.yml`, environments
`pypi` / `testpypi`.

## Documentation

API pages are auto-generated from docstrings; keep docstrings accurate.

```bash
uv run python scripts/build_tutorial.py   # execute tutorial chapters -> docs/tutorial/*.md
uv run python scripts/build_gallery.py    # render the example gallery -> docs/gallery/
uv run zensical serve                     # local preview
uv run zensical build                     # static site in site/
uv run python scripts/check_links.py site # broken internal links and anchors
```

Tutorial chapters are jupytext py:percent scripts in `docs/tutorial/src/`;
`scripts/build_tutorial.py` executes them and renders markdown + figures
into `docs/tutorial/` (gitignored — CI rebuilds them on every docs build,
so a chapter that stops running fails the build). `scripts/build_gallery.py`
does the same for the example gallery. Run both before `zensical` locally or
the Tutorial and Examples nav entries will point at missing pages.

If you change the public API surface, update:

- the `__all__` list in `ob_analytics/__init__.py`
- the relevant `docs/api/<module>.md` page (add `::: <symbol>` blocks)
- `ARCHITECTURE.md`'s class diagram or module map if structural
- `docs/api/cli-flags.md`, if a CLI flag changed: regenerate it with
  `uv run python scripts/cli_reference.py`

Tests fail when one of these is left behind: `tests/test_public_api.py`
(`__all__`), `tests/test_api_pages.py` (the API pages),
`tests/test_module_map.py` (the module map), `tests/test_schema_doc.py` (the
schema page) and `tests/test_cli_reference.py` (the CLI flag page).

## Reporting issues

Open a GitHub issue with:

- ob-analytics version (`pip show ob-analytics`) and Python version
- A minimal reproduction (the bundled `sample_csv_path()` is a good starting
  point if applicable)
- The full traceback and any logs (`-v` on the CLI; `logger.enable("ob_analytics")` in code)
