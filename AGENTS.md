# AGENTS.md

## Code comments

Write code in `ob_analytics/`, `scripts/` and `tests/` with no comments: say it
with a name, a docstring or a test, and record a decision in `adr/`.
`scripts/check_comments.py` fails when a file gains one. Tool directives such
as `noqa` and `ty: ignore` pass. After removing comments, run it with
`--update` to lower the recorded counts.

## Agent skills

Configuration for the engineering skills lives in **`.agents/`**, not
`docs/agents/`. Everything under `docs/` is published to the public
documentation site, and these files are internal. A skill that looks for
`docs/agents/<name>.md` and doesn't find it should read `.agents/<name>.md`
instead — the setup is present, only the directory differs.

### Issue tracker

GitHub Issues on `mczielinski/ob-analytics`. See `.agents/issue-tracker.md`.

### Triage labels

The five canonical triage labels, unchanged. See `.agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` and `adr/` at the repo root. See `.agents/domain.md`.
