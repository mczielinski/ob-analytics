---
title: CLI
---

# Command-Line Interface

The `ob-analytics` command is registered as a console entry point when the
package is installed. Its subcommands process a file (`process`), check a run's
data quality (`audit`), build a gallery (`gallery`), run the two demos
(`bitstamp-demo`, `lobster-demo`), record a live feed (`capture`) and list the
registered sources (`sources`).

```bash
ob-analytics process orders.csv -o results/
ob-analytics gallery results/ -o my_gallery/
ob-analytics bitstamp-demo orders.csv
ob-analytics lobster-demo /path/to/lobster_data --trading-date 2012-06-21
```

Pass `-v` / `--verbose` before the subcommand for debug-level logging. The
[CLI flag reference](cli-flags.md) lists every flag of every subcommand, and
[Run from the command line](../howto/cli.md) shows them in use.

::: ob_analytics.cli
