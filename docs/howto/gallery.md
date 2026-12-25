---
title: Build the plot gallery
---

# Build the plot gallery

The gallery is one HTML page with a card for every plot a run can draw. It is
the quickest way to look at a new capture: build it, open the page, and read
the note under each card for what the plot shows and what it leaves out.

## From the command line

`ob-analytics process` saves a run, and `--gallery` builds the page with it.
`ob-analytics gallery` builds the page from a run that is already saved:

```bash
ob-analytics process orders.csv -o results/ --gallery
ob-analytics gallery results/ -o my_gallery/ --view comparison --title "BTC/USD, 2 May"
```

Both take the same three options (see the [CLI flags](../api/cli-flags.md)):

| Flag | What it sets |
|---|---|
| `--view` | Which faces to draw: `l2`, `l3`, `both` (the default) or `comparison` |
| `--backend` | `matplotlib`, `plotly` or `bokeh`; give it more than once for more columns |
| `--title` | The page title |

## From Python

```python
from ob_analytics import Pipeline, sample_csv_path
from ob_analytics.visualization.gallery import generate_gallery

result = Pipeline().run(sample_csv_path())
page = generate_gallery(result, "gallery/", backends=["matplotlib"])
print(page)
```

<!-- docs-test: output -->

```text
gallery/gallery.html
```

`generate_gallery` returns the path of the page. The figures are in one folder
per backend beside it (`gallery/matplotlib/`), so move the whole folder, not
only the page. Left out, `backends` is Plotly and Matplotlib when Plotly is
installed, and Matplotlib alone when it is not. Bokeh draws only some of the
plots and is never chosen for you: pass `"bokeh"` to add its column.

## Pick a view

A plot has up to two faces. The **L2** face is drawn from the aggregated
tables (depth, depth summary, trades). The **L3** face is drawn from the
per-order events. The view chooses which faces get a card:

| View | Cards | Columns |
|---|---|---|
| `l2` | every L2 face, then the analytics | one per backend |
| `l3` | every L3 face, then the analytics | one per backend |
| `both` | every face, then the analytics | one per backend |
| `comparison` | one per plot, the L2 face beside the L3 face | L2 and L3, on one backend |

```python
generate_gallery(result, "gallery-l2/", view="l2", backends=["matplotlib"])
```

A run from a price-level feed has no per-order events, so it has no L3 faces.
The card of a face the run cannot draw says what the face needs. To see the
same list without drawing anything, ask `available_concepts`:

```python
from ob_analytics.visualization.gallery import available_concepts

faces = available_concepts(result)
print(faces["trade_tape"], faces["depth_heatmap"], faces["order_outcome"])
```

<!-- docs-test: output -->

```text
['L2', 'L3'] ['L2'] ['L3']
```

## Change what the gallery holds

`generate_gallery` draws a `GalleryModel`: a list of plots, each with its
faces, and a list of analytics cards. `build_gallery_model` makes the default
one. Build it yourself to change it before the page is drawn:

```python
from ob_analytics.visualization.gallery import build_gallery_model

model = build_gallery_model(result)
print(len(model.concepts), "plots,", len(model.analytics), "analytics cards")
```

<!-- docs-test: output -->

```text
25 plots, 9 analytics cards
```

Each registered [metric](../api/metrics.md) that applies to the run has an
analytics card with its default settings. To add a card, append a `PlotSpec`
to `model.analytics`. The `*_card` helpers build the common ones:

```python
from ob_analytics import bars, display_result
from ob_analytics.visualization.gallery import bars_card

trades = display_result(result).trades
model.analytics.append(bars_card(bars(trades, rule="volume", threshold=0.5)))

model.concepts = [c for c in model.concepts if c.key != "book_replay"]
generate_gallery(result, "gallery-own/", model=model, backends=["matplotlib"])
```

The last two lines also drop a plot: the model is plain data, so remove what
you do not want. For a card the helpers do not cover, build the `PlotSpec`
from the plot's `prepare` function, as the
[gallery reference](../api/gallery.md#extra-cards) shows.

The model also holds four settings the whole page uses: `session_tz` (the
clock of every time axis), `size_unit` and `price_unit` (the names on the size
and price axes) and `time_cuts` (the spans with no data that a time axis
leaves out). `build_gallery_model` reads them from the run. Set one on the
model to change it, or pass `size_unit` or `price_unit` to `generate_gallery`:

```python
generate_gallery(result, "gallery-unit/", view="l3", backends=["matplotlib"], size_unit="bitcoin")
```

## One plot, not the page

`result.plot("trade_tape", "L2")` draws one card's figure with the same data
and settings the gallery uses. See [Choose a plot](plots.md) for what each
plot answers, and [Theme plots, save artefacts, and export data](output.md)
for themes and saving.
