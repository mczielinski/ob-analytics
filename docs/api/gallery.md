---
title: Gallery
---

# Gallery

HTML gallery generation from pipeline results, plus the one-line
[`plot_result`](#ob_analytics.visualization.gallery.plot_result) entry point for
rendering a single concept straight from a [`PipelineResult`](pipeline.md).

The gallery is assembled from a
[`GalleryModel`](#ob_analytics.visualization.gallery.GalleryModel) of
[`PlotConcept`](#ob_analytics.visualization.gallery.PlotConcept) entries built by
[`build_gallery_model`](#ob_analytics.visualization.gallery.build_gallery_model);
[`generate_gallery`](#ob_analytics.visualization.gallery.generate_gallery) renders
it to a self-contained HTML page.

## One-line plotting

::: ob_analytics.visualization.gallery.plot_result

::: ob_analytics.visualization.gallery.available_concepts

To convert a result to display units yourself, use
[`display_result`](schemas.md#ob_analytics.display.display_result).

A time axis leaves out the long spans a run has no data in. `time_cuts_of`
gives those spans; pass `time_cuts=` to `plot_result` to set them yourself.

::: ob_analytics.visualization.gallery.time_cuts_of

## Gallery model

::: ob_analytics.visualization.gallery.build_gallery_model

::: ob_analytics.visualization.gallery.GalleryModel

::: ob_analytics.visualization.gallery.PlotConcept

::: ob_analytics.visualization.gallery.PlotSpec

::: ob_analytics.visualization.gallery.generate_gallery

## Extra cards

The built-in [metrics](metrics.md) (the L1 quote, book signals, VPIN, Kyle's
λ, trade imbalance, trade imbalance by window, transaction costs, Amihud
illiquidity and the Roll spread) already have cards, with their default
settings. To add bars, LOBSTER trading halts, or a metric's plot from a frame
you computed with other settings, build a card and append it to
`model.analytics` before rendering. The `*_card` helpers below build the
common ones. For any other level-less plot, build a `PlotSpec` with the
plot's `prepare` function:

```python
from ob_analytics import Pipeline, vpin, sample_csv_path
from ob_analytics.visualization import prepare
from ob_analytics.visualization.gallery import (
    PlotSpec, build_gallery_model, generate_gallery,
)

result = Pipeline().run(sample_csv_path())
fit = vpin(result.trades)

model = build_gallery_model(result)
model.analytics.append(
    PlotSpec(
        name="vpin_alert_08",
        title="VPIN (alert at 0.8)",
        plot_name="vpin",
        prepare=prepare.vpin,
        prep_kwargs={"vpin_result": fit, "threshold": 0.8},
    )
)
generate_gallery(result, "out/gallery", model=model)
```

::: ob_analytics.visualization.gallery.bars_card

::: ob_analytics.visualization.gallery.trade_imbalance_by_window_card

::: ob_analytics.visualization.gallery.kyle_lambda_card

::: ob_analytics.visualization.gallery.trading_halts_card
