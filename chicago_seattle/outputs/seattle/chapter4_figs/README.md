# Chapter 4 — Seattle figures (geosmile_v3 run)

Drop this folder's contents into the thesis `Chapter4/Figs/`; the section source
`../chapter4_seattle_section.tex` references exactly these names. Regenerate with
`py -3.13 chapter4_seattle_figs.py` from `geosmile_v3/`.

## Beeswarm sizing

`Local_FI_<city>_location_excluded.pdf` is drawn **170 mm wide at 12 pt** and saved at
its exact size, so it must be placed at that size rather than scaled to `\textwidth`
(150 mm), or its labels stop matching the body text:

```latex
\makebox[\textwidth][c]{\includegraphics[width=170mm]{Chapter4/Figs/Local_FI_seattle_location_excluded.pdf}}
```

That overhangs 10 mm into each margin. To keep it inside the text block instead,
redraw it and use plain `width=\textwidth`:

```
py -3.13 chapter4_beeswarm.py seattle chicago --width-mm 150
```

`--row-in` sets the height per player (default 0.46 in): lower it for a wider aspect,
raise it to give crowded rows more air. Chicago's figure lives in
`outputs/chicago/chapter4_figs/` and is drawn by the same function.

Every figure comes from the same run as the section's numbers: XGBoost black box,
16,581 King County sales (Li, 2024), 4,000 perturbations per branch, geo branch =
100 KMeans groups ranked by the **signed** coefficient.

| File | Figure in section | Source |
|---|---|---|
| `Local_FI_seattle_location_excluded.pdf/.png` | beeswarm, coordinate-excluded branch | drawn here (`chapter4_beeswarm.beeswarm_signed`: packed swarm, sign-coloured, all 16,581 sales, 150 mm wide at 12 pt) |
| `seattle_feature_maps.png` | 8-player signed local-effect map grid | copied from `outputs/seattle_feature_maps.png` |
| `sea_geo_sensitivity_signed.pdf/.png` | geo-branch sensitivity map, annotated | drawn here (Hull map style + basemap) |
| `sea_geo_top20.pdf/.png` | the 20 top-ranked geo players in place | copied from `outputs/seattle/figures/map_geo_top20.*` |
| `sea_att_faithfulness.pdf/.png` | ATT faithfulness, three branches | redrawn via `figures_pipeline.CityFigures.faithfulness` |
| `sea_global_feature_importance.pdf/.png` | signed global attributions, coordinate-included branch | drawn here |
| `sea_geo_sens_vs_location_effect.pdf/.png` | location effect vs geo sensitivity, annotated | drawn here |

## Superseded figures

The hand-annotated `sea abs coef geosensivity.pdf` and
`annotated sea geo sens vs location effect.pdf` in the repo root are **stale** and
should not be reused:

* the cluster annotations ("Northwest core, highest scores on the map") describe the
  `|coef|` geo ranking, which the signed ranking inverts — north-central Seattle now
  holds the *most negative* coefficients and south King County the highest;
* the property annotations (#571, #607, "rank 625/1000") come from the old 1,000-sale
  subsample; this run explains all 16,581 sales.

`sea_geo_sensitivity_signed` and `sea_geo_sens_vs_location_effect` replace them, with
the annotations computed from the current tables.

## Numbers quoted in the section

| Quantity | Value | Source file |
|---|---|---|
| Black box, test R² / MAE / rows | 0.894 / 0.054 / 3,317 | `../stage1_predictive.csv` |
| Feature-A global shares | grade 40.2%, sqft_living 25.5%, age 13.3%, sqft_lot 7.1%, condition 5.7%, view 5.1%, bathrooms 2.2%, waterfront 1.0% | `../feature_a/global_importance.csv` |
| Feature-A fidelity / local fidelity | 0.918 (w. 0.916) / mean 0.984, median 0.994 | `../feature_a/metrics.csv` |
| Feature-B global shares | location 69.9%, sqft_living 13.6%, grade 11.4%, … condition 0.03% | `../feature_b/global_importance.csv` |
| Feature-B fidelity | 0.963 (w. 0.963), Laplace | `../feature_b/metrics.csv` |
| Geo fidelity / faithfulness | 0.924 (w. 0.922) / top-20 0.331 vs random 0.146 [0.091, 0.205], p = 0.001 | `../geo/metrics.csv` |
| Geo extremes | g12 +0.043 (rank 1, Federal Way), g64 −0.044 (rank 100, Capitol Hill) | `../geo/global_importance.csv` |
| Top-20 geo coverage | 3,430 sales, 21% | `map_geo_top20_players.csv` |
| Consistency (5 seeds) | Feature-A 1.000, Feature-B 0.968, geo 0.996 rank Spearman | `../summary.csv` |
| Boundary hold-out stability | feature Jaccard 1.000; geo Spearman 0.996, top-20 Jaccard 0.862, added rank 38/101 | `../stability_boundary_holdout_summary.csv` |
| Location effect vs geo sensitivity | Spearman −0.952 signed, +0.919 on abs; 96.7% of variance between groups | `../units_explanations.csv` |
| Annotated pair | #9828 +0.081 (98th pct), #3681 −0.105 (55th pct), both in g48 (−0.019, rank 83) | `../units_explanations.csv` |
| GeoShapley agreement | location effect vs GEO, Spearman 0.990 (all 16,581) | `../geoshapley/geoshapley_location_benchmark.csv` |
