# Case-study maps and plots (Chapters 4 and 5)

Scripts, inputs and output locations for the maps and plots of the Hull case study
(Chapter 4) and the Seattle and Chicago case studies (Chapter 5). The Geo-SMILE runs that
produce the coefficients are in [`../paper1`](../paper1); the figures below read their
outputs.

```bash
pip install -e ".[paper1]"      # from the repository root
python thesis/scripts/<script>.py
```

Figures are written to `thesis/figures/` (`GEOSMILE_THESIS_FIG` moves it); the input
tables are read from `thesis/data/` (`GEOSMILE_THESIS_DATA` moves it).

## Chapter 4 (Hull)

| Figure | Content | Script |
|---|---|---|
| 1 | Leading global Feature drivers (signed) | `paper1/scripts/hull_global_feature_bar.py` |
| 2 | GeoSensitivity map, keep orientation | `paper1/scripts/hull_geo_signed_map.py` |
| 3 | Local Feature coefficients of the six leading predictors | `thesis/scripts/hull_feature_maps_top6.py` (all 30 predictors: `paper1/scripts/feature_maps.py`) |
| 4 | Expert-highlighted regions and their 58 LSOAs | `hull/figures/plot_random_donor_chapter4_figures.py` |
| 5 | Top-20 GeoSensitivity LSOAs | `hull/figures/plot_random_donor_chapter4_figures.py` |
| 6, 7 | Geo top-20 stability under neighbour additions | `hull/figures/plot_random_donor_chapter4_figures.py` |
| 8 | Feature stability under the west addition | `hull/figures/plot_random_donor_chapter4_figures.py` |
| 9 | Held-out fidelity across perturbation budgets | `paper1/scripts/hull_budget_sweep.py` |

Signed and absolute GeoSensitivity maps for all three cities are made by
`paper1/scripts/geo_signed_maps.py` and `paper1/scripts/geo_magnitude_maps.py`; local
Feature maps for every predictor of every city by `paper1/scripts/feature_maps.py`.

## Chapter 5 (Seattle and Chicago)

| Figure | Content | Script |
|---|---|---|
| 5 | Seattle GeoSensitivity map | `chapter5_seattle_figs_smile.py` |
| 6 | Seattle signed global attributions, coordinate-included branch | `chapter5_seattle_figs_smile.py` |
| 7 | Seattle location effect against GeoSensitivity | `chapter5_seattle_figs_smile.py` |
| 10 | Chicago GeoSensitivity map (160 groups) | `chapter5_chicago_figs_smile.py` |
| 11 | Chicago signed global attributions, coordinate-included branch | `chapter5_chicago_figs_smile.py` |
| 12 | Chicago location effect against GeoSensitivity | `chapter5_chicago_figs_smile.py` |
| 13 | Boundary hold-out maps, Seattle and Chicago | `fig13_boundary_holdout_smile.py` |
| 16 | Seattle location effect against GeoShapley | `chapter5_seattle_figs_smile.py` |
| 17 | Chicago Geo-SMILE against TreeSHAP maps | `fig17_chicago_shap_maps_smile.py` |
| 18 | Chicago location effect against Li (2022) summed-coordinate SHAP | `chapter5_chicago_figs_smile.py` |
| 19-21 | Chicago feature effects, TreeSHAP against Geo-SMILE | `chapter5_chicago_dep_plots_smile.py` |

Beeswarm and per-predictor maps of the coordinate-excluded Feature branch for Seattle and
Chicago are made by `paper1/scripts/feature_beeswarm.py` and `paper1/scripts/feature_maps.py`.

## Inputs (`data/`)

| Folder | Content | Produced by |
|---|---|---|
| `paper1_out/` | Coordinate-included Feature local coefficients, Geo coefficients, stability anchors, Chicago Feature local coefficients (seed 42) | `scripts/core_run_coord_included.py <city> 42` (`NBUDGET` sets the number of perturbations, default 4000); `paper1/scripts/core_run.py`, `paper1/scripts/stability_run.py` |
| `geoshapley/<city>/` | GeoShapley values | `scripts/compute_geoshapley.py --city <city>` |
| `treeshap/` | Li (2022) TreeSHAP values, Chicago | `scripts/treeshap_benchmark.py --city chicago` |
| `units/<city>/units.csv` | Unit id, KMeans group (and, for Seattle, UTM coordinates) in the row order of the city data | shipped table |

`core_run_coord_included.py` writes into `data/paper1_out/`, so a run at a smaller
`NBUDGET` replaces the shipped coefficients; set `GEOSMILE_THESIS_DATA` to keep both.
`vendor/geoshapley_2024.py` is the GeoShapley 0.0.2.2 kernel explainer.
