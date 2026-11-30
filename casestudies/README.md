# Case-study maps and plots

Scripts, inputs and output locations for the maps and plots of the Hull, Seattle and
Chicago case studies. The Geo-SMILE runs that produce the coefficients are in
[`../validation_experiments`](../validation_experiments); the figures below read their outputs.

```bash
pip install -e ".[validation]"      # from the repository root
python casestudies/scripts/<script>.py
```

Figures are written to `casestudies/figures/` (`GEOSMILE_CASE_FIG` moves it); the input
tables are read from `casestudies/data/` (`GEOSMILE_CASE_DATA` moves it).

## Hull

| Output | Content | Script |
|---|---|---|
| 1 | Leading global Feature drivers (signed) | `validation_experiments/scripts/hull_global_feature_bar.py` |
| 2 | GeoSensitivity map, keep orientation | `validation_experiments/scripts/hull_geo_signed_map.py` |
| 3 | Local Feature coefficients of the six leading predictors | `casestudies/scripts/hull_feature_maps_top6.py` (all 30 predictors: `validation_experiments/scripts/feature_maps.py`) |
| 4 | Expert-highlighted regions and their 58 LSOAs | `hull/figures/plot_random_donor_chapter4_figures.py` |
| 5 | Top-20 GeoSensitivity LSOAs | `hull/figures/plot_random_donor_chapter4_figures.py` |
| 6, 7 | Geo top-20 stability under neighbour additions | `hull/figures/plot_random_donor_chapter4_figures.py` |
| 8 | Feature stability under the west addition | `hull/figures/plot_random_donor_chapter4_figures.py` |
| 9 | Held-out fidelity across perturbation budgets | `validation_experiments/scripts/hull_budget_sweep.py` |

Signed and absolute GeoSensitivity maps for all three cities are made by
`validation_experiments/scripts/geo_signed_maps.py` and `validation_experiments/scripts/geo_magnitude_maps.py`; local
Feature maps for every predictor of every city by `validation_experiments/scripts/feature_maps.py`.

## Seattle and Chicago

| Output | Content | Script |
|---|---|---|
| 5 | Seattle GeoSensitivity map | `seattle_comparison_figs.py` |
| 6 | Seattle signed global attributions, coordinate-included branch | `seattle_comparison_figs.py` |
| 7 | Seattle location effect against GeoSensitivity | `seattle_comparison_figs.py` |
| 10 | Chicago GeoSensitivity map (160 groups) | `chicago_comparison_figs.py` |
| 11 | Chicago signed global attributions, coordinate-included branch | `chicago_comparison_figs.py` |
| 12 | Chicago location effect against GeoSensitivity | `chicago_comparison_figs.py` |
| 13 | Boundary hold-out maps, Seattle and Chicago | `boundary_holdout_maps.py` |
| 16 | Seattle location effect against GeoShapley | `seattle_comparison_figs.py` |
| 17 | Chicago Geo-SMILE against TreeSHAP maps | `chicago_treeshap_maps.py` |
| 18 | Chicago location effect against Li (2022) summed-coordinate SHAP | `chicago_comparison_figs.py` |
| 19-21 | Chicago feature effects, TreeSHAP against Geo-SMILE | `chicago_dependence_plots.py` |

Beeswarm and per-predictor maps of the coordinate-excluded Feature branch for Seattle and
Chicago are made by `validation_experiments/scripts/feature_beeswarm.py` and `validation_experiments/scripts/feature_maps.py`.

## Inputs (`data/`)

| Folder | Content | Produced by |
|---|---|---|
| `paper1_out/` | Coordinate-included Feature local coefficients, Geo coefficients, stability anchors, Chicago Feature local coefficients (seed 42) | `scripts/core_run_coord_included.py <city> 42` (`NBUDGET` sets the number of perturbations, default 4000); `validation_experiments/scripts/core_run.py`, `validation_experiments/scripts/stability_run.py` |
| `geoshapley/<city>/` | GeoShapley values | `scripts/compute_geoshapley.py --city <city>` |
| `treeshap/` | Li (2022) TreeSHAP values, Chicago | `scripts/treeshap_benchmark.py --city chicago` |
| `units/<city>/units.csv` | Unit id, KMeans group (and, for Seattle, UTM coordinates) in the row order of the city data | shipped table |

`core_run_coord_included.py` writes into `data/paper1_out/`, so a run at a smaller
`NBUDGET` replaces the shipped coefficients; set `GEOSMILE_CASE_DATA` to keep both.
`vendor/geoshapley_2024.py` is the GeoShapley 0.0.2.2 kernel explainer.
