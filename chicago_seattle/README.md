# Geo-SMILE: Chicago and Seattle

Both case studies run through one shared implementation, so the method is identical and
only the data differs.

| City | Data | Units | Target | Geo players |
|---|---|---|---|---|
| Chicago | Li (2022) ride-hailing tracts (`data/chicago_tnp_cached.geojson`) | 795 tracts | `log_trip_demand` = log1p(TripCount) | one per tract (795), no clustering |
| Seattle | Li (2024) King County sales (`data/seattle_sample_all.csv`) | 16,581 sales | `log_price` (log10) | 100 KMeans groups |

The black box is XGBoost in both cities, as in Li's studies.

## Setup

```bash
pip install -e ..        # the geosmile package (from the repository root)
pip install -r requirements.txt
pytest tests            # 36 regression tests for the core and evaluation suite
```

## Code

| File | Role |
|---|---|
| `geosmile` (package) | The GeoSMILE core now lives in the repository's installable package (`src/geosmile`, `pip install -e ..`). `import geosmile` gives the same API the old `geosmile.py` had, with identical results |
| `geosmile_eval.py` | Evaluation suite (surrogate comparison, convergence, distance ablation, consistency, sparsity), re-exported from the package |
| `city_data.py` | One loader for both datasets (`load_city("chicago" \| "seattle")`) |
| `models.py` | Black-box candidates for model selection |
| `geosmile_modelselect.py` | Stage 1 (black-box predictive benchmark) and Stage 2 (surrogate fidelity) |
| `geosmile_pipeline.py` | The full Geo-SMILE run for one city: Feature-A, Feature-B and geo branches, GeoShapley comparison |
| `geosmile_stability.py` | ATT Stability by boundary hold-out (N/S/E/W edge unit held out, model retrained, added back) |
| `att_metrics.py` | One ATT results table per city and for both cities |
| `figures_pipeline.py`, `figures.py`, `figure_style.py`, `viz_style.py` | All maps and charts, drawn from saved tables |
| `geo_sensitivity_abs_maps.py` | Geo sensitivity as \|coefficient\| (magnitude view beside the signed maps) |
| `li2022_benchmark.py`, `treeshap_benchmark.py` | Independent Chicago references (Li 2022 TreeSHAP, MGWR) |
| `compare_geo_design.py`, `decomposition_check.py` | Design checks: per-tract vs KMeans geo players; GeoShapley-style decomposition |
| `chapter4_*.py`, `chapter5_*.py` | Thesis figure sets and audits that recompute every number quoted in the text |

## Run order

```bash
py -3.13 geosmile_modelselect.py --city chicago        # then --city seattle
py -3.13 geosmile_pipeline.py    --city chicago
py -3.13 geosmile_stability.py   --city chicago
py -3.13 att_metrics.py
py -3.13 figures.py --pdf
py -3.13 geo_sensitivity_abs_maps.py both --pdf
py -3.13 chapter4_chicago_figs.py
py -3.13 chapter4_seattle_figs.py
```

Seattle's pipeline is slow because of GeoShapley on 16,581 sales; `--skip-geoshapley`
leaves it out.

## Outputs (`outputs/<city>/`)

| Path | Contents |
|---|---|
| `summary.csv`, `units_explanations.csv` | Per-branch metrics; per-unit attributions for every branch |
| `feature_a/`, `feature_b/`, `geo/` | Global importance, metrics, kernel selection, convergence, consistency per branch |
| `geoshapley/`, `shap/`, `li2022/` | Comparison methods |
| `stage1_predictive.*`, `stage2_surrogate_fidelity.*` | Model-selection tables |
| `stability_*.csv`, `att_metrics.*` | ATT stability and the consolidated ATT table |
| `figures/` | Maps (`maps_signed/`, `maps_abs/`, `maps_compare/`), the GeoShapley triptych, partial dependence, beeswarm |
| `chapter4_figs/` | The exact figures cited in the thesis chapter |

## Notes

- **Geo sensitivity is the signed coefficient.** The geo branch uses the signed
  coefficient; the absolute value is only an extra view (`maps_abs/`). Under |coef|,
  Seattle's geo faithfulness fails.
- **Seattle `log_price` is log10:** % change = 100 * (10^v - 1). Chicago's target is
  log1p: % change = 100 * expm1(v).
- **No ATT Accuracy here:** neither city has an expert reference.
