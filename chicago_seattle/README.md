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

## Geo-branch designs (current)

| City | Relocation operator | Coalition response | Geo players |
|---|---|---|---|
| Seattle | Whole-region random donors (centroid of a random other group), K = 50 | Per-player: each masked group's own W1, row-weighted, mean over draws | 100 KMeans groups |
| Chicago | Median point (training-median coordinate) | Pooled W1 on the masked rows | 795 tracts (unchanged; `geosmile_pipeline.py`) |

Seattle replaced the median-point design after the operator-adequacy test
(`geo_operator_adequacy.py`) failed it on reference robustness and displacement bias, and
the pooled random-donor response proved non-additive (`seattle_donor_checks.py`).

| File | Role |
|---|---|
| `geo_operator_adequacy.py` | Median-point adequacy test (alternative references, displacement bias) and the random-donor K choice |
| `seattle_donor_checks.py` | Pooled random-donor checks: exhaustive 99-donor run, additivity of the coalition response |
| `seattle_support_sweep.py` | Single-sale sensitivity (real-location donors) and the KMeans support sweep G = 100-1000; look-up engine |
| `seattle_per_player_fast.py` | Pooled vs per-player response at each G (fidelity, consistency, intervention, displacement, agreement) |
| `seattle_per_player_g100.py` | Adopted design (G = 100): boundary hold-out stability and GeoSensitivity maps |
| `seattle_per_player_tables.py` | Paper table entries: fidelity, budget sweep, surrogate families, consistency, intervention |
| `seattle_donor_pool_sensitivity.py` | Donor-pool sensitivity (real locations, size-weighted, near/far, halves, north/south) |
| `seattle_cluster_map.py` | Annotated cluster map of the adopted Seattle GeoSensitivity |
| `location_pairs_figure.py` | Location Feature Effect vs GeoShapley (Seattle) and TreeSHAP (Chicago), shared scale per row |

Outputs: `outputs/geo_operator_adequacy/`, `outputs/seattle_donor_checks/`,
`outputs/seattle_support_sweep/`, `outputs/seattle_per_player/` (adopted design in `g100/`,
paper tables in `tables/`, donor pools in `donor_pool/`), `outputs/location_comparison/`.

```bash
py -3.13 geo_operator_adequacy.py --city seattle chicago
py -3.13 seattle_support_sweep.py
py -3.13 seattle_per_player_fast.py
py -3.13 seattle_per_player_g100.py
py -3.13 seattle_per_player_tables.py
py -3.13 seattle_donor_pool_sensitivity.py
py -3.13 seattle_cluster_map.py
py -3.13 location_pairs_figure.py
```

## Notes

- **Geo sensitivity is the signed coefficient.** The geo branch uses the signed
  coefficient; the absolute value is only an extra view (`maps_abs/`). Under |coef|,
  Seattle's geo faithfulness fails.
- **Seattle `log_price` is log10:** % change = 100 * (10^v - 1). Chicago's target is
  log1p: % change = 100 * expm1(v).
- **No ATT Accuracy here:** neither city has an expert reference.
