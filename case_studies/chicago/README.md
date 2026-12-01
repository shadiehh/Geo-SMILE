# Chicago: ride-hailing demand

Geo-SMILE applied to Li (2022)'s Chicago ride-hailing tract panel: 795 census tracts, target
`log_trip_demand = log1p(TripCount)`. One geo player per 160-group KMeans clustering of the
tracts (not one per tract — see `tab:design` in the paper/thesis for why). 9 non-spatial
predictors plus the projected centroid coordinates.

**Single command to reproduce every Chicago experiment:** `bash run_all.sh` (from this
folder). See [`run_all.sh`](run_all.sh) for the full, commented step list.

## Setup

```bash
pip install -e "../..[validation]"      # from this folder
pytest ../../tests/case_studies/shared  # covers the shared chicago/seattle modules
```

## Layout

| File | Role |
|---|---|
| `data/chicago_tnp_cached.geojson` | The tract panel (input) |
| `chicago_comparison_figs.py` | GeoSensitivity map (160 groups), signed global attributions (coordinate-included branch), location-effect-vs-GeoSensitivity, Li (2022) comparison |
| `chicago_dependence_plots.py` | Feature-effect dependence plots, TreeSHAP vs. Geo-SMILE |
| `chicago_treeshap_maps.py` | Geo-SMILE vs. TreeSHAP maps |
| `treeshap_benchmark.py` | Exact TreeSHAP benchmark (independent Chicago reference) |
| `stability_figure_chicago.py` | Chicago's boundary-stability panel |
| `_paths.py`, `_tpaths.py` | Path helpers (identical copies of [`../_shared/`](../_shared)'s) |

Chicago-agnostic infrastructure — the city loader, black-box model roster, the primary
protocol-driven pipeline (`core_run.py`), stability engine, model-selection benchmark, the
GeoShapley comparison driver and the coordinate-included design variant — is shared with
Seattle in [`../_shared/`](../_shared), not duplicated here; `run_all.sh` calls into it.

## What's reported

- Predictive performance: Stage-1 model screening, held-out fidelity ([`../../results/chicago/predictive_performance/`](../../results/chicago/predictive_performance))
- Global and local Feature attribution, all 9 predictors ([`global_feature_attribution/`](../../results/chicago/global_feature_attribution), [`local_attribution_maps/`](../../results/chicago/local_attribution_maps))
- GeoSensitivity, signed and absolute, 160 groups ([`geosensitivity_maps/`](../../results/chicago/geosensitivity_maps))
- ATT fidelity/stability/consistency ([`evaluation_metrics/`](../../results/chicago/evaluation_metrics), [`stability_sensitivity/`](../../results/chicago/stability_sensitivity))
- Comparative experiments: GeoShapley, TreeSHAP, the coordinate-included design variant, the random-donor operator-adequacy check ([`comparative_experiments/`](../../results/chicago/comparative_experiments))

See [`../../reproducibility/`](../../reproducibility) for exactly which paper/thesis figure
or table each of these backs.
