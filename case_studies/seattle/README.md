# Seattle: house prices

Geo-SMILE applied to Li (2024)'s King County "Home Sales" panel: 16,581 sales, target
`log_price` (log10). One geo player per 100-group KMeans clustering of the sales. 8 housing
attributes (construction grade, building age and condition, etc.) plus UTM coordinates.

**Single command to reproduce every Seattle experiment:** `bash run_all.sh` (from this
folder). See [`run_all.sh`](run_all.sh) for the full, commented step list.

## Setup

```bash
pip install -e "../..[validation]"      # from this folder
pytest ../../tests/case_studies/shared  # covers the shared chicago/seattle modules
```

## Layout

| File | Role |
|---|---|
| `data/seattle_sample_all.csv` | The sales panel (input) |
| `seattle_comparison_figs.py` | GeoSensitivity map (100 groups), signed global attributions (coordinate-included branch), location-effect-vs-GeoSensitivity, GeoShapley comparison |
| `seattle_type_preserving_jitter.py` | Categorical-jitter robustness check: does zeroing the secondary jitter on binary/ordinal predictors (waterfront, view, grade, condition) change the fitted coefficients |
| `stability_figure_seattle.py` | Seattle's boundary-stability panel |
| `_paths.py`, `_tpaths.py` | Path helpers (identical copies of [`../_shared/`](../_shared)'s) |

Seattle-agnostic infrastructure is shared with Chicago in [`../_shared/`](../_shared) — see
that folder's README; `run_all.sh` calls into it.

## What's reported

- Predictive performance: Stage-1 model screening, held-out fidelity ([`../../results/seattle/predictive_performance/`](../../results/seattle/predictive_performance))
- Global and local Feature attribution, all 8 predictors ([`global_feature_attribution/`](../../results/seattle/global_feature_attribution), [`local_attribution_maps/`](../../results/seattle/local_attribution_maps))
- GeoSensitivity, signed and absolute, 100 groups ([`geosensitivity_maps/`](../../results/seattle/geosensitivity_maps))
- ATT fidelity/stability ([`evaluation_metrics/`](../../results/seattle/evaluation_metrics), [`stability_sensitivity/`](../../results/seattle/stability_sensitivity)) — see the consistency gap noted in `evaluation_metrics/INDEX.md`
- Comparative experiments: GeoShapley, the coordinate-included design variant, the random-donor operator-adequacy check ([`comparative_experiments/`](../../results/seattle/comparative_experiments))

See [`../../reproducibility/`](../../reproducibility) for exactly which paper/thesis figure
or table each of these backs.
