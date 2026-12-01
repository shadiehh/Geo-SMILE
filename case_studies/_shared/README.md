# Shared Chicago/Seattle infrastructure, and the protocol-driven primary pipeline

City-agnostic driver code for the Seattle (house prices) and Chicago (ride-hailing demand)
case studies, kept here once rather than duplicated into [`../chicago/`](../chicago) and
[`../seattle/`](../seattle) — there is one canonical implementation of the method
(the `geosmile` package at the repository root) and one canonical copy of each shared
driver. Each city's own `README.md` (`../chicago/README.md`, `../seattle/README.md`) is the
place to start; this file documents what's actually in here.

This folder also holds the frozen-protocol pipeline (`core_run.py`, `hull_core_run.py`,
`stability_run.py`, the consistency/budget/surrogate-family/kernel-shape builders, the
feature-map and beeswarm generators, `config/protocol.json`) that produced the paper's own
numbers for all three cities — see [`../../reproducibility/geosmile_methodology_paper/`](../../reproducibility/geosmile_methodology_paper).

| File | Role |
|---|---|
| `city_data.py` | One loader for both cities: Seattle (16,581 King County sales; `log10` price; 8 housing attributes + UTM coordinates) and Chicago (795 census tracts; `log(1 + trips)`; 9 predictors + projected centroid). Coordinates are model inputs but never Feature players. |
| `models.py` | The black-box candidates (XGBoost, LightGBM, CatBoost, linear, kernel and neural models) behind one `fit_black_box` interface. |
| `geo_operator_adequacy.py` | Builds each city's model, explainer and geographic players and checks the Geo relocation operator (median point, reference-point sensitivity, random donors, donor-count selection) — the decision behind this package's random-donor design. `setup(city)` is used by `core_run.py`. |
| `geosmile_eval.py` | Evaluation helpers on the package: KMeans spatial grouping, locality-distance variants, surrogate-family comparison. |
| `geosmile_stability.py` | Boundary hold-out stability: boundary cluster, retraining without it, re-admission as one extra Geo player. |
| `geosmile_modelselect.py` | Two-stage model selection: held-out error of the candidate black boxes, then fidelity of the surrogate families on one fixed pool. |
| `figure_style.py`, `viz_style.py` | Shared palette, Hull-style choropleth drawing, basemaps and footers used by every map. |
| `core_run.py`, `hull_core_run.py` | The primary protocol run, both branches, any of the three cities |
| `consistency.py`, `stability_run.py`, `stability_table.py` | Cross-seed consistency and boundary-stability for the paper (consistency covers Chicago and Hull only — see the gap noted in `../../reproducibility/geosmile_methodology_paper/MANIFEST.md`) |
| `budget_sweep_validation.py`, `budget_table.py`, `surrogate_table*.py`, `kernel_shape_comparison.py` | Perturbation-budget and surrogate-family/kernel-shape ablations |
| `feature_maps.py`, `feature_beeswarm.py`, `geo_signed_maps.py`, `geo_magnitude_maps.py` | Local Feature maps, the three-city beeswarm, and signed/absolute GeoSensitivity maps |
| `compute_geoshapley.py`, `core_run_coord_included.py`, `boundary_holdout_maps.py`, `_tpaths.py` | The GeoShapley comparison, the coordinate-included design variant, and the Chapter-5 boundary-hold-out maps (cross-city) |
| `vendor/geoshapley_2024.py` | Vendored third-party code — Li (2024)'s `GeoShapleyExplainer`, see its own header for attribution |
| `config/protocol.json` | The frozen protocol: N=4,000, M=10, seeds, kernel, split — every design constant |
| `out/`, `tables/`, `figures/`, `logs/` | Where the scripts above read/write (figures/ is created on first figure-script run; the paper's curated final figures live separately, see above) |
| `outputs/{chicago,seattle}/` | Each city's own stage1/2 model-selection tables and stability anchors |
| `outputs/geo_operator_adequacy/{chicago,seattle}/` | The operator-adequacy checks above, per city |
| `case_data/{geoshapley,treeshap,paper1_out}/` | GeoShapley/TreeSHAP comparison values and the coordinate-included design variant's coefficients |

```bash
pip install -e ".[validation]"      # from the repository root
cd case_studies/_shared
python geosmile_modelselect.py --city seattle      # add --skip-neural to omit the Keras families; otherwise ".[screening]" is needed
python geo_operator_adequacy.py --city seattle chicago
pytest ../../tests/case_studies/shared
```

For the full per-city pipeline (data prep → training → both branches → evaluation →
stability → comparisons → maps), see `../chicago/run_all.sh` and `../seattle/run_all.sh`.
