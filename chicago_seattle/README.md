# Seattle and Chicago

Data, loaders, black-box models and shared evaluation modules for the Seattle (house
prices) and Chicago (ride-hailing demand) case studies. The Paper 1 runs, tables and
figures for these cities are in [`../validation_experiments`](../validation_experiments); this folder holds the modules
those scripts import.

| File | Role |
|---|---|
| `city_data.py` | One loader for both cities: Seattle (16,581 King County sales; `log10` price; 8 housing attributes + UTM coordinates) and Chicago (795 census tracts; `log(1 + trips)`; 9 predictors + projected centroid). Coordinates are model inputs but never Feature players. |
| `models.py` | The black-box candidates (XGBoost, LightGBM, CatBoost, linear, kernel and neural models) behind one `fit_black_box` interface. |
| `geo_operator_adequacy.py` | Builds each city's model, explainer and geographic players and checks the Geo relocation operator (median point, reference-point sensitivity, random donors, donor-count selection). `setup(city)` is used by `validation_experiments/scripts/core_run.py`. |
| `geosmile_eval.py` | Evaluation helpers on the package: KMeans spatial grouping, locality-distance variants, surrogate-family comparison. |
| `geosmile_stability.py` | Boundary hold-out stability: boundary cluster, retraining without it, re-admission as one extra Geo player. |
| `geosmile_modelselect.py` | Two-stage model selection: held-out error of the candidate black boxes, then fidelity of the surrogate families on one fixed pool. |
| `figure_style.py`, `viz_style.py` | Shared palette, Hull-style choropleth drawing, basemaps and footers used by every map. |
| `data/` | `seattle_sample_all.csv`, `chicago_tnp_cached.geojson`. |
| `outputs/<city>/` | Stage-1/2 model-selection tables, the stability anchor definitions (`stability_boundary_holdout.csv`), `geo/global_importance.csv`; `outputs/geo_operator_adequacy/` holds the operator checks. |
| `tests/` | Property tests of the shared modules. |

```bash
pip install -e ".[validation]"
cd chicago_seattle
python geosmile_modelselect.py --city seattle      # add --skip-neural to omit the Keras families; otherwise ".[screening]" is needed
python geo_operator_adequacy.py --city seattle chicago
pytest tests
```
