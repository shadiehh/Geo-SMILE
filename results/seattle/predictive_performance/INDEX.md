# Seattle: predictive model performance

Files live in [`case_studies/_shared/outputs/seattle/`](../../../case_studies/_shared/outputs/seattle)
and [`case_studies/_shared/out/`](../../../case_studies/_shared/out) — kept there because the
chicago_seattle-derived scripts resolve paths relative to their own file location, not through a
central config.

| Item | Content | Produced by |
|---|---|---|
| `stage1_predictive.csv` / `.tex` | Stage-1 black-box model-screening benchmark | `case_studies/_shared/geosmile_modelselect.py` |
| `seattle_s42_feature_results.json`, `seattle_s42_geo_results.json`, `seattle_N10000_s42_geo_results.json` (in `case_studies/_shared/out/`) | Primary run's surrogate fidelity bundle (seed 42 + N=10,000 variant) | `case_studies/_shared/core_run.py seattle` |
