# Chicago: predictive model performance

Files live in [`case_studies/_shared/outputs/chicago/`](../../../case_studies/_shared/outputs/chicago)
and [`case_studies/_shared/out/`](../../../case_studies/_shared/out) — kept there because the
chicago_seattle-derived scripts resolve paths relative to their own file location, not through a
central config; this index makes the category browsable without risking breaking those scripts.

| Item | Content | Produced by |
|---|---|---|
| `stage1_predictive.csv` / `.tex` | Stage-1 black-box model-screening benchmark | `case_studies/_shared/geosmile_modelselect.py` |
| `chicago_*_feature_results.json`, `chicago_*_geo_results.json` (in `case_studies/_shared/out/`) | Each primary run's surrogate fidelity bundle (5 seeds + N=10,000 variant) | `case_studies/_shared/core_run.py chicago` |
