# Hull: predictive model performance

The underlying files live in [`case_studies/hull/outputs/`](../../../case_studies/hull/outputs)
and [`case_studies/_shared/out/`](../../../case_studies/_shared/out) (black-box screening is
case-study code; the Feature/Geo surrogate fidelity bundle is the shared pipeline) — they stay
there because ~100 Hull scripts read/write them by a path relative to their own location, not
through a central config. This index exists so the category is browsable without moving the
files and risking breaking those scripts.

| Item | Content | Produced by |
|---|---|---|
| `eval_by_model/` | Full GeoSMILE pipeline (both branches) for all 10 candidate black-box models | `case_studies/hull/experiments/eval_by_model.py` |
| `eval_combined_model/` | Same, for the combined/26-feature model variant | `case_studies/hull/experiments/eval_combined_model.py` |
| `geosmile_model_comparison_report/` | Cross-model comparison report | `case_studies/hull/evaluation/` builders |
| `hull_chapter4_gp_assets/` | Gaussian-Process alternative-model assets | `case_studies/hull/figures/` |
| `model_comparison.csv`, `run_summary.json`, `run_summary_twobranch.json`, `test_predictions*.csv` | Headline predictive-fit summaries | `case_studies/hull/core/` |
| `hull_s*_{feature,geo}_results.json` (in `case_studies/_shared/out/`) | Each primary run's surrogate fidelity bundle (R², weighted R², held-out metrics) | `case_studies/_shared/core_run.py` → `hull_core_run.py` |
