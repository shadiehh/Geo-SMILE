# Hull: global feature attribution

Files live in [`case_studies/hull/outputs/`](../../../case_studies/hull/outputs) and
[`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note in
`predictive_performance/INDEX.md` on why they aren't physically moved here.

| Item | Content | Produced by |
|---|---|---|
| `feature_category_alignment/` | Global Feature coefficients grouped by predictor category | `case_studies/hull/evaluation/` |
| `feature_with_location/` | Global Feature coefficients with the location player included | `case_studies/hull/experiments/geosmile_hull_feature_with_location.py` |
| `feature_a_global_importance.csv`, `feature_b_global_importance.csv`, `feature_global_importance.csv` | Global Feature-branch coefficients for the Feature-A/Feature-B comparison and the active Feature branch, respectively | `case_studies/hull/core/` |
| `top global drivers.pdf` (in this folder) | Leading global Feature drivers figure | `case_studies/hull/figures/`; the paper's own version of this figure is produced by `hull_global_feature_bar.py`, now at `case_studies/hull/` |
| `hull_s*_feature_coef_global.csv` (in `case_studies/_shared/out/`) | Primary runs' global Feature coefficients (5 seeds, + N=10,000 budget variant) | `case_studies/_shared/hull_core_run.py` |
