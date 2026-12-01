# Chicago: global feature attribution

Files live in [`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note
in `../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `chicago_s*_feature_coef_global.csv` | Primary runs' global Feature coefficients, all 9 predictors (5 seeds + N=10,000 variant) | `case_studies/_shared/core_run.py chicago` |

Local and global signed-attribution figures are drawn by `case_studies/_shared/feature_maps.py`
and `feature_beeswarm.py`, writing into `case_studies/_shared/figures/` when run.
