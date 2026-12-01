# Seattle: global feature attribution

Files live in [`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note
in `../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `seattle_s42_feature_coef_global.csv` | Primary run's global Feature coefficients, all 8 housing attributes | `case_studies/_shared/core_run.py seattle` |

Signed global-attribution figures are drawn by `case_studies/_shared/feature_maps.py` and
`feature_beeswarm.py`, writing into `case_studies/_shared/figures/` when run.
