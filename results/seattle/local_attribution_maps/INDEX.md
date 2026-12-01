# Seattle: local attribution maps (every feature)

Files live in [`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note
in `../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `seattle_s42_feature_coef_local.csv` | Primary run's local Feature coefficients, all 8 housing attributes, every sale | `case_studies/_shared/core_run.py seattle` |
| `seattle_typejitter_full_coef.csv` / `_typepreserving_coef.csv` | Categorical-jitter robustness check (does zeroing secondary jitter on binary/ordinal predictors change the coefficients) | `case_studies/seattle/seattle_type_preserving_jitter.py` |

Local-coefficient maps (one per predictor) are drawn by `case_studies/_shared/feature_maps.py`,
writing into `case_studies/_shared/figures/` when run. The thesis's Chapter 5 location-effect
maps come from `case_studies/seattle/seattle_comparison_figs.py`.
