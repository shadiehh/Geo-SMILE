# Chicago: local attribution maps (every feature)

Files live in [`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note
in `../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `chicago_s*_feature_coef_local.csv` | Primary runs' local Feature coefficients, all 9 predictors, every tract group (5 seeds) | `case_studies/_shared/core_run.py chicago` |

Local-coefficient maps (one per predictor) are drawn by `case_studies/_shared/feature_maps.py`,
writing into `case_studies/_shared/figures/` when run. The thesis's Chapter 5 location-effect
maps and dependence plots come from `case_studies/chicago/chicago_comparison_figs.py` and
`chicago_dependence_plots.py`.
