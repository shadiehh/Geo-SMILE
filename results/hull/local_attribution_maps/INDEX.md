# Hull: local attribution maps (every feature)

Files live in [`case_studies/hull/outputs/`](../../../case_studies/hull/outputs) and
[`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `maps/` | Per-feature local-coefficient maps, Feature A and B, every predictor | `case_studies/hull/figures/` |
| `maps_overlay/` | Lat/lon Geo overlay maps (dominance, RGB, four-panel, top-50 rank) | `case_studies/hull/figures/` |
| `top_maps/` | Top-10-predictor maps across all 10 candidate models | `case_studies/hull/figures/` |
| `feature_a_local_effects.csv`, `feature_b_local_effects.csv`, `feature_local_coefficients.csv`, `feature_local_coefficients_abs.csv` | Local Feature coefficient tables (signed and absolute) | `case_studies/hull/core/` |
| `xgboost_case_figure.png` | Worked single-case illustration | `case_studies/hull/figures/` |
| `top6_feature_local_signed.pdf` (in this folder) | The paper's six-leading-predictor local map (FIG7) | `case_studies/hull/hull_feature_maps_top6.py` |
| `hull_s*_feature_coef_local.csv` (in `case_studies/_shared/out/`) | Primary runs' local Feature coefficients, every predictor, every LSOA-month (5 seeds) | `case_studies/_shared/hull_core_run.py` |
