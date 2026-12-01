# Hull: GeoSensitivity maps (signed and absolute)

Files live in [`case_studies/hull/outputs/`](../../../case_studies/hull/outputs) and
[`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `maps_twobranch/signed/`, `maps_twobranch/absolute/` | **Signed and absolute** GeoSensitivity maps (`geo_coefficient_signed.png` / `geo_coefficient_abs.png`), alongside the Feature branch's own signed/absolute companion maps in the same two folders | `case_studies/hull/figures/` |
| `xgboost_n4000_results/maps/{signed,absolute}/` | The canonical N=4,000 final signed/absolute GeoSensitivity maps | `case_studies/hull/figures/` |
| `location_player_vs_geo/` | GeoSensitivity vs. the location-included Feature player | `case_studies/hull/experiments/` |
| `per_player_response/`, `response_metric_comparison*/` | Per-player response and response-metric comparison checks | `case_studies/hull/experiments/response_metric_comparison.py` |
| `geo_coefficients.csv`, `geo_location_effects.csv` | Headline Geo coefficient tables | `case_studies/hull/core/` |
| `geosmile vs gt.pdf` (in this folder) | GeoSensitivity vs. the Hull expert ("ground truth") reference | `case_studies/hull/figures/` |
| `hull_s*_geo_coef.csv` (in `case_studies/_shared/out/`) | Primary runs' Geo coefficients, all 168 LSOAs (5 seeds, + N=10,000 variant) | `case_studies/_shared/hull_core_run.py` |
