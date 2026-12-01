# Seattle: GeoSensitivity maps (signed and absolute)

Files live in [`case_studies/_shared/outputs/seattle/geo/`](../../../case_studies/_shared/outputs/seattle/geo)
and [`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `global_importance.csv` | Geo-branch global importance (100 KMeans groups) | `case_studies/_shared/geo_operator_adequacy.py` |
| `seattle_s42_geo_coef.csv`, `seattle_N10000_s42_geo_coef.csv` (in `case_studies/_shared/out/`) | Primary run's Geo coefficients, 100 groups (seed 42 + N=10,000 variant) | `case_studies/_shared/core_run.py seattle` |

**Signed and absolute** GeoSensitivity maps are drawn together by `case_studies/_shared/
geo_signed_maps.py` and `geo_magnitude_maps.py` (all three cities in one run); the paper's
final versions are curated under
[`reproducibility/geosmile_methodology_paper/figures/shared/`](../../../reproducibility/geosmile_methodology_paper/figures/shared)
(`fig10.pdf`).
