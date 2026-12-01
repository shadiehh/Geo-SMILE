# Chicago: GeoSensitivity maps (signed and absolute)

Files live in [`case_studies/_shared/outputs/chicago/geo/`](../../../case_studies/_shared/outputs/chicago/geo)
and [`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `global_importance.csv` | Geo-branch global importance (160 KMeans groups) | `case_studies/_shared/geo_operator_adequacy.py` |
| `chicago_s*_geo_coef.csv` (in `case_studies/_shared/out/`) | Primary runs' Geo coefficients, 160 groups (5 seeds + N=10,000 variant) | `case_studies/_shared/core_run.py chicago` |

**Signed and absolute** GeoSensitivity maps are drawn together by `case_studies/_shared/
geo_signed_maps.py` and `geo_magnitude_maps.py` (all three cities in one run), writing into
`case_studies/_shared/figures/`; the paper's final versions are curated under
[`reproducibility/geosmile_methodology_paper/figures/shared/`](../../../reproducibility/geosmile_methodology_paper/figures/shared)
(`fig10.pdf`).
