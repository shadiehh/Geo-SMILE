# Chicago: comparative experiments and design ablations

Files live in [`case_studies/_shared/outputs/geo_operator_adequacy/chicago/`](../../../case_studies/_shared/outputs/geo_operator_adequacy/chicago)
and [`case_studies/_shared/{out,case_data}/`](../../../case_studies/_shared) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `geo_operator_adequacy/chicago/` | Median-point vs. random-donor relocation operator adequacy check (the decision behind this package's random-donor design) | `case_studies/_shared/geo_operator_adequacy.py` |
| `case_data/geoshapley/chicago/geoshapley_values.csv` | GeoSMILE vs. GeoShapley comparison values | `case_studies/_shared/compute_geoshapley.py --city chicago` |
| `case_data/treeshap/treeshap_values.csv` | GeoSMILE vs. Li (2022) TreeSHAP comparison (Chicago only) | `case_studies/chicago/treeshap_benchmark.py` |
| `case_data/paper1_out/chicago_*` | Coordinate-included Feature/Geo branch design variant | `case_studies/_shared/core_run_coord_included.py chicago` |
| `chicago_s42_geo_alpha_selected.json`, `chicago_s42_geo_resplit.json` (in `case_studies/_shared/out/`) | Ridge α selection and 60/20/20 re-split sensitivity | `case_studies/_shared/geo_alpha.py`, `geo_resplit.py` |

The consolidated three-city GeoSMILE-vs-GeoShapley comparison (Paper 2) lives at the repository
root in [`geosmile_vs_geoshapley/`](../../../geosmile_vs_geoshapley), not here.
