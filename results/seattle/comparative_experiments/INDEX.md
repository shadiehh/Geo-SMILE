# Seattle: comparative experiments and design ablations

Files live in [`case_studies/_shared/outputs/geo_operator_adequacy/seattle/`](../../../case_studies/_shared/outputs/geo_operator_adequacy/seattle)
and [`case_studies/_shared/case_data/`](../../../case_studies/_shared/case_data) — see the
note in `../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `geo_operator_adequacy/seattle/` | Median-point vs. random-donor relocation operator adequacy check (the decision behind this package's random-donor design) | `case_studies/_shared/geo_operator_adequacy.py` |
| `case_data/geoshapley/seattle/geoshapley_values.csv` | GeoSMILE vs. GeoShapley comparison values | `case_studies/_shared/compute_geoshapley.py --city seattle` |
| `case_data/paper1_out/seattle_*` | Coordinate-included Feature/Geo branch design variant | `case_studies/_shared/core_run_coord_included.py seattle` |

Seattle has no TreeSHAP comparison (that benchmark is Chicago-only, against Li 2022's results).
The consolidated three-city GeoSMILE-vs-GeoShapley comparison (Paper 2) lives at the repository
root in [`geosmile_vs_geoshapley/`](../../../geosmile_vs_geoshapley), not here.
