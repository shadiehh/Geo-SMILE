# Seattle: evaluation metrics (ATT fidelity, stability, consistency)

Files live in [`case_studies/_shared/outputs/seattle/`](../../../case_studies/_shared/outputs/seattle)
and [`case_studies/_shared/{out,tables}/`](../../../case_studies/_shared) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `stage2_surrogate_fidelity.csv` / `.tex` | Stage-2 surrogate fidelity benchmark | `case_studies/_shared/geosmile_modelselect.py` |
| `seattle_s42_feature_results.json`, `seattle_s42_geo_results.json` (in `case_studies/_shared/out/`) | Primary run's fidelity bundle | `case_studies/_shared/core_run.py seattle` |

Five-seed coefficient consistency (`case_studies/_shared/consistency.py`) covers Chicago and
Hull; Seattle's consistency results are reported in the paper.

