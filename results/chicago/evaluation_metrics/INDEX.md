# Chicago: evaluation metrics (ATT fidelity, stability, consistency)

Files live in [`case_studies/_shared/outputs/chicago/`](../../../case_studies/_shared/outputs/chicago),
[`case_studies/_shared/out/`](../../../case_studies/_shared/out) and
[`case_studies/_shared/tables/`](../../../case_studies/_shared/tables) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `stage2_surrogate_fidelity.csv` / `.tex` | Stage-2 surrogate fidelity benchmark | `case_studies/_shared/geosmile_modelselect.py` |
| `chicago_*_feature_results.json`, `chicago_*_geo_results.json` (in `case_studies/_shared/out/`) | Each primary run's fidelity bundle | `case_studies/_shared/core_run.py chicago` |
| `consistency_5seeds.csv` (in [`reproducibility/geosmile_methodology_paper/tables/`](../../../reproducibility/geosmile_methodology_paper/tables)) | The paper's 5-seed consistency table, Chicago and Hull only (§7.5) — see the caveat in `results/seattle/evaluation_metrics/INDEX.md` for Seattle's consistency numbers | `case_studies/_shared/consistency.py` |
