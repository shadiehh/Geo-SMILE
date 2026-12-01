# Seattle: evaluation metrics (ATT fidelity, stability, consistency)

Files live in [`case_studies/_shared/outputs/seattle/`](../../../case_studies/_shared/outputs/seattle)
and [`case_studies/_shared/{out,tables}/`](../../../case_studies/_shared) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `stage2_surrogate_fidelity.csv` / `.tex` | Stage-2 surrogate fidelity benchmark | `case_studies/_shared/geosmile_modelselect.py` |
| `seattle_s42_feature_results.json`, `seattle_s42_geo_results.json` (in `case_studies/_shared/out/`) | Primary run's fidelity bundle | `case_studies/_shared/core_run.py seattle` |

**Gap, flagged rather than guessed:** the paper's `consistency.py` (`reproducibility/
geosmile_methodology_paper/tables/consistency_5seeds.csv`) explicitly covers only Chicago and
Hull (its own docstring says so, and the file has no Seattle rows). The thesis separately
reports Seattle 5-seed consistency using seeds 42, 52, 62, 72, 82 (a different seed set), but no
script or output file producing those specific numbers was found in this repository snapshot.
This is noted as an open item in the reproducibility manifest rather than invented a source for.

