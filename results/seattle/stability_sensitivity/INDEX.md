# Seattle: stability and sensitivity analyses

Files live in [`case_studies/_shared/outputs/seattle/`](../../../case_studies/_shared/outputs/seattle)
and [`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `stability_boundary_holdout.csv` / `_summary.csv`, `stability_heldout_units.csv`, `stability_rankings.csv` | Boundary hold-out stability (quiet-anchor hold-outs, 4 directions, model retrained) | `case_studies/_shared/geosmile_stability.py` |
| `stab_seattle_{north,south,east,west}_{base,mod}_s42_geo_coef.csv`, `stability_seattle.json` (in `case_studies/_shared/out/`) | The paper's own directional stability run | `case_studies/_shared/stability_run.py seattle` |
