# Chicago: stability and sensitivity analyses

Files live in [`case_studies/_shared/outputs/chicago/`](../../../case_studies/_shared/outputs/chicago)
and [`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `stability_boundary_holdout.csv` / `_summary.csv`, `stability_heldout_units.csv`, `stability_rankings.csv` | Boundary hold-out stability (quiet-anchor hold-outs, 4 directions, model retrained) | `case_studies/_shared/geosmile_stability.py` |
| `stab_chicago_{north,south,east,west}_{base,mod}_s42_*.csv`, `stability_chicago.json` (in `case_studies/_shared/out/`) | The paper's own directional stability run | `case_studies/_shared/stability_run.py chicago` |
