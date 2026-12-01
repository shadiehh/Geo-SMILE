# Hull: stability and sensitivity analyses

Files live in [`case_studies/hull/outputs/`](../../../case_studies/hull/outputs) and
[`case_studies/_shared/out/`](../../../case_studies/_shared/out) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `area_data_sensitivity/` | Sensitivity to the area-level covariate design | `case_studies/hull/experiments/compute_area_data_sensitivity.py` |
| `location_ablation/` | Location-player ablation check | `case_studies/hull/experiments/compute_location_ablation.py`, `compute_geo_location_ablation.py` |
| `geo_design_checks/` | Geo-branch design robustness checks (coordinate masking, reference points) | `case_studies/hull/experiments/geo_coordinate_design_check.py` |
| `feature_fidelity_excl_dominant/` | Fidelity with the dominant predictor excluded | `case_studies/hull/experiments/feature_fidelity_excl_dominant.py` |
| `bootstrap_replicates/` | Raw SMILE-reseed bootstrap replicates (R=10), Feature and Geo, across model families | `case_studies/hull/experiments/bootstrap_seed_replicates.py` |
| `hull_consistency_per_player.csv`, `spatial_holdout_{predictions,summary}.*` | Per-player consistency and spatial-holdout checks | `case_studies/hull/evaluation/geo_consistency_per_lsoa.py` |
| 4 standalone PDFs in this folder (`4 direction addition`, `feature_stability_schematic_4reps`, `geo branch signed baseline-ablation effect`, `stability runs*`) | The paper/thesis's own ATT-stability figures (§7.4, boundary hold-out by cardinal direction) | `case_studies/hull/` figure scripts |
| `stab_hull_*_coef.csv`, `stability_hull.json` (in `case_studies/_shared/out/`) | The paper's own stability run (add one real neighbouring LSOA per direction) | `case_studies/hull/hull_stability.py`, `hull_stability_coefs_{west,nes}.py` |
