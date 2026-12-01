# Hull: comparative experiments and design ablations

Files live in [`case_studies/hull/outputs/`](../../../case_studies/hull/outputs) — see the
note in `../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `surrogate_by_n/`, `surrogate_comparison/`, `surrogate_comparison_combined/`, `_combined_extended/`, `_extended/`, `_unified/` | Linear surrogate vs. alternative regressors, and surrogate choice crossed with perturbation budget | `case_studies/hull/experiments/surrogate_comparison*.py`, `surrogate_by_n.py` |
| `geo_random_donor_design/`, `geo_random_donor_eval/` | The random-donor Geo design: how many donor draws K, and its evaluation (this is the design this repository's `geosmile` package implements generically) | `case_studies/hull/experiments/geo_random_donor_ksweep.py`, `geo_random_donor_eval.py` |
| `geo_aligned_design/`, `geo_area_data_eval/`, `geo_area_data_models/` | The SMILE-aligned design and area-level-covariate design, across all 10 models | `case_studies/hull/experiments/hull_aligned_design_eval.py`, `hull_geo_area_data_eval.py`, `hull_geo_area_data_models.py` |
| `hull_geo_design_review/` (+ `.rar` backup archive) | Consolidated review of every Geo-branch design variant tried | `case_studies/hull/evaluation/build_geo_design_review.py` |
| `spatial_patterns/` | LISA / spatial-autocorrelation diagnostics on GeoSensitivity | `case_studies/hull/figures/compute_geo_spatial_patterns.py` |
| `design_experiments/` | Consolidated design-experiment summary | `case_studies/hull/evaluation/build_design_experiments_summary.py` |
| `eval_by_n_perturb/` | Feature/Geo metrics swept across perturbation counts | `case_studies/hull/experiments/eval_by_n_perturb.py` |
| `seed_sweep_*` | Seed/K selection sweeps behind the design choices above | `case_studies/hull/experiments/` |
| `geosmile_hull_feature_intervention_cardinality_note.md` | Note on why the intervention-test diagnostic (since removed from the paper) doesn't apply here | — |
| `hull_accuracy_by_n.json`, `hull_consistency_by_n.json` (in `case_studies/_shared/out/`) | The paper's own accuracy/consistency swept across budget N (§7.7) | `case_studies/hull/hull_accuracy_by_n.py` |

**Note on GeoSMILE vs. GeoShapley**: this repository reserves a separate, currently-empty
[`geosmile_vs_geoshapley/`](../../../geosmile_vs_geoshapley) folder at the repository root for
a future consolidated comparison; Hull itself does not run a GeoShapley comparison (that's
Chicago/Seattle only, see `results/chicago/comparative_experiments/INDEX.md`).
