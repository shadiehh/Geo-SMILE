# Execution and verification status

## Method

Each script's output is checked against the commit where the script's own content last
changed (via `git log --follow`, which tracks content changes rather than a file's most
recent touch) to confirm the committed result reflects the script as it currently stands.

## Result

**No script's output is stale.** Every traced script/output pair was last changed together —
the committed results reflect the scripts as they currently stand.

## Computationally expensive scripts (not recently rerun, but verified current)

These are expensive by design (large N, 5+ seeds, sweeps over many values, or 10-model
retraining loops) and have not been rerun recently — only their existing, committed output
was checked for currency.

| Script | What it computes | Expense | Verified current |
|---|---|---|---|
| `case_studies/hull/hull_core_run.py` | Core run, both branches | N=4,000 | yes |
| `case_studies/_shared/core_run.py` | Core run, Chicago/Seattle, both branches | N=4,000 | yes |
| `case_studies/_shared/budget_sweep_validation.py` | Perturbation-budget sweep | N: 1,000→10,000 | yes |
| `case_studies/hull/hull_budget_sweep.py` | Hull fidelity swept over N | budget sweep | yes |
| `case_studies/_shared/consistency.py` | 5-seed coefficient consistency (Chicago, Hull) | 5 seeds | yes |
| `case_studies/_shared/stability_run.py`, `case_studies/hull/hull_stability.py` | Boundary hold-out stability | per-direction loop | yes |
| `case_studies/hull/hull_stability_coefs_{nes,west}.py` | Full coefficient vectors per stability direction | 3-4 directions × 2 branches | yes |
| `case_studies/hull/hull_accuracy_by_n.py` | ATT accuracy refit at each budget N | N sweep | yes |
| `case_studies/_shared/geo_resplit.py` | 100 random 60/20/20 resplits, refit each | loop of 100 | yes |
| `case_studies/_shared/kernel_shape_comparison.py` | RBF/Laplace/inverse kernels × 2 cities × 2 branches | sweep | yes |
| `case_studies/_shared/surrogate_table_full.py` | Non-linear + unweighted surrogate family comparison | many model families | yes |
| `case_studies/seattle/seattle_type_preserving_jitter.py` | Full feature-branch rerun with an alternate jitter rule | full N=4,000 refit | yes |
| `case_studies/hull/experiments/bootstrap_seed_replicates.py` | Raw SMILE-reseed bootstrap replicates | R=10 × 10 models × 2 branches | yes |
| `case_studies/hull/experiments/bootstrap_analysis.py` | Bootstrap CIs over the replicates | consumes the 10-reseed run | yes |
| `case_studies/hull/experiments/eval_by_model.py` | Full pipeline for all 10 candidate models | 10-model retrain loop | yes |
| `case_studies/hull/experiments/eval_by_n_perturb.py` | Feature/Geo metrics across perturbation counts | N sweep | yes |
| `case_studies/hull/experiments/surrogate_comparison*.py` (4 variants) | Alternative surrogates vs. Ridge, 10 model categories | many surrogate fits | yes |
| `case_studies/hull/experiments/surrogate_by_n.py` | Surrogate choice × perturbation budget | 2D sweep | yes |
| `case_studies/hull/experiments/geo_random_donor_{ksweep,eval}.py` | Donor-count K sweep; Ch.4 Geo-branch eval | N=4,000, K sweep | yes |
| `case_studies/hull/experiments/combined_model_fidelity.py`, `_26feat_fidelity.py` | SMILE attribution, combined model, 10 candidates | 10-model retrain | yes |
| `case_studies/hull/experiments/feature_fidelity_excl_dominant.py`, `geo_fidelity_all_models.py` | Fidelity excl. dominant feature, across 10 models | 10-model loop | yes |
| `case_studies/hull/experiments/hull_aligned_design_eval.py`, `hull_geo_area_data_{eval,models}.py` | Aligned/area-data design numbers, 10-model comparisons | 10 models, N=4,000 | yes |
| `case_studies/hull/evaluation/accuracy_faithfulness_nsweep.py` | ATT accuracy/faithfulness across budget grid, 10 models | Feature N∈{512..4096}, Geo N∈{2000..8000} | yes |
| `case_studies/hull/evaluation/verify_metrics_all_models.py` | Full 5-metric verification, 10 models, R=10 consistency | R=10 × 10 models | yes |
| `case_studies/hull/evaluation/compute_att_stability.py` | ATT stability, 4 directions, fresh Census/OSM collection | 4 directions | yes |
| `case_studies/hull/evaluation/consistency_core_borderline.py` | R=10 reseed consistency, core/borderline membership | R=10 × 2 models | yes |
| `case_studies/hull/evaluation/geo_consistency_per_lsoa.py` | Per-LSOA consistency, 5 reseeds | 5 seeds, N=4,000 | yes |
| `case_studies/_shared/geosmile_stability.py` | Boundary hold-out engine, Chicago+Seattle | per-direction holdout | yes |
| `case_studies/_shared/compute_geoshapley.py` | GeoShapley values, full coalition powerset | full powerset per unit | yes |

`case_studies/_shared/geosmile_modelselect.py` writes its two-stage model-selection report to
`outputs/<city>/` (resolved relative to its own file location) rather than the pipeline's
`out/` directory used by `core_run.py` and the other protocol-driven scripts in the same
folder — a second, intentional output convention for the model-selection scripts specifically,
confirmed to resolve to real files that match `results/<city>/predictive_performance/` and
`results/<city>/evaluation_metrics/`.

## Test suite

`pip install -e ".[validation,dev]"` then `pytest tests` covers the package and every case
study. No experiment is rerun by the test suite — every reported number is the one already
committed; the tests check that the code reproduces it, not that it is regenerated.
