# Hull: evaluation metrics (ATT fidelity, stability, consistency, accuracy)

Files live in [`case_studies/hull/outputs/`](../../../case_studies/hull/outputs),
[`case_studies/_shared/out/`](../../../case_studies/_shared/out) and
[`case_studies/_shared/tables/`](../../../case_studies/_shared/tables) — see the note in
`../predictive_performance/INDEX.md`.

| Item | Content | Produced by |
|---|---|---|
| `accuracy_faithfulness_nsweep/` | ATT accuracy/faithfulness across the perturbation-budget grid, all 10 models | `case_studies/hull/evaluation/accuracy_faithfulness_nsweep.py` |
| `att_stability/`, `att_stability_catboost/` | ATT stability, XGBoost and CatBoost | `case_studies/hull/evaluation/compute_att_stability.py` |
| `consistency_core_borderline/` | Reseed consistency of core vs. borderline expert-reference membership | `case_studies/hull/evaluation/consistency_core_borderline.py` |
| `faithfulness_accuracy_r2/` | Faithfulness/accuracy vs. R² correlation (the "Hull faithfulness = KG-SMILE" check) | `case_studies/hull/evaluation/faithfulness_accuracy_r2.py` |
| `verify_metrics_all_models/` | Full 5-metric verification across all 10 candidate models | `case_studies/hull/evaluation/verify_metrics_all_models.py` |
| `all_5_metrics_summary.csv` / `_v2.csv` | The five-metric table, then the same table with its faithfulness columns replaced (`_v2.py` reads the first file's output and recomputes only those columns) — a two-stage pipeline, not duplicate versions | `case_studies/hull/evaluation/build_all_5_metrics_summary.py` then `_v2.py` |
| `geosmile_hull_evaluation_full.csv` / `_v3.csv` | Two distinct evaluation tables (Dehghani-style and the current full table), both read by downstream scripts | `case_studies/hull/evaluation/hull_dehghani_eval.py` / `hull_eval_v3.py` |
| `feature_expert_ranking_v2.{csv,md}` | ATT accuracy vs. the expert-ranked predictor reference | `case_studies/hull/evaluation/run_feature_expert_eval_v2.py` |
| `geosmile_hull_expert_*` (12 files) | Expert-reference alignment detail (Feature and Geo, full/merged/unmatched breakdowns) | `case_studies/hull/evaluation/` |
| `geosmile_hull_{faithfulness,feat_consistency,feat_fidelity,geo_consistency,geo_fidelity,sparsity,two_branch_summary,convergence}.csv` | Per-metric headline tables | `case_studies/hull/evaluation/` |
| `hull_accuracy_primary.{csv,tex}`, `hull_accuracy_5seeds.csv` (in `case_studies/_shared/tables/`) | The paper's own ATT-accuracy table | `case_studies/hull/hull_accuracy.py` / `hull_accuracy_by_n.py` |
| `hull_s*_{feature,geo}_results.json` (in `case_studies/_shared/out/`) | Each primary run's fidelity bundle | `case_studies/_shared/hull_core_run.py` |
