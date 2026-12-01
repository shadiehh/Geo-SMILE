#!/usr/bin/env bash
# Reproduce every Hull experiment this repository reports on, in order.
# Run from this folder: bash run_all.sh
set -euo pipefail

echo "== 1. Data prep (fetch/cache covariates; no-op if already cached) =="
python core/geosmile_hull_twobranch.py --police-data Police.uk.zip --output outputs

echo "== 2. Model training / screening (all 10 candidate black boxes) =="
python experiments/eval_by_model.py

echo "== 3. Feature and Geo branches, primary run (protocol: N=4,000, seed 42) =="
python hull_core_run.py 42
python hull_core_run.py 42 feature
python hull_core_run.py 42 geo

echo "== 4. Consistency across seeds (7, 123, 2024, 31415) =="
for s in 7 123 2024 31415; do python hull_core_run.py "$s"; done

echo "== 5. Evaluation: fidelity, accuracy, faithfulness =="
python evaluation/accuracy_faithfulness_nsweep.py
python hull_accuracy.py
python hull_accuracy_by_n.py
python evaluation/verify_metrics_all_models.py
python evaluation/faithfulness_accuracy_r2.py
python evaluation/build_all_5_metrics_summary.py
python evaluation/build_all_5_metrics_summary_v2.py

echo "== 6. Stability (directional boundary checks) =="
python hull_stability.py
python hull_stability_coefs_west.py
python hull_stability_coefs_nes.py
python hull_geo_stability_west.py
python hull_feature_stability_west.py
python evaluation/compute_att_stability.py

echo "== 7. Geo design checks (random-donor relocation) =="
python experiments/geo_coordinate_design_check.py
python experiments/geo_coordinate_reference_check.py
python experiments/geo_random_donor_check.py
python experiments/geo_random_donor_ksweep.py
python experiments/hull_aligned_design_eval.py
python experiments/geo_random_donor_eval.py
python experiments/hull_per_player_response.py

echo "== 8. Perturbation budget sweep =="
python hull_budget_sweep.py

echo "== 9. Maps and figures =="
python hull_global_feature_bar.py
python hull_geo_signed_map.py
python hull_feature_maps_top6.py

echo "Done. See ../../results/hull/*/INDEX.md for where each output lands."
