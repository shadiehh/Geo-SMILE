#!/usr/bin/env bash
# Reproduce every Chicago experiment this repository reports on, in order.
# Run from this folder: bash run_all.sh
set -euo pipefail
SHARED=../_shared

echo "== 1. Data prep (Li 2022 ride-hailing tract panel, already cached in data/) =="
# data/chicago_tnp_cached.geojson ships with the repo; nothing to fetch.

echo "== 2. Model screening (Stage 1) and surrogate fidelity (Stage 2) =="
python "$SHARED/geosmile_modelselect.py" --city chicago

echo "== 3. Geo relocation-operator adequacy (random-donor design decision) =="
python "$SHARED/geo_operator_adequacy.py" --city chicago

echo "== 4. Feature and Geo branches, primary run (protocol: N=4,000, seed 42, 160 KMeans groups) =="
KGROUPS=160 python "$SHARED/core_run.py" chicago 42

echo "== 5. Consistency across seeds (7, 123, 2024, 31415) =="
for s in 7 123 2024 31415; do KGROUPS=160 python "$SHARED/core_run.py" chicago "$s"; done

echo "== 6. Coordinate-included design variant (location as an explicit player) =="
python "$SHARED/core_run_coord_included.py" chicago 42

echo "== 7. Stability (boundary hold-out, 4 directions, model retrained) =="
python "$SHARED/geosmile_stability.py" --city chicago
python "$SHARED/stability_run.py" chicago
python stability_figure_chicago.py

echo "== 8. External benchmarks: GeoShapley and Li (2022) TreeSHAP =="
python "$SHARED/compute_geoshapley.py" --city chicago
python treeshap_benchmark.py --city chicago

echo "== 9. Maps and figures =="
python "$SHARED/feature_maps.py"
python "$SHARED/geo_signed_maps.py"
python "$SHARED/geo_magnitude_maps.py"
python "$SHARED/feature_beeswarm.py"
python chicago_comparison_figs.py
python chicago_dependence_plots.py
python chicago_treeshap_maps.py
python "$SHARED/boundary_holdout_maps.py"

echo "Done. See ../../results/chicago/*/INDEX.md for where each output lands."
