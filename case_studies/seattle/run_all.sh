#!/usr/bin/env bash
# Reproduce every Seattle experiment this repository reports on, in order.
# Run from this folder: bash run_all.sh
set -euo pipefail
SHARED=../_shared

echo "== 1. Data prep (Li 2024 King County home-sales panel, already cached in data/) =="
# data/seattle_sample_all.csv ships with the repo; nothing to fetch.

echo "== 2. Model screening (Stage 1) and surrogate fidelity (Stage 2) =="
python "$SHARED/geosmile_modelselect.py" --city seattle

echo "== 3. Geo relocation-operator adequacy (random-donor design decision) =="
python "$SHARED/geo_operator_adequacy.py" --city seattle

echo "== 4. Feature and Geo branches, primary run (protocol: N=4,000, seed 42, 100 KMeans groups) =="
python "$SHARED/core_run.py" seattle 42

echo "== 5. Categorical-jitter robustness check (binary/ordinal predictors) =="
python seattle_type_preserving_jitter.py

echo "== 6. Coordinate-included design variant (location as an explicit player) =="
python "$SHARED/core_run_coord_included.py" seattle 42

echo "== 7. Stability (boundary hold-out, 4 directions, model retrained) =="
python "$SHARED/geosmile_stability.py" --city seattle
python "$SHARED/stability_run.py" seattle
python stability_figure_seattle.py

echo "== 8. External benchmark: GeoShapley =="
python "$SHARED/compute_geoshapley.py" --city seattle

echo "== 9. Maps and figures =="
python "$SHARED/feature_maps.py"
python "$SHARED/geo_signed_maps.py"
python "$SHARED/geo_magnitude_maps.py"
python "$SHARED/feature_beeswarm.py"
python seattle_comparison_figs.py
python "$SHARED/boundary_holdout_maps.py"

echo "Done. See ../../results/seattle/*/INDEX.md for where each output lands."
