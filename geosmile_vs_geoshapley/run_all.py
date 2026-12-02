"""Run every comparative experiment in this module that is reproducible from the data vendored
here (results/), without needing the author's original raw per-city datasets or trained models.

This is NOT a full re-derivation of Paper 2 from scratch -- see README.md's "Verified vs. not
verified" section. It is the one command the module's own documentation promises: everything that
*can* run end-to-end from a clone of this repository, runs; everything that can't is reported,
not silently skipped or faked.

    py -3.13 run_all.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent

# (script, cwd, description) -- the subset of this module verified at vendoring time to run
# end-to-end from results/ alone.
VERIFIED = [
    (PKG / "tests" / "test_fast_equivalence.py", "tests",
     "GeoShapley kernel equivalence: the hoisted-fast reimplementation vs the reference, "
     "including the real refit 9-player Hull model -- exact (0.0 max|diff|), all cases"),
    (PKG / "evaluation" / "collect_paper2_numbers.py", "evaluation",
     "cross-case headline numbers -> results/cross_case_comparison/paper2_numbers.json"),
    (PKG / "visualisation" / "make_3x3_maps.py", "visualisation",
     "Fig. 4 (map form): GeoSensitivity / Location Feature Effect vs GeoShapley, 3 cities"),
    (PKG / "visualisation" / "make_feature_pair_maps.py", "visualisation",
     "per-feature attribution pair maps, 3 cities"),
    (PKG / "visualisation" / "make_selected_features.py", "visualisation",
     "main-text feature maps (strongest/weakest-agreeing predictor per city)"),
]

# Scripts whose CODE resolves within this module (imports verified) but whose raw-data inputs
# (model training tables, GeoShapley kernel runs, Hull's full panel) were not vendored, so they
# will not run to completion from a clone alone -- see README.md for exactly what each needs.
NOT_DATA_COMPLETE = [
    "visualisation/make_location_scatter.py (Chicago panel: no k50 random-donor per-player file"
    " was ever found in the author's tree -- see the NOT REPRODUCIBLE note in that file)",
    "case_studies/hull/*.py (select_players_xgb/variant, run_comparison_arm, hull_methodology_arm,"
    " eval_hull_10player_trio, hull_coord_included_smile_aligned, hull_interaction_terms,"
    " hull_gwr_benchmark)",
    "case_studies/chicago/chicago_160_trio.py, case_studies/chicago/chicago_balanced_per_player.py",
    "methods/stability_geo_branch.py (Chicago/Seattle's per-player GeoSensitivity;"
    " methods/compute_geoshapley_2024.py and methods/core_run_coord_included.py were removed"
    " from this module entirely -- the canonical case_studies/_shared/ already has equivalents"
    " that produce byte-identical output, verified at vendoring time)",
    "evaluation/{test_svc_analogue,test_synergy_analogue,test_interaction_terms,"
    "test_interaction_stability,test_interaction_subsample_stability,run_surrogate_experiment,"
    "run_background_masking_experiment,test_perturbation_budget,test_regression_type}.py --"
    " their already-computed outputs are vendored under"
    " results/cross_case_comparison/{tables,surrogate_experiment}/, so the numbers are available"
    " even though re-running the underlying sweep is not.",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    failures = []
    for script, cwd, desc in VERIFIED:
        log(f"running {script.name}  ({desc})")
        result = subprocess.run([sys.executable, str(script)], cwd=str(PKG / cwd))
        if result.returncode != 0:
            failures.append(script.name)
            log(f"FAILED: {script.name} (exit {result.returncode})")

    log("")
    log("Not run (raw-data inputs not vendored here; code is portable, data is not):")
    for item in NOT_DATA_COMPLETE:
        log(f"  - {item}")

    if failures:
        log(f"\n{len(failures)} of {len(VERIFIED)} verified scripts failed: {failures}")
        return 1
    log(f"\nAll {len(VERIFIED)} data-complete scripts ran successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
