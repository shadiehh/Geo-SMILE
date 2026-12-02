# GeoSMILE vs. GeoShapley (Paper 2)

The comparative study behind "Paper 2": GeoSMILE's two location channels --
**GeoSensitivity** (the Geo branch's signed Ridge coefficient on a relocation perturbation) and
the **Location Feature Effect** (the coordinate-included Feature branch's local coefficient on a
joint "location" player) -- against **GeoShapley**'s joint location player `phi_GEO` (Li, 2024),
across three case studies: Hull (crime), Chicago (ride-hailing demand) and Seattle (house prices).

GeoSensitivity and the Location Feature Effect are not the same quantity as `phi_GEO`, and neither
is ground truth for the other: `phi_GEO` is a Shapley value over an explicit location player;
GeoSensitivity is a relocation sensitivity; the Location Feature Effect is a local surrogate
coefficient. Where they are compared, it is as independent estimators of a shared underlying
question (how much does location matter here, and in which direction), identified via the
**matched** identity `phi_GEO + 1/2 * sum_j phi_(GEO,j)` -- adding back GeoShapley's
location-feature synergy terms, which the plain Geo-SMILE channels do not separately report. Both
"plain" (`phi_GEO` alone) and "matched" comparisons are reported throughout so the identity's
effect is visible rather than assumed.

## This module reuses the root repository's package -- it does not fork it

Every script here imports the canonical `geosmile` package and `case_studies/_shared/` /
`case_studies/hull/{core,experiments,evaluation,figures}/` from the repository root rather than
vendoring a copy. This was checked line-by-line before relying on it: an earlier pass of this
module vendored its own frozen copies of the Hull/Chicago/Seattle driver code, after a (too hasty)
hash comparison suggested the canonical package had diverged from the code that produced these
numbers. Diffing properly (not just hashing) showed every difference was cosmetic -- an unused
`legacy` path entry, and docstring rewording from a terminology-cleanup pass -- so this module was
rebuilt to import the canonical code directly.

That same check turned up something more: the canonical repository's `case_studies/_shared/`
already has its own Chicago/Seattle GeoShapley comparison (`compute_geoshapley.py`,
`core_run_coord_included.py`, a properly cited `vendor/geoshapley_2024.py`, and
`case_data/{geoshapley,paper1_out}/`), which produces **byte-identical** output to what this
module originally vendored separately. Rather than keep a duplicate, this module's own
`methods/compute_geoshapley_2024.py`, `methods/core_run_coord_included.py`,
`methods/vendor/geoshapley_2024.py` and the matching results CSVs were removed, and every script
that read them now reads `case_studies/_shared/case_data/` directly. Hull is not covered by
`case_studies/_shared/` (it's Chicago/Seattle only), so Hull's equivalents, and the hoisted-fast
GeoShapley reimplementation this module needs for Hull's otherwise-intractable kernel runtime
(`methods/vendor/geoshapley_2024_fast.py`), stay local. The modules that are genuinely specific to
this comparison and have no canonical equivalent -- Chicago's 159-group balanced partition
(`case_studies/chicago/chicago_balanced_per_player.py`), the per-player Geo-branch stability check
(`methods/stability_geo_branch.py`), and a feature-pair-map plotting helper
(`visualisation/build_feature_pair_maps.py`) -- live locally.

## Layout

```
configs/               Frozen/adopted settings: the SMILE-aligned estimand (protocol_frozen.json)
                        and Hull's adopted spatial_gain9 player set.
methods/                City-parameterized comparison machinery not already in the canonical
                        package: the hoisted-fast GeoShapley kernel (needed for Hull's otherwise
                        intractable runtime) and the per-player Geo-branch stability check.
evaluation/             Agreement/correlation computation, feature-location interaction estimators,
                        stability and sensitivity sweeps, uncertainty intervals, the cross-case
                        aggregation script.
case_studies/hull/      Hull-specific drivers: player selection, the comparison arm, the
                        methodology trio, a GWR cross-check. Reference geodata (boundaries, the
                        LSOA panel) lives in case_studies/hull/reference_data/.
case_studies/seattle/   Seattle invocations of methods/*.py (no Seattle-only code of its own).
case_studies/chicago/   Chicago-specific extensions (the balanced 159-group partition, the 159-
                        group trio).
visualisation/          Figure-generating scripts (maps, feature-pair plots, selected-feature maps).
results/hull/           Hull's vendored, already-computed outputs.
results/seattle/        Seattle's vendored, already-computed outputs.
results/chicago/        Chicago's vendored, already-computed outputs.
results/cross_case_comparison/  The three-city headline numbers, figures, and the interaction/
                        sensitivity/uncertainty tables.
tests/                  Code-correctness tests (the GeoShapley kernel's hoisted-fast
                        reimplementation, checked bitwise-equal to the reference).
run_all.py              Runs everything in this module that is reproducible from results/ alone.
```

## Verified vs. not verified

This module was vendored from the author's working tree as a dated snapshot (2026-11-22, the date
these numbers were last computed and the date of Paper 2's most recent Overleaf commit), not
re-derived from scratch. Two different bars were applied, and every script falls into exactly one:

- **Run end-to-end and checked against the original output.** `evaluation/collect_paper2_numbers.py`
  -- "every number Paper 2 needs" -- was re-run from this module's vendored/canonical `results/`
  and its output diffed **byte-for-byte identical** against the author's original
  `paper2_numbers.json`. `visualisation/make_3x3_maps.py`, `make_feature_pair_maps.py` and
  `make_selected_features.py` were likewise run to completion and produced their figures (not
  pixel-diffed against the originals, but zero errors on real data). `tests/test_fast_equivalence.py`
  -- including its "real refit 9-player Hull model" case -- ran to completion and reported
  **exact (0.0 max|diff|) agreement** between the reference GeoShapley kernel and this module's
  hoisted-fast reimplementation on every tested case. `run_all.py` runs all five.
- **Imports resolve; not independently re-executed.** Every other script -- the per-city drivers
  that fit models and run the GeoShapley kernel, the interaction/sensitivity/uncertainty sweeps --
  had its imports rewritten to resolve within this module (no personal absolute paths) and was
  smoke-tested (`python -c "import <module>"`, which executes module-level code but not a guarded
  `main()`). Reproducing these from scratch needs the raw per-city training data and trained models,
  which were out of scope for this vendoring pass. Their **already-computed outputs are vendored**
  under `results/`, so the numbers themselves are available even where the sweep that produced them
  is not re-runnable from this repository alone.
- One real, disclosed gap: `visualisation/make_location_scatter.py`'s Chicago panel needs a
  "k50 random-donor per-player" GeoSensitivity file that was never found anywhere in the author's
  working tree -- it looks like an experiment that was started and never completed. Rather than
  fabricate it, that panel is left unrunnable and documented in the script itself;
  `make_3x3_maps.py` covers the same comparison (as maps, not scatter plots) without this gap.

## What this covers, and one thing it deliberately omits

Location attribution, global and local feature attribution, signed and absolute spatial
attribution maps, spatial and ranking agreement (Pearson/Spearman/sign agreement throughout),
feature-location interactions (direct synergy estimation, interaction-term stability and
subsample-stability, bootstrap rank intervals), stability and sensitivity analyses (kernel/alpha/
coalition sweeps, background-masking, perturbation-budget, regression-family sensitivity, an
independent GWR cross-check for Hull), and cross-case comparison.

**Computational efficiency is not covered.** A timing probe for the GeoShapley kernel
(`probe_kernel_cost.py` in the author's working tree) exists but was never run to completion -- no
output was ever saved. Rather than include an unrun script or invent a number, this category is
omitted here entirely.

## Excluded from this module

- Internal diagnostic scripts (`_check_benchmark_agreement.py`, `_check_paler.py`,
  `_check_slope_vs_scale.py`) -- development-history notes answering "why does this number look
  like that", not paper deliverables.
- `hull_geoshapley_benchmark.py` -- an earlier Hull GeoShapley benchmark, superseded by
  `case_studies/hull/run_comparison_arm.py` (the current pipeline restricts GeoShapley to the
  672 test-period rows; the earlier one ran all 4,704 and compared against a Geo branch computed
  on test rows only, which hid a row-count mismatch).
- Four `_smile`-suffixed figure scripts (`build_interaction_beeswarm_smile.py`,
  `build_three_city_comparison_map_smile.py`, `build_selected_feature_maps_smile.py`,
  `build_location_pairs_3city.py`) and the method/masking schematic figures -- alternate or
  explanatory renderings with a wider, more tangled set of path dependencies (including one that
  writes directly into the author's live Overleaf sync folder) than this pass had scope to safely
  port. The analyses they visualize are not excluded -- their underlying tables are vendored under
  `results/cross_case_comparison/tables/`.
- Scripts named `test_*.py` under `evaluation/` and `case_studies/` are scientific sensitivity/
  robustness checks (interaction stability, regression-family sensitivity), not software tests --
  deliberately placed in `evaluation/`, not `tests/`, which holds only the one genuine
  code-correctness test (the GeoShapley kernel equivalence check).

## Run commands

```
# Per case study (needs raw data not vendored here -- see "Verified vs. not verified")
py -3.13 case_studies/hull/select_players_xgb.py
py -3.13 case_studies/hull/select_players_variant.py
py -3.13 case_studies/hull/run_comparison_arm.py --player-set spatial_gain9 --rows all
py -3.13 case_studies/hull/hull_coord_included_smile_aligned.py 42
py -3.13 ../case_studies/_shared/core_run_coord_included.py seattle 42   # canonical, from the repo root
py -3.13 ../case_studies/_shared/core_run_coord_included.py chicago 42  # canonical, from the repo root
py -3.13 case_studies/chicago/chicago_160_trio.py

# Everything reproducible from the data vendored in this module
py -3.13 run_all.py
```

## Provenance

"GeoShapley" = Li, Z. (2024), *A Game Theory Approach to Measuring Spatial Effects in Machine
Learning Models*, Annals of the American Association of Geographers; reference implementation
`Ziqi-Li/geoshapley`, PyPI release 0.0.2.2 (2024-04-14, the release with the Seattle/King County
house-price example that this comparison uses). `methods/vendor/geoshapley_2024.py` is that release
verbatim; `methods/vendor/geoshapley_2024_fast.py` is a hoisted reimplementation checked bitwise-equal
to it by `tests/test_fast_equivalence.py`. `geoshapley` is distributed under its own license; see
the upstream repository for the full text.
