# GeoSMILE vs. GeoShapley (Paper 2)

Code and data behind "Paper 2" — the comparison of GeoSMILE's two location channels
(GeoSensitivity / Geo branch, and the Location Feature Effect / coordinate-included branch)
against GeoShapley's joint location player (`phi_GEO`, Li 2024) across three case studies: Hull
(crime), Chicago (ride-hailing demand) and Seattle (house prices).

This is a **frozen snapshot**, vendored from the author's own working tree as of **2026-11-22**
(the date the paper's current headline numbers were last computed and the date of the paper's
most recent Overleaf commit). It intentionally does **not** share code with this repo's
`../case_studies/` package: that package was refactored independently (the "XWhy-aligned"
rewrite) after this comparison's numbers were already finalized, and a byte-level check at
vendoring time found several of its Hull driver modules had already diverged from the versions
that actually produced these numbers. Reusing the newer `case_studies/` code here would risk
silently changing a published result, so this folder instead vendors the exact code (and, where
feasible, the exact already-computed data) that produced it. The one piece that *is* shared with
the rest of the repo is the core `GeoSMILE` class itself (`from geosmile import GeoSMILE`,
imported from `../geosmile/`): a regression test elsewhere in this repo already asserts that
package is bit-identical to the core these numbers were computed with.

## Verified vs. not verified

- **`paper2_final/collect_paper2_numbers.py`** reads only already-computed CSV/JSON outputs
  (no model runs) and writes `paper2_numbers.json` — "every number paper 2 needs." Its inputs are
  vendored under `data/`. Running it from this folder reproduces `paper2_numbers.json`
  **byte-for-byte identical** to the one in the author's original working tree — this was checked
  as part of vendoring, not assumed.
- Every other script's **imports** have been rewritten to resolve within this folder (no
  `D:\...` paths to an absolute, personal drive) and were smoke-tested (import without executing
  `main()`). Their **data** inputs mostly were not vendored — the upstream per-city computations
  (training the black-box models, running the GeoShapley kernel, the Hull random-donor
  perturbation sweeps) read raw panel data and cached intermediate results that were out of scope
  for this pass. Reproducing them from scratch needs that raw data, documented per-script below
  and, where a specific path was intentionally left unvendored, commented in the source at the
  point it's used.

## Layout

```
paper2_final/        The run-order scripts (vendored from the author's paper2_final/ almost
                      unchanged — only path setup was rewritten). vendor/ holds the verbatim
                      GeoShapley 0.0.2.2 (Li 2024) kernel explainer and the hoisted-fast
                      reimplementation checked bitwise-equal to it.
coord_included/       Two driver scripts that live outside paper2_final/ in the original tree:
                      the Chicago/Seattle and Hull coordinate-included Feature-branch runs under
                      the SMILE-aligned estimand (paper1_smile_rebuild protocol).
pipeline/             Vendored dependency closure: the Hull core/experiments/evaluation/figures
                      modules and the chicago_seattle shared modules that paper2_final/ and
                      coord_included/ import. Mirrors the original folder names (chicago_seattle,
                      hull/core, hull/experiments, ...) so the code's own relative assumptions
                      still hold; only the absolute root changed.
data/                 The already-computed CSV/JSON/geojson files collect_paper2_numbers.py (and
                      some figure scripts) read: GeoShapley 2024-kernel values, the
                      coordinate-included Feature branch's local coefficients, Hull's LSOA
                      panel/boundaries, Seattle's per-player geo coefficients.
```

## What produced these numbers (see `paper2_final/three_city_results_summary.md`)

- **Location Feature Effect vs matched φ_GEO + ½Σsynergy** (Li 2024 kernel; coordinate-included
  Feature branch under the SMILE-aligned estimand): Seattle **0.992**, Chicago **0.878**, Hull
  **0.668** (row-level) / **0.680** (LSOA).
- **GeoSensitivity vs |φ_GEO|** (Geo branch): strong under random-donor relocation (Seattle 0.820,
  Hull 0.860), weak under Chicago's median-point operator (−0.089) — a known, user-confirmed
  design choice (Chicago keeps the median masking operator; see `paper2_final/README.md`).
- **Methodology trio** (per-player random-donor, one config per city): fidelity 0.83–0.94,
  consistency ρ 0.92–0.98, stability ρ ≥ 0.98.

Paper 2's Overleaf project is already in sync with these numbers (last commit 2026-11-22,
"Regenerate every figure under the SMILE-aligned estimand"); this folder is the code/data
provenance record for them, not a re-derivation.

## Run order

See `paper2_final/README.md` for the full original run order and script→output→paper table. In
this vendored layout:

```
py -3.13 paper2_final/vendor/test_fast_equivalence.py      # must pass before any paper number
py -3.13 paper2_final/select_players_xgb.py                 # gain_top9
py -3.13 paper2_final/select_players_variant.py              # spatial_gain9 (the adopted set)
py -3.13 paper2_final/run_comparison_arm.py --player-set spatial_gain9 --rows all
py -3.13 coord_included/hull/hull_coord_included_smile_aligned.py 42
py -3.13 coord_included/chicago_seattle/core_run_coord_included.py seattle 42
py -3.13 coord_included/chicago_seattle/core_run_coord_included.py chicago 42
py -3.13 paper2_final/eval_hull_10player_trio.py
py -3.13 paper2_final/chicago_160_trio.py
py -3.13 paper2_final/collect_paper2_numbers.py              # verified: reproduces paper2_numbers.json exactly
py -3.13 paper2_final/make_3x3_maps.py
py -3.13 paper2_final/make_feature_pair_maps.py
```

Everything before `collect_paper2_numbers.py` needs raw per-city input data (Hull's LSOA-month
panel with all 30 covariates, Chicago/Seattle's training tables) and trained black-box models
that were not vendored here; `collect_paper2_numbers.py` onward needs only what's in `data/`.

> The author's machine has 3.8 GB RAM. Run scripts one at a time (`n_jobs=1`, small batch sizes);
> an 8 MB `ArrayMemoryError` or a bare exit code 139 is that ceiling, not a code bug.

## Known gaps (left as external, documented in the source at each point)

- `compute_geoshapley_2024.py`'s `setup_hull()` targets the older, superseded
  `hull_geoshapley_benchmark.py` pipeline (not what `collect_paper2_numbers.py` reads for Hull).
- `compute_geoshapley_2024.py`'s row-order cross-check reads a pre-existing tree-explainer run
  that was not part of this vendoring pass.
- `hull_methodology_arm.py` contains one function the author's own comment marks as "never run to
  completion"; its one external input was left at its original path.
- `build_feature_pair_maps.py` copies in one pre-existing Seattle figure rather than redrawing it;
  that figure's source was not vendored.
- A handful of defined-but-unused path constants (e.g. `select_players_xgb.py`'s
  `HULL_EXPERT_RANKING`) were left pointing at their original location rather than vendored, since
  nothing in the vendored code actually reads them.

## Provenance

"GeoShapley 2024" = Li, Z. (2024), *A Game Theory Approach to Measuring Spatial Effects in Machine
Learning Models*, Annals of the AAG; repo `Ziqi-Li/geoshapley`; PyPI 0.0.2.2 (2024-04-14), the
release with the Seattle/King County house-price example.
