# Paper 2 — final pipeline (Geo-SMILE vs GeoShapley, 2024 kernel)

The definitive code behind the current `paper/geosmile_geoshapley_paper.tex` results and the four
figures in `paper/figs/`. Everything here computes GeoShapley with the **Li (2024) kernel
estimator** (exact powerset), compares it against Geo-SMILE on the **synergy-matched** target
φ_GEO + ½Σφ_(GEO,i), and uses Hull's **spatial_gain9** 10-player joint model over all 4,704 rows.
The coordinate-included Feature branch (the side Geo-SMILE's "location" coefficient comes from)
is now computed under the **SMILE-aligned estimand** (`paper1_smile_rebuild`'s protocol: N=4,000
coalitions, M=10 Gaussian jitter at 0.1 column SD applied uniformly to every player including
"location", expected-prediction response, input-marginal-W1 locality kernel, weighted Ridge) via
`paper1_smile_rebuild/scripts/core_run_coord_included.py` (Seattle/Chicago) and
`hull_coord_included_smile_aligned.py` (Hull, alongside `run_comparison_arm.py` in this folder) --
GeoShapley itself and GeoSensitivity (Geo branch) are unaffected by that change.

These scripts were written on the author's machine and reference input data by **absolute path**
(`D:\GEO SMILE CODE\...`) across sibling working folders. They are the provenance record and
reproduction guide for this paper's numbers, not a turnkey/portable package: to re-run, the sibling
repos below must be present at those paths. Outputs are read from / written to those same folders;
this directory holds the code and the consolidated result artifacts only.

## Provenance of "GeoShapley 2024"

`vendor/geoshapley_2024.py` is the **verbatim** `geoshapley` 0.0.2.2 module (PyPI 2024-04-14, repo
`Ziqi-Li/geoshapley`, the release behind Li (2024), *Annals of the AAG*, with the Seattle/King
County example). It exports only the kernel `GeoShapleyExplainer`, enumerates the full powerset of
k+1 players, and has no tree explainer (that arrived in 2026, 0.2.0.0, and is a different
observational game). `vendor/geoshapley_2024_fast.py` is a hoisted re-implementation verified
**bitwise-equal** to it by `vendor/test_fast_equivalence.py`.

## Run order

```
# 1. GeoShapley 2024-kernel values for each city (exact powerset, X_train.sample(100) background)
py -3.13 compute_geoshapley_2024.py --city chicago     # ~15 min, 795 rows
py -3.13 compute_geoshapley_2024.py --city seattle     # ~2.5 h, 16,581 rows (resumable chunks)

# 1b. Coordinate-included Feature branch, SMILE-aligned estimand (replaces tree_vs_kernel_2024.py's
#     old median-point location coefficient; same players, new perturbation/response/kernel design)
cd ..\..\paper1_smile_rebuild\scripts
py -3.13 core_run_coord_included.py seattle 42          # ~70 min, N=4,000
py -3.13 core_run_coord_included.py chicago 42          # ~3 min, N=4,000

# 2. Hull: player selection -> comparison arm (GeoShapley + Geo + Feature branches)
py -3.13 select_players_xgb.py                          # gain_top9
py -3.13 select_players_variant.py                      # spatial_gain9 (the adopted set)
py -3.13 vendor/test_fast_equivalence.py               # MUST pass before any paper number
py -3.13 run_comparison_arm.py --player-set spatial_gain9 --rows all   # 4,704 rows, ~40 min
cd ..\..\hull_paper2_comparison\code
py -3.13 hull_coord_included_smile_aligned.py 42        # location, SMILE-aligned, ~25 min (run_comparison_arm.py's model)

# 3. Trios (fidelity / consistency / stability), per-player random donor
py -3.13 eval_hull_10player_trio.py                    # Hull 10-player, both branches
py -3.13 hull_methodology_arm.py                       # Hull 30-predictor methodology arm
py -3.13 stability_geo_branch.py --city chicago        # three-city stability (balanced-aware)
py -3.13 stability_geo_branch.py --city seattle
py -3.13 chicago_160_trio.py                           # Chicago fidelity+consistency at 159 groups

# 4. Consolidated numbers + figures (what the paper cites)
py -3.13 collect_paper2_numbers.py                     # -> paper2_numbers.json
py -3.13 make_3x3_maps.py                              # -> three_city_geosensitivity_vs_geoshapley
py -3.13 make_feature_pair_maps.py                     # -> {hull,chi,sea}_feature_maps_pairs
```

> Memory note: the dev machine has 3.8 GB RAM. Run these **one at a time** (no concurrency), and
> keep `run_comparison_arm.py --ref-batch` small (default 4). An 8 MB `ArrayMemoryError` is the RAM
> ceiling, not a code bug.

## Script → output → paper

| script | writes | used by paper |
|---|---|---|
| `vendor/geoshapley_2024.py` | — (the estimator) | all GeoShapley values |
| `vendor/geoshapley_2024_fast.py` / `test_fast_equivalence.py` | — | the fast kernel used by the Hull arm; equivalence proof |
| `compute_geoshapley_2024.py` | `geoshapley_provenance/outputs/geoshapley2024/{city}/geoshapley_values.csv` | φ_GEO, synergy for all cities |
| `tree_vs_kernel_2024.py` | `geoshapley_provenance/outputs/tree_vs_kernel2024_headline_{city}.csv` | 2024-kernel vs tree-explainer estimator agreement (validation, not the location headline) |
| `paper1_smile_rebuild/scripts/core_run_coord_included.py` | `paper1_smile_rebuild/out/{city}_s42_featci_*` | Chicago/Seattle location headline (SMILE-aligned) |
| `select_players_xgb.py` / `select_players_variant.py` | `hull_paper2_comparison/outputs/player_selection*.json` | Table 2 (spatial_gain9) |
| `run_comparison_arm.py` | `hull_paper2_comparison/outputs/spatial_gain9/all_rows/*` | Hull correlations, Fig. figures' Hull data |
| `hull_paper2_comparison/code/hull_coord_included_smile_aligned.py` | `hull_paper2_comparison/outputs/spatial_gain9/smile_aligned/*` | Hull location headline (SMILE-aligned) |
| `eval_hull_10player_trio.py` | `.../spatial_gain9/trio_both_branches.{json,csv}` | Hull trio (both branches) |
| `hull_methodology_arm.py` | `hull_methodology_arm/outputs/hull_k50/results.json` | Hull 30-pred methodology trio |
| `stability_geo_branch.py` | `stability_three_city/outputs/stability_{city}.json` | three-city stability |
| `chicago_160_trio.py` | `stability_three_city/outputs/chicago_trio_159groups.{json,csv}` | Chicago trio at 159 groups |
| `collect_paper2_numbers.py` | `paper2_numbers.json` (here) | every `\newcommand` value, Table 3 |
| `make_3x3_maps.py` | `three_city_maps/three_city_3x3_maps.{png,pdf}` → `paper/figs/three_city_geosensitivity_vs_geoshapley.*` | Fig. three-city |
| `make_feature_pair_maps.py` | `three_city_maps/{hull,chicago,seattle}_feature_pairs.*` → `paper/figs/{hull,chi,sea}_feature_maps_pairs.*` | per-feature pair figures |

## Headline results (see `three_city_results_summary.md`, `paper2_numbers.json`)

- **Location Feature Effect vs matched φ_GEO + ½Σsynergy** (Li 2024 kernel; coordinate-included
  Feature branch under the SMILE-aligned estimand): Seattle **0.992**, Chicago **0.878**, Hull
  **0.680** (LSOA; row-level 0.668). Against plain φ_GEO the agreement is weaker (Chicago 0.532)
  and sign-reversed in Hull (−0.324 at LSOA level) — the ½-synergy term is what reconciles the two
  constructions, more so in Hull than under the previous estimand (there: Chicago 0.858, Hull
  0.794).
- **GeoSensitivity vs |φ_GEO|** (Geo branch, not recomputed here) is strong under random-donor
  relocation (Seattle 0.820, Hull 0.860) and weak under Chicago's median point (−0.089).
- **Methodology trio** (per-player random donor, each city one config): fidelity 0.83–0.94,
  consistency ρ 0.92–0.98, stability ρ ≥ 0.98; per-player beats pooled on stability in all three.

## External data dependencies (absolute paths used inside the scripts)

- `D:\GEO SMILE CODE\geoshapley_provenance\` — vendored 2024 module, computed 2024-kernel values
- `D:\GEO SMILE CODE\geosmile_v3\` — Chicago/Seattle models, `units_explanations.csv`, geometry
- `D:\GEO SMILE CODE\Geo-SMILE-paper\hull\` and `Geo-SMILE\hull\` — Hull panel, core, official LSOA boundaries
- `D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle\` — per-player engine, Seattle G100 geo coefficients
- `D:\GEO SMILE CODE\paper1_smile_rebuild\` — Chicago/Seattle coordinate-included Feature branch under the SMILE-aligned estimand (`core_run_coord_included.py`, `out/{city}_s42_featci_*`)
- `D:\GEO SMILE CODE\hull_paper2_comparison\`, `hull_methodology_arm\`, `stability_three_city\`, `three_city_maps\` — this paper's working outputs (Hull's SMILE-aligned coordinate-included run also lives under `hull_paper2_comparison\outputs\spatial_gain9\smile_aligned\`)
