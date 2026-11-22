# Paper 1: SMILE-aligned Geo-SMILE (Chicago, Seattle, Hull)

Reproducing code, lightweight results, and the final figures for the main Geo-SMILE
methods paper (Mohammadi-Kazaj & Aslansefat, University of Hull). The paper follows a
protocol frozen on 2026-11-17 (`config/protocol_frozen.json`): response = expected
black-box prediction (not an output-Wasserstein distance), locality weight from
input-side Wasserstein-1 distance, N=4000 coalitions, M=10 secondary samples, no
test-set peeking in any reported choice.

This folder was developed as a standalone working directory (`paper1_smile_rebuild/`)
alongside this repository and is published here as a snapshot once the paper stopped
being anonymous. It depends on the Chicago/Seattle code in [`../chicago_seattle`](../chicago_seattle)
and the Hull code in [`../hull`](../hull).

## Layout

| Path | Contents |
|---|---|
| `scripts/` | The realigned-protocol pipeline: core runs, figure generators, tables, audits |
| `config/protocol_frozen.json` | The frozen protocol spec everything here implements |
| `docs/` | Method documentation (equations, transition notes, figure checklist) |
| `out/` | Lightweight result files (`*_results.json`, `*_coef_global.csv`, `*_coef_local.csv`, `*_geo_coef.csv`, `*_intervention.json`, stability/consistency/audit summaries) |
| `figures/` | The final figures used in the compiled paper |

`out/` excludes the `*_arrays.npz` per-run coalition/mask caches and the Seattle
checkpoint pickle: these are large, purely reproducible from the scripts and seeds
below, and not needed to check the paper's own numbers.

## Scripts

| File | Role |
|---|---|
| `core_run.py` | Core run for Chicago/Seattle: `py -3.13 core_run.py <city> <seed> [feature\|geo]` |
| `hull_core_run.py` | Core run for Hull: `py -3.13 hull_core_run.py <seed> [feature\|geo]` |
| `intervention.py` | Intervention faithfulness (predeclared sets: top/bottom-k by coefficient, random k-sets) |
| `feature_maps_v2.py`, `feature_maps.py`, `geo_map.py`, `geo_mag_maps.py` | Signed/magnitude coefficient maps |
| `fig_feature_beeswarm.py` | Feature-branch local-coefficient beeswarm (via `shap.summary_plot`) |
| `hull_fig1_global_feature_bar.py` … `hull_fig9_budget_sweep.py` | Hull-specific paper figures |
| `stab_fig_chicago.py`, `stab_fig_hull.py`, `stab_fig_seattle.py` | Per-city stability figures |
| `hull_stability.py`, `hull_accuracy.py`, `hull_accuracy_by_n.py`, `hull_intervention_by_n.py` | Hull stability/accuracy/intervention sweeps by budget N |
| `stability_run.py`, `geo_resplit.py`, `geo_alpha.py` | Supporting stability and design-check runs |
| `build_master.py`, `build_tables.py`, `build_tables2.py`, `surrogate_table.py`, `surrogate_tex.py`, `budget_table.py` | Assemble result tables from `out/` |
| `claim_inventory.py`, `consistency.py`, `model_audit.py` | Cross-checks against the manuscript's claims |
| `resume_budget_seattle.sh` | Resume helper for the Seattle budget sweep |

## Known limitation: hardcoded paths

Most scripts (27 of 34) hardcode absolute Windows paths to the original development
tree (e.g. `D:\GEO SMILE CODE\paper1_smile_rebuild`, `D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle`)
for `sys.path` insertion and I/O. They are published as-is for transparency and
auditability of the numbers reported in the paper; rerunning them on another machine
requires editing those paths first. They were run with `py -3.13`, sequentially and
single-process (the original development machine had limited RAM).
