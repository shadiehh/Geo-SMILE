# Reproducibility manifest: the thesis

Links every figure and table in the MSc-by-Research thesis **"Geo-SMILE: Geospatial
Statistical Model-Agnostic Interpretability with Local Explanations"** (Mohammadi Kazaj,
University of Hull) to the code, config and output that produced it. Machine-readable
companion: [`manifest.csv`](manifest.csv).

**Coverage check (2026-11-30):** `grep -oE '\label\{(fig|tab):[a-zA-Z0-9_-]+\}'` against every
`Chapter{1..7}/chapter{1..7}.tex` in the current `thesis-overleaf-latest` checkout finds **56
figure labels and 42 table labels — 98 items total**, all 98 listed below and in
`manifest.csv`. (Two of those 98 — `fig:wasserstein` and `tab:eval-localfid` — are commented
out of the LaTeX source and are not in the compiled document; see "Disabled in source" below.
Counting only what's actually rendered, the thesis has 55 figures and 41 tables = 96 live
items.)

## Chapter summary

| Chapter | Figures | Tables | Scope |
|---|---|---|---|
| 1 — Introduction | 4 | 0 | Motivation, market context, thesis structure — all manually drawn/sourced, not applicable to this repository |
| 2 — Background and Literature Review | 7 | 2 | Literature-review diagrams and comparison tables — manually written |
| 3 — Geo-SMILE Methodology | 8 | 2 | Method diagrams (several shared with the paper) and metric definitions |
| 4 — Empirical Validation of Geo-SMILE (Hull) | 9 | 14 | Hull's full evaluation suite — `case_studies/hull/` |
| 5 — Geo-SMILE Applications in Seattle and Chicago | 21 | 21 | Seattle/Chicago's full evaluation suite plus GeoShapley/TreeSHAP external benchmarks — `case_studies/{seattle,chicago}/`, `case_studies/_shared/` |
| 6 — Stakeholder-Aligned Geo-SMILE Dashboard for Hull | 7 | 2 | The dashboard application — **entirely out of scope for this repository by design** |
| 7 — Discussion and Conclusion | 0 | 1 | Synthesis table |

## Chapters 1–3: mostly manually drawn, not script output

These chapters are motivation, literature review and method exposition. Most figures/tables
are hand-drawn diagrams or literature comparisons with no corresponding script in this
repository — `manifest.csv` marks each "manually curated - not applicable". A few Chapter 3
figures illustrate the same construction as a paper figure (`fig:geosmile_pipeline` =
paper's `fig:pipeline`, `fig:global_coef`/`fig:geo_perturbation` relate to the paper's
`fig:feature_masking`/`fig:operators`) — cross-referenced to
[`../geosmile_methodology_paper/manifest.csv`](../geosmile_methodology_paper/manifest.csv)
rather than re-derived. `tab:fidelity_metrics_table`'s definitions match the implemented
metrics in `geosmile/evaluation/att.py`.

## Chapter 4 (Hull): fully traceable

Every one of Chapter 4's 23 items maps to a script under `case_studies/hull/` and an output
in `results/hull/*/INDEX.md`. Several are the Hull-side source of a paper table/figure too
(`tab:hull_att_accuracy_primary`, `tab:hull_fidelity_selected` ↔ paper `tab:fidelity`,
`tab:hull_consistency_variance` ↔ paper `tab:consistency`, `fig:hull_top_feature_drivers` ↔
paper `fig:hullfeatures`/FIG7) — the manifest says so explicitly rather than treating them as
independent.

## Chapter 5 (Seattle/Chicago): fully traceable, with one flagged gap

Chapter 5 is the thesis's largest evidentiary chapter — the paper's condensed "Results"
section expands here into the full per-city evaluation suite plus two external benchmarks
(GeoShapley for Seattle, Li 2022's TreeSHAP for Chicago). All 42 items map to
`case_studies/{chicago,seattle,_shared}/` scripts and `results/{chicago,seattle}/*/INDEX.md`,
**except**:

- `tab:att-consistency` — same Seattle 5-seed gap already flagged in the paper manifest and
  `results/seattle/evaluation_metrics/INDEX.md`: `consistency.py` covers Chicago (and Hull)
  only; no script or output was found producing Seattle's separately-reported figures.
- `fig:sea-pdp`, `fig:sea-pdp-cont` — plausibly produced alongside `compute_geoshapley.py`'s
  output, but no dedicated partial-dependence-comparison script was independently confirmed.
  Marked `PLAUSIBLE`, not `verified`.

## Chapter 6: entirely out of scope for this repository

Chapter 6 covers the stakeholder dashboard, which has **no counterpart in the paper at all**
(confirmed when this reorganization began) and whose code (`hull/dashboard/`, `hull/llm/`,
the Streamlit app) is deliberately excluded from this research repository — it stays on
`main` for the live deployment, migrating separately. All 9 Chapter 6 items are marked "not
applicable in this repository" for that reason; this is not a gap, it's the intended
boundary of what this repo covers.

## Chapter 7

`tab:rq_summary` is a synthesis table reasoning over the evidence in Chapters 4–6; its
underlying numbers are verified via their own chapter's rows above, not independently.

## Disabled in source (not in the compiled document)

Two labels exist in the LaTeX source but their entire `\begin{figure}`/`\begin{table}` block
is commented out, so they are **not** in the compiled thesis:

- `fig:wasserstein` (Chapter 3) — the whole figure, including its own `\label`, is commented
  (lines ~181–188 of `Chapter3/chapter3.tex`).
- `tab:eval-localfid` (Chapter 5) — same, and the one place the surrounding prose would have
  cited it (`%(Table~\ref{tab:eval-localfid})`) is also commented out, confirming this was a
  deliberate removal, not an oversight.

A plain `grep` for `\label{}` finds both regardless of the `%` — they're listed in
`manifest.csv` for completeness and audit transparency, each marked `DISABLED IN SOURCE`, but
they are not "reported" figures/tables and don't need a script mapping.

## Environment

Same repository, same pinned environment as the paper — no separate thesis-only dependencies.
See [`../geosmile_methodology_paper/MANIFEST.md`](../geosmile_methodology_paper/MANIFEST.md)
and [`requirements-pinned.txt`](../geosmile_methodology_paper/requirements-pinned.txt) for the
exact Python 3.13 package versions and install steps.

## Verification method

Same standard as the paper manifest: "verified" means the named script exists, its docstring
matches the described computation, and a corresponding output file exists and is consistent
with the figure/table — confirmed via `git log --follow` for freshness (see
[`../../docs/STATUS.md`](../../docs/STATUS.md)), not an exhaustive independent recomputation
of every printed number.
