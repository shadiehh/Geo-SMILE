# Seattle random-donor Geo branch: sampling noise or non-additive response?

Script: `seattle_donor_checks.py`. Model, 100 KMeans groups, 4,000 package coalitions, kernel-weighted
Ridge (α = 1), 60/20/20 split and seed 42 are those of the published Seattle Geo branch; nothing
published was changed. Not causal.

**Decision rule triggered: B.** Exhaustive fidelity R² = 0.362 (< 0.80) and median R(C)/S(C) under random
donors = 0.057 (< 0.7). Under the rule fixed in advance, Seattle reports **no valid Geo ranking**, and the
median-point surface is shown only as a reference-relative gradient.

## 0. Donor draws in the K = 50 run

Redrawn independently for every perturbation, every draw and every masked group (one random stream);
nothing was fixed per player or reused across perturbations.

## 1. Designs compared (`summary_designs.csv`)

| | Median point (published) | Random donor, K = 50 | Exhaustive, 99 donors |
|---|---|---|---|
| Fidelity R² / weighted R² | 0.924 / 0.922 | 0.343 / 0.351 | 0.362 / 0.371 |
| MAE / WRMSE | 0.0095 / 0.0144 | 0.0132 / 0.0175 | 0.0131 / 0.0173 |
| Consistency rank ρ | 0.996 (pipeline seeds 42–82) | 0.846 (seeds 100–104) | 0.858 (seeds 100–104) |
| Displacement ρ | 0.654 | −0.060 | −0.059 |
| ρ / top-20 overlap vs median point | — | −0.262 / 2 | −0.270 / 2 |
| ρ / top-20 overlap vs K = 50 | −0.262 / 2 | — | 0.988 / 20 |

Removing donor sampling noise entirely raises fidelity only from 0.343 to 0.362, and the exhaustive
ranking is essentially the K = 50 ranking (ρ 0.988, same top 20). Sampling noise is therefore not the
cause of the low fidelity.

## 2. Additivity (200 coalitions, stratified by size; `additivity_table.csv`, `additivity_scatter.png`)

| | Exhaustive random donor | Median point |
|---|---|---|
| Pearson / Spearman, R(C) vs S(C) | −0.18 / −0.22 | 0.66 / 0.69 |
| Median R/S (IQR) | 0.057 (0.045–0.081) | 0.110 (0.092–0.138) |
| Median R / row-weighted mean of singles (IQR) | 0.437 (0.376–0.510) | 0.928 (0.842–0.994) |
| Mean sign-mixing share | 0.345 | 0.156 |
| Spearman, sign mixing vs R/S; vs R/M | −0.36; −0.52 | −0.44; −0.89 |

Median R/S by coalition size 5–10: donor 0.101, 0.077, 0.058, 0.051, 0.045, 0.039; median point 0.191,
0.138, 0.122, 0.107, 0.096, 0.087.

**Reading.** The Geo response is W1 over the pooled rows of the masked groups, an average-like quantity,
so R/S falls roughly as 1/|C| for any operator; the rule's R/S < 0.7 threshold is met by the median
point too (0.11) and is not by itself evidence of non-additivity. The row-weighted mean M(C) is the
additive benchmark for this response. Against it, the median point is close to additive (R/M 0.93,
R tracks S with Pearson 0.66), whereas the random-donor response is strongly sub-additive (R/M 0.44)
and unrelated to S (Pearson −0.18). The cause is cancellation: under random donors about a third of the
masked groups move in the minority direction (sign mixing 0.345 vs 0.156), and the more mixed a
coalition, the smaller its pooled W1 relative to its members' own shifts (ρ −0.52). A linear surrogate on
coalition masks cannot represent this, which explains the fidelity ceiling near 0.36. The supplementary
benchmark therefore supports the same conclusion as rule B: the random-donor response in Seattle is
genuinely non-additive, not merely noisy.

## Files

`summary_designs.csv`, `geo_exhaustive_99donors.csv`, `additivity_coalitions.csv`, `additivity_table.csv`,
`additivity_scatter.png`, `decision.json`, `run.log`.
