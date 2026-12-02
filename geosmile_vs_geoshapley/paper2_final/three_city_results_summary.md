# Geo-SMILE three-city results (2026-11-14; Section 2 coordinate-included numbers updated 2026-11-22)

All Geo-branch numbers: **random-donor operator, K=50, per-player W1 response** — the unified
mutual operator. All GeoShapley: **Li (2024) kernel estimator** (`geoshapley` 0.0.2.2, exact full
powerset, background `X_train.sample(100)`), verified additive to the explained model at ~1e-10.
Section 2's coordinate-included Feature branch runs under the SMILE-aligned estimand as of
2026-11-22 (see that section); Section 1's methodology trio is unaffected and still reflects
2026-11-14.

## 1. Methodology trio (priority #1) — one mutual operator, three cities

Each city on its own canonical Geo-SMILE model, per-player response, one internally consistent
config per city.

| city | geo units | fidelity R² | consistency ρ | stability ρ (J) |
|---|---|---|---|---|
| Hull (30-pred) | 168 LSOAs | 0.934 | 0.941 | 0.986 (1.00) |
| Chicago | 159 balanced groups | 0.923 | 0.980 | 0.978 (0.885) |
| Seattle | 100 k-means groups | 0.826 | 0.979 | 0.985 (0.862) |

Per-player beats pooled on **stability** — the one criterion never used to select anything — in
all three cities (Hull 0.986 vs 0.979, Chicago 0.978 vs 0.954, Seattle 0.985 vs 0.886). That is the
independent evidence the mutual-operator claim rests on.

Caveats: response scale differs (Hull counts, Chicago/Seattle log), so **absolute fidelity R² is
not cross-city commensurable** — read each within-city. Stability protocols differ: Hull adds a
real external LSOA with no refit (gentler); Chicago/Seattle hold out a boundary band and refit
(harsher). Report as two protocols, not one averaged figure.

## 2. GeoShapley comparison (priority #2) — the Location Feature Effect identity

Location Feature Effect (coordinate-included branch local coefficient on the joint location player)
vs GeoShapley's location share, under the 2024 kernel. "plain" = φ_GEO alone; "matched" =
φ_GEO + ½·Σⱼ φ_(GEO,j), the quantity Geo-SMILE's joint location player actually tracks. The
coordinate-included Feature branch is now computed under the **SMILE-aligned estimand**
(`paper1_smile_rebuild` protocol: N=4,000 coalitions, M=10 Gaussian jitter at 0.1 column SD applied
uniformly to every player including "location", expected-prediction response, input-marginal-W1
locality kernel, weighted Ridge) rather than the earlier median-point design; GeoShapley itself is
unchanged.

| city | units (all explained) | plain φ_GEO (r) | matched φ_GEO+½Σsyn (r) | Spearman (matched) |
|---|---|---|---|---|
| Chicago | 795 tracts | 0.532 | **0.878** | 0.860 |
| Seattle | 16,581 houses | 0.990 | **0.992** | 0.991 |
| Hull (spatial_gain9) | 4,704 LSOA-months | −0.291 | **0.668** | 0.614 |

All three cities explain **every unit** (parity): Chicago 795, Seattle 16,581, Hull all 4,704
panel rows. (Explaining Hull's full panel rather than its 672 test rows is legitimate here because
this is an attribution-agreement correlation, not a fidelity score; the methodology trio's R²
stays on test rows.)

The ½-synergy correction is decisive where it needs to be, more so under the new estimand than the
old one: it rescues Hull from a **negative** plain correlation (−0.29 → +0.67) and lifts Chicago
from weak-moderate (0.53 → 0.88). Seattle's location effect is already near-separable from its
features, so plain φ_GEO is already 0.99 and the correction only tidies it (→ 0.99). In every city
the matched target dominates the plain one — the identity holds across all three under the new
estimand too, though Hull's matched correlation is now lower than before (0.794 under the old
estimand vs 0.68 now; Seattle and Chicago are close to their old values of 0.996 and 0.858).

Caveats: Hull's comparison uses the 10-player **spatial_gain9** refit model (not the 30-predictor
methodology model — two Hull black boxes, both labelled); Chicago/Seattle use their canonical
9- and 8-player models. Hull per-LSOA (168) is a touch higher than the row-level figure above
(plain −0.324, matched 0.680). GeoSensitivity (the Geo-branch coefficient) vs |φ_GEO| is reported
separately, is unaffected by the Feature-branch estimand change, and carries sign-convention
differences across cities (Hull is sign-flipped vs Chicago/Seattle), so it is a secondary quantity,
not part of this headline.

## Provenance

"GeoShapley 2024" = Li, Z. (2024), *A Game Theory Approach to Measuring Spatial Effects in Machine
Learning Models*, Annals of the AAG; repo Ziqi-Li/geoshapley; PyPI 0.0.2.2 (2024-04-14), the release
with the Seattle/King County house-price example. The tree explainer used in the earlier runs did
not exist in 2024 (added 2026, 0.2.0.0) and is a different observational game; all three cities are
now on the 2024 kernel, which also repairs Chicago's early-stopping model mismatch for free.
