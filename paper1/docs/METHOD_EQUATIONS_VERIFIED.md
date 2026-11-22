# METHOD_EQUATIONS_VERIFIED (Gate 0) — Paper 1, SMILE-aligned estimand

Frozen protocol: `config/protocol_frozen.json`, SHA-256 `b33f335f30e21b9896a7a476a6a5aa581cba0377af412352bcf2444d22412cde`, written 2026-11-17T12:35Z **before** any run in this directory. Implementation: `scripts/core_run.py` (verified against `smile_feature_configs_v3.py` and `smile_faithful_two_branches_v2.py`, which are untouched).

## Verified equations
Data X∈R^{n×d}; z(x)=(x−μ)/s (original column mean/sd). N=4000 coalitions, M=10 secondary samples, jitter 0.1·s.

1. **Feature masks** b_j∈{0,1}^P, Bernoulli(½), b_0=1 (anchor). Masked predictor columns → column median. P=9 predictors (Chicago/Seattle: 9 / 8). Coordinates are not players, are never perturbed, never jittered, and are excluded from the distance (asserted for all 4000 coalitions × M samples).
2. **Geo masks** a_j∈{0,1}^G from the package coalition sampler; each selected unit's rows relocated to a donor unit's centroid, fresh donor for every secondary sample; the two coordinate columns of all n rows jittered.
3. **Reference**: M jittered copies of the original data (same noise columns as the perturbed set).
4. **Target** y_j = (1/(nM)) Σ_k Σ_i f(x̃_i^{(k)}) — expected black-box prediction over a **fixed support** (all n rows). Local Feature target: per-row mean over k.
5. **Distance** D_j = Σ_{c∈C} W1(ECDF_ref,c , ECDF_j,c) on standardised values (scipy exact area). C = predictor columns (Feature) or the 2 coordinate columns (Geo). Pooled ECDF is a secondary diagnostic only.
6. **Kernel** w_j = exp(−D_j²/σ²), σ = median of training-split D_j.
7. **Surrogate** min Σ w_j (y_j−β0−b_jᵀβ)² + α‖β‖², α=1 (unpenalised intercept). Coefficients reported as fitted.
8. **Split** 60/20/20 by distinct mask; zero shared masks asserted; fidelity from train-only fit; coefficients from train+validation refit.

## Gate-0 findings
- **K×M nesting.** K=50 belonged to the superseded per-player output-W1 estimator (K sampled response-evaluations per player). In this estimand each secondary sample / donor draw is one of M=10; there is no K. Paper text citing K=50 describes the *old* estimator and must change.
- **Fixed-support mean.** Because the denominator n is fixed, the Feature response is an exact linear function of the mask only when the model is additive; the Geo target is Σ_g (n_g/n)·(mean per-row change), so the Geo coefficient of unit g scales with n_g/n. Chicago n_g=1 → coefficients ≈ 1/795 of the per-row effect; Hull n_g=4; Seattle n_g unequal. Coefficients are **not** multiplied by n; cross-unit comparisons in Seattle/Hull must note group size.
- **Reference-mean/intercept.** `reference_mean_check` in each Feature result compares the anchor target y_0 (all predictors kept), the intercept and the mean target. Intercept ≠ y_0 is expected for a ridge with an unpenalised intercept; the check is reported, not forced.
- **Sign semantics.** Feature coefficient >0: keeping the predictor at its observed value raises the expected prediction relative to the median baseline. Geo coefficient >0: relocating that unit to random donors raises the expected prediction. (Hull local-feature signs are flipped relative to Chicago/Seattle in the legacy outputs — see memory note; not applicable until Hull is rebuilt.)
- **Naming.** The old output-W1 quantity "GeoSensitivity" is a different estimand; the rebuilt Geo coefficient is called *Geo coefficient (SMILE-aligned)*. No old numbers are reused.

## Sign-convention amendment (2026-11-17)
Geo mask bit 1 = unit RELOCATED, Feature mask bit 1 = predictor KEPT. Reported raw Geo coefficients are therefore the effect of relocating (removing true location). To match Paper 2 / Shapley orientation (positive = presence raises the prediction), Geo maps and tables use β_keep = −β_relocate. For ridge with an unpenalised intercept, refitting on the complemented mask (1−a) gives exactly −β, so no rerun is needed; fidelity is unchanged. Raw files `*_geo_coef.csv` keep the relocation sign (column `coef`).
