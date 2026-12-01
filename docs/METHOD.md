# Method

## 1. Setting and notation

Let X = {(**x**ᵢ, **c**ᵢ)}, i = 1…n, where **x**ᵢ ∈ ℝᴾ holds the substantive predictors and
**c**ᵢ = (Eᵢ, Nᵢ) the projected coordinates. A regressor f : ℝᴾ⁺² → ℝ (XGBoost in every case
study) is fitted on predictors **and** coordinates. B ∈ {F, G} denotes the Feature or Geo
branch and j = 1…N indexes a sampled coalition (a binary mask).

## 2. Feature branch

A mask **m**ⱼ ∈ {0,1}ᴾ retains predictor p when mⱼₚ = 1 and otherwise replaces it by its
reference median b\_p:

```
x_ip^(j,F) = m_jp · x_ip + (1 − m_jp) · b_p ,        c_i^(j,F) = c_i
```

Masks use an independent retention probability of 0.5; the all-retained mask is the
reference. The same mask is applied to all explained observations. Coordinates remain
inputs to f but are not Feature players.

## 3. Geo branch

Let A\_g be the observations assigned to geographic player g (g = 1…G). In the mask
**s**ⱼ ∈ {0,1}ᴳ, sⱼg = 1 means player g is *relocated*. Each coalition draws a size
uniformly from a fixed integer range and selects that many players without replacement. For
every selected player a donor d\_j(g) ≠ g is drawn from the eligible players, and the
player's rows receive the donor's representative centroid:

```
c_i^(j,G) = c_d_j(g)  if s_jg = 1 (i in A_g),     c_i otherwise ;        x_i^(j,G) = x_i
```

The two masks therefore have opposite codings: **Feature 1 = retain, Geo 1 = relocate**.
Geo coefficients refer to players, not independently to every observation inside a group.

| Case | Geographic players G | Players relocated per coalition |
|---|---|---|
| Hull | 168 LSOAs | 5–10 |
| Seattle | 100 KMeans groups of sales | 5–10 |
| Chicago | 160 KMeans groups of tracts | 8–16 |

## 4. Secondary sampling and responses

Every coalition is evaluated on **M = 10** independent secondary samples.

* Feature branch: Gaussian jitter with standard deviation 0.1 × the column's standard
  deviation is added to the substantive predictors (continuous, binary and ordinal alike).
* Geo branch: each secondary sample independently assigns a randomly selected eligible donor
  to every relocated player, then applies jitter of the same relative scale to the
  coordinate columns of all n observations (so unselected players' coordinates also vary).

All perturbed samples are scored by the same fitted black box. The response is the
**expected prediction**:

```
y_ij^F = (1/M) Σ_k f(X_i^(j,F,k)) ,      y_j^F = (1/n) Σ_i y_ij^F          (Feature)
y_j^G  = (1/(M·n)) Σ_k Σ_i f(X_i^(j,G,k))                                  (Geo)
```

The per-observation response y\_ij^F is kept for local Feature maps. Because the Geo mean runs
over retained and relocated observations alike, a player's coefficient also depends on its
share of the explained observation set.

## 5. Locality weights

As in SMILE, a statistical distance defines the surrogate's locality, here between the
distributions of the **inputs**. The original and perturbed values of each permitted column
are standardised with the original mean and standard deviation; with F̂₀,c and F̂ⱼ,c their
empirical CDFs,

```
D_j^B = Σ_{c ∈ C_B}  W1( F̂_0,c , F̂_j,c ) ,        C_F = {1…P} ,   C_G = {E, N}
```

where W1 is the univariate Wasserstein-1 distance (the integral of the absolute ECDF
difference). The marginal sum is not a multivariate spatial distance. SMILE's exponential
kernel turns it into a weight:

```
w_j^B = exp[ −(D_j^B / σ_B)² ] ,        σ_B = median of D_j^B over the training coalitions
```

The bandwidth is estimated on the training coalitions and then held fixed.

## 6. Surrogate and GeoSensitivity

Each branch fits a weighted Ridge surrogate h(**z**) = β₀ + **z**ᵀ**β**, with **z**ⱼᶠ = **m**ⱼ and
**z**ⱼᴳ = **s**ⱼ, by minimising

```
Σ_j  w_j^B · ( y_j^B − h(z_j^B) )²  +  α ‖β‖² ,        α = 1 , intercept unpenalised
```

Feature coefficients describe retention relative to median masking. Because the Geo mask
codes relocation as 1, GeoSensitivity is reported in the **keep orientation**:

```
GeoSensitivity_g = − β̂_g^G
```

— the coefficient of keeping player g at its true location rather than relocating it to a
random donor. A positive value raises the expected prediction relative to relocation, a
negative value lowers it. The signed value is used for direction and for the full-vector
consistency and stability comparisons; the magnitude |GeoSensitivity| is used for the
GeoSensitivity surfaces, the top-20 stability overlap and the expert-reference comparison.
GeoSensitivity is conditional on the geographic grouping, the number of observations in each
player and the donor distribution.

## 7. Implementation parameters

| Quantity | Value |
|---|---|
| Coalitions per branch, N | 4,000 |
| Secondary samples, M | 10 |
| Jitter (× column SD) | 0.1 |
| Mask retention probability (Feature) | 0.5 |
| Partition | 60 / 20 / 20 train / validation / test, grouped by **distinct mask** |
| Kernel bandwidth σ | median of the training distances |
| Surrogate | weighted Ridge, α = 1, unpenalised intercept |
| Fidelity | from the train-only fit on the held-out test coalitions |
| Reported coefficients | refit on train + validation (test masks unused) |
| Primary seed | 42 |
| Consistency seeds | 42, 7, 123, 2024, 31415 (Chicago, Hull); 42, 52, 62, 72, 82 (Seattle) |
| Perturbation-budget grid | 1,000 · 2,000 · 3,000 · 4,000 · 5,000 · 7,500 · 10,000 |

The same values are stored machine-readably in
[`../case_studies/_shared/config/protocol.json`](../case_studies/_shared/config/protocol.json).

---

## Evaluation framework

Four attribution (ATT) properties are assessed — fidelity, stability, consistency and
accuracy — plus two diagnostics.

| Property | Question | Measures |
|---|---|---|
| **ATT fidelity** | Does the surrogate reproduce the black-box response on unseen coalitions? | held-out R², weighted R²ᵥ, WMAE, WRMSE |
| **ATT stability** | Does the explanation survive a small change of the study area? | top-k Jaccard, full-ranking Spearman, rank of the added / re-admitted unit |
| **ATT consistency** | Do independently seeded runs agree? | across-run SD of each coefficient (mean and maximum over players); rank correlations |
| **ATT accuracy** (Hull) | Do the rankings match an independent expert reference? | ATT ACC, F1, AUROC, top-k overlap, lift over chance, hypergeometric *p* |
| Perturbation budget | Is N sufficient for the number of players? | held-out fidelity for N = 1,000 … 10,000 |
| Design diagnostics | Are conclusions robust to configuration? | five linear surrogate families; kernel shape; Seattle categorical-jitter check |

* **Fidelity** uses coalition-disjoint partitions, so it measures generalisation beyond the
  masks used for fitting.
* **Stability.** One unit is added at each cardinal direction in turn with everything else
  fixed. *Hull* adds a real neighbouring LSOA (black box fixed). *Seattle* and *Chicago* use
  quiet-anchor boundary hold-outs: a cluster around the anchor is withheld (166 sales in
  Seattle; five tracts in Chicago), XGBoost is retrained without it, groups are refit on the
  retained units, and the cluster is re-admitted as one additional Geo player (101 and 161
  players). Hull therefore holds the black box fixed whereas Seattle and Chicago retrain it.
* **Consistency.** Each branch is recomputed over five seeds with everything else fixed:
  s\_j² = (1/(R−1)) Σᵣ (β\_j⁽ʳ⁾ − β̄\_j)². Chicago and Hull are covered by
  `case_studies/_shared/consistency.py`; Seattle's separately-reported figures (different
  seed set) have no corresponding script found in this repository — see
  `../reproducibility/geosmile_methodology_paper/MANIFEST.md`.
* **Accuracy.** The reference is ten substantive predictors for Feature and 58 of the 168
  LSOAs for Geo. With G units, expert set 𝓡 and k selected units, the overlap *m* is tested
  with p = Pr(X ≥ m), X ~ Hypergeometric(G, |𝓡|, k). The test assumes exchangeable units and
  is not adjusted for spatial autocorrelation.

## Case studies

| | Hull | Seattle | Chicago |
|---|---|---|---|
| Outcome | next-month crime count | log₁₀ sale price | log(1 + ride-hailing trips) |
| Units | 168 LSOAs, monthly | 16,581 sales (points) | 795 census tracts |
| Predictors | 30 (crime history, census, built environment) | 8 (structure, quality) | 9 (socio-economic, built environment) |
| Coordinates | LSOA centroid (British National Grid) | sale location (UTM) | tract centroid |
| Black box | XGBoost, Poisson objective (500 trees, learning rate 0.04, depth 5, min child weight 3, subsample 0.85, L2 = 2.0) | XGBoost | XGBoost |
| Held-out units | months from January 2026 | 3,317 sales | 159 tracts |
| Stability protocol | real neighbour added | boundary hold-out | boundary hold-out |
| Accuracy reference | expert predictor list and map | – | – |

Seattle and Chicago reuse the data of the corresponding spatial-XAI studies (Li 2024; Li 2022);
Hull is an independent application with an expert reference. Data locations:

| Case | Data in this repository |
|---|---|
| Hull | `case_studies/hull/Police.uk.zip` (Humberside street crime), `case_studies/hull/data/` (LSOA 2021 boundaries, Census 2021 cache, static and neighbour covariates), expert references `case_studies/hull/*.xlsx` |
| Seattle | `case_studies/seattle/data/seattle_sample_all.csv` (16,581 King County sales) |
| Chicago | `case_studies/chicago/data/chicago_tnp_cached.geojson` (tract panel) |
