# Geo-SMILE

Geo-SMILE explains a fitted geospatial predictor with two separate perturbation
experiments built on SMILE's perturb–predict–distance–weight–fit principle:

* a **Feature branch**, which masks substantive predictors to their median while the
  coordinates stay fixed, and
* a **Geo branch**, which relocates selected geographic players to randomly drawn donor
  locations while the predictors stay fixed.

Each branch fits a weighted linear surrogate whose coefficients are the explanation:
Feature coefficients for the predictors, and **GeoSensitivity** for the geographic
players. The two branches are reported side by side and are never added. The coefficients
describe how the fitted model responds to the specified perturbations; they are not causal
effects of location.

## Run Geo-SMILE on your own data

```bash
pip install -e ".[validation]"
geosmile run data.csv --target price --coords easting northing --out results/my_run
```

The input is a table (CSV, Parquet, or a GeoJSON / GeoPackage / Shapefile, whose centroids
become the coordinates) with a numeric target, two coordinate columns and numeric predictors.
`geosmile run` fits a black box (XGBoost by default), explains it along both branches
(one Feature player per predictor; one Geo player per spatial unit, either your `--unit-id`
column or `--groups` k-means groups) and writes:

| File | Content |
|---|---|
| `feature_global.csv`, `feature_local.csv` | Feature coefficients, global and per row (keep orientation) |
| `geosensitivity.csv` | GeoSensitivity per spatial unit (keep orientation), magnitude, rank, mean coordinates |
| `metrics.json` | Held-out fidelity of both surrogates and the black box's own test error |
| `maps/` | GeoSensitivity and leading local Feature effects as coordinate maps |

The ATT metrics are switched on with flags: `--seeds 42 7 123` (consistency across seeded
reruns), `--stability` (boundary hold-out with retraining), `--reference-features a b c` and
`--reference-units u1 u2` (accuracy against an expert reference), `--budget 500 1000 2000`
(fidelity across perturbation budgets). `geosmile run --help` lists every option; the same
functions are available from Python (§5.6) and `python -m geosmile run ...`.

## Results of the three case-study runs

[`results/`](results) holds the primary runs of the three case studies (seed 42,
N = 4,000 perturbations per branch):

| Case | Feature players | Geo players | Files |
|---|---|---|---|
| Hull, next-month crime | 30 predictors | 168 LSOAs | `results/hull/` |
| Seattle, house prices | 8 predictors | 100 k-means groups | `results/seattle/` |
| Chicago, ride-hailing demand | 9 predictors | 160 k-means groups | `results/chicago/` |

Each folder has `feature_global.csv` and `geosensitivity.csv`; `results/summary.csv` lists the
held-out surrogate fidelity of every shipped run (all seeds, branches and budgets). The
complete coefficient, local-effect, stability and consistency outputs are in `validation_experiments/out`
and `validation_experiments/tables`; `validation_experiments/scripts/results_export.py` writes `results/`.

## What is in this repository

1. the `geosmile` package (`src/geosmile`) and the `geosmile` command, laid out like
   [XWhy](https://github.com/Dependable-Intelligent-Systems-Lab/xwhy);
2. the three case studies, **Hull** (crime), **Seattle** (house prices) and **Chicago**
   (ride-hailing demand), with the code that runs, evaluates and maps them;
3. `validation_experiments/`, the scripts that produce every table and figure input of the paper, and
   `casestudies/`, the maps and plots of the case-study results with their inputs;
4. `results/`, the shipped results of the runs.

---

## 1. Method

### 1.1 Setting and notation

Let X = {(**x**ᵢ, **c**ᵢ)}, i = 1…n, where **x**ᵢ ∈ ℝᴾ holds the substantive predictors and
**c**ᵢ = (Eᵢ, Nᵢ) the projected coordinates. A regressor f : ℝᴾ⁺² → ℝ (XGBoost in every case
study) is fitted on predictors **and** coordinates. B ∈ {F, G} denotes the Feature or Geo
branch and j = 1…N indexes a sampled coalition (a binary mask).

### 1.2 Feature branch

A mask **m**ⱼ ∈ {0,1}ᴾ retains predictor p when mⱼₚ = 1 and otherwise replaces it by its
reference median b\_p:

```
x_ip^(j,F) = m_jp · x_ip + (1 − m_jp) · b_p ,        c_i^(j,F) = c_i
```

Masks use an independent retention probability of 0.5; the all-retained mask is the
reference. The same mask is applied to all explained observations. Coordinates remain
inputs to f but are not Feature players.

### 1.3 Geo branch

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

### 1.4 Secondary sampling and responses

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

### 1.5 Locality weights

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

### 1.6 Surrogate and GeoSensitivity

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

### 1.7 Implementation parameters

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
| Consistency seeds | 42, 7, 123, 2024, 31415 |
| Perturbation-budget grid | 1,000 · 2,000 · 3,000 · 4,000 · 5,000 · 7,500 · 10,000 |

The same values are stored machine-readably in [`validation_experiments/config/protocol.json`](validation_experiments/config/protocol.json).

---

## 2. Evaluation framework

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
  s\_j² = (1/(R−1)) Σᵣ (β\_j⁽ʳ⁾ − β̄\_j)².
* **Accuracy.** The reference is ten substantive predictors for Feature and 58 of the 168
  LSOAs for Geo. With G units, expert set 𝓡 and k selected units, the overlap *m* is tested
  with p = Pr(X ≥ m), X ~ Hypergeometric(G, |𝓡|, k). The test assumes exchangeable units and
  is not adjusted for spatial autocorrelation.

## 3. Case studies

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
| Hull | `hull/Police.uk.zip` (Humberside street crime), `hull/data/` (LSOA 2021 boundaries, Census 2021 cache, static and neighbour covariates), expert references `hull/*.xlsx` |
| Seattle | `chicago_seattle/data/seattle_sample_all.csv` (16,581 King County sales) |
| Chicago | `chicago_seattle/data/chicago_tnp_cached.geojson` (tract panel) |

---

## 4. Repository layout

```
src/geosmile/        the package (explainer, perturbations, distances, kernels, surrogates, evaluation, plots) and the `geosmile` command (cli.py)
tests/               unit, integration and XWhy-compatibility tests of the package
examples/            six runnable examples of the package API
chicago_seattle/     Seattle and Chicago: data, loaders, black-box models, geo-operator checks, model selection, boundary stability
hull/                Hull: data, models, evaluation, experiments, figures, dashboard
validation_experiments/  Geo-SMILE methodology validation experiments (below)
results/             shipped results of the three case-study runs
casestudies/         maps and plots of the Hull, Seattle and Chicago results, with their inputs (casestudies/README.md)
mismatch.md          where the package cannot yet match XWhy's interfaces
```

`validation_experiments/`

```
config/protocol.json   every design constant of §1.7
scripts/               all runs, evaluations, tables and figures (index in §5)
out/                   result files written by the scripts (coefficients, per-run JSON); coalition arrays (*.npz) are re-created
tables/                tables written by the scripts
requirements.txt       tested environment
```

Every script locates the repository from its own position (`validation_experiments/scripts/_paths.py`), so
the scripts can be run from any working directory. Two environment variables redirect
output: `GEOSMILE_OUT` (default `validation_experiments/out`) and `GEOSMILE_FIG` (default `validation_experiments/figures`).

## 5. Running the pipeline

### 5.1 Install

Python 3.12 or 3.13.

```bash
pip install -e ".[validation,dev]"
pip install -r validation_experiments/requirements.txt          # exact versions of the tested environment
```

The model-screening script (`chicago_seattle/geosmile_modelselect.py`) additionally needs
`pip install -e ".[screening]"`. Basemaps and the Hull boundary download need network access.

### 5.2 Primary runs (both branches, N = 4,000)

```bash
cd validation_experiments/scripts
python hull_core_run.py 42                         # Hull
python core_run.py seattle 42                      # Seattle (100 KMeans groups)
KGROUPS=160 python core_run.py chicago 42          # Chicago (160 KMeans groups)
```

Append `feature` or `geo` to run one branch only. Each run writes
`out/<case>_s<seed>_<branch>_{results.json, arrays.npz, coef*.csv}`; the arrays hold the
masks, responses, distances and partition and are reused by the budget, surrogate and
re-split analyses. Repeat with seeds `7 123 2024 31415` for consistency. `NBUDGET=<N>` sets the
coalition budget and tags the output names with `_N<N>`.

### 5.3 Evaluation and diagnostics

| Analysis | Script(s) | Writes |
|---|---|---|
| Black-box test metrics (Seattle, Chicago) | `model_audit.py` | `out/model_audit_chi_sea.json` |
| Stability, Seattle / Chicago | `stability_run.py <city> [feature geo] [north south east west]` | `out/stability_<city>.json`, `out/stab_*` |
| Stability, Hull | `hull_stability.py [feature geo]`, `hull_stability_coefs_west.py`, `hull_stability_coefs_nes.py <direction>` | `out/stability_hull.json`, `out/stab_hull_*` |
| Stability table | `stability_table.py` | `tables/stability.csv` |
| Consistency (5 seeds) | `consistency.py` | `tables/consistency_5seeds.csv` |
| ATT accuracy (Hull) | `hull_accuracy.py`, `hull_accuracy_by_n.py` | `tables/hull_accuracy_primary.{csv,tex}`, `tables/hull_accuracy_5seeds.csv` |
| Perturbation budget | `NBUDGET=10000` runs of `hull_core_run.py 42`, `core_run.py seattle 42` and `KGROUPS=160 core_run.py chicago 42`, then `budget_table.py`, `budget_sweep_validation.py` | `tables/budget_table.csv` |
| Surrogate families | `surrogate_table.py`, `surrogate_table_full.py`, `surrogate_tex.py` | `tables/surrogate_families*.{csv,tex}` |
| Kernel shape | `kernel_shape_comparison.py` | `tables/kernel_shape_comparison.csv` |
| Ridge α and re-split sensitivity (Geo) | `geo_alpha.py <city> <seed>`, `geo_resplit.py <city> <seed>` | `out/<city>_s<seed>_geo_alpha_selected.json`, `…_geo_resplit.json` |
| Seattle categorical-jitter check | `seattle_type_preserving_jitter.py` | `out/seattle_typejitter_*_coef.csv` |
| Geo operator adequacy, model selection, stability protocol (shared modules) | `chicago_seattle/geo_operator_adequacy.py`, `geosmile_modelselect.py`, `geosmile_stability.py` | `chicago_seattle/outputs/` |
| Hull screened-model evaluation and expert alignment | `hull/evaluation/*.py`, `hull/experiments/*.py` | `hull/outputs/` |

### 5.4 Maps and figures (written to `validation_experiments/figures/`)

The final, publication-ready versions are kept there too, split by case study
(`hull/`, `seattle/`, `chicago/`, and `shared/` for figures spanning more than one case
or the method itself) — see [`validation_experiments/figures/README.md`](validation_experiments/figures/README.md).

| Output | Script |
|---|---|
| **Local Feature maps for every predictor** (30 Hull, 8 Seattle, 9 Chicago), signed, keep orientation | `feature_maps.py` |
| Feature local-coefficient beeswarms | `feature_beeswarm.py` |
| **Signed GeoSensitivity** maps | `hull_geo_signed_map.py` (Hull), `geo_signed_maps.py` (Seattle, Chicago) |
| **Absolute GeoSensitivity** maps, \|β\| | `geo_magnitude_maps.py` (all three cases) |
| Hull global Feature drivers | `hull_global_feature_bar.py` |
| Stability panels; Hull top-20 expert map | `stability_figure_hull.py` (panel and expert map), `stability_figure_seattle.py`, `stability_figure_chicago.py` |
| Hull west-neighbour stability figures | `hull_geo_stability_west.py`, `hull_feature_stability_west.py` |
| Hull budget sweep | `hull_budget_sweep.py` |

### 5.5 Case-study maps and plots

The Hull, Seattle and Chicago maps and plots, including the location-effect comparisons with
GeoShapley and TreeSHAP, are indexed with their scripts and input tables in
[`casestudies/README.md`](casestudies/README.md).

### 5.6 Package quick start

```python
from geosmile import GeoSMILEExplainer

explainer = GeoSMILEExplainer(
    model,                                   # fitted on predictor + coordinate columns
    feature_columns=["income", "density"],
    spatial_columns=["easting", "northing"],
    spatial_unit_id="tract_id",              # one geo player per tract (None: per row)
    num_perturbations=4000,
    seed=42,
)
context = explainer.prepare(frame)           # predictions, baseline, units: computed once
feature = explainer.explain(context, branch="feature")
geo = explainer.explain(context, branch="geo")

feature.importance      # players ranked by |coefficient|
geo.importance          # players ranked by the signed relocation coefficient; GeoSensitivity = -coefficient
feature.metrics         # held-out fidelity (XWhy RegressionMetricResult)
```

`geosmile.evaluation` holds the ATT accuracy, stability, consistency and diagnostic
functions. See `examples/` for runnable scripts (`01`–`04` use synthetic data and run in
seconds; `05` draws maps; `06` is the Chicago case end to end).

## 6. Tests

```bash
pytest                                  # package tests
ruff check src tests examples && ruff format --check src tests examples
mypy
cd hull && pytest tests                 # Hull dashboard and evaluation tests (see hull/README.md)
```

## 7. Package relationship to XWhy

`geosmile` follows XWhy's `src/xwhy` layout, with the same abstract-base names and
signatures where the two packages overlap (checked against XWhy's source by
`tests/compat`, which needs `XWHY_SRC` pointing at an XWhy checkout). The package does not
depend on XWhy. [`mismatch.md`](mismatch.md) lists every place where Geo-SMILE cannot
currently match XWhy and what a merge would need.

## Licence

MIT; see [`LICENSE`](LICENSE).
