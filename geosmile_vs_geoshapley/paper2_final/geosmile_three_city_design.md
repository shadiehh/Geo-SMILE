# Geo-SMILE three-city design (Chicago · Seattle · Hull), both branches

Current as of 2026-11-14. Reflects the runs actually on disk, not any one script's defaults.
Open / recently-changed points are called out in the footnotes — those are the design choices
still worth a decision.

## 1. Black box (one XGBoost per city, seed 42)

| city | target | objective | response scale | early stopping | trees used by `model.predict` |
|---|---|---|---|---|---|
| Chicago | `log1p(TripCount)` | `reg:squarederror` | **log** | yes, `best_iteration` 234 | 235 ⁴ |
| Seattle | `log_price` | `reg:squarederror` | **log** | effectively none, best 498/500 | ~500 |
| Hull | next-month crime **count** | `count:poisson` | **counts** | none (all 500 kept) | 500 |

Scale lives in the model spec, not the `predict` call — so SMILE's "always `model.predict`" rule
leaves Chicago/Seattle on log and Hull on counts. **Absolute fidelity R² is therefore not
cross-city commensurable.** ³

## 2. Players and coordinates

| city | feature players (non-spatial) | n | spatial columns | geo units (Geo-branch players) |
|---|---|---|---|---|
| Chicago | pct_18to34, pct_white, pct_bachelorORhigher, pct_no_vehicle, log_population_den, job_entropy, network_den, TripMiles_mean, pct_share | 9 | x_coord, y_coord | **795 tracts** ² |
| Seattle | bathrooms, sqft_living, sqft_lot, grade, condition, waterfront, view, age | 8 | UTM_X, UTM_Y | 100 k-means groups |
| Hull (methodology) | all non-spatial covariates | 30 | centroid_easting, centroid_northing (BNG) | 168 LSOAs |
| Hull (comparison) | spatial_gain9 set ⁵ | 9 | centroid_easting, centroid_northing | 168 LSOAs |

## 3. Feature branch — mask non-spatial players, coordinates stay observed

| aspect | all three cities |
|---|---|
| what is masked | the non-spatial feature players; coordinates held at observed values |
| baseline / operator | **median point** (masked features → train-period median) |
| response | Wasserstein-1 between masked-row and original predictions |
| coalitions | N = 4,000 random masks (Hull 10-player comparison: **exhaustive 1,024**, no sampling) |
| surrogate | kernel-weighted Ridge; kernel ∈ {rbf, laplace, inverse} chosen on validation R² |
| output | global player importance + per-observation **local** Ridge coefficients |

**Coordinate-included (Feature-B) variant.** The GeoShapley location comparison uses a feature
branch in which *location* is added as one extra joint player alongside the features; the
"Location Feature Effect" is the per-unit local coefficient on that location player. Hull's
10-player comparison arm is exactly this (9 features + 1 joint location = 10 players).

## 4. Geo branch — mask coordinates, features stay observed

| aspect | all three cities |
|---|---|
| what is masked | the coordinates of the selected units; all features held at observed values |
| operator | **random donor, K = 50** — each masked unit's rows take a randomly drawn *other* unit's centroid, redrawn per draw ¹ |
| response | **per-player W1** (per masked unit over the K draws, averaged weighted by row count) — unified choice; pooled W1 kept as a robustness column ⁶ |
| coalitions | N = 4,000; each masks a random 5–10 units |
| surrogate | kernel-weighted Ridge; kernel ∈ {rbf, laplace, inverse} chosen on validation R² |
| output | one signed GeoSensitivity coefficient per spatial unit |

## 5. GeoShapley side (comparison, Li 2024)

| aspect | all three cities |
|---|---|
| estimator | **Li (2024) kernel GeoShapley**, PyPI `geoshapley` 0.0.2.2 (2024-04-14), repo Ziqi-Li/geoshapley; the release behind the Annals AAG paper with the Seattle/King County example |
| coalitions | **exact full powerset** of (features + 1 joint location): 2^(k+1) per (row × reference) — Chicago 1,024, Seattle 512, Hull 1,024 |
| background | `X_train.sample(100)` drawn from the training slice (README convention) |
| scale | user-supplied `predict_f = model.predict` → same scale as each city's Geo-SMILE (log / log / counts) |
| decomposition | per-feature `primary`, per-feature synergy `geo_intera`, joint location `geo_intrinsic` (φ_GEO) |
| matched location target | **φ_GEO + ½·Σⱼ φ_(GEO,j)** — the quantity Geo-SMILE's joint location player tracks |

---

### Footnotes — the choices still worth a decision

1. **Chicago operator — OPEN, and the numbers don't fully settle it.** All recent three-city runs
   put Chicago on random donor, but the 2026-11-13 decision was to keep Chicago on the **median
   point**, justified on the trio. Two corrections to that justification: (a) it compared median
   against *pooled* random donor (0.807/0.790/0.800); (b) the per-player random donor adopted today
   is much better — 0.918 / 0.916 / 0.930 (795) or 0.978 (159). But median still **edges** Chicago's
   trio (0.929 / 0.947 / 0.990); per-player random donor only overtakes it on the reference-
   robustness axis median fails. The reason to switch Chicago to random donor is therefore the
   **mutual-operator** goal (priority #1: one shared operator across all three cities — Hull and
   Seattle are random donor), accepting a small trio cost at Chicago. Needs your explicit call.
2. **Chicago geo-unit granularity — OPEN.** `pipeline_config.json` has `n_geo_groups: null`, i.e.
   795 individual tracts; fidelity 0.918 / consistency ρ 0.916 and the 795-tract stability
   (J 0.84, ρ 0.93) are all at that granularity. But the balanced stability harness used ~159
   k-means groups (giving J 0.885, ρ 0.978), matching your earlier "160–190 coefficients" ask.
   Pick one: 795 tracts (internally consistent trio already on disk) or ~159 groups (needs a short
   fidelity/consistency rerun to match its stability).
3. **Scale is not cross-city commensurable in absolute R².** Compare each city to its own
   GeoShapley on its own scale; do not read Hull's 0.93 against Seattle's 0.83 as "Hull better".
4. **Chicago early-stopping.** `model.predict` uses 235 trees; the old tree explainer walked all
   285, so the published tree GeoShapley explained a different function. The 2024 kernel calls
   `model.predict` directly and removes this — additivity 2.1e-09 on the full Chicago run.
5. **spatial_gain9** = top-9 by XGBoost gain minus month_sin & crime_lag_3, plus
   long_term_sick_disabled_pct & retail_count; chosen 2026-11-14. Report gain_top9 alongside.
6. **Per-player vs pooled** is the response axis (unified to per-player); the operator axis
   (random donor) is separate. Per-player won every non-selection criterion in all three cities.
