# Geo-SMILE ↔ XWhy mismatches

Reference: XWhy at
[`Dependable-Intelligent-Systems-Lab/xwhy`](https://github.com/Dependable-Intelligent-Systems-Lab/xwhy),
commit `bdb55022c413513466d57ae1142bb8af3d04c989` (2026-09-24), package version 0.0.4.

This file lists every known place where the `geosmile` package does not match
XWhy one-to-one, and what a merge would need for each. Where XWhy defines a concept,
Geo-SMILE mirrors its names, signatures, dataclass fields, enum values and
properties. `tests/compat/test_xwhy_interfaces.py` compares these against XWhy's
source. It covers parameter kinds, names, order and literal defaults for the base
classes, factory, result, metrics and plotting functions, plus the fields of
`BaseXWhyResult`, `RegressionMetricResult`, `ExplainerConfig` and `Explanation`,
enum name→value maps and properties, and public method sets. CI runs these
against the pinned commit.

The comparisons are structural: they don't prove equal *behaviour*. The
behavioural differences are all in this file.

Impact scale:
- **High:** a merge needs a design decision in XWhy.
- **Medium:** a merge needs code changes on one side.
- **Low:** renaming or moving code.

---

## Mismatch: What is explained — a dataset, not an instance

### Geo-SMILE behavior
Geo-SMILE explains a model's behaviour **over a whole dataset**. A perturbation
changes a column (or a unit's coordinates) in every affected row, and the response
is the Wasserstein-1 distance between the prediction distribution before and
after. Each call explains **one branch** (`branch="feature"` or `"geo"`).

### XWhy behavior
`BaseExplainer.explain(instance, **kwargs)` explains **one instance**.
`TabularExplainer` samples a neighbourhood around it.

### Why they do not align
Geo-SMILE's players (features, spatial units) only have meaning across many rows:
a geo player *is* a set of rows. And the two branches are separate explanations.

### Current solution
`GeoSMILEExplainer.explain(instance, branch=..., **kwargs)` keeps XWhy's signature
and calling conventions:
- `instance` is a `DataFrame`, or a prepared `GeoContext`. Other types raise
  `GeoSMILETypeError`.
- Unknown keyword arguments (e.g. XWhy's `feature_names`) are ignored and logged
  at debug level.
- `fidelity_plot=True` works as in XWhy.
- `GeoSMILEXWhyResult.data` is `None`.

The class is still **not a drop-in replacement** where code expects an instance
explainer. Its docstring says so, and the typed `explain_feature_branch` /
`explain_geo_branch` are the primary API.

### Recommended future XWhy integration
Introduce a `BaseGlobalExplainer` with `explain(dataset, **kwargs)`, sharing the
result classes. Alternatively, document in `BaseExplainer` that `instance` may be
a dataset.

### Compatibility impact
High

---

## Mismatch: Wasserstein-1 implementation, and the same loop bound in five other XWhy distances

### Geo-SMILE behavior
The response is `scipy.stats.wasserstein_distance`, exact W1 on 1-D samples. Every
call compares equal-length vectors: all rows in the feature branch, and the moved
rows before and after in the geo branch. It runs thousands of times over up to
16,581 rows, and all published numbers use it.

### XWhy behavior
`xwhy.distance.distances.WassersteinDistance` is a `BaseNumericDistance`: a
pure-Python ECDF loop (`distances.py:296`), `for i in range(n - 2)`.
- Over `n` pooled points there are `n - 1` intervals, so the loop **drops the last
  interval's contribution** and the result is not exact. Checked against SciPy:
  n = 2 gives 1.213 vs 1.749, n = 50 gives 1.1218 vs 1.1290, n = 1000 gives
  1.21690 vs 1.21700.
- `range(n - 1)` reproduces SciPy exactly.
- The **same `range(n - 2)` bound** appears in XWhy's Anderson–Darling, CvM, DTS,
  KS and Kuiper loops (`distances.py:174, 198, 221, 246, 271`). Its effect on each
  statistic was not assessed here.
- `BaseNumericDistance.compute` returns `inf` for 1-D inputs of unequal length,
  and supports 2-D/3-D inputs via `mode`.

### Why they do not align
XWhy's version is not exact, so it would change every published coefficient, and
its pure-Python loop is too slow for Seattle.

### Current solution
`geosmile.distance.WassersteinDistance.compute(source, target, mode="latent",
**kwargs)` has `BaseNumericDistance.compute`'s signature, checked by test. It uses
SciPy's exact routine. As a harmless extension it also accepts 1-D inputs of
unequal length (W1 is well defined there); Geo-SMILE itself never passes them. It
rejects `mode != "latent"`
and non-1-D input with `GeoSMILEValueError`, rather than ignoring them.
`DistanceType` keeps XWhy's value and `is_numeric_metric` / `is_text_metric`
properties.

### Recommended future XWhy integration
Change the six loops to `range(n - 1)`, or use SciPy where it exists, and
vectorise them. Geo-SMILE can then use XWhy's class unchanged: it passes
equal-length vectors, so XWhy's `inf` for unequal lengths never applies.

### Compatibility impact
Medium

---

## Mismatch: Kernel weighting and bandwidth

### Geo-SMILE behavior
There are three kernels (`KernelType`: rbf `exp(-(d/σ)²)`, laplace `exp(-d/σ)`,
inverse `1/(1+d/σ)`). σ is the median training distance, floored at
`1/n_players`, and the kernel is chosen by validation R².

### XWhy behavior
`SurrogateTrainer.compute_weights` uses one fixed-width kernel,
`sqrt(exp(-d²/kernel_width²)) + epsilon`.

### Why they do not align
Player counts range from 3 to 795, so a fixed width suits one branch and fails the
other.

### Current solution
`KernelType` lives in `surrogate/types.py`, next to `SurrogateType` as in XWhy's
layout. `apply_kernel` and `kernel_bandwidth` are in `surrogate/kernels.py`.
`GeoSMILEConfig` inherits `kernel_width`, `epsilon` and `min_valid_ratio` for
field parity. It does not use them, and it **logs a warning** if they are set.

### Recommended future XWhy integration
Add `KernelType` and a `bandwidth="median"` option to `SurrogateTrainer`, with
XWhy's current kernel as one member.

### Compatibility impact
Medium

---

## Mismatch: Surrogate training and fidelity protocol; unweighted GLM types rejected

### Geo-SMILE behavior
The pool is split 60/20/20 with a seeded permutation. The kernel is chosen on the
validation split, the surrogate is refit on train+validation, and fidelity is
reported on the untouched test split.
- Only **kernel-weighted linear** surrogates are valid (`LIME`, `LIME_RIDGE`,
  `BAYLIME`).
- A held-out split with constant responses reports NaN R², not a misleading 1.0.
- Non-finite responses raise, rather than being filtered.

### XWhy behavior
`SurrogateTrainer.fit_and_evaluate` fits and scores on the same samples.
`find_best` searches all families, including trees. `GLM_OLS` / `GLM_RIDGE` are
fitted with **unit weights** (global surrogates). `min_valid_ratio` filters
non-finite distances.

### Why they do not align
In-sample R² overstates fidelity. Tree surrogates have no signed coefficients. And
applying kernel weights to `GLM_*` would silently change the meaning of those enum
members.

### Current solution
`KernelSelectingTrainer.fit` builds surrogates through the XWhy-style
`SurrogateFactory` (`LIME_RIDGE` → `Ridge(alpha, random_state=seed)`, XWhy's own
builder). It returns XWhy's `RegressionMetricResult` on the held-out split.
`GeoSMILEConfig` and the trainer reject `use_best_surrogate=True`, tree types and
`GLM_*` types.

### Recommended future XWhy integration
Add a held-out evaluation option to `SurrogateTrainer` and merge
`KernelSelectingTrainer` into it, keeping XWhy's in-sample default.

### Compatibility impact
Medium

---

## Mismatch: Perturbation conventions and pattern

### Geo-SMILE behavior
Perturbations are **coalitions** that replace players with a baseline (column
medians).
- **Feature masks** use `1` = kept.
- **Geo masks** are unit-level and use `1` = **masked**. This is opposite to the
  feature branch, and to every XWhy perturbation (image, text and point cloud all
  use `1` = keep). Flipping it would change the sign of every published geo
  coefficient.
- `SpatialCoalitionPerturbation.apply_mask(item, generate()[j])` works: it maps
  the unit mask to rows. `move_rows` is the row-level helper.
- The random generator is passed to each `generate(n, rng)` call.

### XWhy behavior
XWhy's perturbation classes take a `seed` in `__init__`, own `self._rng`, and
expose `set_seed`.

### Why they do not align
The geo convention is part of the published method. The generator pattern is a
style difference only: an owned `_rng`, re-created from the seed at the start of
each explain call, would draw in exactly the same order, so adopting XWhy's pattern
would not change results. It is deferred, not blocked.

### Current solution
The conventions are named in `distance/coalition.py`
(`kept_fraction_distance`, `masked_fraction_distance`,
`coalition_distance(masks, branch)`) and are never inferred. `generate` and
`apply_mask` agree on one mask type, and the explainer uses `generate`.

### Recommended future XWhy integration
Add the seed/`_rng`/`set_seed` pattern with an optional per-call `rng` override.
Flip the geo convention only at XWhy's boundary, if XWhy requires `1` = keep,
negating coefficients to preserve results.

### Compatibility impact
Medium

---

## Mismatch: XWhy's `PointCloudExplainer` already has a spatial-coalition design

### Geo-SMILE behavior
Points or rows are grouped into players (`spatial_unit_id`,
`kmeans_spatial_groups`, `SpatialUnits.row_to_player`). Coalitions mask whole
groups. Locality is measured on the mask (`coalition_distance`) or in coordinate
space (`distance.locality`).

### XWhy behavior
`PointCloudExplainer` does the same for point clouds:
- KMeans or precomputed clustering (`clustering_mode`, `cluster_labels`)
- cluster masks mapped to points through `segments`
  (`perturbation/point_cloud.py:60-100`)
- `distance_mode = "mask" | "spatial" | "latent"` (`PointCloudConfig`)

### Why they do not align
Geo-SMILE was designed from the SMILE papers and the case studies, not from
XWhy's point-cloud code. The concepts match but the names don't.

### Current solution
The design is unchanged, and this entry records the parallel.

### Recommended future XWhy integration
Align the names on merge: `clustering_mode={"precomputed","kmeans"}` for
`spatial_unit_id` / `kmeans_spatial_groups`, `segments` for `row_to_player`, and
`distance_mode={"mask","spatial"}` for coalition vs coordinate locality. Consider
one shared "grouped coalition" perturbation base for both explainers.

### Compatibility impact
Medium

---

## Mismatch: Model adapter keeps DataFrames

### Geo-SMILE behavior
The model receives a `pandas.DataFrame`, because the explained black boxes were
fitted on named columns. The output must be one value per row: `(n, 1)` is
accepted, and anything else raises.

### XWhy behavior
`TabularModelAdapter.predict` converts input to `np.ndarray`, supports PyTorch
and Hugging Face pipelines, falls back to `predict_proba`, and imports torch and
transformers at load time.

### Why they do not align
Arrays break name-checked models, and torch is an unnecessary dependency here.

### Current solution
`GeoModelAdapter` supports `.predict(frame)` or a callable. It has no torch
dependency.

### Recommended future XWhy integration
Add `keep_dataframe=True` to `TabularModelAdapter`, and move its torch and
transformers imports into the branches that need them.

### Compatibility impact
Low

---

## Mismatch: Result object: row-aligned held-out `raw_data`, plus Geo-SMILE fields

### Geo-SMILE behavior
`GeoSMILEXWhyResult` has XWhy's fields and methods (`to_explanation`, `to_shap`,
`plot`, and `feature_list` for XWhy's tabular plots). Its `raw_data` uses XWhy's
keys, **all row-aligned over the held-out perturbations** fidelity is measured
on: `x_matrix`, `y_target`, `y_pred`, `weights` and `distances`. It also has
`surrogate_method` and `split`. The full pool is on `result.surrogate`. The
extras are `branch`, `surrogate`, `seed`, `n_perturb_requested`, `all_pert`,
`context_signature`, `importance` and `fidelity`.

### XWhy behavior
XWhy's `raw_data` holds the same keys over **all** samples, because XWhy's
fidelity is in-sample.

### Why they do not align
Geo-SMILE's fidelity protocol is held-out (see the surrogate-training entry).

### Current solution
The keys agree with each other row for row, and with what the metrics were
computed on, so generic XWhy consumers that zip them stay correct.

### Recommended future XWhy integration
Document the keys as "the samples fidelity was evaluated on".

### Compatibility impact
Low

---

## Mismatch: Importance ranking differs by branch

### Geo-SMILE behavior
Feature players are ranked by `|coefficient|`. Geo units are ranked by the
**signed** coefficient:
- The geo response is intensive (measured on the moved rows only), so large,
  barely-moving units get large negative coefficients.
- In both published case studies, `|coef|` is uncorrelated with each unit's
  isolated shift (Spearman 0.01), while the signed coefficient tracks it
  (0.89 / 0.95).
- Every ATT metric (accuracy, faithfulness, stability, consistency) ranks by the
  branch's `score`.
- The **design diagnostics** `sparsity_entropy_metrics` and
  `consistency_metrics` default to `|coef|`, which is what the published tables
  used. They take `signed=True` for geo-consistent summaries.

### XWhy behavior
XWhy's plots rank by magnitude (e.g. `_global_importance`).

### Why they do not align
It is a methodological property of the geo branch.

### Current solution
`GeoSMILEXWhyResult.importance` carries a `score` column.

### Recommended future XWhy integration
Give XWhy's bar and beeswarm plots a `sort_by` argument, so geo explanations are
not re-sorted by magnitude.

### Compatibility impact
Medium

---

## Mismatch: Configuration restrictions and constructor order

### Geo-SMILE behavior
`GeoSMILEConfig(ExplainerConfig)` is frozen and uses `extra="forbid"`. It coerces
strings to `SurrogateType` / `DistanceType`, validates combinations, and adds the
geospatial fields.

`GeoSMILEExplainer(model, config=None, *, feature_columns, spatial_columns, ...)`
follows XWhy's `TabularExplainer(model, config, ...)` order. The method keyword
arguments default to `None` and build a config from their non-`None` values.
Passing both a config and keyword arguments **raises**, where XWhy silently
prefers the config.

### XWhy behavior
XWhy's configs accept any `surrogate_type`, default to
`use_best_surrogate=True`, and store strings uncoerced. Its explainer keyword
arguments have concrete defaults.

### Why they do not align
The surrogate-training entry explains the restrictions. Raising on a config plus
keyword arguments prevents silently ignored settings.

### Current solution
The restrictions are validated with clear messages. `ExplainerConfig` itself is
unchanged: its fields, defaults and constraints are compared with XWhy's by test.

### Recommended future XWhy integration
Keep `GeoSMILEConfig` as the geospatial subclass.

### Compatibility impact
Low

---

## Mismatch: Subsets of XWhy's enums and features

### Geo-SMILE behavior
- `DistanceType` has only `WASSERSTEIN`, and `calculate_distance(...,
  return_p_value=True)` raises.
- `SurrogateType` has XWhy's members except `XGBOOST`, which would be a hard
  dependency.
- `SurrogateFactory.create` also accepts the string value.
- The surrogate-family benchmark (`evaluation.surrogate_comparison`) builds its
  own estimators (ElasticNet, Tweedie, KernelRidge, ...) outside the registry. It
  reproduces the published Stage-2 table with exact settings, and adding those
  families to `SurrogateType` would widen a shared enum.
- Fidelity is reported in three vocabularies:
  - XWhy's `RegressionMetricResult`;
  - Geo-SMILE's six-key `fidelity` dict (keys `R2`, `Weighted_R2`, …);
  - the benchmark's lower-case keys.

  The latter two are kept because published tables use them.

### XWhy behavior
XWhy has eight distance types with bootstrap p-values, an XGBoost surrogate, and
one metric container.

### Why they do not align
Geo-SMILE uses only W1 and weighted linear surrogates, and it reproduces
published tables exactly.

### Current solution
The enum values that exist are identical to XWhy's, checked by test. Missing
members fail with `GeoSMILEValueError`.

### Recommended future XWhy integration
Use XWhy's full enums. Register the benchmark families under a Geo-SMILE-only
enum if XWhy wants them. Derive the legacy dicts from `RegressionMetricResult`.

### Compatibility impact
Low

---

## Mismatch: `Explanation`

### Geo-SMILE behavior
`geosmile.explanation.Explanation` has XWhy's fields in XWhy's order. It uses
XWhy's slicing semantics (`feature_names` is sliced only by a tuple index's
second element) and has XWhy's reductions (`abs`, `mean`, `sum`, `max`, `min`).
It is a leaf module, so results don't import matplotlib.

### XWhy behavior
XWhy's version is the same, plus rendering helpers in the same module.

### Why they do not align
Importing XWhy's would pull in torch and more.

### Current solution
Copy semantics, with field and method sets checked by test.

### Recommended future XWhy integration
Delete the Geo-SMILE class and import XWhy's.

### Compatibility impact
Low

---

## Mismatch: Plotting conventions

### Geo-SMILE behavior
`plot_fidelity(metrics, y_target, y_pred, weights, save_path, show)` has XWhy's
signature and length check. `plot_importance` and `plot_unit_map` follow XWhy's
conventions (`show=True` by default, returning the absolute saved path) and accept
`ax=` for composition. The maps take arrays, not an `Explanation`.

### XWhy behavior
XWhy has no maps. Its attribution plots accept an `Explanation` or a result via
`_as_explanation`.

### Why they do not align
Maps need geometry or coordinates that an `Explanation` does not carry.

### Current solution
The map API is array-based and documented.

### Recommended future XWhy integration
Add `xwhy.plots.maps`. Let it accept a result plus a geometry.

### Compatibility impact
Low

---

## Mismatch: Exceptions and module names

### Geo-SMILE behavior
The hierarchy is `GeoSMILEError` with `GeoSMILEValueError` / `GeoSMILEKeyError` /
`GeoSMILETypeError`, which also subclass `ValueError` / `KeyError` / `TypeError`.
Every deliberate error, including the `from_str`, factory, calculator and adapter
errors, is one of these (tested). They are defined in the leaf module
`geosmile.exceptions` and re-exported at XWhy's location, `geosmile.core.exceptions`.
`Branch` likewise lives in the leaf `geosmile.enums`, re-exported from
`geosmile.core.types`.

Package `__init__`s are eager, as in XWhy. The layers run leaves → metrics /
surrogate / distance / perturbation → core → explainers → evaluation → compat,
and a fresh interpreter can import any submodule first (checked).

### XWhy behavior
XWhy has a single `XWhyError(Exception)`. Its `core/types.py` holds
`BaseImageGenerationAndEditing`.

### Why they do not align
Geo-SMILE must stand alone, so it cannot subclass `XWhyError`, and the two
`core/types.py` files hold different things.

### Current solution
The layout mirrors XWhy's, with the leaf modules documented.

### Recommended future XWhy integration
Make `GeoSMILEError` subclass `XWhyError`, and merge `Branch` into XWhy's
`core/types.py`.

### Compatibility impact
Low

---

## Mismatch: Geospatial components with no XWhy counterpart

### Geo-SMILE behavior
The package adds:
- `SpatialUnits`: rows → geo players, with string ids and unknown names raising.
- `kmeans_spatial_groups`.
- `GeoContext`: rows, predictions, baseline and units prepared once, with a
  **signature** of the model and specification that built it. Explainers refuse
  a context from another model, and `local_effects` refuses a result from
  another context.
- `distance.locality`: coordinate-space locality distances.
- `plots.maps`.
- `evaluation.att`: ATT accuracy, intervention faithfulness, KG-SMILE
  faithfulness correlation, stability and consistency.

### XWhy behavior
XWhy has no geography and no ATT metrics.

### Why they do not align
These components are what makes Geo-SMILE geospatial.

### Current solution
They are new modules in XWhy's style.

### Recommended future XWhy integration
Add them as `xwhy.spatial`, `xwhy.evaluation` / `xwhy.metrics.att` and
`xwhy.plots.maps`, with `geopandas` / `contextily` as an extra.

### Compatibility impact
Medium

---

## Mismatch: Coordinate reference systems

### Geo-SMILE behavior
Coordinates are model inputs in a **projected** CRS. Integer coordinate columns
are cast to float, so they can take the median baseline. The Chicago data file
labels Illinois State Plane feet as `EPSG:4326`.
`plots.maps.add_basemap` detects a mislabelled CRS **in both directions** and
skips the basemap with an explanation. It corrects the aspect ratio for latitude
on geographic data.

### XWhy behavior
XWhy has no CRS handling.

### Why they do not align
It is new functionality.

### Current solution
See above. `examples/06` and the regression test relabel the Chicago file.

### Recommended future XWhy integration
Carry a `crs` on the context, and validate it once at `prepare()`.

### Compatibility impact
Low

---

## Mismatch: The Hull case study keeps its own implementation

### Geo-SMILE behavior
`hull/core/geosmile_hull_twobranch.py` implements the earlier Hull design:
- a separate model per branch;
- the train/validation/test split drawn from the perturbations' RNG stream;
- no train+validation refit for the feature surrogate;
- local effects with the opposite sign;
- a fixed geo selection of 5–10 units.

### XWhy behavior
Not applicable.

### Why they do not align
Routing Hull through the package would change every published Hull number.

### Current solution
The Hull scripts run unchanged. `geosmile.evaluation.faithfulness_correlation`
provides Hull's KG-SMILE faithfulness for new work.

### Recommended future XWhy integration
Re-run Hull through the package and republish, or add a `design="hull_2025"`
option. XWhy integration needs neither.

### Compatibility impact
Low (XWhy); High (reproducing Hull numbers through the package)

---

## Mismatch: Case-study pipelines stay outside the package

### Geo-SMILE behavior
City loading, model selection, ATT stability by boundary hold-out
(`geosmile_stability.py`) and the case-study figures remain in `case_studies/_shared/`
and import the package. The pipeline still calls two private helpers,
`GeoSMILE._geo_players()` and `geosmile_eval._unit_scale`, which are kept for it.

### XWhy behavior
XWhy keeps dataset-specific code in `examples/` and `datasets/`.

### Why they do not align
These scripts are research pipelines with fixed paths and case-study-specific output
names.

### Current solution
The package holds only the general method. The case-study tests (36) pass against
it.

### Recommended future XWhy integration
Generalise the boundary hold-out into `evaluation.att` once it no longer depends
on `CityData`.

### Compatibility impact
Low
