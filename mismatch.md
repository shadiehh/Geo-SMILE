# Geo-SMILE ↔ XWhy mismatches

Reference: XWhy at
[`Dependable-Intelligent-Systems-Lab/xwhy`](https://github.com/Dependable-Intelligent-Systems-Lab/xwhy),
commit `bdb55022c413513466d57ae1142bb8af3d04c989` (2026-09-24), package version 0.0.4.

This file lists every place where the refactored `geosmile` package cannot match
XWhy one-to-one. For each, it records what Geo-SMILE does, what XWhy does, how the
package handles the difference now, and what a merge into XWhy would need.
Everything not listed here mirrors XWhy: names, signatures, field lists and enum
values. `tests/compat/test_xwhy_interfaces.py` checks those against XWhy's source.

Impact scale:
- **High:** a merge needs a design decision in XWhy.
- **Medium:** a merge needs code changes on one side.
- **Low:** renaming or moving code.

---

## Mismatch: What is explained — a dataset, not an instance

### Geo-SMILE behavior
Geo-SMILE explains a model's behaviour **over a whole dataset**. A perturbation
changes a column (or a unit's coordinates) in every affected row. The response is
the Wasserstein-1 distance between the prediction distribution before and after.
There is one explanation per branch, not one per row. Per-row effects are a
secondary product (`local_effects`).

### XWhy behavior
`BaseExplainer.explain(instance, **kwargs)` explains **one instance**.
`TabularExplainer` samples a Gaussian neighbourhood around it and returns one
`TabularXWhyResult` for that instance.

### Why they do not align
The unit of explanation differs. Geo-SMILE's players (features, spatial units)
only have meaning across many rows. A geo player *is* a set of rows.

### Current solution
`GeoSMILEExplainer.explain(instance, branch=..., **kwargs)` keeps XWhy's signature.
`instance` is the explained dataset (a `DataFrame`), or a prepared `GeoContext` so
both branches can share one set of predictions. `GeoSMILEXWhyResult.data` returns
`None`, because no single instance exists.

### Recommended future XWhy integration
Add a documented "dataset-level" explanation mode to XWhy. The minimal change is to
state in `BaseExplainer.explain` that `instance` may be a dataset. A cleaner option
is a separate `BaseGlobalExplainer` with `explain(dataset, **kwargs)` sharing the
result classes.

### Compatibility impact
High

---

## Mismatch: Wasserstein-1 implementation

### Geo-SMILE behavior
The response is `scipy.stats.wasserstein_distance` (exact W1). It runs on thousands
of perturbations × up to 16,581 rows. All published numbers use it.

### XWhy behavior
`xwhy.distance.distances.WassersteinDistance._compute_1d` is a pure-Python ECDF
loop. The loop runs `for i in range(n - 2)`, so it drops the last CDF step. The
result is not exactly W1, and it is O(n) Python per call.

### Why they do not align
Swapping in XWhy's version would change every published coefficient. It would also
make the Seattle geo branch impractically slow.

### Current solution
`geosmile.distance.WassersteinDistance` implements XWhy's `BaseDistance.compute`
interface with SciPy's exact routine. `DistanceType.WASSERSTEIN` keeps XWhy's value
`"wasserstein"`, and `calculate_distance` keeps XWhy's signature.

### Recommended future XWhy integration
Fix XWhy's `WassersteinDistance` to use `scipy.stats.wasserstein_distance`, or at
least iterate over `n - 1` steps and vectorise. Geo-SMILE could then use XWhy's
class directly. If XWhy keeps its version for reproducibility, register Geo-SMILE's
as a separate `DistanceType` (e.g. `"wasserstein_exact"`).

### Compatibility impact
Medium

---

## Mismatch: Kernel weighting and bandwidth

### Geo-SMILE behavior
There are three kernels: rbf `exp(-(d/σ)²)`, laplace `exp(-d/σ)` and inverse
`1/(1+d/σ)`. The bandwidth σ is the median training distance, floored at
`1/n_players`. The kernel is chosen by validation R².

### XWhy behavior
`SurrogateTrainer.compute_weights` uses one fixed-width kernel,
`sqrt(exp(-d²/kernel_width²)) + epsilon`, with `kernel_width` and `epsilon` taken
from `ExplainerConfig`.

### Why they do not align
Geo-SMILE's player counts range from 3 to 795. A fixed width that suits one branch
is wrong for the other, so the bandwidth has to follow the data.

### Current solution
`geosmile.surrogate.kernels` defines `KernelType` (a `StrEnum`, like XWhy's enums),
`apply_kernel` and `kernel_bandwidth`. `GeoSMILEConfig` inherits `kernel_width` and
`epsilon` for field parity but documents them as unused.

### Recommended future XWhy integration
Add `KernelType` and a `bandwidth="median"` option to `SurrogateTrainer`. XWhy's
current kernel would become one more `KernelType` member.

### Compatibility impact
Medium

---

## Mismatch: Surrogate training and fidelity protocol

### Geo-SMILE behavior
The perturbation pool is split 60/20/20 (train/validation/test) with a seeded
permutation. Candidate kernels are fitted on train and scored on validation. The
winner is refitted on train+validation, and fidelity is reported on the untouched
test split. `use_best_surrogate` (surrogate-family search) is not used, because
the attributions must be linear coefficients.

### XWhy behavior
`SurrogateTrainer.fit_and_evaluate` fits on all samples and reports weighted R² on
the same samples. `find_best` searches every surrogate family, including tree
models.

### Why they do not align
In-sample R² overstates fidelity, and the published tables use held-out fidelity.
Tree surrogates have no signed coefficients, so they can't be Geo-SMILE
attributions.

### Current solution
`KernelSelectingTrainer.fit` builds its surrogate through the XWhy-style
`SurrogateFactory` (`LIME_RIDGE` = `Ridge(alpha, random_state=seed)`, the same
builder as XWhy's). It returns XWhy's `RegressionMetricResult`, computed on the
held-out split. `GeoSMILEConfig` rejects `use_best_surrogate=True` and non-linear
`surrogate_type`s.

### Recommended future XWhy integration
Add a held-out evaluation option (`validation_split`) to `SurrogateTrainer`, and
merge `KernelSelectingTrainer` into it. Keep XWhy's in-sample default for existing
explainers.

### Compatibility impact
Medium

---

## Mismatch: Perturbation and locality distance

### Geo-SMILE behavior
Perturbations are **coalitions**: binary masks that replace players with a
baseline (column medians). The feature branch masks predictors; the geo branch
moves the coordinates of whole spatial units. The locality distance is computed on
the mask itself, as the fraction of players masked. The two branches use
**opposite mask conventions**:
- feature: `1` = kept
- geo: `1` = masked

### XWhy behavior
`TabularExplainer` draws Gaussian samples and measures locality as the sum over
features of distances between local noise distributions. `BasePerturbation`
exists, but there is no tabular perturbation class.

### Why they do not align
Coalition masking is what makes each coefficient a player's contribution. The geo
branch has no equivalent in XWhy at all.

### Current solution
`FeatureMaskPerturbation` and `SpatialCoalitionPerturbation` subclass XWhy's
`BasePerturbation` (`generate` + `apply_mask`). `distance.coalition` names each
convention explicitly (`kept_fraction_distance`, `masked_fraction_distance`,
`coalition_distance(masks, branch)`), so neither is ever inferred.

### Recommended future XWhy integration
Contribute both perturbation classes as `xwhy.perturbation.tabular` and
`xwhy.perturbation.spatial`. Add `coalition` distances under `xwhy.distance`.

### Compatibility impact
Low

---

## Mismatch: Model adapter keeps DataFrames

### Geo-SMILE behavior
The model receives a `pandas.DataFrame`. The explained black boxes (XGBoost,
scikit-learn pipelines) were fitted on named columns, and masking addresses
columns by name.

### XWhy behavior
`TabularModelAdapter.predict` converts input to `np.ndarray` and supports PyTorch
and Hugging Face pipelines. The module imports `torch` and `transformers` at load.

### Why they do not align
Passing arrays breaks name-checked models. Importing torch just to explain a
scikit-learn model is a heavy, unnecessary dependency.

### Current solution
`geosmile.models.GeoModelAdapter` supports `.predict(frame)` or a callable, and
returns a flat float array. It has no torch dependency.

### Recommended future XWhy integration
Add a `keep_dataframe=True` option to `TabularModelAdapter`, and move its torch and
transformers imports inside the branches that need them.

### Compatibility impact
Low

---

## Mismatch: Result object carries more than XWhy's

### Geo-SMILE behavior
`GeoSMILEXWhyResult` has XWhy's fields (`coefficients`, `metrics`, `raw_data`,
`base_values`) plus the original `BranchResult` API: `branch`, `surrogate`
(`SurrogateFit`), `n_perturb_requested`, `seed`, `all_pert`, `importance` and
`fidelity`. `raw_data` keeps XWhy's keys (`x_matrix`, `y_target`, `y_pred`,
`weights`, `distances`, `surrogate_method`) with one difference: `y_target`,
`y_pred` and `weights` are the **held-out split**. The full pool is under
`responses` / `distances`, and the split under `split`.

### XWhy behavior
In XWhy, `raw_data["y_target"]` and the related keys hold all samples.

### Why they do not align
Geo-SMILE's fidelity plot must show the held-out split (see the fidelity protocol
above), and existing code needs the `BranchResult` attributes.

### Current solution
One class serves both APIs, and `BranchResult` is an alias of it. `plot()` works
unchanged, because the keys it needs are present.

### Recommended future XWhy integration
Document that `raw_data["y_target"]`, `["y_pred"]` and `["weights"]` are "the
samples fidelity was evaluated on". Keep the Geo-SMILE extras on the subclass.

### Compatibility impact
Low

---

## Mismatch: Importance ranking differs by branch

### Geo-SMILE behavior
Feature players are ranked by `|coefficient|`. Geo units are ranked by the
**signed** coefficient: the geo response is intensive (measured on the moved rows
only), so large, barely-moving units get large negative coefficients. In both
published case studies, `|coef|` is uncorrelated with each unit's isolated shift
(Spearman 0.01), while the signed coefficient tracks it (0.89 / 0.95).

### XWhy behavior
Rankings are left to plotting code, which uses magnitudes (e.g. `_global_importance`).

### Why they do not align
This is a methodological property of the geo branch, not a style choice.

### Current solution
`GeoSMILEXWhyResult.importance` adds a `score` column (`|coef|` or signed,
depending on the branch). Every ATT metric ranks by `score`.

### Recommended future XWhy integration
Keep `importance` on the Geo-SMILE result. XWhy's bar and beeswarm plots should
accept a `sort_by` argument, so geo explanations are not re-sorted by magnitude.

### Compatibility impact
Medium

---

## Mismatch: Explanation container is a subset

### Geo-SMILE behavior
`geosmile.plots.Explanation` has XWhy's core fields: `values`, `base_values`,
`data`, `feature_names`, `display_data` and `output_names`. It also has feature
slicing, plus a `metadata` dict.

### XWhy behavior
`xwhy.plots.visualisation.Explanation` mirrors `shap.Explanation`. It has bounds,
clustering, hierarchical values and reductions (`.abs`, `.mean(0)`).

### Why they do not align
Porting the full 800-line container would duplicate XWhy code. Geo-SMILE's global
player rankings need none of the reductions.

### Current solution
A minimal container with identical field names, so `result.to_explanation()`
means the same thing in both packages.

### Recommended future XWhy integration
Delete `geosmile.plots.explanation` and import XWhy's `Explanation`. The
`metadata` field is the only addition, and it could move to `raw_data`.

### Compatibility impact
Low

---

## Mismatch: Configuration restrictions

### Geo-SMILE behavior
`GeoSMILEConfig(ExplainerConfig)` is frozen, uses `extra="forbid"` like XWhy's
subclasses, and inherits XWhy's base fields unchanged. It adds `kernels`,
`distance_type`, `train_fraction`, `validation_fraction`, `geo_selection_fraction`
and `geo_selection_floor`, and overrides defaults (`num_perturbations=4000`,
`surrogate_type=LIME_RIDGE`, `use_best_surrogate=False`). It validates the
combinations, rejecting `use_best_surrogate=True` and non-linear surrogates.

### XWhy behavior
XWhy's configs accept any `surrogate_type` and default to `use_best_surrogate=True`.

### Why they do not align
See the surrogate-training mismatch above: attributions must be linear coefficients.

### Current solution
The restrictions are validated in the config, with clear error messages.

### Recommended future XWhy integration
Keep this as the geospatial subclass. `ExplainerConfig` itself is unchanged.

### Compatibility impact
Low

---

## Mismatch: Supported distance and surrogate types are a subset

### Geo-SMILE behavior
`DistanceType` has only `WASSERSTEIN`. `calculate_distance(..., return_p_value=True)`
raises. `SurrogateType` has XWhy's members except `XGBOOST`.

### XWhy behavior
XWhy has eight distance types with bootstrap p-values, and an XGBoost surrogate.

### Why they do not align
Geo-SMILE's method uses only W1 and linear surrogates. Carrying the rest would
duplicate XWhy code, and XGBoost would become a hard dependency.

### Current solution
The enum values that exist are identical to XWhy's. Missing members fail with
XWhy-style messages.

### Recommended future XWhy integration
After a merge, use XWhy's full enums. Geo-SMILE needs no changes for that.

### Compatibility impact
Low

---

## Mismatch: Exception hierarchy and module layout

### Geo-SMILE behavior
The exceptions are `GeoSMILEError`, plus `GeoSMILEValueError` / `GeoSMILEKeyError`,
which also subclass `ValueError` / `KeyError` so that code catching the original
API's `ValueError` keeps working. They are defined in the leaf module
`geosmile.exceptions` and re-exported at XWhy's location, `geosmile.core.exceptions`.
`geosmile.core` and `geosmile.metrics` load their exports lazily (PEP 562) to avoid
import cycles between leaf modules.

### XWhy behavior
XWhy has a single `XWhyError(Exception)` in `xwhy.core.exceptions`, and eager
package `__init__`s.

### Why they do not align
Geo-SMILE must stand alone, so it cannot subclass `XWhyError`. Its leaf modules
(kernels, units, context) raise these errors and are imported by `core` itself.

### Current solution
The layout mirrors XWhy, with the leaf-module indirection documented in both files.

### Recommended future XWhy integration
Make `GeoSMILEError` subclass `XWhyError` (a one-line change). Moving the modules
under `xwhy/` removes the need for the lazy `__init__`s, because XWhy's `core`
does not import geospatial leaves.

### Compatibility impact
Low

---

## Mismatch: Geospatial components with no XWhy counterpart

### Geo-SMILE behavior
The package adds:
- `spatial.SpatialUnits`: rows → geo players
- `spatial.kmeans_spatial_groups`: points → compact units
- `core.GeoContext`: rows, predictions, baseline and units, prepared once
- `distance.locality`: coordinate-space locality distances for the ablation
- `plots.maps`: choropleth and point maps with a keyless basemap
- `metrics.att`: ATT accuracy, intervention faithfulness, KG-SMILE faithfulness
  correlation, stability and consistency

### XWhy behavior
XWhy has no geography and no ATT metrics (it has text stability and token AUC).

### Why they do not align
These components are what makes Geo-SMILE geospatial.

### Current solution
They are new modules written in XWhy's style: Google docstrings, strict types and
the package exception hierarchy.

### Recommended future XWhy integration
Add them as `xwhy.spatial`, `xwhy.metrics.att` and `xwhy.plots.maps`, with
`geopandas` and `contextily` as an optional extra.

### Compatibility impact
Medium

---

## Mismatch: Coordinate reference systems

### Geo-SMILE behavior
Coordinates are model inputs in a **projected** CRS (metres or feet). Perturbation
moves them to the median; the method computes no geodesic distances. The data file
of one case study (Chicago) labels projected feet as `EPSG:4326`. The published
pipeline relabels it `EPSG:3435` and projects to UTM 16N.

### XWhy behavior
XWhy has no CRS handling.

### Why they do not align
It is new functionality.

### Current solution
`plots.maps.add_basemap` refuses a geographic CRS whose extent cannot be degrees,
and explains why. `examples/06` shows the fix.

### Recommended future XWhy integration
Carry a `crs` on the spatial context, and validate it once at `prepare()`.

### Compatibility impact
Low

---

## Mismatch: The Hull case study keeps its own implementation

### Geo-SMILE behavior
`hull/core/geosmile_hull_twobranch.py` implements the earlier Hull design:
- a **separate model per branch** (feature-only and coordinate-only)
- the train/validation/test split drawn from the **same RNG stream** as the
  perturbations
- a feature surrogate that is **not refitted** on train+validation
- per-row local effects with the **opposite sign**
- geo selection of 5-10 units, **fixed** rather than a share

### XWhy behavior
Not applicable.

### Why they do not align
The package reproduces the later, shared Chicago/Seattle design. Porting Hull
would change every published Hull number.

### Current solution
The Hull scripts keep running unchanged against their own module.
`geosmile.metrics.faithfulness_correlation` provides Hull's KG-SMILE faithfulness
for new work.

### Recommended future XWhy integration
Before a merge, either re-run Hull through the package and republish, or add a
`design="hull_2025"` option covering the four differences. The package itself
needs neither for integration.

### Compatibility impact
Low (for XWhy), High (for reproducing Hull numbers through the package)

---

## Mismatch: Case-study pipelines stay outside the package

### Geo-SMILE behavior
City loading (`city_data.py`), model selection (`models.py`,
`geosmile_modelselect.py`), ATT stability by boundary hold-out
(`geosmile_stability.py`) and the thesis figures remain in `chicago_seattle/`.
They now import the package as their core.

### XWhy behavior
XWhy keeps dataset-specific code in `examples/` and `datasets/`.

### Why they do not align
These scripts are research pipelines with fixed paths and thesis-specific output
names.

### Current solution
The package holds only the general method. The pipelines depend on it, and their
36 tests still pass.

### Recommended future XWhy integration
The boundary hold-out logic in `geosmile_stability.py` is general, and could become
`xwhy.metrics.att.boundary_stability` once it no longer depends on `CityData`.

### Compatibility impact
Low
