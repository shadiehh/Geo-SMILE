# Geo-SMILE

**Geo-SMILE** explains a black-box model's predictions with a spatial extension of
SMILE (Statistical Model-agnostic Interpretability with Local Explanations). It
attributes the model's behaviour to its **features** and to **location**, using two
branches that perturb different things:

| Branch | Players | A perturbation... | Response |
|---|---|---|---|
| Feature | non-spatial predictors | masks a random set of predictors to their baseline | Wasserstein-1 between original and perturbed predictions (all rows) |
| Geo | spatial units (tracts, LSOAs, KMeans groups) | moves 5-10% of the units to the baseline location | Wasserstein-1 over the moved units' rows |

In each branch a kernel-weighted Ridge surrogate is fitted on (mask → response).
Its coefficients are the attributions. The kernel (rbf / laplace / inverse) is
chosen by validation R², and fidelity is reported on a held-out split.

This repository contains the **`geosmile` package** (`src/geosmile`), which is
designed to fit into [XWhy](https://github.com/Dependable-Intelligent-Systems-Lab/xwhy),
and the three case studies that use it.

## Install

Python 3.12 or 3.13.

```bash
pip install -e .              # core: numpy, pandas, scipy, scikit-learn, pydantic, matplotlib
pip install -e ".[maps]"      # + geopandas and contextily for polygon maps and basemaps
pip install -e ".[dev]"       # + pytest, ruff, mypy
```

## Quick start

```python
from geosmile import GeoSMILEExplainer

explainer = GeoSMILEExplainer(
    model,                                   # fitted on feature + coordinate columns
    feature_columns=["income", "density"],
    spatial_columns=["easting", "northing"],
    spatial_unit_id="tract_id",              # one geo player per tract (None: per row)
    num_perturbations=4000,
    seed=42,
)
context = explainer.prepare(frame)           # predictions, baseline, units: computed once
feature = explainer.explain(context, branch="feature")
geo = explainer.explain(context, branch="geo")

feature.importance          # players ranked by |coefficient|
geo.importance              # units ranked by the SIGNED coefficient (see below)
feature.metrics             # XWhy RegressionMetricResult on the held-out split
feature.to_explanation()    # XWhy-style Explanation (values, feature_names, ...)
```

Code written for the original single-module API still works unchanged:

```python
from geosmile import GeoSMILE
explainer = GeoSMILE(X=X, y=y, feature_columns=..., spatial_columns=..., model=model)
result = explainer.explain_feature_branch(n_perturb=4000)
```

### Examples

| Script | Shows |
|---|---|
| [`examples/01_basic_explanation.py`](examples/01_basic_explanation.py) | Both branches on synthetic data |
| [`examples/02_geospatial_distances.py`](examples/02_geospatial_distances.py) | W1 response distance; coalition and coordinate-space locality distances |
| [`examples/03_spatial_neighbourhood.py`](examples/03_spatial_neighbourhood.py) | Spatial units, KMeans grouping, geo coalitions |
| [`examples/04_surrogate_explanation.py`](examples/04_surrogate_explanation.py) | Kernel selection, surrogate factory, surrogate-family benchmark |
| [`examples/05_map_visualisation.py`](examples/05_map_visualisation.py) | Signed and absolute geo maps, importance and fidelity plots |
| [`examples/06_chicago_end_to_end.py`](examples/06_chicago_end_to_end.py) | Real data: 795 Chicago tracts, XGBoost, faithfulness, tract map with basemap |

### Two things to know when reading results

- **Geo units are ranked by the signed coefficient.** The geo response is measured
  only on the moved units' rows. As a result, a large unit whose rows barely move
  gets a large *negative* coefficient. Ranking by |coef| would put those units
  first, and in both published case studies |coef| is uncorrelated with a unit's
  isolated effect.
- **Attributions are not causal effects.** They describe how the fitted model
  responds to perturbation.

## Package layout and its relationship to XWhy

`geosmile` follows XWhy's `src/xwhy` layout. The abstract bases have XWhy's names
and signatures (checked against XWhy's source in `tests/compat`).

| `geosmile` | XWhy counterpart | Relation |
|---|---|---|
| `core.explainer.BaseExplainer` | `xwhy.core.explainer.BaseExplainer` | same interface |
| `core.config.ExplainerConfig` → `GeoSMILEConfig` | `ExplainerConfig` → `TabularConfig` | same base fields; geospatial subclass |
| `core.result.BaseXWhyResult` → `GeoSMILEXWhyResult` | `BaseXWhyResult` → `TabularXWhyResult` | same fields and methods |
| `explainers.GeoSMILEExplainer` | `explainers.TabularExplainer` | same construction pattern; explains a dataset, not an instance |
| `surrogate.*` (base, types, factory, linear, tree) | `xwhy.surrogate.*` | same; Geo-SMILE uses `LIME_RIDGE` |
| `surrogate.KernelSelectingTrainer` | `SurrogateTrainer` | adapted: kernel chosen by validation, data-driven bandwidth |
| `distance.BaseDistance`, `DistanceType`, `calculate_distance` | `xwhy.distance.*` | same interface; exact W1 |
| `perturbation.BasePerturbation` → feature / spatial | `xwhy.perturbation.*` | same base; new strategies |
| `metrics.regression` | `xwhy.metrics.regression` | same fidelity container |
| `models.GeoModelAdapter` | `models.tabular.TabularModelAdapter` | adapted: passes DataFrames |
| `plots.Explanation`, `plots.plot_fidelity` | `xwhy.plots` | same fields and signature |
| `spatial`, `core.context`, `distance.coalition` / `locality`, `plots.maps`, `metrics.att` | none | new geospatial components |

The package does not depend on XWhy: XWhy imports torch, transformers and several
LLM SDKs at package import, which a tabular geospatial explainer does not need.
[`mismatch.md`](mismatch.md) lists every place where Geo-SMILE cannot currently
match XWhy, and what a merge would need. [`review_report.md`](review_report.md)
records the independent review of this refactor.

**What remains before integration.** The main pieces are:
- Make Geo-SMILE's kernel selection an option of XWhy's `SurrogateTrainer`.
- Replace XWhy's Wasserstein implementation with an exact one, or register Geo-SMILE's.
- Give XWhy a way to explain a dataset as well as a single instance.

The details are in `mismatch.md`.

## Tests

```bash
pytest                                   # package: unit, integration, compat, regression
pytest -m "not slow"                     # skip the real-data regression check
XWHY_SRC=/path/to/xwhy/src/xwhy pytest tests/compat   # compare signatures with XWhy
ruff check src tests examples && mypy    # XWhy's lint rules; strict typing
```

The regression tests keep a frozen copy of the pre-refactor implementation
(`tests/regression/reference`). They require the package to reproduce its masks,
responses, coefficients, kernel choice, fidelity, rankings and evaluation metrics
**exactly**, on synthetic data and on the Chicago data.

## Case studies

| Folder | Case study | Unit | Target | Black box |
|---|---|---|---|---|
| [`chicago_seattle/`](chicago_seattle/) | Chicago ride-hailing | 795 census tracts | log1p(trip count) | XGBoost |
| [`chicago_seattle/`](chicago_seattle/) | Seattle (King County) house sales | 16,581 sales | log10 price | XGBoost |
| [`hull/`](hull/) | Hull next-month street crime | 168 LSOAs x month | crime count | 10 models in 3 families |

The Chicago/Seattle pipeline imports this package as its core (`import geosmile`).
The Hull study predates the package and keeps its own implementation
(`hull/core/geosmile_hull_twobranch.py`). Its design differs in ways that change the
numbers, as `mismatch.md` explains. Each folder has its own README.

In Hull, **ATT Faithfulness** follows KG-SMILE (2025, Sec. 5.3). It is the Pearson
correlation, across the screened models, between predictive R² and attribution
quality. This is available as `geosmile.metrics.faithfulness_correlation`.
