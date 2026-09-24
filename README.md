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

A prepared context belongs to the explainer (model and column specification)
that built it; passing it to another explainer raises instead of mixing two
models' predictions. Evaluation lives in `geosmile.evaluation` (ATT accuracy,
faithfulness, stability, consistency, the KG-SMILE `faithfulness_correlation`,
and the design diagnostics).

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
| [`examples/05_map_visualisation.py`](examples/05_map_visualisation.py) | Signed geo map (plus a magnitude-only companion), importance and fidelity plots |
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
| `core.BaseExplainer` | `core.explainer.BaseExplainer` | same interface (signature checked) |
| `core.ExplainerConfig` → `GeoSMILEConfig` | `ExplainerConfig` → `TabularConfig` | base fields, defaults and constraints identical; subclass restricts `surrogate_type` to weighted linear types |
| `core.BaseXWhyResult` → `GeoSMILEXWhyResult` | `BaseXWhyResult` → `TabularXWhyResult` | same fields and methods (`to_explanation`, `to_shap`, `plot`, `feature_list`); `raw_data` keys row-aligned over the held-out split; `data` is `None` |
| `explainers.GeoSMILEExplainer` | `explainers.TabularExplainer` | same `(model, config, ...)` pattern and tolerant `explain(**kwargs)`; explains a dataset, one branch per call, so not a drop-in instance explainer |
| `surrogate.*` (base, types, factory, linear, tree) | `xwhy.surrogate.*` | same signatures and builders; `XGBOOST` omitted; `GLM_*` rejected (unweighted in XWhy) |
| `surrogate.KernelSelectingTrainer` | `SurrogateTrainer` | adapted: kernel chosen on validation, data-driven bandwidth, held-out fidelity |
| `distance.BaseDistance`, `DistanceType`, `calculate_distance` | `xwhy.distance.*` | same signatures and properties; `WassersteinDistance` is exact W1 (XWhy's loop drops the last interval) |
| `perturbation.BasePerturbation` → feature / spatial | `xwhy.perturbation.*` | same base; geo masks use 1 = masked (XWhy: 1 = keep) |
| `metrics.regression` | `xwhy.metrics.regression` | same fidelity container and calculator |
| `models.GeoModelAdapter` | `models.tabular.TabularModelAdapter` | adapted: passes DataFrames, no torch |
| `explanation.Explanation`, `plots.plot_fidelity` | `xwhy.plots` | same fields, slicing, reductions and signature |
| `spatial`, `core.GeoContext`, `distance.coalition` / `locality`, `plots.maps`, `evaluation` | none (closest: `PointCloudExplainer`'s clustering) | new geospatial components |

The package does not depend on XWhy: XWhy imports torch, transformers and several
LLM SDKs at package import, which a tabular geospatial explainer does not need.
[`mismatch.md`](mismatch.md) lists every place where Geo-SMILE cannot currently
match XWhy, and what a merge would need. [`review_report.md`](review_report.md)
records the independent review of this refactor. [`docs/xwhy_refactor_report.md`](docs/xwhy_refactor_report.md)
summarises the whole refactor, from starting point to final state.

**What remains before integration.** The main pieces are:
- Make Geo-SMILE's kernel selection an option of XWhy's `SurrogateTrainer`.
- Replace XWhy's Wasserstein implementation with an exact one, or register Geo-SMILE's.
- Give XWhy a way to explain a dataset as well as a single instance.

The details are in `mismatch.md`.

## Tests

```bash
pytest                                   # package: unit, integration, compat, regression
pytest -m "not slow"                     # skip the real-data regression check
# CI (.github/workflows/ci.yml) runs lint, mypy and tests on 3.12/3.13, Linux + Windows
XWHY_SRC=/path/to/xwhy/src/xwhy pytest tests/compat   # compare signatures with XWhy
ruff check src tests examples && mypy    # XWhy's lint rules; strict typing
```

The regression tests keep a frozen copy of the pre-refactor implementation
(`tests/regression/reference`) and require the package to reproduce it **exactly**:
both branches (per unit and per row, with non-default seeds, `min_sel`/`max_sel`
overrides, Feature-B player groups and a nine-feature pool), local effects,
faithfulness, accuracy, stability against a modified dataset, consistency, and the
evaluation suite, on synthetic data. On the Chicago data the two branches are
checked. Deliberate behaviour changes affect only inputs the original accepted
silently and got wrong (see `review_report.md`).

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

Re-running Hull's final Chapter 4 analysis through the package with Hull's two-model
design leaves the results essentially unchanged: the same top-10 features, the same
expert overlaps (6/10, 15/20) and a geo rank correlation of 0.994. A unified model
changes the geo branch completely. See
[`validation/hull_package_rerun/`](validation/hull_package_rerun/).

In Hull, **ATT Faithfulness** follows KG-SMILE (2025, Sec. 5.3). It is the Pearson
correlation, across the screened models, between predictive R² and attribution
quality. This is available as `geosmile.metrics.faithfulness_correlation`.

## Licence and data

The code is released under the MIT licence ([`LICENSE`](LICENSE)). The case-study
data are third-party and keep their own terms:

- **Chicago:** Li (2022) ride-hailing tracts, from `Ziqi-Li/SHAP_spatial_data_paper`.
- **Seattle:** Li (2024) King County sales, from `Ziqi-Li/geoshapley`, derived from
  King County public records.
- **Hull:** Police.uk street-crime data (Open Government Licence v3.0), with
  Census 2021 and OSM covariates (OGL / ODbL).

Cite the original sources when using them.
