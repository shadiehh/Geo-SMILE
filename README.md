# Geo-SMILE

Geo-SMILE explains a fitted geospatial predictor with two separate perturbation experiments
built on SMILE's perturb–predict–distance–weight–fit principle:

* a **Feature branch**, which masks substantive predictors to their median while the
  coordinates stay fixed, and
* a **Geo branch**, which relocates selected geographic players to randomly drawn donor
  locations while the predictors stay fixed.

Each branch fits a weighted linear surrogate whose coefficients are the explanation: Feature
coefficients for the predictors, and **GeoSensitivity** for the geographic players. The two
branches are reported side by side and are never added — the coefficients describe how the
fitted model responds to the specified perturbations, not a causal effect of location. The
method, its evaluation framework and the three case studies are described in full in
[`docs/METHOD.md`](docs/METHOD.md).

This is a research-methods repository: the `geosmile` package, the code and data behind the
three case studies, and the reproducibility manifests for the accompanying thesis and paper.
It does not contain application or dashboard code — see
[`docs/REPO_MAP.md`](docs/REPO_MAP.md).

## Run Geo-SMILE on your own data

```bash
pip install -e ".[validation]"
geosmile run data.csv --target price --coords easting northing --out my_run
```

The input is a table (CSV, Parquet, or a GeoJSON / GeoPackage / Shapefile, whose centroids
become the coordinates) with a numeric target, two coordinate columns and numeric predictors.
`geosmile run` fits a black box (XGBoost by default) and explains it along both branches (one
Feature player per predictor; one Geo player per spatial unit, either your `--unit-id` column
or `--groups` k-means groups), writing `feature_global.csv`, `feature_local.csv`,
`geosensitivity.csv`, `metrics.json` and a `maps/` folder. ATT metrics switch on with flags:
`--seeds`, `--stability`, `--reference-features`/`--reference-units`, `--budget`. See
`geosmile run --help`, or the Python API directly:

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
context = explainer.prepare(frame)
feature = explainer.explain(context, branch="feature")
geo = explainer.explain(context, branch="geo")      # GeoSensitivity = -geo.coefficients
```

`geosmile.evaluation` holds the ATT accuracy/stability/consistency/diagnostic functions. See
[`examples/`](examples) for six runnable scripts (`01`–`04` use synthetic data and run in
seconds; `05` draws maps; `06` is the Chicago case end to end).

## Repository layout

```
geosmile/            the canonical method package and the `geosmile` command (see geosmile/cli.py)
case_studies/        Hull, Chicago, Seattle and their shared driver code — see case_studies/*/README.md
                      for setup and the single `run_all.sh` that reproduces each city's experiments
results/             results organised by city and analytical category (results/README.md)
reproducibility/     manifests linking every paper/thesis figure, table and experiment to its code
geosmile_vs_geoshapley/  reserved for a future consolidated comparison (currently empty)
examples/            runnable tutorials against the package API
tests/               every test: the package's own, plus every case study's
docs/                method write-up, repository map, execution/verification status
mismatch.md          where the package cannot yet match XWhy's interfaces
```

## Case studies at a glance

| Case | Feature players | Geo players | Code | Results |
|---|---|---|---|---|
| Hull, next-month crime | 30 predictors | 168 LSOAs | [`case_studies/hull/`](case_studies/hull) | [`results/hull/`](results/hull) |
| Seattle, house prices | 8 predictors | 100 k-means groups | [`case_studies/seattle/`](case_studies/seattle) | [`results/seattle/`](results/seattle) |
| Chicago, ride-hailing demand | 9 predictors | 160 k-means groups | [`case_studies/chicago/`](case_studies/chicago) | [`results/chicago/`](results/chicago) |

Each case study's `README.md` has its exact setup and run commands, and a single `run_all.sh`
that reproduces every experiment for that city.

## Reproducibility

[`reproducibility/geosmile_methodology_paper/`](reproducibility/geosmile_methodology_paper)
and [`reproducibility/thesis/`](reproducibility/thesis) each hold a `MANIFEST.md` and a
machine-readable `manifest.csv` linking every reported figure, table and experiment to its
script, config and output file, with a verification status and date. Known gaps (where no
script producing a specific reported number was found) are flagged there explicitly rather
than guessed at. See [`docs/STATUS.md`](docs/STATUS.md) for how every computationally
expensive script's output was checked for being current.

## Install and test

Python 3.12 or 3.13.

```bash
pip install -e ".[validation,dev]"
pytest tests
ruff check geosmile tests examples && ruff format --check geosmile tests examples
mypy
```

## Package relationship to XWhy

`geosmile` follows XWhy's `src/xwhy` layout, with the same abstract-base names and signatures
where the two packages overlap (checked against XWhy's source by `tests/compat`, which needs
`XWHY_SRC` pointing at an XWhy checkout). The package does not depend on XWhy.
[`mismatch.md`](mismatch.md) lists every place where Geo-SMILE cannot currently match XWhy and
what a merge would need.

## Licence

MIT; see [`LICENSE`](LICENSE). The vendored third-party GeoShapley explainer
(`case_studies/_shared/vendor/geoshapley_2024.py`, Li 2024) is not covered by this licence —
see its own file header.
