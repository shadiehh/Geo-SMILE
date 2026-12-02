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
fitted model responds to the specified perturbations, not a causal effect of location.

## Paper

[**Geo-SMILE: Statistical Model-Agnostic Interpretability with Local Explanations for
Geospatial Machine Learning**](https://arxiv.org/abs/2611.31731) — Shadieh Mohammadi, Koorosh
Aslansefat. arXiv:2611.31731 [cs.LG], 2026.

A stakeholder-facing dashboard built on the Hull case study is maintained independently at
[`Geo-SMILE-Dashboard-HULL-Crime-prediction`](https://github.com/shadiehh/Geo-SMILE-Dashboard-HULL-Crime-prediction)
([live app](https://geo-smile-stakeholder-decision-support.streamlit.app/)).

## Comparative study: GeoSMILE vs. GeoShapley

A separate, second paper compares GeoSMILE's two location channels against GeoShapley's joint
location player (Li, 2024) across all three case studies -- location and feature attribution,
spatial/ranking agreement, feature-location interactions, stability and sensitivity. This is a
distinct study from the methodology paper above, not a revision of it: see
[`geosmile_vs_geoshapley/`](geosmile_vs_geoshapley/) for the code (which reuses this repository's
own `geosmile`/`case_studies/` directly rather than a separate copy), vendored results and the
comparison's own README.

## Methodological framework

Feature and Geo perturbations, SMILE-style Wasserstein-1 locality weighting, the weighted
Ridge surrogate and GeoSensitivity's keep-orientation sign, plus the four-property ATT
evaluation framework (fidelity, stability, consistency, accuracy), are defined precisely in
[`docs/METHOD.md`](docs/METHOD.md).

## Installation

Python 3.12 or 3.13.

```bash
pip install -e ".[validation,dev]"
```

## Run Geo-SMILE on your own data

```bash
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

## Case studies

| Case | Outcome | Feature players | Geo players | Code | Results |
|---|---|---|---|---|---|
| Hull | next-month crime count | 30 predictors | 168 LSOAs | [`case_studies/hull/`](case_studies/hull) | [`results/hull/`](results/hull) |
| Seattle | log sale price | 8 predictors | 100 k-means groups | [`case_studies/seattle/`](case_studies/seattle) | [`results/seattle/`](results/seattle) |
| Chicago | log ride-hailing demand | 9 predictors | 160 k-means groups | [`case_studies/chicago/`](case_studies/chicago) | [`results/chicago/`](results/chicago) |

Each case study's `README.md` has its dataset, configuration and exact setup; `run_all.sh`
reproduces every experiment for that city in one command.

## Execution commands

```bash
pip install -e ".[validation,dev]"
bash case_studies/hull/run_all.sh        # or seattle/, chicago/
pytest tests
ruff check geosmile tests examples && ruff format --check geosmile tests examples
mypy
```

## Results and visualisations

[`results/<city>/`](results) organises each city's outputs by category: predictive
performance, global feature attribution, local attribution maps for every feature, signed and
absolute GeoSensitivity maps, evaluation metrics, stability/sensitivity analyses and
comparative experiments. [`reproducibility/geosmile_methodology_paper/`](reproducibility/geosmile_methodology_paper)
links every figure and table in the paper to the script, configuration and output that
produced it, with a verification status; see [`docs/STATUS.md`](docs/STATUS.md) for how
execution status was checked. [`docs/REPO_MAP.md`](docs/REPO_MAP.md) explains the full
repository layout.

## Repository layout

```
geosmile/            the canonical method package and the `geosmile` command (see geosmile/cli.py)
case_studies/        Hull, Chicago, Seattle and their shared driver code
results/             results organised by city and analytical category
reproducibility/     manifest linking every paper figure, table and experiment to its code
geosmile_vs_geoshapley/  Paper 2: GeoSMILE vs. GeoShapley across Hull/Chicago/Seattle (reuses geosmile/case_studies/)
examples/            runnable tutorials against the package API
tests/               every test: the package's own, plus every case study's
docs/                method write-up, repository map, execution/verification status
mismatch.md          where the package cannot yet match XWhy's interfaces
```

## Package relationship to XWhy

`geosmile` follows XWhy's `src/xwhy` layout, with the same abstract-base names and signatures
where the two packages overlap (checked against XWhy's source by `tests/compat`, which needs
`XWHY_SRC` pointing at an XWhy checkout). The package does not depend on XWhy.
[`mismatch.md`](mismatch.md) lists every place where Geo-SMILE cannot currently match XWhy and
what a merge would need.

## Citation

```bibtex
@misc{mohammadi2026geosmile,
  title         = {Geo-SMILE: Statistical Model-Agnostic Interpretability with Local
                   Explanations for Geospatial Machine Learning},
  author        = {Mohammadi, Shadieh and Aslansefat, Koorosh},
  year          = {2026},
  eprint        = {2611.31731},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.31731}
}
```

See [`CITATION.cff`](CITATION.cff) for the machine-readable form.

## Licence

MIT; see [`LICENSE`](LICENSE). The vendored third-party GeoShapley explainer
(`case_studies/_shared/vendor/geoshapley_2024.py`, Li 2024) is not covered by this licence —
see its own file header.
