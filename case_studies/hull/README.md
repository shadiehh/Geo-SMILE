# Hull: next-month crime prediction

Geo-SMILE applied to Police.uk street crime in Hull. The unit is the LSOA-month (168
LSOAs) and the target is next-month total crime. Ten black-box models are screened and the
explanations are evaluated against an expert reference. This folder holds the case study's
data, models and every script that produces a reported Hull number, figure or table — see
[`../../results/hull/`](../../results/hull) for where each script's output ends up, and
[`../../reproducibility/`](../../reproducibility) for which figure/table in the paper or the
thesis each one backs.

**Single command to reproduce every Hull experiment:** `bash run_all.sh` (from this folder).
It is long and computationally expensive (10-model screening, N=4,000 coalitions, 5-seed
consistency, directional stability) — see [`run_all.sh`](run_all.sh) for the full, commented
step list if you only want to rerun part of it.

| Branch | Model inputs | Attribution players |
|---|---|---|
| Feature | 30 non-spatial predictors (crime history, Census 2021, OpenStreetMap) | the 30 predictors (top 10 compared with the expert list) |
| Geo | LSOA easting and northing | one player per LSOA (168; top 20 compared with the expert list) |

**Model families screened:** boosting (xgboost, lightgbm, catboost), kernel (svr, gp), neural
(mlp, dl, ann, cnn, transformer).

## Setup

```bash
pip install -e "../..[validation]"      # from this folder; installs the geosmile package + Hull's extra deps
pip install -r requirements.txt
pytest ../../tests/case_studies/hull    # from the repository root: pytest tests/case_studies/hull
```

## Layout

| Folder | Contents |
|---|---|
| `core/` | Hull two-branch implementation (`geosmile_hull_twobranch.py`), the ten-model factory, LSOA boundaries and neighbours (`hull_boundaries.py`, `hull_boundary_neighbors.py`), covariate download, area-data helpers (`geo_area_data.py`), expert-reference alignment |
| `experiments/` | Perturbation-count sweep (`eval_by_n_perturb.py`), per-model runs (`eval_by_model.py`), surrogate and response-metric comparisons, location ablations, coordinate-design and random-donor checks (`geo_random_donor_eval.py` builds the Hull context used by the Paper 1 scripts), bootstrap analyses |
| `evaluation/` | The five ATT metrics for all models (`verify_metrics_all_models.py`), accuracy sweep, ATT faithfulness (`faithfulness_accuracy_r2.py`), stability (`compute_att_stability.py`), expert-region accuracy, summary tables |
| `figures/` | Maps, panels, stability schematics and report assembly |
| `data/` | LSOA 2021 boundaries, Census 2021 cache, static covariates, neighbour covariates |
| `outputs/` | Result tables and figures written by the scripts above (browsable by analytical category via [`../../results/hull/`](../../results/hull)) |
| `hull_*.py`, `_paths.py`, `_tpaths.py` | The protocol-driven primary pipeline (core runs, stability, accuracy, budget sweep, maps) — shared with Chicago and Seattle's equivalent scripts in [`../_shared/`](../_shared) |

The Hull stakeholder dashboard (Streamlit app + LLM narration) is intentionally **not** in
this repository — it is excluded by design (this is a research-methods repository, not an
application) and lives separately. It still runs from the `main` branch's `hull/dashboard/`
until its independent migration is complete; nothing here affects that.
| `Police.uk.zip` | Humberside Police street-crime download (input) |
| `*.xlsx` | Expert annotations and the expert top-20 reference |

Scripts in the role folders put all the role folders on `sys.path` themselves, so they
import each other by name. Run them as `python <folder>/<script>.py` from this folder.

## ATT faithfulness

Faithfulness follows KG-SMILE (2025, Sec. 5.3): the Pearson correlation, across models,
between an external measure of model competence and attribution quality.

- x = predictive R² (test)
- y = ATT accuracy (overlap with the expert top-k) and, as in KG-SMILE, ATT-AUC

`evaluation/faithfulness_accuracy_r2.py` writes `outputs/faithfulness_accuracy_r2/`.
`evaluation/build_all_5_metrics_summary_v2.py` writes `outputs/all_5_metrics_summary_v2.csv`,
the consolidated five-metric table.

## Run order

```bash
python core/geosmile_hull_twobranch.py --police-data Police.uk.zip --output outputs
python experiments/eval_by_model.py
python evaluation/accuracy_faithfulness_nsweep.py
python evaluation/verify_metrics_all_models.py
python evaluation/compute_att_stability.py
python evaluation/build_all_5_metrics_summary.py
python evaluation/faithfulness_accuracy_r2.py
python evaluation/build_all_5_metrics_summary_v2.py
```

## Geo design: one model, random-donor relocation

The Hull Geo branch uses the same design as Seattle and Chicago: one XGBoost model on the
30 predictors plus the British National Grid centroid easting/northing. A selected LSOA's
test-period rows are relocated to a random other Hull LSOA's centroid, and the response is
the expected prediction. Design checks:

```bash
python experiments/geo_coordinate_design_check.py      # median-point relocation
python experiments/geo_coordinate_reference_check.py   # sensitivity to the reference point
python experiments/geo_random_donor_check.py           # random donors vs median point
python experiments/geo_random_donor_ksweep.py          # donor count K in {5, 10, 20, 50}
python experiments/hull_aligned_design_eval.py         # Feature branch and predictive models
python experiments/geo_random_donor_eval.py            # random-donor Geo branch, N sweep 1,000-10,000
python experiments/hull_per_player_response.py
```

This is also the design `geosmile`'s Geo branch implements generically for any dataset
(`geosmile run ... --groups <k>`): relocate a selected player's rows to a randomly drawn
donor, same as here.

## Data

Police.uk data comes from <https://data.police.uk/data/> (Humberside Police, crime data
only). Its coordinates are anonymised, so the pipeline aggregates them to LSOA-month and
never treats them as exact offence locations. Overall IMD and its crime domain are not
used, because they leak crime information.

`.env.example` is kept for the (separately maintained) dashboard's LLM API keys; nothing in
this folder's own pipeline needs it.
