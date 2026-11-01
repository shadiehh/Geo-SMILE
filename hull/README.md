# Geo-SMILE: Hull next-month crime prediction

Geo-SMILE applied to Police.uk street crime in Hull. The unit is LSOA-month (168 LSOAs)
and the target is next-month total crime. The study screens 10 black-box models in
three families and evaluates their explanations against an expert reference.

| Branch | Model inputs | Attribution players |
|---|---|---|
| Feature | 30 non-spatial variables (crime history, Census 2021, OSM) | the 30 variables (top-10 compared with the expert list) |
| Geo | LSOA easting and northing | one player per LSOA (168; top-20 compared with the expert list) |

**Model families:** boosting (xgboost, lightgbm, catboost), kernel (svr, gp), neural
(mlp, dl, ann, cnn, transformer).

## Setup

Run everything from this `hull/` folder:

```bash
pip install -r requirements.txt
pytest tests
```

The test suite gives 157 passed and 10 failed. The 10 failures are assertions written
against earlier outputs (dashboard data, diagnostics, evidence and prompt tests, and
`hull_eval_v3`). They fail the same way in the original, pre-reorganisation working folder.

## Layout

| Folder | Contents |
|---|---|
| `core/` | Geo-SMILE for Hull (`geosmile_hull_twobranch.py`), the model factory (10 models), LSOA boundaries and neighbours, covariate download, the expert reference (`hull_expert_topk.py`, `hull_expert_alignment.py`) and the metric implementations (`hull_dehghani_eval.py`) |
| `experiments/` | Perturbation-count sweep (`eval_by_n_perturb.py`), per-model runs (`eval_by_model.py`), surrogate and response-metric comparisons, combined-model and bootstrap studies |
| `evaluation/` | The five ATT metrics for all models (`verify_metrics_all_models.py`), accuracy sweep (`accuracy_faithfulness_nsweep.py`), **ATT Faithfulness** (`faithfulness_accuracy_r2.py`), ATT stability (`compute_att_stability.py`), consolidated tables |
| `figures/` | Thesis maps, panels, stability schematics, report assembly |
| `dashboard/`, `llm/`, `streamlit_app.py` | Stakeholder dashboard (`streamlit run streamlit_app.py`) |
| `legacy/` | The earlier three-branch design (`geosmile_hull.py`, `run_pipeline.py`, Feature-A/B figures), compatibility shims and superseded sweeps. Kept for provenance only; not used by current results |
| `data/` | LSOA 2021 boundaries, Census 2021 cache, static covariates, neighbour covariates |
| `outputs/` | Every result table and figure |
| `Police.uk.zip` | Humberside Police street-crime download (input) |
| `*.xlsx` | Expert annotations and the expert top-20 reference |

Scripts in the role folders put all the role folders on `sys.path` themselves, so they
import each other by name. Run them as `py -3.13 <folder>/<script>.py`.

## ATT Faithfulness

Faithfulness follows the definition in KG-SMILE (2025, Sec. 5.3): the **Pearson
correlation, across models, between an external measure of model competence and
attribution quality**. Here:

- x = predictive R^2 (test)
- y = ATT accuracy (overlap with the expert top-k) and, as in KG-SMILE, ATT-AUC

The run uses N = 4,000 perturbations. The Feature branch uses its nearest sweep run,
N = 4,096. A strong positive r means attribution quality tracks model competence.

| Branch | Models | r(R^2, overlap) | p | r(R^2, ATT-AUC) | p |
|---|---|---|---|---|---|
| Feature | 10 | -0.12 | 0.74 | +0.10 | 0.79 |
| Geo | 9 | +0.12 | 0.77 | +0.25 | 0.52 |

- cnn has no Geo attribution run, so the Geo branch has 9 models.
- The svr Geo score comes from its only run, at N = 2,000.
- Outputs are in `outputs/faithfulness_accuracy_r2/` (tables, per-family and per-N
  robustness, scatter plot).
- `evaluation/build_all_5_metrics_summary_v2.py` writes `outputs/all_5_metrics_summary_v2.csv`,
  the consolidated five-metric table using this definition. It replaces the per-model
  intervention faithfulness (top-k minus random) in `all_5_metrics_summary.csv`.

## Run order (current design)

```bash
py -3.13 core/geosmile_hull_twobranch.py --police-data Police.uk.zip --output outputs
py -3.13 experiments/eval_by_model.py
py -3.13 evaluation/accuracy_faithfulness_nsweep.py
py -3.13 evaluation/verify_metrics_all_models.py
py -3.13 evaluation/compute_att_stability.py
py -3.13 evaluation/build_all_5_metrics_summary.py
py -3.13 evaluation/faithfulness_accuracy_r2.py
py -3.13 evaluation/build_all_5_metrics_summary_v2.py
```

## Geo design: aligned model and random-donor operator

The published Hull Geo branch uses the same design as Seattle and Chicago: one XGBoost
model on the 30 predictors plus the BNG centroid easting/northing. A masked LSOA's
test-period rows are relocated, and LSOAs are ranked by the signed coefficient. The
relocation target is a **random other Hull LSOA's centroid**, averaged over K = 50 donor
draws, because the training-median point failed both operator checks.

```bash
# design checks (publish nothing)
py -3.13 experiments/geo_coordinate_design_check.py      # median-point relocation
py -3.13 experiments/geo_coordinate_reference_check.py   # sensitivity to the reference point
py -3.13 experiments/geo_random_donor_check.py           # random donors vs median point
py -3.13 experiments/geo_random_donor_ksweep.py          # donor count K in {5, 10, 20, 50}
# aligned design: Feature branch and predictive models
py -3.13 experiments/hull_aligned_design_eval.py         # -> outputs/geo_aligned_design/
py -3.13 evaluation/make_chapter4_tables_aligned.py
# random-donor Geo branch (published), N sweep 1,000-10,000
py -3.13 experiments/geo_random_donor_eval.py            # -> outputs/geo_random_donor_eval/, geo_random_donor_design/
py -3.13 experiments/hull_per_player_response.py         # single-unit shift vs pooled W1
py -3.13 figures/plot_random_donor_chapter4_figures.py
py -3.13 evaluation/make_random_donor_report_data.py
node figures/build_random_donor_report.js                # Word report
py -3.13 figures/build_random_donor_dashboard_files.py   # files the dashboard reads
```

`outputs/hull_geo_design_review/` collects the design checks in review order
(`evaluation/build_geo_design_review.py`). The superseded area-data Geo design
(`core/geo_area_data.py`, `experiments/hull_geo_area_data_*.py`, `figures/plot_geo_area_data_*.py`)
and its outputs (`outputs/geo_area_data_*`) are kept for provenance.

## Data

Police.uk data comes from <https://data.police.uk/data/> (Humberside Police, crime data
only). Its coordinates are anonymised, so the pipeline aggregates them to LSOA-month and
never treats them as exact offence locations. Overall IMD and its crime domain are not
used, because they leak crime information.

For the dashboard's LLM explanations, copy `.env.example` to `.env` and add
`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`. `.env` is git-ignored.
