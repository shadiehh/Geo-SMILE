# Hull: next-month crime prediction

Geo-SMILE applied to Police.uk street crime in Hull. The unit is the LSOA-month (168
LSOAs) and the target is next-month total crime. Ten black-box models are screened and the
explanations are evaluated against an expert reference. The Paper 1 runs, tables and
figures for Hull are in [`../paper1`](../paper1); this folder holds the data, models and
the Hull-specific modules those scripts import.

| Branch | Model inputs | Attribution players |
|---|---|---|
| Feature | 30 non-spatial predictors (crime history, Census 2021, OpenStreetMap) | the 30 predictors (top 10 compared with the expert list) |
| Geo | LSOA easting and northing | one player per LSOA (168; top 20 compared with the expert list) |

**Model families screened:** boosting (xgboost, lightgbm, catboost), kernel (svr, gp), neural
(mlp, dl, ann, cnn, transformer).

## Setup

```bash
pip install -r requirements.txt
pytest tests          # run from this folder
```

Ten tests currently fail: they are in `test_dashboard_data.py`, `test_dashboard_diagnostics.py`,
`test_dashboard_evidence.py`, `test_dashboard_llm.py`, `test_dashboard_stakeholder_figures.py`
and `test_eval_v3.py`, and assert on result tables and reference lists stored in `outputs/`.
The other 157 pass.

## Layout

| Folder | Contents |
|---|---|
| `core/` | Hull two-branch implementation (`geosmile_hull_twobranch.py`), the ten-model factory, LSOA boundaries and neighbours (`hull_boundaries.py`, `hull_boundary_neighbors.py`), covariate download, area-data helpers (`geo_area_data.py`), expert-reference alignment |
| `experiments/` | Perturbation-count sweep (`eval_by_n_perturb.py`), per-model runs (`eval_by_model.py`), surrogate and response-metric comparisons, location ablations, coordinate-design and random-donor checks (`geo_random_donor_eval.py` builds the Hull context used by the Paper 1 scripts), bootstrap analyses |
| `evaluation/` | The five ATT metrics for all models (`verify_metrics_all_models.py`), accuracy sweep, ATT faithfulness (`faithfulness_accuracy_r2.py`), stability (`compute_att_stability.py`), expert-region accuracy, summary tables |
| `figures/` | Maps, panels, stability schematics and report assembly |
| `dashboard/`, `llm/`, `streamlit_app.py` | Stakeholder dashboard (`streamlit run streamlit_app.py`) |
| `data/` | LSOA 2021 boundaries, Census 2021 cache, static covariates, neighbour covariates |
| `outputs/` | Result tables and figures written by the scripts above |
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
python figures/build_random_donor_dashboard_files.py   # files the dashboard reads
```

## Data

Police.uk data comes from <https://data.police.uk/data/> (Humberside Police, crime data
only). Its coordinates are anonymised, so the pipeline aggregates them to LSOA-month and
never treats them as exact offence locations. Overall IMD and its crime domain are not
used, because they leak crime information.

For the dashboard's LLM explanations, copy `.env.example` to `.env` and add
`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`. `.env` is git-ignored.
