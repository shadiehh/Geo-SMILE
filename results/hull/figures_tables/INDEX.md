# Hull: publication figures and tables

Files live in [`case_studies/hull/outputs/`](../../../case_studies/hull/outputs) — see the
note in `../predictive_performance/INDEX.md`. The paper's own final figures (not Hull-specific
generation output, but the manuscript-ready images and cross-city tables actually printed) are
curated separately under
[`reproducibility/geosmile_methodology_paper/figures/hull/`](../../../reproducibility/geosmile_methodology_paper/figures/hull)
and `.../tables/`.

| Item | Content | Produced by |
|---|---|---|
| `figures/` | Every map/panel/report figure generator's raw output | `case_studies/hull/figures/*.py` |
| `xgboost_n4000_results/` (+ `.rar` backup) | The canonical N=4,000 run's full results and figure bundle | `case_studies/hull/figures/`, `core/` |
| `chapter4_area_data_design.tex`, `chapter4_v7_area_data_geo.tex`, `geosmile_hull_chapter4_updated.tex`, `geosmile_hull_workflow_figure.tex`, `hull_latex_rows.tex` | LaTeX snippets for the Hull Geo-design and area-data tables and workflow figure | `case_studies/hull/evaluation/`, `figures/` |
