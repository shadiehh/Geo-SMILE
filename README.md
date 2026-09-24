# Geo-SMILE

Code and results for **Geo-SMILE**, a spatially aware extension of SMILE (a
perturbation-based, model-agnostic explainer) that attributes a black-box model's
predictions to its features and to location. It is applied to three case studies:

| Folder | Case study | Unit | Target | Black box |
|---|---|---|---|---|
| [`chicago_seattle/`](chicago_seattle/) | Chicago ride-hailing | 795 census tracts | log1p(trip count) | XGBoost |
| [`chicago_seattle/`](chicago_seattle/) | Seattle (King County) house sales | 16,581 sales | log10 price | XGBoost |
| [`hull/`](hull/) | Hull next-month street crime | 168 LSOAs x month | crime count | 10 models in 3 families |

Each folder has its own README with setup, run order and an index of outputs.

## Two explanation branches

- **Feature branch:** masks non-spatial features and fits a kernel-weighted Ridge
  surrogate. Its coefficients are the feature attributions.
- **Geo branch:** masks location (one player per tract in Chicago, per KMeans group in
  Seattle, per LSOA in Hull). Its **signed** coefficient is each place's geo sensitivity.

## Evaluation metrics

Attributions are evaluated with five ATT metrics: fidelity, faithfulness, stability,
consistency and, where an expert reference exists (Hull), accuracy.

In Hull, **ATT Faithfulness** follows KG-SMILE (2025, Sec. 5.3). It is the Pearson
correlation, across all screened models, between predictive R^2 and attribution quality:
the overlap with the expert top-k, and ATT-AUC. See
[`hull/evaluation/faithfulness_accuracy_r2.py`](hull/evaluation/faithfulness_accuracy_r2.py).

## Environment

Python 3.13. Install the requirements of the folder you want to run:

```bash
pip install -r chicago_seattle/requirements.txt
pip install -r hull/requirements.txt
```
