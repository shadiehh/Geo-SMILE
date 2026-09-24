# Validation: Hull re-run through the `geosmile` package

How much would Hull's final Chapter 4 results change if Hull used the package?
`compare_hull_package.py` answers this without modifying `hull/`: it imports Hull's own
functions and data, and writes only to this folder.

All three versions share Hull's data (`hull/outputs/hull_lsoa_month_panel_with_covariates.csv`),
temporal split, train-median baseline, test-month reference rows (672 rows, 168 LSOAs), expert
references (Feature top 10, Geo top 20) and seed 42.

| Version | What it is |
|---|---|
| **A** | Final Hull Chapter 4 implementation (`hull/core/geosmile_hull_twobranch.py`), with two XGBoost models: features only and coordinates only |
| **B** | Package (`GeoSMILEExplainer`) with the same two models and Hull's fixed 5–10 LSOA geo selection. Isolates the package's surrogate split and train+validation refit |
| **C** | Package with one unified XGBoost on features plus coordinates, and the default geo selection (5–10% of units, i.e. 8–17 LSOAs) |

## Reproduce

From the repository root, with the package installed (`pip install -e .`):

```bash
py -3.13 validation/hull_package_rerun/compare_hull_package.py --feat-n 4000 --geo-n 4000
py -3.13 validation/hull_package_rerun/compare_hull_package.py --feat-n 1024 --geo-n 4000
```

Each run writes `n<feat>_<geo>/`:
- `comparison_summary.csv`
- `feature_coefficients_A_B_C.csv`
- `geo_coefficients_A_B_C.csv`
- `model_r2.json`

**Checks performed:**
- The N = 4,000 / 4,000 run was repeated inside this repository and reproduced these
  files byte-for-byte.
- Version A equals the committed Chapter 4 outputs (`hull/outputs/eval_by_n_perturb/n_4000/`)
  exactly: every feature and geo coefficient, with a maximum difference of 0.0.

## Results (Feature N = 4,000, Geo N = 4,000)

| | A: Chapter 4 | B: package, two models | C: package, unified model |
|---|---|---|---|
| Feature: rank correlation with A | 1.00 | 0.93 | 0.79 |
| Feature: top 10 same as A | 10/10 | 10/10 | 8/10 |
| Feature: expert overlap (top 10) | 6/10 | 6/10 | 8/10 |
| Feature: fidelity R² | 0.976 | 0.977 | 0.977 |
| Geo: rank correlation with A | 1.00 | 0.994 | −0.17 |
| Geo: top 20 same as A | 20/20 | 18/20 | 3/20 |
| Geo: expert overlap (top 20, by \|coef\| as in Chapter 4) | 15/20 | 15/20 | 4/20 |
| Geo: fidelity R² | 0.939 | 0.948 | 0.900 |

- **B vs A:** the package's own implementation changes almost nothing. The top 10 is
  identical, expert overlaps are unchanged, and the geo ranking correlates at 0.994.
- **C vs A:** one unified model changes the feature branch moderately (expert overlap
  6/10 → 8/10) and the geo branch completely. The unified XGBoost barely uses coordinates
  (about 2% of gain; best coordinate ranked 18th of 32), so geo responses are about 40×
  smaller. The geo branch then measures residual location effects after crime history,
  not where crime levels are.
- **Feature N = 1,024 (`n1024_4000/`):** the same picture. B has rank correlation 0.95
  and 10/10 top 10; C has 0.87, 8/10 and 7/10.

The full discussion is in [`docs/xwhy_refactor_report.md`](../../docs/xwhy_refactor_report.md),
section 6.
