# Changelog

## 0.1.0 (unreleased): first packaged release

The single-module research code (`chicago_seattle/geosmile.py`, `geosmile_eval.py`)
became the installable `geosmile` package, laid out like XWhy's `src/xwhy`.

- **The original API is unchanged.** `from geosmile import GeoSMILE, split_masks,
  GEO_SEL_FRAC, ...` works as before and gives bit-identical results; this is
  checked against a frozen copy in `tests/regression`.
- **New XWhy-style API:** `GeoSMILEExplainer(model, config=None, *,
  feature_columns, spatial_columns, ...)`, whose `explain(instance, branch=...)`
  returns a `GeoSMILEXWhyResult`. The column arguments are keyword-only, after
  `(model, config)`, as in XWhy's `TabularExplainer`.
- **Evaluation** (ATT accuracy, faithfulness, KG-SMILE `faithfulness_correlation`,
  stability, consistency, diagnostics, surrogate benchmark) is in
  `geosmile.evaluation`. It was briefly under `geosmile.metrics`, before the first
  review round; `geosmile.metrics` now holds only the fidelity metrics.
- **Stricter inputs:** these raise `GeoSMILE*Error` where the original silently
  produced meaningless output:
  - geo designs that mask every unit;
  - an invalid `k`;
  - contexts from another model, specification, baseline or set of rows;
  - NaN unit ids;
  - unknown player names;
  - overlapping or duplicated columns.
- **Other behaviour changes:**
  - Held-out fidelity R² is NaN, not 1.0, when the held-out responses are constant.
  - Integer coordinate columns are passed to the model as float, so they can take
    the median baseline.
