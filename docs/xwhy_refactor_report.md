# Geo-SMILE → XWhy-aligned package: work report

**Date:** 24 September 2026
**Repository:** [shadiehh/Geo-SMILE](https://github.com/shadiehh/Geo-SMILE) (private). The refactor
was merged into `main` via [PR #1](https://github.com/shadiehh/Geo-SMILE/pull/1) (merge commit
`22e1be5`); this report and the Hull validation record followed in commit `c25969c`
**Reference:** XWhy, [Dependable-Intelligent-Systems-Lab/xwhy](https://github.com/Dependable-Intelligent-Systems-Lab/xwhy)
at commit `bdb55022c413513466d57ae1142bb8af3d04c989`

This report covers the task set by the master prompt: refactor Geo-SMILE into a
clean, tested package that is architecturally compatible with XWhy, without merging
it into XWhy. It records the starting point, what was done, the results at each
stage, and the final state. Details are in the linked files; this is the summary.

---

## 1. Starting point

- **Code:** Geo-SMILE was research code, not a package.
  - The Chicago/Seattle core was one module, `chicago_seattle/geosmile.py`, plus an
    evaluation module, `geosmile_eval.py`, imported by about 40 case-study scripts.
  - Hull had its own, older copy of the method (`hull/core/geosmile_hull_twobranch.py`).
- **Tests:** 36 case-study tests (Chicago/Seattle). There were no package tests, no
  CI, no licence and no installable package.
- **XWhy:** the authoritative repository was identified and verified: the lab that
  published SMILE, maintained by Koorosh Aslansefat (co-author of KG-SMILE), with a
  `src/xwhy` package, pyproject metadata and tests. A personal fork two commits
  behind was ruled out.
- **Tooling:** GitHub CLI was installed and later authenticated by the owner; git
  already had push access.

## 2. What was done

### 2.1 Architecture analysis

Every Geo-SMILE component was classified and matched to XWhy's equivalent.

| Decision | Geo-SMILE components |
|---|---|
| **Reuse / mirror** | Explainer base class, config base, result container, `Explanation`, surrogate base / factory / linear / tree (Geo-SMILE's surrogate is XWhy's own `LIME_RIDGE` builder), distance base and enum, perturbation base, fidelity metrics |
| **Adapt** | Tabular explainer → `GeoSMILEExplainer`; `SurrogateTrainer` → `KernelSelectingTrainer`; `TabularModelAdapter` → `GeoModelAdapter` (keeps DataFrames); `WassersteinDistance` (exact, via SciPy) |
| **New geospatial components** | Spatial units and KMeans grouping; `GeoContext` (the prepared dataset); coalition and coordinate locality distances; maps with a basemap and CRS check; ATT evaluation, including the KG-SMILE faithfulness correlation |

### 2.2 First implementation

- **Package:** `src/geosmile/`, laid out like `src/xwhy`: `core`, `distance`,
  `surrogate`, `perturbation`, `spatial`, `explainers`, `metrics`, `evaluation`,
  `plots` and `models`, with a pydantic config and `StrEnum` types.
- **Backward compatibility:**
  - The original API (`GeoSMILE`, `split_masks`, the constants, …) is kept in
    `geosmile.compat` and re-exported, so existing code runs unchanged.
  - `chicago_seattle/geosmile.py` was removed. Its scripts now import the package.
- **Regression oracle:** a frozen copy of the pre-refactor code
  (`tests/regression/reference/`) is run next to the package, and the outputs must
  be bit-identical.
- **Documentation:** a README, [`mismatch.md`](../mismatch.md) and six examples,
  including a real-data Chicago run.

## 3. Initial results

### 3.1 First implementation

| Check | Result |
|---|---|
| Package tests | 60 passed, 93% coverage |
| Chicago/Seattle tests against the package | 36 passed |
| Numerical equivalence with the original | bit-identical (masks, responses, coefficients, kernel choice, fidelity, rankings, local effects, faithfulness, consistency, evaluation suite; synthetic data and Chicago tracts) |
| `ruff` (XWhy's rule set) / `mypy --strict` | clean |
| Examples 01–06 | all run |

**Found along the way:** the Chicago data file labels Illinois State Plane feet
(EPSG:3435) as EPSG:4326, which silently removed the basemap. It is now detected,
and the example corrects it.

**Found in XWhy:** its `WassersteinDistance` loop runs over `range(n - 2)`, which
drops the last interval, so the result is not exact W1. The same bound appears in
five other XWhy distances. This should be reported upstream.

### 3.2 First independent review

Three reviewer agents examined the code independently. The full findings are in
[`review_report.md`](../review_report.md).

| Reviewer | Critical | Major | Initial verdict |
|---|---|---|---|
| R1: architecture | 2 | 9 | "Not yet acceptable": silent-wrong-result paths, a hidden import cycle, uneven validation and error types, duplicated constants, no LICENSE |
| R2: XWhy compatibility | 2 | 8 | `raw_data` keys not row-aligned; `explain()` unusable by generic XWhy code; shallow compatibility tests; `Explanation` with the same name but different semantics |
| R3: scientific correctness | 0 | 6 | "Method preserved; every probed path equivalent", but polygon maps mis-aligned, contexts reusable across models, degenerate geo designs reporting perfect fidelity, gaps in the regression suite |

**Most serious:** a prepared context could be passed to an explainer with a
different model, silently computing the Wasserstein distance between two models'
predictions (R1-C1 / R3-M2).

## 4. Revision

The findings were consolidated into 36 decisions (A1–A36 in
`review_report.md`): accepted, partly accepted, rejected or deferred, each with a
reason.

### 4.1 Fixes

- **Correctness:**
  - A context is bound to its model, specification, baseline and a fingerprint of
    its rows, and results are bound to their context.
  - Full input validation: columns, players, baseline, unit ids, `k`, perturbation
    counts, selection bounds.
  - Degenerate geo designs are rejected.
  - NaN fidelity when the held-out responses are constant.
  - Player ids are always strings, and unknown names raise.
- **Structure:**
  - Leaf modules plus a separate `evaluation` layer, so the real import cycle is
    removed and eager `__init__`s restored.
  - One `_defaults.py` for the method constants.
  - Every deliberate error is a `GeoSMILE*Error`.
  - `import geosmile` time down from 2.9 s to 1.2 s.
- **XWhy alignment:**
  - Row-aligned `raw_data`.
  - `explain()` tolerates XWhy-style options and warns on typos.
  - The `(model, config, …)` constructor.
  - `feature_list`, `to_shap`, XWhy's `Explanation` semantics, the
    `BaseNumericDistance.compute` signature and the `DistanceType` properties.
  - Unweighted `GLM_*` surrogates rejected.
- **Geospatial:**
  - Polygon values aligned by position.
  - CRS check in both directions, with latitude-corrected aspect.
  - Draw order fixed.
  - A `signed=` option for the geo diagnostics.
- **Tests and packaging:**
  - AST comparison against XWhy's source: parameter kinds, names, order and
    defaults, fields, methods, enum values and properties.
  - Negative-path, known-answer (brute-force), map and extended regression tests.
  - CI on Ubuntu and Windows with Python 3.12 and 3.13, with XWhy pinned.
  - MIT `LICENSE`, PEP 639 metadata, `.gitattributes`, `py.typed`, `CHANGELOG.md`.

### 4.2 Rejected or deferred, with reason

- **Geo masks keep 1 = masked,** the opposite of XWhy. Flipping would negate every
  published geo coefficient; it can be flipped at XWhy's boundary.
- **The legacy names stay at the package root** without deprecation warnings: the
  case-study pipelines use them by design.
- **The surrogate benchmark stays outside the surrogate registry:** it reproduces a
  published table with its exact estimator settings.
- **Deferred:**
  - XWhy's rng-ownership pattern for perturbations;
  - typed result dataclasses for the ATT metrics;
  - a vectorised `local_effects`;
  - reorganising the tests to mirror XWhy's layout.

### 4.3 Verification round

The same three reviewers re-checked the revision. They raised four further points,
all fixed:

- `local_effects` accepted a context built on reordered rows. Fixed with a data
  fingerprint.
- `explain()` silently ignored typos in its options. They now log a warning.
- Invalid explainer settings surfaced as raw pydantic errors. They now raise
  `GeoSMILEValueError`.
- Two justifications in the documentation were wrong: the unequal-length
  Wasserstein claim and the random-generator claim. Both corrected.

**Final verdicts:**
- **R1 (architecture):** acceptable as a research-software contribution to a
  maintained library. Its two conditions are met.
- **R2 (XWhy):** future merge difficulty is "moderate: two documented design
  decisions plus mechanical renames; no hidden structural traps".
- **R3 (science):** "the refactor has preserved the research method; the
  geospatial extensions are now technically sound".

## 5. Final situation

| Item | State |
|---|---|
| Code on `main` | `src/geosmile/` package + `chicago_seattle/` (uses the package) + `hull/` (unchanged, own implementation) + `validation/hull_package_rerun/` (Hull re-run through the package, section 6) |
| Package tests | 126 passed (incl. 30 XWhy source comparisons, regression oracle, real Chicago data) |
| Case-study tests | 36 passed |
| CI | all 6 jobs passed (lint + mypy, regression, tests on Ubuntu/Windows × Python 3.12/3.13) on PR #1, on the merge into `main`, and on commit `c25969c` |
| Lint / types | `ruff` (XWhy rules) and `mypy --strict` clean |
| Published Chicago/Seattle numbers | unchanged (bit-identical) |
| Documentation | `README.md`, `mismatch.md` (18 mismatches, each with a merge plan), `review_report.md`, `CHANGELOG.md`, `LICENSE`, this report (`docs/xwhy_refactor_report.md`), `validation/hull_package_rerun/README.md` |
| Hull under the package | validated: with Hull's two-model design, Chapter 4 results are essentially unchanged (section 6); reproducible from the repository byte-for-byte |
| Repository independence | no dependency on XWhy; nothing pushed to XWhy |

**What remains before an XWhy integration.** These are XWhy-side decisions:

1. Whether to support **dataset-level explanation**, next to single-instance
   explanation.
2. Whether to add **held-out, kernel-selecting surrogate training** to
   `SurrogateTrainer`.
3. Mechanical work: renames (e.g. aligning with `PointCloudExplainer`'s clustering
   terms), flipping the geo mask convention at the boundary, and fixing XWhy's
   Wasserstein loop.

## 6. Follow-up: Hull re-run through the package

**Question:** how much would Hull's final Chapter 4 results change if Hull used the
package?

**Method:** a read-only comparison,
[`validation/hull_package_rerun/compare_hull_package.py`](../validation/hull_package_rerun/compare_hull_package.py)
`--feat-n 4000 --geo-n 4000`. Results are in `validation/hull_package_rerun/n4000_4000/`,
and a repeat run inside the repository reproduced them byte-for-byte. All three versions use
Hull's data, temporal split, train-median baseline, test-month reference rows and
expert references, with Feature N = 4,000, Geo N = 4,000 and seed 42.

- **A. Final Hull Chapter 4 implementation:** Hull's `smile_global_feature` and
  `geo_smile_coefficients`, and two XGBoost models (features only; coordinates
  only). It reproduces the saved Chapter 4 outputs
  (`hull/outputs/eval_by_n_perturb/n_4000/`) exactly: every feature and geo
  coefficient, with a maximum difference of 0.0.
- **B. Package with Hull's two-model architecture:** the same two models and Hull's
  fixed 5–10 LSOA geo selection, explained by `GeoSMILEExplainer`. It isolates the
  package's surrogate split and train+validation refit.
- **C. Package with one unified model:** one XGBoost on features plus coordinates,
  with the package's default geo selection (5–10% of units, i.e. 8–17 LSOAs).

| | A: Chapter 4 | B: package, two models | C: package, unified model |
|---|---|---|---|
| Feature: rank correlation with A (signed) | 1.00 | 0.93 | 0.79 |
| Feature: rank correlation with A (\|coef\|) | 1.00 | 0.92 | 0.77 |
| Feature: top 10 same as A | 10/10 | 10/10 | 8/10 |
| Feature: expert overlap (top 10) | 6/10 | 6/10 | 8/10 |
| Feature: fidelity R² / kernel | 0.976 / inverse | 0.977 / inverse | 0.977 / inverse |
| Geo: rank correlation with A | 1.00 | 0.994 | −0.17 |
| Geo: top 20 same as A | 20/20 | 18/20 | 3/20 |
| Geo: expert overlap (top 20, ranked by \|coef\| as in Chapter 4) | 15/20 | 15/20 | 4/20 |
| Geo: expert overlap (top 20, ranked by signed coef) | 8/20 | 8/20 | 4/20 |
| Geo: fidelity R² / kernel | 0.939 / rbf | 0.948 / inverse | 0.900 / inverse |

Top-10 features by |coef|:

- **A:** 6-month rolling crime, 3-month rolling crime, crime lag 1, unemployment,
  long-term sick/disabled, owner-occupied, social rented, road length,
  no qualifications, private rented.
- **B:** the same ten; only positions 7–10 swap order.
- **C:** the top 6 are the same set in a different order. Crime lag 2 and
  nightlife density enter; no qualifications and private rented leave.

**Findings:**

- **The package's own implementation changes almost nothing (B vs A).** The feature
  top 10 is identical (only positions 7–10 reorder), expert overlaps are unchanged
  (6/10, 15/20), the geo ranking correlates at 0.994, and fidelity is slightly
  higher.
- **The unified-model design changes the feature branch moderately and the geo
  branch completely (C).**
  - Feature: expert overlap rises from 6/10 to 8/10.
  - Geo: the unified XGBoost barely uses coordinates (about 2% of gain; best
    coordinate ranked 18th of 32), so its geo responses are about 40× smaller.
    The geo branch then measures the residual location effect after crime history,
    a different question from Hull's coordinates-only model, whose geo map shows
    where crime levels are.
- **At N = 4,000 vs 1,024 for the feature branch,** the picture is the same. At
  1,024: B has rank correlation 0.95 and 10/10 top 10; C has 0.87, 8/10 top 10 and
  7/10 expert overlap. That earlier run is in
  `validation/hull_package_rerun/n1024_4000/`.

**Open decision for the thesis:** keep Hull's two-model design and state it as a
deliberate choice, or report both views. The published Hull numbers remain valid
under the current design.

## 7. Decisions pending with the owner

1. **Confirm the MIT licence** now in the repository.
2. **Hull design for the thesis.** Section 6 now provides the evidence for this
   decision:
   - **Keep the two-model design:** the published numbers stand. Moving Hull onto
     the package with this design would change only the lower ranks (same top 10,
     same expert overlaps, geo rank correlation 0.994).
   - **Adopt the unified-model design** for consistency with Chicago/Seattle: the
     feature results stay close (expert overlap 6/10 → 8/10), but the geo branch
     answers a different question and every geo table and map would change.
   - **Report both:** use the unified-model geo result as evidence that Hull's
     spatial pattern comes almost entirely from crime persistence.
3. **Tell the XWhy maintainers** about the Wasserstein-loop issue (`range(n - 2)`
   in six distance classes).
