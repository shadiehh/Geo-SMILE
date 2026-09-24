# Review report: Geo-SMILE refactor for future XWhy integration

## 1. Scope

The review covered the refactor of the Geo-SMILE research code into the installable
package `src/geosmile/` on branch `refactor/xwhy-aligned-package`:

- the first implementation: commits `5d2b727`..`b1a71ae` on top of `f75c606`;
- the package, its tests (`tests/`), examples, `README.md` and `mismatch.md`;
- the switch of the Chicago/Seattle pipeline (`chicago_seattle/`) to the package.

The XWhy reference is `Dependable-Intelligent-Systems-Lab/xwhy` at commit
`bdb55022c413513466d57ae1142bb8af3d04c989`. The Hull case study (`hull/`) was out
of scope except as context.

The reviewers read the code, ran the test suites, linters and type checker, and
wrote their own throwaway probes. They did not modify the repository.

## 2. Reviewer roles

| Reviewer | Role | Question |
|---|---|---|
| R1 | Software architecture and engineering | Would this be acceptable as a serious research-software contribution to a maintained open-source library? |
| R2 | XWhy compatibility and integration | If this were a future XWhy contribution, what would prevent or complicate integration? |
| R3 | Scientific and geospatial correctness | Has the refactor preserved the research method, and are the geospatial extensions sound? |

The three reviewed independently and in parallel, then verified the revision
(section 7).

## 3. First-round findings

Findings are reproduced in full. Each reviewer's original numbering (C =
critical, M = major, m = minor) is used in the consolidated table.

### Reviewer 1: Architecture and engineering

**Verdict:** "Not yet acceptable. The numerical core is faithful (bit-identical
oracle, clean lint/types), but there are silent-wrong-result paths in the public
API, a real layering cycle hidden rather than fixed, uneven input validation and
error types, duplicated method constants, and no LICENSE."

- **R1-C1:** `GeoContext` was not bound to the model or explainer that built it.
  - A context from another model gave W1 between two models' predictions, with no error.
  - `local_effects` accepted a result from different rows: a 120-row result with a
    60-row context returned 60×2 effects, with no error.
- **R1-C2:** No LICENSE file, although `pyproject.toml` declared MIT. Data licensing
  was undocumented.
- **R1-M1:** The circular import was a layering violation hidden by lazy PEP 562
  `__init__`s:
  - The chains were `core.result → surrogate.trainer → metrics/__init__ →
    metrics.att → core.types → core/__init__` and `trainer → metrics/__init__ →
    surrogate_benchmark → trainer`.
  - The `metrics` package mixed leaf and high-level modules.
  - `mismatch.md` wrongly said a merge would remove the need for the lazy imports.
- **R1-M2:** The stated exception policy was not followed. `from_str`, the factory,
  the calculator (`TypeError`), the adapter and several paths raised plain or raw
  errors.
- **R1-M3:** Incomplete input validation:
  - overlapping feature and spatial columns;
  - a column in two players;
  - a baseline missing columns;
  - NaN unit ids (a raw `TypeError` on pandas 3; a player called `"nan"` on pandas 2);
  - `num_perturbations=0` silently became 4000;
  - `mask_pool(1, …)` raised `IndexError`.
- **R1-M4:** ATT metrics mishandled `k`:
  - `faithfulness(k=0)` masked every player as "bottom-k";
  - `k > n` gave an opaque numpy error;
  - `2k > n` overlapped silently;
  - `accuracy` treated `k=0` as the default.
- **R1-M5:** Method constants were duplicated: `RIDGE_ALPHA` ×3, the 1e-8 floor ×4,
  and the split fractions. The diagnostics and benchmark ignored the user's config,
  and `local_effects` re-derived the stored split.
- **R1-M6:** The perturbation abstraction leaked:
  - Spatial `generate` produced unit masks, but `apply_mask` expected row masks.
  - The explainer bypassed `generate`.
  - The two branches used opposite mask conventions.
- **R1-M7:** Weak typing and data contracts:
  - `build() -> object` needed five type-ignores;
  - results were `dict[str, Any]`;
  - `accuracy` was annotated `float` but returned ints, and `n_models` was a float;
  - `raw_data` duplicated `surrogate`;
  - mypy did not cover tests or examples.
- **R1-M8:** Legacy and new APIs were mixed at the root without a deprecation
  policy. `import geosmile` took ~2.9 s and loaded pyplot and sklearn.ensemble.
  Private members were used externally, and there were dead private aliases.
- **R1-M9:** Thin non-oracle coverage: `locality` 0%, `surrogate_benchmark` 0%,
  `diagnostics` 38%, `tree` 37%, `maps` 59%. There were no negative-path tests, the
  parity tests skipped by default, there was no CI, and one test enshrined
  silently ignored keyword arguments.
- **Minor issues:**
  - m1: no `.gitattributes`, so format checks failed on Windows.
  - m2: no `py.typed`.
  - m3: the version was duplicated.
  - m4: packaging details (upper Python cap, dev deps not in a dependency group,
    matplotlib a hard dependency).
  - m5: shallow freezing.
  - m6: config enums uncoerced, unused fields accepted, keyword arguments silently
    ignored with a config.
  - m7: `explain(**kwargs)` routing gave bare `TypeError`s.
  - m8: unknown geo names were silently skipped.
  - m9: `fit_score` caught any `TypeError`.
  - m10: pool de-duplication was silent.
  - m11: `local_effects` ran a per-row Python loop.
  - m12: duplicated `player_groups` validation.
  - m13: inconsistent plotting API.
  - m14: case-study requirements and `sys.path` handling.
- **Positive:** strict mypy and ruff pass on `src`; the docstrings are thorough;
  the oracle regression suite is the right safety net; the XWhy mirroring is
  careful; the mask-convention hazard is named; `mismatch.md` is candid.

### Reviewer 2: XWhy compatibility

- **R2-C1:** The `raw_data` XWhy keys were not row-aligned. `x_matrix` and
  `distances` held the full pool, while `y_target`, `y_pred` and `weights` held the
  test split, so a generic XWhy consumer would misalign rows. `mismatch.md`
  understated this as Low.
- **R2-C2:** `GeoSMILEExplainer` was not callable by generic XWhy code:
  - `explain(x, feature_names=…)` and `explain(x, fidelity_plot=True)` raised
    `TypeError`;
  - a numpy instance failed with a raw `AttributeError`;
  - the default branch silently explained only the feature branch.

  The signature test checked names only.
- **R2-M1:** The compatibility tests checked less than the docs claimed:
  - names only, not defaults, varargs or annotations;
  - `SurrogateType` names, not values;
  - nothing for `DistanceType`, `Explanation`, `plot_fidelity`,
    `calculate_distance`, `RegressionMetrics.calculate`,
    `WassersteinDistance.compute` or the result method set;
  - they skipped by default;
  - a moved XWhy class caused an opaque `StopIteration`.
- **R2-M2:** `Explanation` had the same name but different semantics:
  - `feature_names` was sliced for any index (XWhy slices it only on a tuple's
    second element);
  - five fields were missing and `metadata` was extra;
  - there were no reductions.
- **R2-M3:** `GLM_*` types received kernel weights (XWhy fits them unweighted),
  and inherited fields (`kernel_width`, `epsilon`, `min_valid_ratio`) were silently
  ignored.
- **R2-M4:** The distance classes matched the base but not the
  `BaseNumericDistance` family:
  - `mode` was ignored;
  - unequal lengths were accepted where XWhy returns `inf`;
  - `DistanceType` properties were missing.

  The W1 claim was correct but loosely worded; the same `range(n - 2)` bound is in
  five other XWhy distances.
- **R2-M5:** XWhy's `PointCloudExplainer` already has a spatial-coalition design,
  contradicting `mismatch.md`'s "no equivalent".
- **R2-M6:** The perturbation classes did not follow XWhy's pattern. The spatial
  `generate`/`apply_mask` masks disagreed, geo uses `1` = masked (XWhy uses
  `1` = keep), and the rng was passed per call rather than owned as `self._rng`.
- **R2-M7:** The README table overstated compatibility:
  - `to_shap` and `feature_list` were missing, so XWhy's tabular plots raised
    `AttributeError`;
  - the constructor order differed and there was no `state`;
  - `plot_fidelity` lacked the length check;
  - the lint claim was inaccurate;
  - there was a dangling `review_report.md` link;
  - it said "Everything not listed mirrors XWhy".
- **R2-M8:** Three fidelity vocabularies, and the surrogate benchmark bypassed the
  registry.
- **Minor issues:**
  - m1: enum placement and error types.
  - m2: `core/types.py` name collision.
  - m3: `num_perturbations=0` became the default.
  - m4: `build() -> object`.
  - m5: plotting conventions.
  - m6: test layout and docstrings.
  - m7: adapter gaps (flattening `(n, k)` output).
  - m8: the lazy-import claim was unverified.
  - m9: `base_values` is always 0.
- **Positive:** `ExplainerConfig` matches field for field, including defaults and
  constraints; the `SurrogateType` values and builders are identical; the factory
  and registry-reset fixture match; `mismatch.md` is candid on the big design gaps;
  and the W1 bug report is correct.

### Reviewer 3: Scientific and geospatial correctness

**Verdict:** "Yes, the refactor preserves the research method. Every numerical path
I checked is equivalent to the frozen original, including paths the regression
suite does not cover. No critical issues."

- **R3-M1:** Polygon maps matched values to geometry by **index label**:
  - a permuted index put values on the wrong tracts;
  - a non-default index (e.g. tract ids) made every geometry `None`, giving a
    blank map.
- **R3-M2:** A prepared context was reused across models, corrupting every
  response (the all-kept response was 0.308 instead of 0). This exposes the
  multi-model KG-SMILE workflow. Same finding as R1-C1.
- **R3-M3:** The geo design degenerated for small unit counts:
  - 3 units gave coefficients `[0, 0, 0]` with fidelity R² = 1.0;
  - below 200 units the floors override the 5–10% rule;
  - `min_sel=0` gave empty coalitions;
  - `min_sel > max_sel` was silently clipped.
- **R3-M4:** Per-row geo players were ints in `SpatialUnits.players` but strings
  elsewhere. `intervene(ctx, "geo", [0..4])` returned 0.0, and `accuracy` with int
  ids scored zero matches.
- **R3-M5:** Geo sparsity and local-effect consistency used |coef|, contradicting
  the signed-ranking rationale (faithful to the original).
- **R3-M6:** Regression-suite gaps:
  - the stability check compared a result with itself;
  - not covered: `stability()` recompute, feature consistency, per-row
    faithfulness, seed overrides for `local_effects` and the feature branch, polygon
    maps and the CRS guard, non-default `GeoSMILEExplainer` settings;
  - the 3-feature pool (8 masks) barely exercised kernel selection;
  - the Chicago test used the mislabelled CRS.
- **Minor issues:**
  - m1: integer coordinates crashed under pandas 3.
  - m2: the sequential point draw order buried the maxima.
  - m3: the CRS guard worked in one direction only, and the aspect was not
    latitude-corrected.
  - m4: NaN or float unit ids.
  - m5: faithfulness `k` was not validated.
  - m6: little warning about low power in the KG-SMILE correlation at small n.
  - m7: README errors (dangling link, over-broad Chicago claim).
  - m8: the example promoted an absolute geo map.
- **Positive:** numerical equivalence holds everywhere it was probed; the mask
  conventions and every distance direction are correct; the `local_effects` sign
  is right; the signed ranking is consistent across ATT metrics; the guardrails
  are sound; example 06 fixes the CRS correctly.

## 4. Consolidated findings and decisions

Overlaps were merged: R1-C1 with R3-M2, R1-M6 with R2-M6, R1-M4 with R3-m5, and
R1-m6 with R2-M3. Each issue was assessed rather than accepted mechanically.
"Accepted" means it was fixed in the revision.

| ID | Reviewer | Severity | Issue | Decision | Required change |
|---|---|---|---|---|---|
| A1 | R1-C1, R3-M2 | Critical | Context not bound to model/spec; results not bound to context | Accepted | `GeoContext.signature` (model id + spec); `prepare` rejects foreign contexts; results store `context_signature`; `local_effects` checks it and the row count |
| A2 | R2-C1 | Critical | `raw_data` XWhy keys not row-aligned | Accepted | All XWhy keys over the held-out split; full pool only on `surrogate` |
| A3 | R2-C2 | Critical | `explain()` unusable by generic XWhy callers | Accepted | Tolerate and log unknown kwargs; `fidelity_plot`; `GeoSMILETypeError` for non-DataFrame input; docstring states it is not a drop-in replacement |
| A4 | R1-C2 | Critical | No LICENSE | Accepted | MIT `LICENSE` (matches declared metadata and XWhy), PEP 639 fields, data provenance in README. **Owner to confirm the licence** |
| A5 | R3-M1 | Major | Polygon maps aligned by index label | Accepted | Build geometry positionally; tests with permuted and string indices |
| A6 | R1-M1, R2-m8 | Major | Import cycle hidden by lazy `__init__`s | Accepted | Leaf `enums`, `explanation`, `_defaults`; new `evaluation` layer; eager `__init__`s; fresh-interpreter import of every submodule checked |
| A7 | R1-M2, R2-m1 | Major | Exception policy not followed | Accepted | All deliberate errors are `GeoSMILE*Error` (new `GeoSMILETypeError`); parametrised test |
| A8 | R1-M3, R3-m1, R3-m4, R2-m3 | Major | Incomplete input validation | Accepted | `validate_spec`; baseline coverage; NaN unit ids; integer coordinates cast to float; `num_perturbations` via `is None`, ≥ 2; `mask_pool` bounds |
| A9 | R1-M4, R3-m5 | Major | `k` handling in ATT metrics | Accepted | `1 ≤ k ≤ n`; warn when `2k > n`; `is None` default |
| A10 | R3-M3 | Major | Degenerate geo designs; fake perfect fidelity | Accepted | Validate `min_sel`/`max_sel`; reject designs that mask every unit; warn when floors dominate; NaN R² on constant held-out responses; "5–10%, at least 5–10 units" wording |
| A11 | R3-M4, R1-m8 | Major | int/str player ids; unknown names skipped | Accepted | `SpatialUnits.players` is always `str`; `indices_of` and `accuracy` normalise with `str()`; unknown names raise |
| A12 | R1-M5, R1-m6 | Major | Duplicated constants; diagnostics ignore the config | Accepted (partly) | `_defaults.py` single source; `ridge_alpha` parameter on diagnostics and benchmark; `local_effects` reuses the stored split; explainer kwargs default to `None`; config + kwargs raises. The diagnostics take `ridge_alpha` rather than a whole config, to stay pool-level functions |
| A13 | R1-M6, R2-M6 | Major | Perturbation contract leak; mask conventions | Accepted (partly) | Spatial `apply_mask` takes the unit mask; explainer uses `generate`; typed. **Rejected:** unifying the geo convention to `1` = kept would negate every published geo coefficient; documented in `mismatch.md` instead. **Deferred:** XWhy's `seed`/`_rng`/`set_seed` pattern. The first-round rationale ("keeps the draw order exact") was wrong, as R2 noted in verification: an owned rng reseeded per call draws identically. It is a style difference only |
| A14 | R2-M1, R1-M9 | Major | Compat tests shallow and skipped; thin non-oracle coverage; no CI | Accepted | AST parity of parameter kinds, names, order and literal defaults, fields, method sets, enum values and properties, free functions; clear failure on moved symbols; CI with pinned XWhy; known-answer tests (`locality` brute force, diagnostics, benchmark), map tests, negative paths |
| A15 | R2-M2 | Major | `Explanation` same name, different semantics | Accepted | XWhy fields, order, slicing and reductions; `metadata` removed; leaf module |
| A16 | R2-M3, R1-m6 | Major | `GLM_*` given kernel weights; unused inherited fields | Accepted | Only `LIME`/`LIME_RIDGE`/`BAYLIME` allowed; warning when unused fields are set; enums coerced; non-finite responses raise |
| A17 | R2-M4 | Major | Distance-family mismatch; W1 wording | Accepted (partly) | `compute(source, target, mode="latent")` signature; reject other modes and non-1-D input; `DistanceType` properties; precise wording plus the five other XWhy loops. **Kept:** unequal lengths are accepted as a harmless extension. The first-round rationale ("the geo response needs them") was wrong, as R2 noted in verification: every call passes equal-length vectors. Corrected in `mismatch.md`, the docstring and the README |
| A18 | R2-M5 | Major | `PointCloudExplainer` analogue missing | Accepted (docs) | New `mismatch.md` entry with a naming-alignment plan; renaming deferred to the merge |
| A19 | R2-M7, R3-m7, R3-m8 | Major | README/mismatch overstatements; dangling link; abs map | Accepted | Corrected table rows; honest scope statement; `review_report.md` added; narrowed regression claim; `feature_list`, `to_shap`, `plot_fidelity` length check added; abs map captioned as a companion |
| A20 | R3-M5 | Major | Geo diagnostics use \|coef\| | Accepted (partly) | `signed=` option on `sparsity_entropy_metrics` and `consistency_metrics`; default stays \|coef\| (published tables); documented |
| A21 | R3-M6 | Major | Regression gaps; self-comparison | Accepted | Stability against a modified dataset; feature consistency; per-row faithfulness and interventions; seed overrides; 9-feature pool; Chicago CRS relabelled |
| A22 | R1-M7 | Major | Typing/data contracts | Accepted (partly) | `build() -> BaseSurrogate` (no ignores); honest `accuracy` annotation; `n_models` int; `raw_data` no longer duplicates the pool. **Deferred:** typed result dataclasses for ATT metrics (the dict returns are the legacy contract the case studies consume); mypy on tests |
| A23 | R1-M8 | Major | Legacy API at root; import cost; private use | Accepted (partly) | Import no longer loads pyplot (2.9 s → 1.2 s); dead aliases removed; compat documented as a frozen surface. **Rejected:** deprecation warnings on the root legacy names, which would flood the case-study pipelines that depend on them by design. `_geo_players` and `_unit_scale` stay for the pipeline (documented) |
| A24 | R2-M8 | Major | Benchmark outside the registry; three vocabularies | Rejected (documented) | The benchmark reproduces a published table with exact estimator settings; registering those families would widen a shared enum. Documented in `mismatch.md` |
| A25 | R3-m2, R3-m3, R2-m5, R1-m13 | Minor | Draw order; CRS guard; plotting API | Accepted | Sequential maxima drawn last; guard in both directions; latitude aspect; `show=True`, absolute path, `ax=` |
| A26 | R2-m7 | Minor | Adapter flattens `(n, k)` output | Accepted | `(n, 1)` accepted, anything else raises. **Deferred:** `predict_proba`/`device` (regression only) |
| A27 | R1-m1..m3 | Minor | `.gitattributes`, `py.typed`, version | Accepted | Added; version from package metadata |
| A28 | R1-m4 | Minor | Packaging | Accepted (partly) | PEP 735 `[dependency-groups]` plus the `dev` extra. **Kept:** the `<3.14` cap (matches XWhy) and matplotlib as a core dependency (plots are core, as in XWhy) |
| A29 | R1-m9, R1-m10 | Minor | `fit_score` catch-all; silent pool shrink | Accepted | `has_fit_parameter`; warning when de-duplication halves the pool |
| A30 | R3-m6 | Minor | KG-SMILE low power at small n | Accepted | Documented; `n_models` int |
| A31 | R1-m11 | Minor | Per-row loop in `local_effects` | Deferred | A multi-output Ridge could change floating-point results; bit-identity takes priority |
| A32 | R1-m12, R1-m14 | Minor | Duplicate validation; case-study requirements | Accepted | Shared `validate_spec`; `-e ..` in `chicago_seattle/requirements.txt` |
| A33 | R2-m2 | Minor | `core/types.py` collision | Accepted (docs) | `Branch` in `geosmile.enums`, re-exported; merge plan in `mismatch.md` |
| A34 | R2-m6 | Minor | Test layout differs from XWhy | Deferred | Suites are organised by purpose (unit / integration / compat / regression), which the regression oracle needs. Reorganising is cosmetic |
| A35 | R2-m9 | Minor | `base_values` always 0 | Deferred | Same as XWhy's tabular explainer |
| A36 | R3 optional | Minor | `SeedSequence` independence; numpy pinning | Rejected / documented | Changing the streams changes published numbers; reviewer found no detectable dependence |

## 5. Changes made in response

The revision is commits `2f04129`, `1fbbd48`, `25ea259` and `940c1f1`.

- **Structure:**
  - leaf modules (`enums`, `explanation`, `exceptions`, `_defaults`, `_typing`);
  - an `evaluation` layer on top;
  - eager `__init__`s;
  - `import geosmile` ≈ 1.2 s without pyplot.
- **Correctness safeguards:**
  - context and result binding;
  - spec, baseline, unit-id, `k`, `num_perturbations` and selection-bound
    validation;
  - degenerate-design rejection and NaN fidelity for constant responses;
  - string player ids with unknown names raising;
  - integer coordinates cast to float;
  - model-output shape checks.
- **XWhy alignment:**
  - row-aligned `raw_data`;
  - tolerant `explain()`;
  - the `(model, config, …)` constructor;
  - `feature_list` and `to_shap`;
  - XWhy `Explanation` semantics;
  - `BaseNumericDistance.compute` signature and `DistanceType` properties;
  - `GLM_*` rejected;
  - plotting conventions.
- **Geospatial:**
  - positional polygon alignment;
  - CRS guard in both directions with latitude aspect;
  - sequential draw order;
  - `signed=` diagnostics.
- **Tests:** 60 → 122.
  - XWhy AST parity: 30 comparisons.
  - Negative paths.
  - Known-answer brute-force checks.
  - Map tests.
  - Extended oracle regression.
  - CI with pinned XWhy.
  - Coverage outside the oracle: `locality` 100%, `diagnostics` 99%,
    `surrogate_benchmark` 97%; total 91%.
- **Documentation:** `mismatch.md` rewritten (18 entries, including the
  `PointCloudExplainer` analogue and the five other XWhy loop bounds); README
  table and claims corrected; LICENSE and data provenance added.
- **Scientific behaviour:** unchanged for every valid input. The oracle tests
  still require bit-identical output. Changes affect only inputs the original
  accepted silently and got wrong: degenerate geo designs, invalid `k`, foreign
  contexts, NaN unit ids, unknown player names and constant held-out responses.

## 6. Unresolved issues

- **Kept deliberately:**
  - geo masks use `1` = masked (A13);
  - legacy names at the package root without deprecation warnings (A23);
  - the surrogate benchmark outside the registry (A24).
- **Deferred:**
  - XWhy's rng-ownership pattern for perturbations (A13);
  - typed dataclasses for the ATT metric results (A22);
  - mypy over tests and examples (A22);
  - a vectorised `local_effects` (A31);
  - test reorganisation (A34);
  - `base_values` as the intercept (A35);
  - `predict_proba` support in the adapter (A26).
- **Needs the owner:**
  - confirm the MIT licence (A4);
  - decide whether Hull's published numbers should be regenerated through the
    package (`mismatch.md`, Hull entry).
- **Upstream (XWhy):** the `range(n - 2)` loop bound in six distance classes.

## 7. Final verification

Each reviewer re-checked its own critical and major findings against the revision
and looked for new problems. The follow-up fixes are commits `142edc1`,
`716ac82` and the final commit on the branch.

### Reviewer 1: Architecture

**Result:** 9 of 11 fully resolved, 2 partly (M2, M8). All rejected and deferred
decisions accepted (A13, A22, A23, A28, A31, A34), with a request to keep tracking
typed ATT results and mypy on tests.

**New issues:**
- **N1 (major):** `explain()` ignored unknown options at DEBUG level, so a typo
  like `sead=3` passed silently.
  - **Fixed:** XWhy's `feature_names` stays tolerated; anything else now logs a
    WARNING naming the valid options (tested). R2-C2 rules out raising, since XWhy
    callers pass extra options.
- **M2 remainder:** invalid explainer keyword settings raised a pydantic
  `ValidationError`.
  - **Fixed:** they now raise `GeoSMILEValueError` (tested). Constructing
    `GeoSMILEConfig` directly with invalid values still raises pydantic's
    `ValidationError`, which is a `ValueError`, as in XWhy. `exceptions.py`
    documents this.
- **N2 (minor):** the baseline was missing from the context signature, and models
  are identified by `id()`.
  - **Fixed:** the baseline is now in the signature (tested). The `id()` reuse
    and in-place refit limitations are documented.
- **N3 (minor):** the package docstring still passed columns positionally.
  - **Fixed**, and a `CHANGELOG.md` was added.
- **N4 (minor):** `metrics.att` moved to `evaluation.att` with no alias.
  - **Accepted:** the package is unreleased, and the move is noted in the
    changelog.
- **N5 (minor):** integer coordinates are cast to float without documentation.
  - **Fixed:** documented in `GeoContext` and the changelog.

**Verdict:** "Yes, conditionally: with N1 fixed and config errors wrapped, this is
acceptable as a serious research-software contribution to a maintained
open-source library." Both conditions are now met.

### Reviewer 2: XWhy compatibility

**Result:** both critical findings resolved. R2-M1..M5 and M7 resolved, M6 partly
(convention kept, rng pattern deferred), and M8 rejected with documentation. No
new integration problems.

**Corrections:**
- Two first-round rationales were wrong:
  - "The geo branch needs unequal-length W1" is false: every call compares
    equal-length vectors.
  - "The per-call rng keeps the draw order exact" is false: an owned rng
    reseeded per call draws identically.
- **Fixed:** both corrected in `mismatch.md`, the `WassersteinDistance`
  docstring, the README and the table above (A13, A17).

**Remaining test gaps:** non-literal defaults compare as `<expr>`, enum properties
are checked for existence only, and `Explanation` slicing is compared by name, not
behaviour. None contradicts a current claim.

**Verdict:** "Future merge difficulty: moderate. What remains is two documented
design decisions for XWhy (dataset-level explanation; kernel-selecting / held-out
training) plus mechanical renames and convention flips at the boundary. No hidden
structural traps."

### Reviewer 3: Scientific and geospatial correctness

**Result:** R3-M1, M3, M4 and M6 resolved; M5 partly, which is acceptable as a
documented option. The deliberate behaviour changes were judged scientifically
sound, and A36 was accepted.

**New issue:**
- **R3-M2 remainder (major):** `local_effects` accepted a context built by the
  same model on reordered rows, which misaligns per-row effects.
  - **Fixed in `716ac82`:** the signature now includes a data fingerprint (a hash
    of the model-input rows and the predictions).
  - Reviewer 3 re-ran its probe and confirmed: "R3-M2 is resolved … I have
    nothing that would make me withhold approval."

**Accepted limitations:**
- A model refitted in place after `prepare` is not detected.
- The CRS guard gives a false positive on small local grids labelled with a
  projected CRS. It only skips the basemap, with a warning.

**Verdict:** "Yes, the refactor has preserved the research method (oracle tests
and 36 pipeline tests pass); the geospatial extensions are now technically sound."

### State at completion

| Check | Result |
|---|---|
| Package tests (with XWhy parity, oracle regression, Chicago data) | 126 passed |
| Case-study tests (`chicago_seattle/tests`) | 36 passed |
| Examples 01-06 | all run |
| `ruff check` / `ruff format --check` (XWhy rule set) | clean |
| `mypy --strict` on `src/geosmile` | clean (51 files) |
| Every submodule importable first in a fresh interpreter | yes |
| Published numbers | bit-identical to the pre-refactor code (oracle tests) |

All three reviewers' critical and major concerns are resolved, or were rejected or
deferred with reasons they accepted. The open items are listed in section 6.
