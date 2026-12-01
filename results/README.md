# Results

Results are organised by city and by analytical category, each with an `INDEX.md`:

```
results/
  hull/    predictive_performance/  global_feature_attribution/  local_attribution_maps/
           geosensitivity_maps/     evaluation_metrics/          stability_sensitivity/
           comparative_experiments/ figures_tables/
  seattle/ (same 8 categories)
  chicago/ (same 8 categories)
```

Each `INDEX.md` lists the relevant files with what they contain and which script produced
them, and links to where the files actually live. **The files themselves are not physically
inside these category folders.** Hull's own `core/evaluation/experiments/figures` scripts, and
the chicago/seattle-derived shared scripts, resolve their input/output paths relative to their
own file location (not through a central config), so the generated data has to stay next to
the code that reads and writes it:

- Hull's own generated data: [`case_studies/hull/outputs/`](../case_studies/hull/outputs)
- Chicago/Seattle's own generated data: [`case_studies/_shared/outputs/{chicago,seattle}/`](../case_studies/_shared/outputs)
- The shared, protocol-driven pipeline's output (`core_run.py`, `hull_core_run.py`, the
  stability/consistency/budget/surrogate builders): [`case_studies/_shared/{out,tables}/`](../case_studies/_shared)
- The paper's own final, curated figures and cross-city tables:
  [`reproducibility/geosmile_methodology_paper/`](../reproducibility/geosmile_methodology_paper)

A handful of standalone result PDFs with no script dependency (manually exported chapter
figures) *are* physically inside the category folders, since nothing reads them back.

`feature_global.csv`, `geosensitivity.csv` and `summary.csv` at the top of each city folder
(and at the top of `results/`) are a separate, pre-existing artifact: the output of the
installed `geosmile` package's own CLI (`geosmile run ...`) on each case's primary seed-42
run — a minimal, dependency-free demo of the package, distinct from the full validation
pipeline indexed above.

See [`reproducibility/`](../reproducibility) for the manifests linking every figure, table and
experiment in the thesis and the paper to its code, config and output.
