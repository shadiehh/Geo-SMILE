# Repository map

```
geosmile/                  the canonical Geo-SMILE method: one implementation, used
                            generically (any dataset) and by every case study below
case_studies/
  hull/                     Hull crime case: code, data, tests, generated outputs
  chicago/                  Chicago ride-hailing case: city-specific driver code + data
  seattle/                  Seattle house-price case: city-specific driver code + data
  _shared/                  code shared by Chicago and Seattle (and some by Hull too):
                            loaders, black-box models, the protocol-driven primary
                            pipeline that produced the paper's numbers for all 3 cities
results/
  hull/, chicago/, seattle/  one subfolder per analytical category (predictive
                            performance, global/local attribution, GeoSensitivity,
                            evaluation metrics, stability, comparative experiments,
                            figures/tables) — each an INDEX.md pointing at the real
                            files, which stay next to the code that reads/writes them
                            (see results/README.md for why)
reproducibility/
  geosmile_methodology_paper/  manifest linking every paper figure/table to its code
  thesis/                   manifest linking every thesis figure/table to its code
geosmile_vs_geoshapley/     reserved, currently empty: a future consolidated comparison
examples/                   runnable tutorials against the geosmile package API
tests/                      all tests: the package's own, plus every case study's
                            (consolidated here, not scattered per case study)
docs/                       this file, STATUS.md, and method documentation
```

## What's deliberately not here

Dashboard, Streamlit and LLM-narration application code is excluded by design — this is a
research-methods repository, not an application. It still exists and runs on the `main`
branch (`hull/dashboard/`, `hull/llm/`, `hull/streamlit_app.py`) for the live, examiner-facing
deployment, until its independent migration to its own repository is complete; nothing on
this branch touches `main` or that deployment.

## Why case-study data isn't physically inside `results/`

~100 scripts across `case_studies/hull/{core,evaluation,experiments,figures}/` and the
chicago/seattle-derived `case_studies/_shared/` scripts resolve their own input/output paths
relative to their own file location, not through a central config — the generated data has
to stay next to that code, or every one of those scripts breaks. `results/<city>/<category>/`
documents and links to the real files instead of holding a physical, driftable copy. See
`results/README.md` for the full explanation, and `docs/STATUS.md` for how this was verified.

## One canonical implementation

The method itself — perturbation, locality weighting, the surrogate, GeoSensitivity, the ATT
evaluation suite — lives once, in `geosmile/`, and is dataset-agnostic (`geosmile run
data.csv --target ... --coords ...` works on any tabular dataset with coordinates). Every
case study calls into it; none of them re-implements any part of it. The chicago/seattle
driver code that genuinely doesn't differ between the two cities (loaders, model roster,
stability engine, model selection, the protocol pipeline) lives once in `case_studies/
_shared/`, not duplicated into both city folders.
