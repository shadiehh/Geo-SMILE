# Seattle

Seattle has no case-study-specific code of its own in this comparison. Its GeoShapley values and
coordinate-included coefficients are already produced by the canonical repository's own
`case_studies/_shared/`; its per-player GeoSensitivity stability check is this module's
`../../methods/stability_geo_branch.py`:

```
py -3.13 ../../../case_studies/_shared/compute_geoshapley.py --city seattle   # canonical, from the repo root
py -3.13 ../../../case_studies/_shared/core_run_coord_included.py seattle 42  # canonical, from the repo root
py -3.13 ../../methods/stability_geo_branch.py --city seattle
```

Seattle's already-computed GeoShapley/coordinate-included results live in the canonical
repository's `case_studies/_shared/case_data/`; this module's own Seattle-specific results
(per-player GeoSensitivity, units lookup) are vendored at `../../results/seattle/`.
