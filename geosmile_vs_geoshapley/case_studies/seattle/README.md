# Seattle

Seattle has no case-study-specific code of its own in this comparison -- it is run through the
same city-parameterized scripts as Chicago, in `../../methods/`:

```
py -3.13 ../../methods/compute_geoshapley_2024.py --city seattle
py -3.13 ../../methods/core_run_coord_included.py seattle 42
py -3.13 ../../methods/stability_geo_branch.py --city seattle
```

Seattle's already-computed results are vendored at `../../results/seattle/`.
