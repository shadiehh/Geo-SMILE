# Chicago

Chicago's own code here is the balanced 159-group partition used for its per-player methodology
trio (published Chicago uses one player per tract, 795 players, which degenerates the per-player
Wasserstein response -- see `chicago_balanced_per_player.py`'s docstring):

```
py -3.13 chicago_balanced_per_player.py
py -3.13 chicago_160_trio.py
```

Chicago's GeoShapley values and coordinate-included coefficients are already produced by the
canonical repository's own `case_studies/_shared/`; the rest of Chicago's pipeline runs through
this module's `../../methods/`:

```
py -3.13 ../../../case_studies/_shared/compute_geoshapley.py --city chicago   # canonical, from the repo root
py -3.13 ../../../case_studies/_shared/core_run_coord_included.py chicago 42  # canonical, from the repo root
py -3.13 ../../methods/stability_geo_branch.py --city chicago
```

Chicago keeps the **median** masking operator (not random-donor), a deliberate choice justified
on fidelity/consistency/stability -- see the root README's provenance notes. Chicago's
already-computed GeoShapley/coordinate-included results live in the canonical repository's
`case_studies/_shared/case_data/`; this module's own Chicago-specific results (the balanced
159-group partition, units lookup) are vendored at `../../results/chicago/`.
