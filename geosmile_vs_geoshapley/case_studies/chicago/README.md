# Chicago

Chicago's own code here is the balanced 159-group partition used for its per-player methodology
trio (published Chicago uses one player per tract, 795 players, which degenerates the per-player
Wasserstein response -- see `chicago_balanced_per_player.py`'s docstring):

```
py -3.13 chicago_balanced_per_player.py
py -3.13 chicago_160_trio.py
```

The rest of Chicago's pipeline runs through the city-parameterized scripts in `../../methods/`:

```
py -3.13 ../../methods/compute_geoshapley_2024.py --city chicago
py -3.13 ../../methods/core_run_coord_included.py chicago 42
py -3.13 ../../methods/stability_geo_branch.py --city chicago
```

Chicago keeps the **median** masking operator (not random-donor), a deliberate choice justified
on fidelity/consistency/stability -- see the root README's provenance notes. Chicago's
already-computed results are vendored at `../../results/chicago/`.
