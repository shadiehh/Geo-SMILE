"""How the geo branch builds its perturbation neighbourhood.

Spatial units become players; each coalition selects 5-10% of them. This example shows
the coalition draw and the single-reference-location relocation primitive; the
explainer's Geo branch relocates each selected unit to a randomly drawn donor unit
instead (see the README).
Points (e.g. house sales) are first grouped with KMeans.

Run:  python examples/03_spatial_neighbourhood.py
"""

import numpy as np
import pandas as pd

from geosmile import SpatialUnits, kmeans_spatial_groups
from geosmile.perturbation import SpatialCoalitionPerturbation, selection_bounds

rng = np.random.default_rng(2)
sales = pd.DataFrame(
    {"utm_x": rng.uniform(0, 20_000, 3000), "utm_y": rng.uniform(0, 30_000, 3000)}
)

# Points are not an areal partition: group them into compact units first.
sales["group"] = kmeans_spatial_groups(sales, ["utm_x", "utm_y"], n_groups=100, seed=42)
units = SpatialUnits.from_frame(sales, "group")
print(
    f"{units.n_players} geo players; rows per player: "
    f"min {units.rows_per_player.min()}, max {units.rows_per_player.max()}"
)

# Each coalition masks the same SHARE of the study area whatever the unit count.
for n_players in (100, 795):
    print(f"{n_players} players -> {selection_bounds(n_players)} masked per coalition")

baseline = sales[["utm_x", "utm_y"]].median()
perturbation = SpatialCoalitionPerturbation(
    units, ["utm_x", "utm_y"], baseline, selection_bounds(units.n_players)
)
masks = perturbation.generate(5, np.random.default_rng(0))
print("\nUnits masked by the first 5 coalitions:", masks.sum(axis=1).tolist())

rows = units.rows_of(np.flatnonzero(masks[0]))
moved = perturbation.apply_mask(
    sales[["utm_x", "utm_y"]], masks[0]
)  # unit-level coalition
print(
    f"Coalition 0 moves {rows.sum()} sales to the reference location "
    f"({baseline['utm_x']:.0f}, {baseline['utm_y']:.0f}); "
    f"{(moved != sales[['utm_x', 'utm_y']]).any(axis=1).sum()} rows changed."
)
