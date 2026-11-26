"""The two distances in Geo-SMILE, and the geospatial alternatives.

1. The Wasserstein-1 distance between two samples (the building block of the
   locality distance, which Geo-SMILE applies to input columns).
2. The locality distances that weight each perturbation: the coalition
   distance, plus the coordinate-space alternatives used in the ablation.

Run:  python examples/02_geospatial_distances.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from geosmile import GeoSMILEExplainer
from geosmile.distance import (
    WassersteinDistance,
    calculate_distance,
    coalition_distance,
)
from geosmile.distance.locality import geo_distance_variants

rng = np.random.default_rng(1)
n, n_zones = 400, 30
zone = rng.integers(0, n_zones, n)
frame = pd.DataFrame(
    {
        "zone_id": zone,
        "x": rng.uniform(0, 5000, n_zones)[zone],  # projected metres
        "y": rng.uniform(0, 5000, n_zones)[zone],
        "f": rng.normal(size=n),
    }
)
target = frame["f"] + np.sin(frame["x"] / 800)
model = RandomForestRegressor(100, random_state=0).fit(frame[["f", "x", "y"]], target)

# 1. Wasserstein-1 between two prediction samples (lengths may differ).
original = model.predict(frame[["f", "x", "y"]])
moved = frame[["f", "x", "y"]].assign(x=frame["x"].median())
print(
    "W1(original, all x moved to median):",
    round(WassersteinDistance().compute(original, model.predict(moved)), 4),
)
print(
    "Same through the XWhy-style router:",
    round(calculate_distance("wasserstein", original, model.predict(moved)), 4),
)

# 2. Locality distances of a geo pool.
explainer = GeoSMILEExplainer(
    model,
    feature_columns=["f"],
    spatial_columns=["x", "y"],
    spatial_unit_id="zone_id",
    num_perturbations=300,
)
context = explainer.prepare(frame)
geo = explainer.explain(context, branch="geo")
masks = geo.surrogate.masks  # 1 = zone masked
coalition = coalition_distance(masks, "geo")  # share of zones masked
variants = geo_distance_variants(context, masks)
print("\nFirst 5 perturbations:")
print(
    pd.DataFrame(
        {
            "coalition (share masked)": coalition[:5],
            "coord displacement (m)": variants["coord_displacement"][:5],
            "cosine": variants["cosine"][:5],
        }
    )
    .round(3)
    .to_string()
)
