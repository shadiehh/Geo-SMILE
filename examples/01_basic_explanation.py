"""Basic Geo-SMILE explanation: one model, a Feature branch and a Geo branch.

Run:  python examples/01_basic_explanation.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from geosmile import GeoSMILEExplainer

rng = np.random.default_rng(0)
n_rows, n_zones = 600, 40
zone = rng.integers(0, n_zones, size=n_rows)
frame = pd.DataFrame(
    {
        "zone_id": zone,
        "easting": rng.uniform(0, 100, n_zones)[zone] + rng.normal(0, 0.5, n_rows),
        "northing": rng.uniform(0, 100, n_zones)[zone] + rng.normal(0, 0.5, n_rows),
        "income": rng.normal(size=n_rows),
        "density": rng.normal(size=n_rows),
        "noise": rng.normal(size=n_rows),
    }
)
# The target depends on income, density and on location (a bowl in easting).
y = (
    3.0 * frame["income"]
    - 1.5 * frame["density"]
    + 0.05 * (frame["easting"] - 50) ** 2 / 25
    + rng.normal(0, 0.5, n_rows)
)

features, spatial = ["income", "density", "noise"], ["easting", "northing"]
model = RandomForestRegressor(n_estimators=200, random_state=42).fit(
    frame[features + spatial], y
)

explainer = GeoSMILEExplainer(
    model,
    feature_columns=features,
    spatial_columns=spatial,
    spatial_unit_id="zone_id",  # one geo player per zone
    num_perturbations=500,  # the published runs use 4,000
    seed=42,
)
context = explainer.prepare(frame)  # predictions, baseline and units, computed once

feature = explainer.explain(context, branch="feature")
geo = explainer.explain(context, branch="geo")

print("Feature branch (ranked by |coefficient|):")
print(feature.importance.to_string(index=False))
print(f"\nHeld-out fidelity: weighted R2 = {feature.metrics.weighted_r2:.3f}")
print(f"Kernel chosen: {feature.surrogate.best_kernel}")

print("\nGeo branch, top 5 zones (ranked by the SIGNED coefficient):")
print(geo.importance.head().to_string(index=False))
print(f"\nHeld-out fidelity: weighted R2 = {geo.metrics.weighted_r2:.3f}")
