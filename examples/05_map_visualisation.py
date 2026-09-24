"""Maps of geo sensitivity: signed, absolute, and the top-player bar chart.

Run:  python examples/05_map_visualisation.py      (writes to examples/output/)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from geosmile import GeoSMILEExplainer
from geosmile.plots import plot_importance, plot_unit_map

OUT = Path(__file__).parent / "output"
rng = np.random.default_rng(4)
n, n_zones = 800, 60
zone = rng.integers(0, n_zones, n)
frame = pd.DataFrame(
    {
        "zone_id": zone,
        "x": rng.uniform(0, 100, n_zones)[zone] + rng.normal(0, 1, n),
        "y": rng.uniform(0, 100, n_zones)[zone] + rng.normal(0, 1, n),
        "f": rng.normal(size=n),
    }
)
target = frame["f"] + np.exp(-((frame["x"] - 70) ** 2 + (frame["y"] - 30) ** 2) / 300)
model = RandomForestRegressor(150, random_state=0).fit(frame[["f", "x", "y"]], target)

explainer = GeoSMILEExplainer(
    model,
    feature_columns=["f"],
    spatial_columns=["x", "y"],
    spatial_unit_id="zone_id",
    num_perturbations=600,
)
context = explainer.prepare(frame)
geo = explainer.explain(context, branch="geo")

# One value per row, taken from its zone's coefficient.
coefficient = dict(zip(geo.feature_names, geo.coefficients, strict=True))
per_row = np.array([coefficient[str(z)] for z in context.frame["zone_id"]])
coords = context.frame[["x", "y"]].to_numpy()

plot_unit_map(
    per_row,
    coords=coords,
    signed=True,
    title="Geo sensitivity (signed)",
    cbar_label="Signed geo SMILE coefficient",
    save_path=OUT / "geo_signed.png",
    show=False,
)
# The magnitude view is a companion only: geo units are RANKED by the signed
# coefficient, because |coef| also rewards large units whose rows barely move.
plot_unit_map(
    np.abs(per_row),
    coords=coords,
    signed=False,
    title="Geo sensitivity (magnitude; ranking uses the signed map)",
    cbar_label="|Geo SMILE coefficient|",
    save_path=OUT / "geo_abs.png",
    show=False,
)
plot_importance(geo, top_k=10, save_path=OUT / "geo_top10.png", show=False)
geo.plot(save_path=OUT / "geo_fidelity.png", show=False)
print("Wrote:", *sorted(p.name for p in OUT.glob("geo_*.png")))
