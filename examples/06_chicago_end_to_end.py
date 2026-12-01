"""Realistic end-to-end run: Chicago ride-hailing demand, 795 census tracts.

Data: Li (2022), ``case_studies/chicago/data/chicago_tnp_cached.geojson``. One geo
player per tract (tracts are already an areal partition). The published run
uses XGBoost and 4,000 perturbations; defaults here are smaller so the example
finishes in a few minutes. The geo branch has 795 players, so its fidelity needs
the full budget: weighted R2 is about 0.2 at N = 300 and 0.93 at N = 4,000.

Run:  python examples/06_chicago_end_to_end.py [n_perturbations]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from geosmile import GeoSMILEExplainer
from geosmile.evaluation import att
from geosmile.plots import plot_unit_map

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent / "output"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 600

tracts = gpd.read_file(
    ROOT / "case_studies" / "chicago" / "data" / "chicago_tnp_cached.geojson"
)
# The file is labelled EPSG:4326 but holds Illinois State Plane feet (EPSG:3435);
# fix the label, then project to UTM 16N metres like the published pipeline.
tracts = tracts.set_crs("EPSG:3435", allow_override=True).to_crs("EPSG:32616")
features = [
    "pct_18to34",
    "pct_white",
    "pct_bachelorORhigher",
    "pct_no_vehicle",
    "population_den",
    "job_entropy",
    "network_den",
    "TripMiles_mean",
    "pct_share",
]
frame = pd.DataFrame(tracts.drop(columns="geometry"))
frame["population_den"] = np.log1p(frame["population_den"])
centroids = tracts.geometry.centroid
frame["x_coord"], frame["y_coord"] = centroids.x, centroids.y
frame["tract_id"] = [f"t{i:03d}" for i in range(len(frame))]
y = np.log1p(frame["TripCount"])  # log1p(trips): % change = 100 * expm1(effect)

try:
    from xgboost import XGBRegressor

    model = XGBRegressor(
        n_estimators=400, max_depth=5, learning_rate=0.05, random_state=42
    )
except ImportError:
    model = RandomForestRegressor(n_estimators=300, random_state=42)
model.fit(frame[[*features, "x_coord", "y_coord"]], y)

explainer = GeoSMILEExplainer(
    model,
    feature_columns=features,
    spatial_columns=["x_coord", "y_coord"],
    spatial_unit_id="tract_id",
    num_perturbations=N,
    seed=42,
)
context = explainer.prepare(frame)
feature = explainer.explain(context, branch="feature")
geo = explainer.explain(context, branch="geo")

print(f"Feature branch, weighted R2 {feature.metrics.weighted_r2:.3f}:")
print(feature.importance.head(5).to_string(index=False))
print(
    f"\nGeo branch over {context.units.n_players} tracts, "
    f"weighted R2 {geo.metrics.weighted_r2:.3f}"
)

consistent = att.consistency(
    explainer, context, "feature", seeds=[42, 7], num_perturbations=N
)
print(
    "\nATT consistency of the Feature branch over two seeds: rank Spearman "
    f"{consistent['rank_spearman_mean']:.3f}, top-20% Jaccard "
    f"{consistent['top_20pct_jaccard_mean']:.3f}"
)

# GeoSensitivity is reported in the keep orientation: minus the relocation coefficient.
coefficient = dict(zip(geo.feature_names, geo.coefficients, strict=True))
values = -np.array([coefficient[t] for t in context.frame["tract_id"]])
plot_unit_map(
    values,
    geometry=tracts.geometry,
    signed=True,
    crs=str(tracts.crs),
    title="Chicago: GeoSensitivity (keep orientation)",
    cbar_label="GeoSensitivity",
    footer=f"{len(values)} tracts, one geo player each; N = {N}. Not causal effects.",
    save_path=OUT / "chicago_geo_signed.png",
    show=False,
)
print("Wrote", OUT / "chicago_geo_signed.png")
