"""city_data.py -- one loader for both case-study datasets.

Gives Chicago and Seattle a single shape so the pipelines and the model-selection
benchmark can treat them interchangeably. Mirrors how each city's original script
prepared its data; nothing is re-derived differently.

  Chicago  Ziqi Li's ride-hailing tract panel (SHAP_spatial_data_paper/chicago_tnp.geojson).
           Target log_trip_demand = log1p(TripCount).
           9 non-spatial players + projected centroid coordinates.
  Seattle  Li's King County "Home Sales" panel (geoshapley/data/seattle_sample_all.csv),
           16,581 sales. Target log_price. 8 housing attributes + UTM coordinates.
           This is the dataset behind the published XGBoost out-of-sample R2 of 0.908,
           which doubles as a correctness check on the loader and the model config.

Coordinates are part of the model's inputs in both cities (the unified-model design),
but are never maskable players in the feature branch -- the geo branch owns them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CITIES = ("chicago", "seattle")

CHICAGO_URL = (
    "https://raw.githubusercontent.com/Ziqi-Li/"
    "SHAP_spatial_data_paper/main/Notebooks/chicago_tnp.geojson"
)
CHICAGO_CACHE = DATA / "chicago_tnp_cached.geojson"

SEATTLE_URL = "https://raw.githubusercontent.com/Ziqi-Li/geoshapley/main/data/seattle_sample_all.csv"
# Full 16,581-record panel first; the 1k file is Li's own subsample and only a fallback.
SEATTLE_SOURCES = (
    DATA / "seattle_sample_all.csv",
    Path("/kaggle/input/datasets/shadiemohammadi/ziqi-seattle/seattle_sample_all.csv"),
    Path("/kaggle/input/datasets/shadiemohammadi/ziqi-seattle/seattle_sample_1k.csv"),
    ROOT.parent / "interpreter LLM" / "map_pipeline_seattle" / "seattle_sample_1k.csv",
)


@dataclass
class CityData:
    city: str
    X: pd.DataFrame            # model inputs: players + spatial columns
    y: pd.Series
    players: list[str]         # non-spatial, maskable feature-branch players
    spatial_columns: list[str]
    target: str
    unit_id: pd.Series         # per-row identifier (tract id / row index)
    n_geo_groups: int | None = 100
    """Geo-branch players: KMeans groups, or None for one player per spatial unit.

    Chicago's 795 census tracts are already an aggregated spatial unit, so each tract is
    its own player and no clustering is applied -- matching the original Chicago study.
    Seattle's 16,581 individual sales are not a spatial partition, so they are grouped
    into 100 KMeans clusters to give the geo branch estimable players.
    """
    frame: pd.DataFrame = field(repr=False, default=None)  # full source frame

    @property
    def feature_columns(self) -> list[str]:
        return list(self.X.columns)

    def __post_init__(self) -> None:
        leaked = [p for p in self.players if p in self.spatial_columns]
        if leaked:
            raise ValueError(f"Spatial leak: {leaked} are players and spatial columns")
        missing = [c for c in self.players + self.spatial_columns if c not in self.X.columns]
        if missing:
            raise ValueError(f"Missing model columns: {missing}")


def _load_chicago() -> CityData:
    import geopandas as gpd

    source = CHICAGO_CACHE if CHICAGO_CACHE.exists() else CHICAGO_URL
    gdf = gpd.read_file(source)

    gdf["log_trip_demand"] = np.log1p(gdf["TripCount"])
    gdf["log_population_den"] = np.log1p(gdf["population_den"])

    # The file reports EPSG:4326 but the coordinates behave as projected; this
    # override matches the original pipeline.
    gdf = gdf.set_crs("EPSG:3435", allow_override=True)
    gdf = gdf.to_crs("EPSG:32616").copy()
    gdf["x_coord"] = gdf.geometry.centroid.x
    gdf["y_coord"] = gdf.geometry.centroid.y
    gdf["tract_id"] = (
        gdf["Pickup Census Tract"].astype(str)
        if "Pickup Census Tract" in gdf.columns
        else np.arange(len(gdf)).astype(str)
    )

    players = [
        "pct_18to34", "pct_white", "pct_bachelorORhigher", "pct_no_vehicle",
        "log_population_den", "job_entropy", "network_den", "TripMiles_mean", "pct_share",
    ]
    spatial = ["x_coord", "y_coord"]
    target = "log_trip_demand"

    frame = (
        gdf[players + spatial + [target, "tract_id", "geometry"]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .reset_index(drop=True)
    )
    return CityData(
        city="chicago",
        X=frame[players + spatial].copy(),
        y=frame[target].copy(),
        players=players,
        spatial_columns=spatial,
        target=target,
        unit_id=frame["tract_id"],
        n_geo_groups=None,          # one geo player per census tract
        frame=frame,
    )


def _load_seattle() -> CityData:
    path = next((p for p in SEATTLE_SOURCES if p.exists()), None)
    data = pd.read_csv(path if path is not None else SEATTLE_URL)
    data = data.drop(columns=[c for c in data.columns if c.startswith("Unnamed")])

    players = ["bathrooms", "sqft_living", "sqft_lot", "grade", "condition", "waterfront", "view", "age"]
    spatial = ["UTM_X", "UTM_Y"]
    target = "log_price"

    frame = (
        data[players + spatial + [target]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .reset_index(drop=True)
    )
    return CityData(
        city="seattle",
        X=frame[players + spatial].copy(),
        y=frame[target].copy(),
        players=players,
        spatial_columns=spatial,
        target=target,
        unit_id=pd.Series(np.arange(len(frame)).astype(str), name="row_id"),
        n_geo_groups=100,           # individual sales clustered into spatial groups
        frame=frame,
    )


def load_city(city: str) -> CityData:
    city = city.lower()
    if city == "chicago":
        return _load_chicago()
    if city == "seattle":
        return _load_seattle()
    raise ValueError(f"Unknown city {city!r}; expected one of {CITIES}")


if __name__ == "__main__":
    for name in CITIES:
        d = load_city(name)
        print(f"{name:9s} rows={len(d.X):5d}  players={len(d.players)}  "
              f"model cols={len(d.feature_columns)}  target={d.target}")
