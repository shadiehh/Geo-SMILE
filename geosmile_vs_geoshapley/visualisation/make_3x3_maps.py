"""3x3 location-attribution map in paper 2's house style, on CURRENT (2024-kernel) data.

Rows  : Hull, Seattle, Chicago            (paper 2 order)
Cols  : GeoSensitivity (Geo branch, signed) | Location Feature Effect (feature-attribution branch,
        joint location player) | GeoShapley phi_GEO (Li 2024 KERNEL)

Style is paper 2's: imported verbatim from figure_style.py -- HULL_DIVERGING blue->white->pink
(#1E88E5 / #FF0051), TwoSlopeNorm centred at 0 at the 98th percentile of |value|, polygons for
Hull/Chicago, point scatter for Seattle, horizontal colourbars, no basemap (matching the existing
three_city_geosensitivity_vs_geoshapley figure). Columns 2 and 3 are two estimates of the SAME
joint-location quantity, so within a city they share one colour scale (the attenuation is the
point); column 1 (GeoSensitivity) keeps its own.

Data differs from the paper 2 figure only in being CURRENT:
  * GeoShapley phi_GEO = the Li (2024) KERNEL run (geoshapley_provenance/outputs/geoshapley2024),
    not the earlier tree explainer.
  * Hull = the spatial_gain9 10-player model, all 4,704 rows, per-LSOA mean.
  * Seattle GeoSensitivity = the adopted per-player G100 design (geosmile_v3's stored
    geo_sensitivity there is the superseded median-point branch), joined via geo_group.
  * Chicago / Hull GeoSensitivity = their stored adopted-design signed coefficients.

    py -3.13 make_3x3_maps.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

PKG = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG.parent
OUT = PKG / "results" / "cross_case_comparison"
PAPER_CS = REPO_ROOT / "case_studies" / "_shared"  # reused from the root repository
HULL_CORE = REPO_ROOT / "case_studies" / "hull" / "core"  # reused from the root repository
RESULTS = PKG / "results"
CANON_DATA = REPO_ROOT / "case_studies" / "_shared" / "case_data"  # reused: byte-identical to this module's prior local copy, verified at vendoring time
# The OFFICIAL ONS boundaries (OFFICIAL_CACHE in hull_boundaries.py), NOT hull_lsoa_boundaries.geojson
# -- that file is the Voronoi APPROXIMATION (VORONOI_CACHE, ~1,686 vertices, angular/"funny"); the
# official set has the real ~6,039-vertex LSOA shapes, which is what paper 2's load_boundaries uses.
HULL_GEOJSON = PKG / "case_studies" / "hull" / "reference_data" / "hull_lsoa_2021_official.geojson"
HULL_ALL = RESULTS / "hull"
SEA_PP = RESULTS / "seattle" / "geo_per_player_G100.csv"

sys.path.insert(0, str(PAPER_CS))
sys.path.insert(0, str(HULL_CORE))
import figure_style as fs  # noqa: E402  (paper 2's validated style + draw helpers)

COLUMNS = [("geosensitivity", "GeoSensitivity\n(Geo branch)"),
           ("location_effect", "Location Feature Effect\n(feature-attribution branch)"),
           ("geoshapley_geo", "GeoShapley " + r"$\phi_{GEO}$")]


def hull_data():
    g = gpd.read_file(HULL_GEOJSON); g["lsoa21cd"] = g["lsoa21cd"].astype(str)
    rows = pd.read_csv(HULL_ALL / "row_level_comparison.csv")
    rows["lsoa21cd"] = rows["lsoa21cd"].astype(str)
    by = rows.groupby("lsoa21cd")[["smile__location", "geo_intrinsic"]].mean()
    geo = pd.read_csv(HULL_ALL / "geo_per_player.csv")[["lsoa21cd", "geo_coefficient"]]
    geo["lsoa21cd"] = geo["lsoa21cd"].astype(str)
    gdf = g.merge(by, on="lsoa21cd").merge(geo, on="lsoa21cd").rename(columns={
        "geo_coefficient": "geosensitivity", "smile__location": "location_effect",
        "geo_intrinsic": "geoshapley_geo"})
    from hull_boundaries import hull_outline
    return "hull", gdf, hull_outline(gdf)


def chicago_data():
    u = pd.read_csv(RESULTS / "chicago" / "units_explanations.csv", dtype={"unit_id": str})
    gs = pd.read_csv(CANON_DATA / "geoshapley" / "chicago" / "geoshapley_values.csv",
                     usecols=["unit_id", "geo_intrinsic"], dtype={"unit_id": str})
    df = u[["unit_id", "geo_sensitivity", "feature_b__location"]].merge(gs, on="unit_id")
    df = df.rename(columns={"geo_sensitivity": "geosensitivity",
                            "feature_b__location": "location_effect",
                            "geo_intrinsic": "geoshapley_geo"})
    return "chicago", df, None


def seattle_data():
    u = pd.read_csv(RESULTS / "seattle" / "units_explanations.csv", dtype={"unit_id": str})
    gs = pd.read_csv(CANON_DATA / "geoshapley" / "seattle" / "geoshapley_values.csv",
                     usecols=["unit_id", "geo_intrinsic"], dtype={"unit_id": str})
    assert list(u["unit_id"]) == list(gs["unit_id"]), "seattle order mismatch"
    coef = pd.read_csv(SEA_PP).set_index("player")["coefficient"]
    df = u.copy()
    df["geosensitivity"] = coef.loc[u["geo_group"].astype(str)].to_numpy()   # adopted per-player design
    df["location_effect"] = u["feature_b__location"].to_numpy()
    df["geoshapley_geo"] = gs["geo_intrinsic"].to_numpy()
    return "seattle", df, None


def vmax(v) -> float:
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return max(float(np.percentile(np.abs(v), 98)), 1e-9)


def draw(ax, city, data, column, lim):
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    if city == "hull":
        data.plot(ax=ax, column=column, cmap=fs.HULL_DIVERGING, norm=norm,
                  edgecolor="white", linewidth=0.1)
        outline = draw.outline
        if outline is not None:
            gpd.GeoSeries([outline], crs=data.crs).plot(ax=ax, color="none",
                                                        edgecolor=fs.INK, linewidth=0.8)
        ax.set_aspect("equal")
    else:
        fs.draw_units(ax, city, data, data[column].to_numpy(float), fs.HULL_DIVERGING, norm,
                      point_size=1.2 if city == "seattle" else None,
                      edge_width=0.05 if city == "chicago" else 0.15)
    ax.set_axis_off()
    return plt.cm.ScalarMappable(cmap=fs.HULL_DIVERGING, norm=norm)


def main() -> None:
    cities = [hull_data(), seattle_data(), chicago_data()]
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 13.5))
    for r, (city, data, outline) in enumerate(cities):
        draw.outline = outline
        # cols 2 & 3 share one scale (same joint-location quantity); col 1 its own.
        loc_lim = vmax(np.concatenate([np.asarray(data["location_effect"], float),
                                       np.asarray(data["geoshapley_geo"], float)]))
        for c, (col, title) in enumerate(COLUMNS):
            ax = axes[r, c]
            lim = vmax(data[col]) if c == 0 else loc_lim
            sm = draw(ax, city, data, col, lim)
            cb = fig.colorbar(sm, ax=ax, shrink=0.75, pad=0.02, orientation="horizontal",
                              location="bottom")
            cb.ax.tick_params(labelsize=7, colors=fs.INK_MUTED, length=0)
            cb.outline.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
            if c == 0:
                ax.text(-0.05, 0.5, city.capitalize(), transform=ax.transAxes, fontsize=12,
                        fontweight="bold", rotation=90, va="center", ha="center", color=fs.INK)
    fig.suptitle("GeoSensitivity and the joint location player: Geo-SMILE vs GeoShapley "
                 r"$\phi_{GEO}$ (Li 2024 kernel), three cities", fontsize=13, fontweight="bold",
                 y=0.995, color=fs.INK)
    fig.tight_layout(rect=(0.02, 0.0, 1, 0.97))
    png, pdf = OUT / "three_city_3x3_maps.png", OUT / "three_city_3x3_maps.pdf"
    fig.savefig(png, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {png}\nwrote {pdf}")


if __name__ == "__main__":
    main()
