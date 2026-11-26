"""Chapter 5 Chicago figures: fig10 (GeoSensitivity map, 160 groups), fig11 (signed global
attributions), fig12 (location effect against GeoSensitivity) and fig18 (location effect
against the Li 2022 summed-coordinate SHAP effect).

Inputs are the coordinate-included Feature branch, the 160-group Geo branch, the GeoShapley
values and the TreeSHAP values.

    py -3.13 chapter5_chicago_figs_smile.py
"""
from __future__ import annotations

import _tpaths  # noqa: F401
import sys
import shutil
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

import figure_style as fs  # noqa: E402

FEATCI = _tpaths.DATA / "paper1_out"
G2024 = _tpaths.DATA / "geoshapley"
V3 = _tpaths.DATA / "units"
TREESHAP = _tpaths.DATA / "treeshap" / "treeshap_values.csv"
CITY = "chicago"
DEST = _tpaths.FIG / "chapter5_chicago_figs_smile"


def load():
    from city_data import _load_chicago
    from geosmile.spatial.units import kmeans_spatial_groups

    data = _load_chicago()
    frame = data.frame.copy()
    frame["tract_id"] = frame["tract_id"].astype(str)
    gdf = gpd.GeoDataFrame(frame[["tract_id", "geometry"]], geometry="geometry", crs="EPSG:32616")

    loc = pd.read_csv(FEATCI / "chicago_k160_s42_featci_coef_local.csv").drop(columns=["Unnamed: 0"], errors="ignore")
    units = pd.read_csv(V3 / "chicago" / "units.csv", dtype={"unit_id": str})
    gs = pd.read_csv(G2024 / "chicago" / "geoshapley_values.csv", dtype={"unit_id": str})
    assert len(loc) == len(units) == len(gs)
    players = [c for c in loc.columns if c != "location"]
    loc = loc.assign(unit_id=units["unit_id"].to_numpy())

    gdf = gdf.merge(loc, left_on="tract_id", right_on="unit_id", how="inner")
    gdf = gdf.merge(gs[["unit_id", "geo_intrinsic"]], on="unit_id", how="inner")
    gdf = gdf.rename(columns={"geo_intrinsic": "phi_geo"})
    assert len(gdf) == len(loc)

    grp = kmeans_spatial_groups(data.X, data.spatial_columns, 160, 42)
    gdf["geo_group"] = grp
    geo_coef = pd.read_csv(FEATCI / "chicago_k160_s42_geo_coef.csv").set_index("unit")["coef"]
    gdf["geosensitivity"] = gdf["geo_group"].astype(str).map(geo_coef).to_numpy(float)

    ts = pd.read_csv(TREESHAP,
                     dtype={"unit_id": str})
    gdf = gdf.merge(ts[["unit_id", "L_loc"]], on="unit_id", how="inner")
    assert len(gdf) == len(loc)
    return gdf, players


def fig10_geomap(gdf: gpd.GeoDataFrame) -> None:
    values = gdf["geosensitivity"].to_numpy(float)
    norm = TwoSlopeNorm(vmin=float(values.min()), vcenter=0.0, vmax=float(values.max()))
    with fs.hull_style():
        fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE[CITY])
        gdf.assign(v=values).plot(ax=ax, column="v", cmap=fs.HULL_DIVERGING, norm=norm,
                                  edgecolor="white", linewidth=0.1)
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set_title("Chicago — GeoSensitivity (signed, 160 KMeans groups)", fontsize=12,
                     fontweight="bold", color=fs.INK, pad=8)
        fs.hull_colorbar(fig, ax, fs.HULL_DIVERGING, norm, "Signed GeoSensitivity coefficient", shrink=0.75)
        fs.save(fig, DEST / "fig10.png", pdf=True)
    print("Saved fig10")


def fig11_signed_global(gdf: gpd.GeoDataFrame, players: list[str]) -> None:
    all_players = players + ["location"]
    net = gdf[all_players].mean()
    mag = gdf[all_players].abs().mean()
    order = mag.sort_values(ascending=True).index
    with fs.hull_style():
        fig, ax = plt.subplots(figsize=(170 / 25.4, 0.42 * len(order) + 1.7))
        y = np.arange(len(order))
        colours = [fs.SECOND if net[p] > 0 else fs.ACCENT for p in order]
        span = float(net.max() - net.min())
        vals = net[order].to_numpy()
        drawn = np.where(np.abs(vals) < 0.008 * span, np.sign(vals) * 0.008 * span, vals)
        ax.barh(y, drawn, height=0.62, color=colours, edgecolor=fs.PANEL, linewidth=1.0, zorder=2)
        ax.scatter(mag[order].to_numpy(), y, color=fs.INK, s=22, zorder=3, label="mean |local effect|")
        ax.axvline(0, color=fs.INK_MUTED, linewidth=0.9)
        ax.set_yticks(y, [fs.PLAYER_LABELS.get(p, p) for p in order])
        ax.set_xlabel("Net mean local attribution / mean |local effect| (log trips)")
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        xlo, xhi = ax.get_xlim()
        ax.set_xlim(xlo - 0.12 * (xhi - xlo), xhi + 0.12 * (xhi - xlo))
        for yi, value in zip(y, vals):
            digits = 4 if abs(value) < 0.001 else 3
            ax.text(value + (0.03 if value >= 0 else -0.03), yi, f"{value:+.{digits}f}",
                    va="center", ha="left" if value >= 0 else "right", fontsize=7.5, color=fs.INK)
        ax.set_title("Chicago: signed global player attributions (coordinate-included branch)",
                     loc="left", fontsize=9)
        fs.tight(fig)
        fs.save(fig, DEST / "fig11.png", pdf=True)
    print("Saved fig11")


def fig12_location_vs_sensitivity(gdf: gpd.GeoDataFrame) -> None:
    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 8.2))
        panels = [
            (axes[0], gdf["location"].to_numpy(float), "Location Feature Effect\n(coordinate-included branch)"),
            (axes[1], gdf["geosensitivity"].to_numpy(float), "GeoSensitivity\n(Geo branch, 160 groups)"),
        ]
        for ax, values, title in panels:
            vmax = max(float(np.percentile(np.abs(values), 98)), 1e-9)
            norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
            gdf.assign(v=values).plot(ax=ax, column="v", cmap=fs.HULL_DIVERGING, norm=norm,
                                      edgecolor="white", linewidth=0.1)
            ax.set_axis_off()
            ax.set_aspect("equal")
            ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
            fs.hull_colorbar(fig, ax, fs.HULL_DIVERGING, norm, "value (own scale)", shrink=0.8)
        fig.suptitle("Chicago: Location Feature Effect and GeoSensitivity (inversely "
                     "associated; Section~5.3.2)", fontsize=10, color=fs.INK)
        fs.tight(fig)
        fs.save(fig, DEST / "fig12.png", pdf=True)
    print("Saved fig12")


def fig18_location_vs_treeshap(gdf: gpd.GeoDataFrame) -> None:
    both = np.concatenate([gdf["location"].to_numpy(float), gdf["L_loc"].to_numpy(float)])
    vmax = max(float(np.percentile(np.abs(both), 98)), 1e-9)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 8.2))
        panels = [
            (axes[0], gdf["location"].to_numpy(float), "Geo-SMILE Location Feature Effect"),
            (axes[1], gdf["L_loc"].to_numpy(float), "Li (2022) summed-coordinate SHAP"),
        ]
        for ax, values, title in panels:
            gdf.assign(v=values).plot(ax=ax, column="v", cmap=fs.HULL_DIVERGING, norm=norm,
                                      edgecolor="white", linewidth=0.1)
            ax.set_axis_off()
            ax.set_aspect("equal")
            ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
            fs.hull_colorbar(fig, ax, fs.HULL_DIVERGING, norm, "log trips (shared scale)", shrink=0.8)
        fs.tight(fig)
        fs.save(fig, DEST / "fig18.png", pdf=True)
    print("Saved fig18")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    gdf, players = load()
    fig10_geomap(gdf)
    fig11_signed_global(gdf, players)
    fig12_location_vs_sensitivity(gdf)
    fig18_location_vs_treeshap(gdf)



if __name__ == "__main__":
    main()
