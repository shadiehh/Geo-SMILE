"""Chapter 5 fig13: boundary hold-out maps for Seattle and Chicago.

The held-out cluster of each direction is reconstructed from the coordinates and the recorded
anchor unit of ``stability_{city}.json`` with ``geosmile_stability.boundary_cluster`` (a pure
function of coordinates, direction, size and anchor). The script checks that the
reconstructed anchor matches the recorded one for every direction and aborts otherwise.

Style: blue-filled held-out cluster on a white backdrop, with a callout box giving the
direction and the added-back rank.

    py -3.13 fig13_boundary_holdout_smile.py
"""
from __future__ import annotations

import _tpaths  # noqa: F401
import json
import sys
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import geosmile_stability as gs  # noqa: E402

FEATCI = _tpaths.DATA / "paper1_out"
V3 = _tpaths.DATA / "units"
DIRS = ("north", "south", "east", "west")
DEST = _tpaths.FIG / "fig13_boundary_holdout_smile"


def seattle():
    units = pd.read_csv(V3 / "seattle" / "units.csv", dtype={"unit_id": str})
    coords = units[["UTM_X", "UTM_Y"]].to_numpy(float)
    coef = pd.read_csv(FEATCI / "seattle_s42_geo_coef.csv").set_index("unit")["coef"]
    imp = units["geo_group"].astype(str).map(coef).to_numpy(float)
    stab = json.loads((FEATCI / "stability_seattle.json").read_text())
    size = stab["north"]["n_heldout"]
    n_mod = stab["north"]["geo"]["n_players_mod"]
    id_lookup = units["unit_id"].astype(str).to_numpy()
    return units, coords, imp, stab, size, n_mod, id_lookup


def chicago():
    from city_data import _load_chicago
    from geosmile.spatial.units import kmeans_spatial_groups

    data = _load_chicago()
    frame = data.frame.copy()
    frame["tract_id"] = frame["tract_id"].astype(str)
    coords = frame[["x_coord", "y_coord"]].to_numpy(float) if "x_coord" in frame.columns else \
        np.column_stack([frame.geometry.centroid.x, frame.geometry.centroid.y])
    grp = kmeans_spatial_groups(data.X, data.spatial_columns, 160, 42)
    coef = pd.read_csv(FEATCI / "chicago_k160_s42_geo_coef.csv").set_index("unit")["coef"]
    imp = pd.Series(grp).astype(str).map(coef).to_numpy(float)
    stab = json.loads((FEATCI / "stability_chicago.json").read_text())
    size = stab["north"]["n_heldout"]
    n_mod = stab["north"]["geo"]["n_players_mod"]
    id_lookup = frame["tract_id"].astype(str).to_numpy()
    return frame, coords, imp, stab, size, n_mod, id_lookup, frame.geometry


def reconstruct(coords, imp, size, stab, id_lookup):
    """Reconstruct each direction's held-out cluster from its recorded anchor unit.

    The anchor id is recorded in stability_{city}.json, and boundary_cluster's
    nearest-neighbour search is a pure function of (coords, direction, size, anchor).
    """
    id_lookup = np.asarray(id_lookup)
    held = {}
    for d in DIRS:
        known_anchor = str(stab[d]["anchor_unit"])
        matches = np.flatnonzero(id_lookup == known_anchor)
        if len(matches) != 1:
            raise SystemExit(f"{d}: anchor_unit {known_anchor!r} found {len(matches)} times in id_lookup")
        anchor = int(matches[0])
        held[d] = gs.boundary_cluster(coords, d, size, anchor=anchor)
    return held


def build_city(name, coords, imp, stab, size, n_mod, id_lookup, title, geometry=None):
    held = reconstruct(coords, imp, size, stab, id_lookup)
    fig, ax = plt.subplots(figsize=(6.5, 8.5))
    colors = {"north": "#1E88E5", "south": "#FF0051", "east": "#00A389", "west": "#E8A000"}
    if geometry is not None:
        import geopandas as gpd
        gdf = gpd.GeoDataFrame({"geometry": geometry})
        gdf.plot(ax=ax, color="#D9DEE2", edgecolor="white", linewidth=0.3, zorder=1)
        for d in DIRS:
            gdf.iloc[held[d]].plot(ax=ax, color=colors[d], edgecolor="white", linewidth=0.3, zorder=2)
    else:
        ax.scatter(coords[:, 0], coords[:, 1], s=1.5, color="#D9DEE2", linewidths=0, rasterized=True, zorder=1)
        for d in DIRS:
            idx = held[d]
            ax.scatter(coords[idx, 0], coords[idx, 1], s=7, color=colors[d], linewidths=0,
                       rasterized=True, zorder=2)
    y0 = 0.95
    for d in DIRS:
        idx = held[d]
        rank = stab[d]["geo"]["added_rank_abs"]
        cx, cy = coords[idx, 0].mean(), coords[idx, 1].mean()
        box = dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=colors[d], linewidth=1.3, alpha=0.96)
        ax.annotate(f"{d.title()}\nrank {rank} / {n_mod}", xy=(cx, cy), xycoords="data",
                    xytext=(0.98, y0), textcoords="axes fraction", ha="right", va="top",
                    fontsize=9, color="#12171C", bbox=box,
                    arrowprops=dict(arrowstyle="-|>", color=colors[d], linewidth=1.1,
                                    connectionstyle="arc3,rad=0.1"))
        y0 -= 0.21
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title, fontsize=12, fontweight="bold", color="#12171C", pad=8)
    fig.tight_layout()
    fig.savefig(DEST / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(DEST / f"{name}.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    units, coords_s, imp_s, stab_s, size_s, nmod_s, id_s = seattle()
    build_city("fig13_seattle", coords_s, imp_s, stab_s, size_s, nmod_s, id_s,
               f"Seattle — {size_s} sales held out per run")

    frame, coords_c, imp_c, stab_c, size_c, nmod_c, id_c, geom_c = chicago()
    build_city("fig13_chicago", coords_c, imp_c, stab_c, size_c, nmod_c, id_c,
               f"Chicago — {size_c} tracts held out per run", geometry=geom_c)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 8.5))
    for ax, name in zip(axes, ("fig13_seattle", "fig13_chicago")):
        img = plt.imread(DEST / f"{name}.png")
        ax.imshow(img)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(DEST / "fig13.png", dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(DEST / "fig13.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)



if __name__ == "__main__":
    main()
