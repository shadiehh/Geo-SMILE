"""Chapter 5 fig17: Chicago Geo-SMILE (coordinate-excluded branch) against TreeSHAP, spatial
comparison for all nine non-spatial players.

    py -3.13 fig17_chicago_shap_maps_smile.py
"""
from __future__ import annotations

import _tpaths  # noqa: F401
import shutil
import sys
import textwrap
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

FEATCI = _tpaths.DATA / "paper1_out"
TREESHAP = _tpaths.DATA / "treeshap" / "treeshap_values.csv"
V3 = _tpaths.DATA / "units"
DEST = _tpaths.FIG / "fig17_chicago_shap_maps_smile"
import figure_style as fs  # noqa: E402

INK, INK_MUTED = "#12171C", "#57646D"


def load():
    from city_data import _load_chicago

    data = _load_chicago()
    frame = data.frame.copy()
    frame["tract_id"] = frame["tract_id"].astype(str)
    gdf = gpd.GeoDataFrame(frame[["tract_id", "geometry"]], geometry="geometry", crs="EPSG:32616")

    loc = pd.read_csv(FEATCI / "chicago_s42_feature_coef_local.csv").drop(columns=["Unnamed: 0"], errors="ignore")
    units = pd.read_csv(V3 / "chicago" / "units.csv", dtype={"unit_id": str})
    assert len(loc) == len(units) == len(gdf)
    players = list(loc.columns)
    loc = loc.assign(unit_id=units["unit_id"].to_numpy())
    gdf = gdf.merge(loc, left_on="tract_id", right_on="unit_id", how="inner")

    shap = pd.read_csv(TREESHAP, dtype={"unit_id": str})
    gdf = gdf.merge(shap, on="unit_id", how="inner")
    assert len(gdf) == len(loc)
    return gdf, players


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    gdf, players = load()
    order = list(gdf[players].abs().mean().sort_values(ascending=False).index)

    n_per_row = 3
    rows = int(np.ceil(len(order) / n_per_row))
    fig, axes = plt.subplots(rows, 2 * n_per_row, figsize=(170 / 25.4, 2.3 * rows),
                             gridspec_kw=dict(hspace=0.38, wspace=0.05))
    for i, player in enumerate(order):
        g = gdf[player].to_numpy(float)
        s = gdf[f"phi__{player}"].to_numpy(float)
        vmax = max(float(np.percentile(np.abs(np.concatenate([g, s])), 90)), 1e-9)
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        left = axes[i // n_per_row][2 * (i % n_per_row)]
        right = axes[i // n_per_row][2 * (i % n_per_row) + 1]
        for ax, values in ((left, g), (right, s)):
            gdf.assign(v=values).plot(ax=ax, column="v", cmap=fs.HULL_DIVERGING, norm=norm,
                                      edgecolor="white", linewidth=0.08)
            ax.set_axis_off()
            ax.set_aspect("equal")
        label = fs.PLAYER_LABELS.get(player, player)
        wrapped = "\n".join(textwrap.wrap(label, 20))
        mid_x = 0.5 * (left.get_position().x0 + right.get_position().x1)
        top_y = left.get_position().y1
        fig.text(mid_x, top_y + 0.012, wrapped, ha="center", va="bottom", fontsize=7.5,
                 fontweight="bold", color=INK)
        for ax, name in ((left, "Geo-SMILE"), (right, "TreeSHAP")):
            fig.text(0.5 * (ax.get_position().x0 + ax.get_position().x1), top_y + 0.003, name,
                     ha="center", va="bottom", fontsize=6.3, color=INK_MUTED)
    for ax in axes.flat[2 * len(order):]:
        ax.set_visible(False)
    fig.suptitle("Chicago: Geo-SMILE (coordinate-excluded branch) vs TreeSHAP, per-tract local effects",
                 fontsize=10, fontweight="bold", color=INK, y=1.01)
    fig.savefig(DEST / "fig17.png", dpi=250, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(DEST / "fig17.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved fig17")



if __name__ == "__main__":
    main()
