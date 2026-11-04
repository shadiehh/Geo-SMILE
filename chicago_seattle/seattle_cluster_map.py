"""Seattle per-player GeoSensitivity (random donors, G = 100) with named clusters A-F.

Reads outputs/seattle_per_player/g100/geo_importance.csv and the sale table of seattle_support_sweep;
no model is run. Clusters are sets of KMeans groups chosen by centroid latitude/longitude (UTM 10N ->
WGS84); each is outlined by the convex hull of its member sales and its ranks are reported in the text,
computed here, not typed. Writes outputs/seattle_per_player/g100/sea_geo_sensitivity_clusters.png/.pdf.
    py -3.13 seattle_cluster_map.py
"""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import ConnectionPatch, Polygon  # noqa: E402
from pyproj import Transformer  # noqa: E402
from shapely.geometry import MultiPoint  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

import figure_style as fs  # noqa: E402
from seattle_support_sweep import DEST as SWEEP  # noqa: E402

G100 = SWEEP.parent / "seattle_per_player" / "g100"
CITY = "seattle"
HIGH, LOW, GREY = "#8E1B6E", "#1F5FA8", "#6B7280"


def main() -> None:
    pts = pd.read_csv(SWEEP / "point_sensitivity.csv")
    coef = pd.read_csv(G100 / "geo_importance.csv", dtype={"player": str}).set_index("player")
    grp = pts.groupby("group_G100")[["UTM_X", "UTM_Y"]].mean()
    grp["lon"], grp["lat"] = Transformer.from_crs(32610, 4326, always_xy=True).transform(grp.UTM_X.values, grp.UTM_Y.values)
    grp = grp.join(coef)
    lat, lon, rank = grp["lat"], grp["lon"], grp["rank"]

    members = {
        "A": grp.index[lat.between(47.62, 47.69) & lon.between(-122.42, -122.27)],
        "B": grp.index[lat.between(47.55, 47.64) & lon.between(-122.25, -122.18)],
        "C": grp.index[(lat < 47.42) & (lon > -122.42)],              # mainland only: g34 is Vashon Island
        "D": rank.nlargest(3).index,                                   # the three lowest: West Seattle
        "E": grp.index[(lat > 47.69) & (lon < -122.25)],
        "F": grp.index[lat.between(47.50, 47.615) & lon.between(-122.33, -122.25)],
    }
    assert set(members["D"]) <= set(grp.index[lat.between(47.49, 47.59) & (lon < -122.35)]), "D is not West Seattle"
    r = {k: rank.loc[v].sort_values() for k, v in members.items()}
    top10 = lambda k: int((r[k] <= 10).sum())  # noqa: E731
    top20 = lambda k: int((r[k] <= 20).sum())  # noqa: E731
    med = lambda k: f"{r[k].median():.0f}"  # noqa: E731
    first = rank.idxmin()

    panels = {  # letter: (side, top y, colour, title, subtitle, body)
        "E": ("left", 0.95, LOW, "Cluster E: low northern band", "NORTH SEATTLE–SHORELINE",
              f"North of the Ship Canal, sensitivity drops quickly: {len(r['E'])} groups, median rank {med('E')} of 100, "
              f"including ranks {', '.join(str(int(v)) for v in r['E'].tail(4))}."),
        "A": ("left", 0.71, HIGH, "Cluster A: high core", "LAKE UNION–SHIP CANAL RING",
              f"Queen Anne, Fremont, Capitol Hill, Laurelhurst and Madison Park: {top10('A')} of the top 10 groups, "
              f"including rank 1 (Madison Park–Washington Park, {first}). Relocating these sales anywhere in the "
              "study area moves their own predicted prices most."),
        "D": ("left", 0.43, LOW, "Cluster D: low pocket", "WEST SEATTLE",
              f"The three lowest groups (ranks {int(r['D'].iloc[0])}–{int(r['D'].iloc[-1])}): relocating these "
              "sales barely changes their predicted prices."),
        "C": ("left", 0.22, HIGH, "Cluster C: southern high belt", "SOUTH KING COUNTY",
              f"Federal Way, Kent and Auburn: {len(r['C'])} groups, median rank {med('C')}, {top20('C')} of the top 20. "
              "Broader and less concentrated than Cluster A."),
        "B": ("right", 0.87, HIGH, "Cluster B: eastside peak", "LAKE WASHINGTON EAST SHORE",
              f"Medina–Clyde Hill and the west Bellevue / Mercer Island shore mirror Cluster A across the lake: "
              f"ranks {', '.join(str(int(v)) for v in r['B'])}."),
        "F": ("right", 0.58, LOW, "Cluster F: quiet corridor", "CENTRAL AND SOUTH-EAST SEATTLE",
              f"Central District, Beacon Hill and Rainier Valley (median rank {med('F')}): a pale corridor directly "
              "south of the rank-1 core, separating the two high areas A and C."),
    }

    u = pts[["unit_id", "UTM_X", "UTM_Y"]].astype({"unit_id": str})
    beta = pts["group_G100"].map(coef["coefficient"]).to_numpy()
    with fs.hull_style():
        fig = plt.figure(figsize=(16.5, 11.0))
        ax = fig.add_axes([0.285, 0.07, 0.40, 0.89])
        norm = fs.geo_norm(beta)
        fs.draw_units(ax, CITY, u, beta, fs.GEO_SENS_CMAP, norm)
        fs.add_basemap(ax, CITY)
        ax.set_axis_off()
        cax = fig.add_axes([0.695, 0.30, 0.011, 0.45])
        fig.colorbar(plt.cm.ScalarMappable(cmap=fs.GEO_SENS_CMAP, norm=norm), cax=cax).set_label(
            fs.GEO_SENS_LABEL, color=fs.INK_MUTED, fontsize=10)

        label_at = {}
        for k, groups in members.items():
            colour = HIGH if panels[k][2] == HIGH else LOW
            # union of the member groups' own hulls, closed and smoothed: follows the groups, not the gaps
            shapes = [MultiPoint(pts.loc[pts["group_G100"] == g, ["UTM_X", "UTM_Y"]].to_numpy()).convex_hull.buffer(350)
                      for g in groups]
            area = unary_union(shapes).buffer(900).buffer(-700)
            parts = list(getattr(area, "geoms", [area]))
            for part in parts:
                ax.add_patch(Polygon(np.asarray(part.exterior.coords), closed=True, fill=False, edgecolor=colour,
                                     linestyle=(0, (4, 3)), linewidth=1.5, zorder=5))
            c = np.asarray(max(parts, key=lambda q: q.area).representative_point().coords[0])
            label_at[k] = c
            ax.text(*c, k, fontsize=15, fontweight="bold", color=colour, ha="center", va="center", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))

        for k, (side, y, colour, title, sub, body) in panels.items():
            x = 0.012 if side == "left" else 0.80
            fig.text(x, y, title, fontsize=13.5, fontweight="bold", color=colour, va="top")
            fig.text(x, y - 0.03, sub, fontsize=9.5, color=GREY, va="top")
            fig.text(x, y - 0.058, textwrap.fill(body, 40 if side == "left" else 34), fontsize=10.5, color=fs.INK, va="top", linespacing=1.35,
                     bbox=dict(boxstyle="square,pad=0.6", facecolor="white", edgecolor=colour, linewidth=1.2))
            anchor = (0.268 if side == "left" else 0.797, y - 0.012)
            fig.add_artist(ConnectionPatch(xyA=anchor, coordsA=fig.transFigure, xyB=tuple(label_at[k]),
                                           coordsB=ax.transData, color=colour, linewidth=1.0, alpha=0.8))

        fig.text(0.80, 0.27, "Reading the map", fontsize=12, fontweight="bold", color=fs.INK, va="top")
        fig.text(0.80, 0.24, textwrap.fill(
            "Darker = a group's own predictions move more when it is relocated anywhere in the study area "
            "(random-donor operator, per-player response, 100 KMeans groups, K = 50, N = 4,000). The sign is "
            "not a direction of price change. Restricting donors to one part of the area changes the ranking. "
            "Not causal effects.", 38), fontsize=9.5, color=fs.INK_MUTED, va="top", linespacing=1.35)
        fig.suptitle("Seattle — GeoSensitivity clusters (random donors, per-player)", x=0.485, y=0.995,
                     fontsize=16, fontweight="bold", color=fs.INK)
        out = G100 / "sea_geo_sensitivity_clusters"
        fig.savefig(out.with_suffix(".png"), dpi=fs.MAP_DPI, bbox_inches="tight", facecolor="white")
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig)
    for k in "ABCDEF":
        print(k, len(r[k]), "groups, ranks", list(map(int, r[k])))
    print(f"saved {out}.png")


if __name__ == "__main__":
    main()
