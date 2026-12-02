"""Figure 3: selected per-feature attribution maps, Geo-SMILE vs GeoShapley, readable.

Two predictors per city (strongest and weakest per-feature agreement), each a Geo-SMILE |
GeoShapley pair. 3 rows (cities) x 4 columns (2 pairs). Current 2024-kernel / gain-9 data.
The complete per-feature set is in the per-city pair figures.
"""
from __future__ import annotations
import sys, textwrap
from pathlib import Path
import numpy as np, pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PKG = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG.parent
OUT = PKG / "results" / "cross_case_comparison"
RESULTS = PKG / "results"
CANON_DATA = REPO_ROOT / "case_studies" / "_shared" / "case_data"  # reused: byte-identical to this module's prior local copy, verified at vendoring time
HULL_ALL = RESULTS / "hull"
HULL_GEOJSON = PKG / "case_studies" / "hull" / "reference_data" / "hull_lsoa_2021_official.geojson"
sys.path.insert(0, str(REPO_ROOT / "case_studies" / "_shared"))  # reused from the root repository
sys.path.insert(0, str(REPO_ROOT / "case_studies" / "hull" / "core"))  # reused from the root repository
import figure_style as fs  # noqa: E402
from hull_boundaries import hull_outline  # noqa: E402

SEL = {  # (strong, weak) per city, with display labels
    "Hull":    [("nightlife_count", "Nightlife venue count"), ("owner_occupied_pct", "% owner-occupied")],
    "Seattle": [("sqft_living", "Living area"), ("age", "Building age")],
    "Chicago": [("pct_bachelorORhigher", "% bachelor's+"), ("log_population_den", "Log population density")],
}


def hull_data():
    local = pd.read_csv(HULL_ALL / "feature_branch_local_effects.csv", dtype={"lsoa21cd": str})
    gs = pd.read_csv(HULL_ALL / "geoshapley_2024_kernel_test_rows_bg100.csv", dtype={"unit_id": str})
    gs["lsoa21cd"] = gs["unit_id"].str.split("__").str[0]
    g = gpd.read_file(HULL_GEOJSON); g["lsoa21cd"] = g["lsoa21cd"].astype(str)
    def get(p):
        s = local.groupby("lsoa21cd")[f"smile__{p}"].mean()
        v = gs.groupby("lsoa21cd")[f"svc__{p}"].mean()
        gg = g.set_index("lsoa21cd")
        codes = [c for c in gg.index if c in s.index and c in v.index]
        return gg.loc[codes], s.loc[codes].to_numpy(), v.loc[codes].to_numpy()
    return "hull", get


def v3_data(city):
    u = pd.read_csv(RESULTS / city / "units_explanations.csv", dtype={"unit_id": str})
    gs = pd.read_csv(CANON_DATA / "geoshapley" / city / "geoshapley_values.csv", dtype={"unit_id": str})
    u["unit_id"] = u["unit_id"].astype(str); gs["unit_id"] = gs["unit_id"].astype(str)
    def get(p):
        m = u.merge(gs[["unit_id", f"svc__{p}"]], on="unit_id")  # keep UTM_/unit_id for draw_units
        return m, m[f"feature_b__{p}"].to_numpy(), m[f"svc__{p}"].to_numpy()
    return city, get


LOADERS = {"Hull": hull_data, "Seattle": lambda: v3_data("seattle"), "Chicago": lambda: v3_data("chicago")}


def draw(ax, kind, frame, values, norm, outline=None):
    if kind == "hull":
        frame.assign(v=values).plot(ax=ax, column="v", cmap=fs.HULL_DIVERGING, norm=norm,
                                    edgecolor="white", linewidth=0.08)
        gpd.GeoSeries([outline], crs=frame.crs).plot(ax=ax, color="none", edgecolor=fs.INK, linewidth=0.5)
        ax.set_aspect("equal")
    else:
        fs.draw_units(ax, kind, frame, values, fs.HULL_DIVERGING, norm,
                      point_size=1.4 if kind == "seattle" else None, edge_width=0.05)
    ax.set_axis_off()


def main():
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.6), gridspec_kw=dict(hspace=0.28, wspace=0.04))
    for r, (city, loaderf) in enumerate(LOADERS.items()):
        kind, get = loaderf()
        outline = None
        for j, (p, lab) in enumerate(SEL[city]):
            frame, s, g = get(p)
            if kind == "hull" and outline is None:
                outline = hull_outline(frame.reset_index())
            norm = fs.signed_norm(np.concatenate([s, g]), pct=90)
            left, right = axes[r, 2 * j], axes[r, 2 * j + 1]
            draw(left, kind, frame, s, norm, outline)
            draw(right, kind, frame, g, norm, outline)
            mid = 0.5 * (left.get_position().x0 + right.get_position().x1)
            fig.text(mid, left.get_position().y1 + 0.004, lab, ha="center", va="bottom",
                     fontsize=8.5, fontweight="bold", color=fs.INK)
            for ax, who in ((left, "Geo-SMILE"), (right, "GeoShapley")):
                fig.text(0.5 * (ax.get_position().x0 + ax.get_position().x1),
                         ax.get_position().y1 - 0.004, who, ha="center", va="top",
                         fontsize=6.5, color=fs.INK_MUTED)
        axes[r, 0].text(-0.06, 0.5, city, transform=axes[r, 0].transAxes, fontsize=12,
                        fontweight="bold", rotation=90, va="center", ha="center", color=fs.INK)
    fig.suptitle("Selected per-feature attributions, Geo-SMILE vs GeoShapley "
                 "(strongest and weakest per city)", fontsize=11, fontweight="bold", color=fs.INK, y=0.995)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"selected_feature_maps.{ext}", dpi=200, facecolor="white", bbox_inches="tight")
    print("wrote selected_feature_maps.{png,pdf}")


if __name__ == "__main__":
    main()
