"""Per-feature attribution pair maps (Geo-SMILE | GeoShapley), paper 2 style, CURRENT 2024 data.

One figure per city; within it, one pair per feature player: left = Geo-SMILE feature-attribution
branch local coefficient, right = GeoShapley svc (primary + location synergy), on a shared
blue->white->pink scale per feature. Mirrors paper 2's build_feature_pair_maps.py exactly (reuses
its pair_grid / finish_pairs_figure layout and figure_style's draw helpers) but swaps in the
Li (2024) KERNEL GeoShapley values and Hull's spatial_gain9 all-rows run.

    py -3.13 make_feature_pair_maps.py
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PKG = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG.parent
OUT = PKG / "results" / "cross_case_comparison"
PAPER_CS = REPO_ROOT / "case_studies" / "_shared"  # reused from the root repository
HULL_CORE = REPO_ROOT / "case_studies" / "hull" / "core"  # reused from the root repository
BFP_DIR = Path(__file__).resolve().parent  # build_feature_pair_maps.py is colocated here
RESULTS = PKG / "results"
CANON_DATA = REPO_ROOT / "case_studies" / "_shared" / "case_data"  # reused: byte-identical to this module's prior local copy, verified at vendoring time
# Official ONS boundaries, not the Voronoi approximation (hull_lsoa_boundaries.geojson).
HULL_GEOJSON = PKG / "case_studies" / "hull" / "reference_data" / "hull_lsoa_2021_official.geojson"
HULL_ALL = RESULTS / "hull"

sys.path.insert(0, str(PAPER_CS))
sys.path.insert(0, str(HULL_CORE))
sys.path.insert(0, str(BFP_DIR))
import figure_style as fs  # noqa: E402
import build_feature_pair_maps as bfp  # noqa: E402  (pair_grid, finish_pairs_figure)

HULL_LABELS = {
    "crime_rolling_mean_6": "Crime (6-month rolling mean)",
    "nightlife_count": "Nightlife venue count",
    "crime_rolling_mean_3": "Crime (3-month rolling mean)",
    "crime_lag_1": "Crime (1-month lag)",
    "crime_lag_2": "Crime (2-month lag)",
    "unemployed_pct_age16plus": "% unemployed (16+)",
    "owner_occupied_pct": "% owner-occupied housing",
    "long_term_sick_disabled_pct": "% long-term sick / disabled",
    "retail_count": "Retail venue count",
}


def norm90(s, g):
    return fs.signed_norm(np.concatenate([np.asarray(s, float), np.asarray(g, float)]), pct=90)


def build_hull() -> None:
    from hull_boundaries import hull_outline
    local = pd.read_csv(HULL_ALL / "feature_branch_local_effects.csv", dtype={"lsoa21cd": str})
    players = [c[len("smile__"):] for c in local.columns
               if c.startswith("smile__") and c != "smile__location"]
    smile = local.groupby("lsoa21cd")[[f"smile__{p}" for p in players]].mean()
    smile.columns = players

    gs = pd.read_csv(HULL_ALL / "geoshapley_2024_kernel_test_rows_bg100.csv",
                     dtype={"unit_id": str})
    gs["lsoa21cd"] = gs["unit_id"].str.split("__").str[0]
    svc = gs.groupby("lsoa21cd")[[f"svc__{p}" for p in players]].mean()
    svc.columns = players

    g = gpd.read_file(HULL_GEOJSON); g["lsoa21cd"] = g["lsoa21cd"].astype(str)
    codes = [c for c in g["lsoa21cd"] if c in smile.index and c in svc.index]
    bound = g.set_index("lsoa21cd").loc[codes]
    outline = hull_outline(bound.reset_index())
    order = list(smile.loc[codes].abs().mean().sort_values(ascending=False).index)

    n_per = 2
    fig, axes = bfp.pair_grid(len(order), n_per)
    placed = []
    for i, p in enumerate(order):
        s, gg = smile.loc[codes, p].to_numpy(float), svc.loc[codes, p].to_numpy(float)
        norm = norm90(s, gg)
        left = axes[i // n_per][2 * (i % n_per)]; right = axes[i // n_per][2 * (i % n_per) + 1]
        for ax, v in ((left, s), (right, gg)):
            bound.assign(value=v).plot(ax=ax, column="value", cmap=fs.HULL_DIVERGING, norm=norm,
                                       edgecolor="white", linewidth=0.1)
            gpd.GeoSeries([outline], crs=bound.crs).plot(ax=ax, color="none", edgecolor=fs.INK,
                                                         linewidth=0.5)
            ax.set_axis_off(); ax.set_aspect("equal")
        cap = norm.vmax; d = 2 if cap >= 0.1 else 3 if cap >= 0.01 else 4
        lab = "\n".join(textwrap.wrap(HULL_LABELS.get(p, p), 20))
        placed.append((left, right, f"{lab}  ($\\pm${cap:.{d}f})"))
    bfp.finish_pairs_figure(fig, axes, placed, len(order), n_per,
                            title="Hull — per-LSOA feature attributions, Geo-SMILE vs GeoShapley "
                                  "(Li 2024 kernel)", out_path=OUT / "hull_feature_pairs.png")


def build_point_or_tract(city: str, n_per: int, point_size, edge_width, title, out) -> None:
    u = pd.read_csv(RESULTS / city / "units_explanations.csv", dtype={"unit_id": str})
    gs = pd.read_csv(CANON_DATA / "geoshapley" / city / "geoshapley_values.csv", dtype={"unit_id": str})
    players = [c[len("feature_b__"):] for c in u.columns
               if c.startswith("feature_b__") and not c.endswith("local_r2")
               and c != "feature_b__location"]
    u["unit_id"] = u["unit_id"].astype(str); gs["unit_id"] = gs["unit_id"].astype(str)
    m = u.merge(gs[["unit_id"] + [f"svc__{p}" for p in players]], on="unit_id")
    order = list(m[[f"feature_b__{p}" for p in players]].abs().mean()
                 .rename(lambda c: c[len("feature_b__"):]).sort_values(ascending=False).index)

    fig, axes = bfp.pair_grid(len(order), n_per)
    placed = []
    with fs.hull_style():
        for i, p in enumerate(order):
            s, gg = m[f"feature_b__{p}"].to_numpy(float), m[f"svc__{p}"].to_numpy(float)
            norm = norm90(s, gg)
            left = axes[i // n_per][2 * (i % n_per)]; right = axes[i // n_per][2 * (i % n_per) + 1]
            for ax, v in ((left, s), (right, gg)):
                fs.draw_units(ax, city, m, v, fs.HULL_DIVERGING, norm,
                              point_size=point_size, edge_width=edge_width)
                ax.set_axis_off()
            cap = norm.vmax; d = 2 if cap >= 0.1 else 3 if cap >= 0.01 else 4
            lab = "\n".join(textwrap.wrap(fs.PLAYER_LABELS.get(p, p), 17))
            placed.append((left, right, f"{lab}  ($\\pm${cap:.{d}f})"))
    bfp.finish_pairs_figure(fig, axes, placed, len(order), n_per, title=title, out_path=out)


def main() -> None:
    build_hull()
    build_point_or_tract("chicago", 3, None, 0.05,
                         "Chicago — per-tract feature attributions, Geo-SMILE vs GeoShapley "
                         "(Li 2024 kernel)", OUT / "chicago_feature_pairs.png")
    build_point_or_tract("seattle", 3, 1.2, None,
                         "Seattle — per-sale feature attributions, Geo-SMILE vs GeoShapley "
                         "(Li 2024 kernel)", OUT / "seattle_feature_pairs.png")
    print("done")


if __name__ == "__main__":
    main()
