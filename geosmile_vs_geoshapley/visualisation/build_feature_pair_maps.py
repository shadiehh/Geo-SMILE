"""Per-feature attribution pair maps: Geo-SMILE beside GeoShapley, one pair per player.

Mirrors the existing Seattle/Chicago "pairs" figures (chicago_seattle/
chapter4_attribution_pairs.py) but standardises every city on the SAME
benchmark -- GeoShapley's primary effect + its location synergy (the
estimand-matched "svc__" quantity) -- instead of Seattle-only GeoShapley /
Chicago-only TreeSHAP:

    hull      new: this project's own 10-predictor joint model (no prior
              pairs figure existed for Hull against any benchmark)
    chicago   new: GeoShapley svc__, from geosmile_v3's existing Chicago run
              (previously only paired against Li (2022) TreeSHAP)
    seattle   unchanged: already paired against GeoShapley svc__ by the
              existing chicago_seattle/chapter4_attribution_pairs.py; this
              script only copies that figure into this project's paper/figs.

Hull's left-hand panel is NOT a true coordinate-excluded ("feature_a") branch
like Seattle/Chicago have -- Hull's existing two-branch pipeline trains
features and coordinates as two separate models, which GeoShapley cannot
use (Section hull_geoshapley_benchmark.py docstring). Instead, Hull's left
panel is the per-feature local coefficient from the SAME 11-player
(10 features + 1 joint location player) feature attribution branch used
for this paper's headline Location Feature Effect comparison -- the
faithful quantity available from one joint model, computed jointly with
GeoShapley on identical rows.

    py -3.13 build_feature_pair_maps.py
"""

from __future__ import annotations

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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT.parent
CHICAGO_SEATTLE = REPO_ROOT / "case_studies" / "_shared"  # reused from the root repository
HULL_CORE = REPO_ROOT / "case_studies" / "hull" / "core"  # reused from the root repository
GEOSMILE_V3 = PROJECT / "results"
HULL_OUT = PROJECT / "outputs" / "hull"
FIG_OUT = PROJECT / "results" / "cross_case_comparison"
PAPER_FIGS = PROJECT / "results" / "cross_case_comparison"
# A pre-existing Seattle figure this script copies in rather than redraws; its source (an output
# of chicago_seattle/chapter4_attribution_pairs.py) was not part of this vendoring pass.
EXISTING_SEATTLE_PAIRS = Path(
    r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle\outputs\seattle\chapter4_figs\sea_feature_maps_pairs"
)

sys.path.insert(0, str(CHICAGO_SEATTLE))
sys.path.insert(0, str(HULL_CORE))

BLUE, PINK = "#1E88E5", "#FF0051"
DIVERGING = LinearSegmentedColormap.from_list("geosmile_diverging", [BLUE, "#FFFFFF", PINK])
INK, INK_MUTED = "#12171C", "#57646D"
WIDTH_IN = 170 / 25.4

HULL_LABELS = {
    "crime_lag_1": "Crime (1-month lag)",
    "crime_rolling_mean_3": "Crime (3-month rolling mean)",
    "unemployed_pct_age16plus": "% unemployed (16+)",
    "nightlife_per_km2": "Nightlife venues / km$^2$",
    "crime_lag_2": "Crime (2-month lag)",
    "economically_inactive_pct": "% economically inactive",
    "social_rented_pct": "% socially rented housing",
    "crime_rolling_mean_6": "Crime (6-month rolling mean)",
    "retail_per_km2": "Retail venues / km$^2$",
    "owner_occupied_pct": "% owner-occupied housing",
}


def shared_limit(values: np.ndarray, pct: float = 90) -> float:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return max(float(np.percentile(np.abs(v), pct)), 1e-9)


def pair_grid(n_players: int, n_pairs_per_row: int):
    rows = int(np.ceil(n_players / n_pairs_per_row))
    fig, axes = plt.subplots(
        rows, 2 * n_pairs_per_row, figsize=(WIDTH_IN, 2.15 * rows), squeeze=False,
        gridspec_kw=dict(hspace=0.34, wspace=0.04),
    )
    return fig, axes


def finish_pairs_figure(fig, axes, placed, n_players, n_pairs_per_row, *, title, out_path):
    for ax in axes.flat[2 * n_players:]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=11, fontweight="bold", color=INK)
    top = 1.0 - 0.75 / fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, 0, 1, top))
    for left, right, text in placed:
        left.apply_aspect(), right.apply_aspect()
        lb = left.get_position(original=False)
        rb = right.get_position(original=False)
        for box, method in ((lb, "Geo-SMILE"), (rb, "GeoShapley")):
            fig.text(0.5 * (box.x0 + box.x1), box.y1 + 0.002, method, ha="center",
                      va="bottom", fontsize=7.0, color=INK_MUTED)
        fig.text(0.5 * (lb.x0 + rb.x1), lb.y1 + 0.018, text, ha="center", va="bottom",
                  fontsize=8.0, fontweight="bold", color=INK)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Hull
# ---------------------------------------------------------------------------

def build_hull_pairs() -> None:
    from hull_boundaries import load_boundaries, hull_outline

    local = pd.read_csv(HULL_OUT / "geo_branch" / "coordinate_included_local_effects.csv",
                         dtype={"lsoa21cd": str})
    players = [c[len("feature_b__"):] for c in local.columns
               if c.startswith("feature_b__") and c != "feature_b__location"]
    smile = local.groupby("lsoa21cd")[[f"feature_b__{p}" for p in players]].mean()
    smile.columns = players

    gs_raw = pd.read_csv(HULL_OUT / "geoshapley" / "geoshapley_values.csv", dtype={"unit_id": str})
    gs_raw["lsoa21cd"] = gs_raw["unit_id"].str.split("__").str[0]
    gs = gs_raw.groupby("lsoa21cd")[[f"svc__{p}" for p in players]].mean()
    gs.columns = players

    codes = sorted(set(smile.index) & set(gs.index))
    boundaries, _ = load_boundaries(codes)
    boundaries = boundaries.set_index("lsoa21cd").loc[codes]
    outline = hull_outline(boundaries.reset_index())
    order = list(smile.loc[codes].abs().mean().sort_values(ascending=False).index)

    n_pairs_per_row = 2
    fig, axes = pair_grid(len(order), n_pairs_per_row)
    placed = []
    for i, player in enumerate(order):
        s = smile.loc[codes, player].to_numpy(dtype=float)
        g = gs.loc[codes, player].to_numpy(dtype=float)
        vmax = shared_limit(np.concatenate([s, g]))
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        left = axes[i // n_pairs_per_row][2 * (i % n_pairs_per_row)]
        right = axes[i // n_pairs_per_row][2 * (i % n_pairs_per_row) + 1]
        for ax, values in ((left, s), (right, g)):
            gdf = boundaries.assign(value=values)
            gdf.plot(ax=ax, column="value", cmap=DIVERGING, norm=norm, edgecolor="white", linewidth=0.1)
            gpd.GeoSeries([outline], crs=boundaries.crs).plot(ax=ax, color="none", edgecolor=INK, linewidth=0.5)
            ax.set_axis_off()
            ax.set_aspect("equal")
        wrapped = "\n".join(textwrap.wrap(HULL_LABELS.get(player, player), 20))
        digits = 2 if vmax >= 0.1 else 3 if vmax >= 0.01 else 4
        placed.append((left, right, f"{wrapped}  ($\\pm${vmax:.{digits}f})"))

    finish_pairs_figure(
        fig, axes, placed, len(order), n_pairs_per_row,
        title="Hull — per-LSOA feature attributions, Geo-SMILE against GeoShapley",
        out_path=FIG_OUT / "hull_feature_maps_pairs_geoshapley.png",
    )


# ---------------------------------------------------------------------------
# Chicago (GeoShapley, replacing/augmenting the existing TreeSHAP pairs)
# ---------------------------------------------------------------------------

def build_v3_pairs(city: str, title: str, out_name: str, n_pairs_per_row: int,
                    edge_width: float | None, point_size: float | None) -> None:
    """Seattle / Chicago pair maps from the FEATURE ATTRIBUTION branch (feature_b__).

    Both cities previously used the coordinate-excluded branch (feature_a__) here,
    and Seattle's figure was copied pre-built from the thesis pipeline rather than
    regenerated. Both are wrong for this paper now: the comparison rests on the
    feature attribution branch throughout (it is the branch that also carries the
    joint location player), so the maps must show the same coefficients the
    per-feature correlation table reports, and Seattle's copied figure additionally
    carried a baked-in footer naming the dropped branch.
    """
    import figure_style as fs

    units = pd.read_csv(GEOSMILE_V3 / "outputs" / city / "units_explanations.csv",
                         dtype={"unit_id": str})
    gs = pd.read_csv(GEOSMILE_V3 / "outputs" / city / "geoshapley" / "geoshapley_values.csv",
                      dtype={"unit_id": str})
    players = [c[len("feature_b__"):] for c in units.columns
               if c.startswith("feature_b__") and not c.endswith("local_r2")
               and c != "feature_b__location"]
    units["unit_id"] = units["unit_id"].astype(str)
    gs["unit_id"] = gs["unit_id"].astype(str)
    merged = units.merge(gs[["unit_id"] + [f"svc__{p}" for p in players]],
                         on="unit_id", how="inner")

    order = list(merged[[f"feature_b__{p}" for p in players]].abs().mean()
                 .rename(lambda c: c[len("feature_b__"):]).sort_values(ascending=False).index)

    fig, axes = pair_grid(len(order), n_pairs_per_row)
    placed = []
    with fs.hull_style():
        for i, player in enumerate(order):
            s = merged[f"feature_b__{player}"].to_numpy(dtype=float)
            g = merged[f"svc__{player}"].to_numpy(dtype=float)
            norm = fs.signed_norm(np.concatenate([s, g]), pct=90)
            left = axes[i // n_pairs_per_row][2 * (i % n_pairs_per_row)]
            right = axes[i // n_pairs_per_row][2 * (i % n_pairs_per_row) + 1]
            kw = {}
            if edge_width is not None:
                kw["edge_width"] = edge_width
            if point_size is not None:
                kw["point_size"] = point_size
            for ax, values in ((left, s), (right, g)):
                fs.draw_units(ax, city, merged, values, fs.HULL_DIVERGING, norm, **kw)
                ax.set_axis_off()
            wrapped = "\n".join(textwrap.wrap(fs.PLAYER_LABELS.get(player, player), 17))
            cap = norm.vmax
            digits = 2 if cap >= 0.1 else 3 if cap >= 0.01 else 4
            placed.append((left, right, f"{wrapped}  ($\\pm${cap:.{digits}f})"))

    finish_pairs_figure(fig, axes, placed, len(order), n_pairs_per_row,
                        title=title, out_path=FIG_OUT / f"{out_name}.png")


def main() -> None:
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    build_hull_pairs()
    build_v3_pairs("chicago",
                   "Chicago — per-tract feature attributions, Geo-SMILE against GeoShapley",
                   "chi_feature_maps_pairs_geoshapley", 3, edge_width=0.05, point_size=None)
    build_v3_pairs("seattle",
                   "Seattle — per-sale feature attributions, Geo-SMILE against GeoShapley",
                   "sea_feature_maps_pairs", 3, edge_width=None, point_size=1.2)
    for name in ("hull_feature_maps_pairs_geoshapley", "chi_feature_maps_pairs_geoshapley",
                 "sea_feature_maps_pairs"):
        for ext in (".png", ".pdf"):
            src = FIG_OUT / f"{name}{ext}"
            if src.exists():
                shutil.copyfile(src, PAPER_FIGS / src.name)
    print(f"Copied into {PAPER_FIGS}")


if __name__ == "__main__":
    main()
