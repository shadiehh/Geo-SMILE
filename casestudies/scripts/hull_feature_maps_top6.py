"""Signed local Feature-coefficient maps (seed 42). Hull: the six leading predictors by |global
coefficient|, LSOA mean of the local coefficients (explained rows are LSOA-months).
Seattle and Chicago: the three leading predictors each. Diverging scale centred at 0 with a
per-panel symmetric limit (Hull style), keep orientation (bit 1 = keep).

    py -3.13 hull_feature_maps_top6.py
"""
import sys
import _tpaths  # noqa: F401
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc, numpy as np, pandas as pd
import figure_style as fs
from city_data import load_city
R = str(_tpaths.REPO / "validation_experiments"); cm = fs.HULL_DIVERGING
lab = lambda p: fs.PLAYER_LABELS.get(p, p.replace("_", " "))
def top(city, k):
    g = pd.read_csv(f"{R}/out/{city}_s42_feature_coef_global.csv", index_col=0)["coef"]; return list(g.abs().sort_values(ascending=False).index[:k])
def norm_for(v):
    lim = float(np.quantile(np.abs(v), .98)) or float(np.abs(v).max()); return mc.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
def save(fig, stem):
    fig.savefig(f"{_tpaths.FIG}/{stem}.png", dpi=250, bbox_inches="tight", facecolor="white")
    try: fig.savefig(f"{_tpaths.FIG}/{stem}.pdf", bbox_inches="tight", facecolor="white")
    except PermissionError: fig.savefig(f"{_tpaths.FIG}/{stem}_new.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
# ---------------- Hull ----------------
import geopandas as gpd, contextily as ctx
from hull_boundaries import load_boundaries
from geo_random_donor_eval import setup
panel, cols, spl, *_ = setup(); ids = panel.loc[spl[2], "lsoa21cd"].astype(str).to_numpy()
loc = pd.read_csv(f"{R}/out/hull_s42_feature_coef_local.csv"); assert len(loc) == len(ids), (len(loc), len(ids))
agg = loc.groupby(ids).mean(); b, _ = load_boundaries(list(agg.index)); b = b.to_crs("EPSG:27700").merge(agg, left_on="lsoa21cd", right_index=True)
P = top("hull", 6)
with fs.hull_style():
    fig, axs = plt.subplots(2, 3, figsize=(15, 11))
    for ax, p in zip(axs.ravel(), P):
        nm = norm_for(b[p].to_numpy()); b.plot(column=p, cmap=cm, norm=nm, edgecolor="white", linewidth=0.1, ax=ax)
        try: ctx.add_basemap(ax, crs="EPSG:27700", source=ctx.providers.Esri.WorldGrayCanvas, attribution_size=4, zorder=0, alpha=0.55)
        except Exception as e: print("basemap", e)
        ax.set_axis_off(); ax.set_title(lab(p), fontsize=10, fontweight="bold", color=fs.INK); fs.hull_colorbar(fig, ax, cm, nm, "local coefficient", shrink=0.6)
    fig.suptitle("Hull — signed local Feature coefficients (crimes per month; LSOA mean over test months)", fontsize=12, fontweight="bold", color=fs.INK)
    fig.text(0.5, 0.01, "Seed 42, N=4000, M=10. Pink = keeping the predictor at its observed value raises the expected prediction relative to the median baseline; blue = lowers. Per-panel symmetric scale (98th percentile). Not causal.", ha="center", fontsize=8, color=fs.INK_MUTED)
    save(fig, "feature_local_maps_hull"); print("hull", P)
# ---------------- Seattle (top) + Chicago (bottom) ----------------
fig, axs = plt.subplots(2, 3, figsize=(15, 13))
for r, city in enumerate(("seattle", "chicago")):
    d = load_city(city); loc = pd.read_csv(f"{R}/out/{city}_s42_feature_coef_local.csv", index_col=0)
    for ax, p in zip(axs[r], top(city, 3)):
        v = loc[p].to_numpy(); assert len(v) == len(d.X); nm = norm_for(v)
        u = pd.DataFrame({"unit_id": d.unit_id.astype(str).to_numpy()}) if city == "chicago" else d.X[["UTM_X", "UTM_Y"]].reset_index(drop=True)
        if city == "chicago": v = pd.Series(v, index=loc.index.astype(str)).reindex(u["unit_id"]).to_numpy()
        with fs.hull_style():
            fs.draw_units(ax, city, u, v, cm, nm, edge_width=0.1); fs.add_basemap(ax, city); ax.set_axis_off()
            ax.set_title(f"{city.capitalize()} — {lab(p)}", fontsize=10, fontweight="bold", color=fs.INK); fs.hull_colorbar(fig, ax, cm, nm, "local coefficient", shrink=0.6)
    print(city, top(city, 3))
fig.text(0.5, 0.06, "Seed 42, N=4000, M=10, log-price (Seattle) and log-ridership (Chicago) scale. Pink = keeping the predictor raises the expected prediction; blue = lowers. Per-panel symmetric scale (98th percentile). Not causal.", ha="center", fontsize=8, color=fs.INK_MUTED)
save(fig, "feature_local_maps_seattle_chicago")
