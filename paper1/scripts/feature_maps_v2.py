import re
"""Signed local Feature-coefficient maps (SMILE-aligned, seed 42). Hull: top-6 predictors by |global coef|, LSOA mean of local coefficients (explained rows are LSOA-months).
Seattle/Chicago: top-3 each by |global coef|. Diverging scale centred at 0, per-panel symmetric limit (Hull style), keep orientation (bit 1 = keep)."""
import sys
sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle", r"D:\GEO SMILE CODE\seattle_weighted_rerun_preserved", r"D:\GEO SMILE CODE\Geo-SMILE-GeoShapley-3City\code"]
sys.path.append(r"D:\GEO SMILE CODE\Geo-SMILE\hull\core")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc, numpy as np, pandas as pd
import figure_style as fs
from city_data import load_city
R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"; cm = fs.HULL_DIVERGING
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
def cbar(fig, ax, nm):
    sm = plt.cm.ScalarMappable(cmap=cm, norm=nm); sm.set_array([]); cb = fig.colorbar(sm, ax=ax, shrink=0.72, pad=0.01, fraction=0.06, aspect=22)
    cb.ax.tick_params(labelsize=7.5, length=2); cb.set_label("local coefficient", fontsize=8.5, labelpad=2); return cb

lab = lambda p: fs.PLAYER_LABELS.get(p, p.replace("_", " "))
def top(city, k):
    g = pd.read_csv(f"{R}/out/{city}_s42_feature_coef_global.csv", index_col=0)["coef"]; return list(g.abs().sort_values(ascending=False).index[:k])
def norm_for(v):
    lim = float(np.quantile(np.abs(v), .98)) or float(np.abs(v).max()); return mc.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
def save(fig, stem):
    fig.savefig(f"{R}/figures/{stem}.png", dpi=400, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    try: fig.savefig(f"{R}/figures/{stem}.pdf", bbox_inches="tight", pad_inches=0.02, facecolor="white")
    except PermissionError: fig.savefig(f"{R}/figures/{stem}_new.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
# ---------------- Hull ----------------
import geopandas as gpd, contextily as ctx
from hull_boundaries import load_boundaries
sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\hull\experiments", r"D:\GEO SMILE CODE\Geo-SMILE\hull\evaluation", r"D:\GEO SMILE CODE\Geo-SMILE\hull\legacy", r"D:\GEO SMILE CODE\Geo-SMILE\hull\figures"]
from geo_random_donor_eval import setup
panel, cols, spl, *_ = setup(); ids = panel.loc[spl[2], "lsoa21cd"].astype(str).to_numpy()
loc = pd.read_csv(f"{R}/out/hull_s42_feature_coef_local.csv"); assert len(loc) == len(ids), (len(loc), len(ids))
agg = loc.groupby(ids).mean(); b, _ = load_boundaries(list(agg.index)); b = b.to_crs("EPSG:27700").merge(agg, left_on="lsoa21cd", right_index=True)
P = top("hull", 6)
with fs.hull_style():
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.5))
    for ax, p in zip(axs.ravel(), P):
        nm = norm_for(b[p].to_numpy()); b.plot(column=p, cmap=cm, norm=nm, edgecolor="white", linewidth=0.1, ax=ax)
        try: ctx.add_basemap(ax, crs="EPSG:27700", source=ctx.providers.Esri.WorldGrayCanvas, attribution_size=3, zorder=0, alpha=0.55)
        except Exception as e: print("basemap", e)
        ax.set_axis_off(); ax.set_title(lab(p).capitalize(), fontsize=10, fontweight="bold", color=fs.INK, pad=3); cbar(fig, ax, nm)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.955, bottom=0.005, wspace=0.26, hspace=0.12)
    save(fig, "feature_local_maps_hull"); print("hull", P)
# ---------------- Seattle (top) + Chicago (bottom) ----------------
fig, axs = plt.subplots(2, 3, figsize=(7.2, 7.3)); TT = []
# Finalise each axis's box (and anchor) BEFORE attaching colorbars: a geographic
# axis with equal aspect can end up visually shorter than its nominal subplot
# cell (Chicago's shape shrinks more than Seattle's does), and fig.colorbar(ax=ax)
# sizes itself from whatever box is current when called. Doing this first means
# the colorbar matches the map it sits next to, not the cell's nominal height.
fig.subplots_adjust(left=0.005, right=0.96, top=0.97, bottom=0.005, wspace=0.30, hspace=-0.25)
[a.set_anchor("N") for a in axs.ravel()]
for r, city in enumerate(("seattle", "chicago")):
    d = load_city(city); loc = pd.read_csv(f"{R}/out/{city}_s42_feature_coef_local.csv", index_col=0)
    for ax, p in zip(axs[r], top(city, 3)):
        v = loc[p].to_numpy(); assert len(v) == len(d.X); nm = norm_for(v)
        u = pd.DataFrame({"unit_id": d.unit_id.astype(str).to_numpy()}) if city == "chicago" else d.X[["UTM_X", "UTM_Y"]].reset_index(drop=True)
        if city == "chicago": v = pd.Series(v, index=loc.index.astype(str)).reindex(u["unit_id"]).to_numpy()
        with fs.hull_style():
            fs.draw_units(ax, city, u, v, cm, nm, edge_width=0.1); fs.add_basemap(ax, city); ax.set_axis_off()
            for t in list(ax.texts):
                if t.get_text().startswith("Tiles"): t.remove()
            fig.canvas.draw(); ax.apply_aspect()
            TT.append((ax, f"{city.capitalize()} — {lab(p)}")); cbar(fig, ax, nm)
    print(city, top(city, 3))
fig.canvas.draw()
for ax, t in TT:
    pos = ax.get_position(); fig.text(pos.x0 + pos.width / 2, pos.y1 + 0.006, t, ha="center", va="bottom", fontsize=9, fontweight="bold", color=fs.INK)
save(fig, "feature_local_maps_seattle_chicago")
