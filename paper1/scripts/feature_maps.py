"""Signed local Feature-coefficient maps for every predictor (seed 42): all 30 for Hull,
all 8 for Seattle and all 9 for Chicago. Panels are ordered by |global coefficient| on a
diverging scale centred at 0 with a symmetric per-panel limit, in the keep orientation
(bit 1 = keep), over a Hull-style basemap.
"""
import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import math
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc, numpy as np, pandas as pd
import figure_style as fs
from city_data import load_city

R = str(_paths.P1)
cm = fs.HULL_DIVERGING
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})


def cbar(fig, ax, nm):
    sm = plt.cm.ScalarMappable(cmap=cm, norm=nm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, shrink=0.72, pad=0.01, fraction=0.06, aspect=18)
    cb.ax.tick_params(labelsize=6.5, length=2)
    return cb


lab = lambda p: fs.PLAYER_LABELS.get(p, p.replace("_", " "))


def ordered_players(city):
    g = pd.read_csv(f"{R}/out/{city}_s42_feature_coef_global.csv", index_col=0)["coef"]
    return list(g.abs().sort_values(ascending=False).index)


def norm_for(v):
    lim = float(np.quantile(np.abs(v), .98)) or float(np.abs(v).max())
    return mc.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)


def save(fig, stem):
    fig.savefig(f"{_paths.FIG}/{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    try:
        fig.savefig(f"{_paths.FIG}/{stem}.pdf", bbox_inches="tight", pad_inches=0.02, facecolor="white")
    except PermissionError:
        fig.savefig(f"{_paths.FIG}/{stem}_new.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grid_shape(n, ncols):
    return math.ceil(n / ncols), ncols


# ---------------- Hull: all 30 predictors ----------------
import geopandas as gpd, contextily as ctx
from hull_boundaries import load_boundaries
from geo_random_donor_eval import setup

panel, cols, spl, *_ = setup()
ids = panel.loc[spl[2], "lsoa21cd"].astype(str).to_numpy()
loc = pd.read_csv(f"{R}/out/hull_s42_feature_coef_local.csv")
assert len(loc) == len(ids), (len(loc), len(ids))
agg = loc.groupby(ids).mean()
b, _ = load_boundaries(list(agg.index))
b = b.to_crs("EPSG:27700").merge(agg, left_on="lsoa21cd", right_index=True)

P = ordered_players("hull")
nrows, ncols = grid_shape(len(P), 6)
with fs.hull_style():
    fig, axs = plt.subplots(nrows, ncols, figsize=(2.3 * ncols, 1.9 * nrows))
    axs_flat = axs.ravel()
    for ax, p in zip(axs_flat, P):
        nm = norm_for(b[p].to_numpy())
        b.plot(column=p, cmap=cm, norm=nm, edgecolor="white", linewidth=0.08, ax=ax)
        try:
            ctx.add_basemap(ax, crs="EPSG:27700", source=ctx.providers.Esri.WorldGrayCanvas, attribution_size=2, zorder=0, alpha=0.55)
        except Exception as e:
            print("basemap", e)
        ax.set_axis_off()
        ax.set_title(lab(p).capitalize(), fontsize=8, fontweight="bold", color=fs.INK, pad=2)
        cbar(fig, ax, nm)
    for ax in axs_flat[len(P):]:
        ax.set_axis_off()
    fig.subplots_adjust(left=0.005, right=0.995, top=0.97, bottom=0.005, wspace=0.30, hspace=0.18)
    save(fig, "feature_local_maps_hull_all")
    print("hull all", len(P), P)

# ---------------- Seattle: all 8 predictors ----------------
for city, ncols in (("seattle", 4), ("chicago", 3)):
    d = load_city(city)
    loc = pd.read_csv(f"{R}/out/{city}_s42_feature_coef_local.csv", index_col=0)
    P = ordered_players(city)
    nrows, ncols_ = grid_shape(len(P), ncols)
    with fs.hull_style():
        fig, axs = plt.subplots(nrows, ncols_, figsize=(3.3 * ncols_, 3.1 * nrows))
        axs_flat = np.atleast_1d(axs).ravel()
        fig.subplots_adjust(left=0.005, right=0.96, top=0.93, bottom=0.005, wspace=0.30, hspace=0.05)
        for a in axs_flat:
            a.set_anchor("N")
        pairs = []
        for ax, p in zip(axs_flat, P):
            v = loc[p].to_numpy()
            assert len(v) == len(d.X)
            nm = norm_for(v)
            u = pd.DataFrame({"unit_id": d.unit_id.astype(str).to_numpy()}) if city == "chicago" else d.X[["UTM_X", "UTM_Y"]].reset_index(drop=True)
            if city == "chicago":
                v = pd.Series(v, index=loc.index.astype(str)).reindex(u["unit_id"]).to_numpy()
            fs.draw_units(ax, city, u, v, cm, nm, edge_width=0.08)
            fs.add_basemap(ax, city)
            ax.set_axis_off()
            for t in list(ax.texts):
                if t.get_text().startswith("Tiles"):
                    t.remove()
            fig.canvas.draw()
            ax.apply_aspect()
            pairs.append((ax, lab(p)))
            cbar(fig, ax, nm)
        for ax in axs_flat[len(P):]:
            ax.set_axis_off()
        fig.canvas.draw()
        for ax, t in pairs:
            pos = ax.get_position()
            fig.text(pos.x0 + pos.width / 2, pos.y1 + 0.008, t, ha="center", va="bottom", fontsize=8, fontweight="bold", color=fs.INK)
        save(fig, f"feature_local_maps_{city}_all")
    print(city, "all", len(P), P)
