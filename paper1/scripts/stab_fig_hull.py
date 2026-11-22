"""Hull stability panel + top-20 expert map, rebuilt on the SMILE-aligned estimand (|beta| ranks, seed 42)."""
import sys, json
sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\hull\%s" % d for d in ("core", "experiments", "evaluation", "figures", "legacy")]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc, numpy as np, pandas as pd, geopandas as gpd
from hull_boundaries import load_boundaries
import hull_boundary_neighbors as hbn
from geo_random_donor_eval import setup
R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"; BLUE, INK = "#1E88E5", "#111827"
h = pd.read_csv(f"{R}/out/hull_s42_geo_coef.csv", dtype={"unit": str}); h["mag"] = h["coef"].abs()
b, _ = load_boundaries(list(h["unit"])); b = b.to_crs("EPSG:27700").merge(h[["unit", "mag"]], left_on="lsoa21cd", right_on="unit")
st = json.load(open(f"{R}/out/stability_hull.json")); nb = gpd.read_file(hbn.NEIGHBOR_GEOJSON).to_crs("EPSG:27700")
code_col = "lsoa21cd" if "lsoa21cd" in nb.columns else nb.columns[0]
# ---------- stability panel ----------
fig, ax = plt.subplots(figsize=(2.6, 3.2))
b.plot(ax=ax, color="#E5E7EB", edgecolor="#6B7280", linewidth=0.25)
pos = {"north": (0.30, 0.72), "west": (0.02, 0.60), "east": (0.62, 0.60), "south": (0.30, 0.12)}
for d, v in st.items():
    g = nb[nb[code_col].astype(str) == v["added_lsoa"]]; g.plot(ax=ax, color=BLUE, edgecolor=BLUE, linewidth=0.6)
    c = g.geometry.unary_union.representative_point(); r = v["geo"]["added_rank_abs"]; n = v["geo"]["n_players_mod"]
    ax.annotate(f"{d.capitalize()}\nrank {r} / {n}", xy=(c.x, c.y), xycoords="data", xytext=pos[d], textcoords="figure fraction", fontsize=6.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=BLUE, lw=0.9), arrowprops=dict(arrowstyle="-", color=INK, lw=1.0))
ax.set_axis_off(); ax.set_position([0.03, 0.03, 0.94, 0.86]) if False else fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.03); fig.text(0.5, 0.955, "Hull — 1 LSOA added per run", ha="center", va="center", fontsize=8, fontweight="bold", color=INK); ax.set_aspect("equal")
fig.savefig(f"{R}/figures/stab_panel_hull.png", dpi=600, facecolor="white"); plt.close(fig)
# ---------- top-20 expert map ----------
panel, cols, spl, hull, names, refs, rules = setup(); expert = b[b["lsoa21cd"].isin(refs["map1"])]
top = b.sort_values("mag", ascending=False).head(20).reset_index(drop=True); top["rank"] = np.arange(1, 21)
cmap = mc.LinearSegmentedColormap.from_list("geo_sensitivity", ["#FBE0EA", "#FF0066", "#8A0033"]); norm = mc.PowerNorm(0.5, vmin=0, vmax=float(top["mag"].max()))
fig, ax = plt.subplots(figsize=(8, 7.2)); b.plot(ax=ax, color="#E8EAF0", edgecolor="#D1D5DB", linewidth=0.2)
top.plot(ax=ax, column="mag", cmap=cmap, norm=norm, edgecolor="white", linewidth=0.4)
gpd.GeoSeries([expert.geometry.unary_union], crs=b.crs).boundary.plot(ax=ax, color=INK, linewidth=1.3, linestyle=(0, (4, 3)))
import matplotlib.patheffects as pe
for _, r in top.iterrows():
    p = r.geometry.representative_point(); ax.text(p.x, p.y, str(int(r["rank"])), ha="center", va="center", fontsize=9, fontweight="bold", color=INK, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
ax.set_axis_off(); ax.set_aspect("equal")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([]); cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.01); cb.set_label(r"GeoSensitivity magnitude $|\beta|$ (top 20)", fontsize=11)
from matplotlib.patches import Patch; from matplotlib.lines import Line2D
ax.legend(handles=[Patch(fc="#E8EAF0", label="Outside top 20"), Line2D([0], [0], color=INK, ls="--", label="Expert-highlighted areas")], loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False, fontsize=11)
fig.savefig(f"{R}/figures/hull_top20_expert_map.png", dpi=300, bbox_inches="tight", facecolor="white")
try: fig.savefig(f"{R}/figures/hull_top20_expert_map.pdf", bbox_inches="tight", facecolor="white")
except PermissionError: pass
print(top[["unit", "mag", "rank"]].assign(in_expert=top["unit"].isin(refs["map1"])).to_string())
