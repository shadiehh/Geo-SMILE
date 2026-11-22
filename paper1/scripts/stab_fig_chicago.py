import sys, json
sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle", r"D:\GEO SMILE CODE\seattle_weighted_rerun_preserved", r"D:\GEO SMILE CODE\Geo-SMILE-GeoShapley-3City\code"]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
import figure_style as fs
from city_data import load_city
from geosmile_stability import holdout_size, boundary_cluster
R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"; BLUE, INK = "#1E88E5", "#111827"
d = load_city("chicago"); uid = d.unit_id.astype(str).reset_index(drop=True); coords = d.X[d.spatial_columns].to_numpy(float); size = holdout_size(len(d.X), 160)
st = json.load(open(f"{R}/out/stability_chicago.json")); geo = fs.unit_geometry("chicago").set_index("unit_id")
fig, ax = plt.subplots(figsize=(2.6, 3.2)); geo.plot(ax=ax, color="#E5E7EB", edgecolor="white", linewidth=0.15)
pos = {"west": (0.02, 0.80), "north": (0.58, 0.82), "east": (0.58, 0.36), "south": (0.58, 0.12)}
for dr, v in st.items():
    anchor = int(np.flatnonzero(uid.to_numpy() == v["anchor_unit"])[0]); held = uid.iloc[boundary_cluster(coords, dr, size, anchor=anchor)].tolist()
    g = geo.loc[held]; g.plot(ax=ax, color=BLUE, edgecolor=BLUE, linewidth=0.8); c = g.geometry.union_all().representative_point()
    ax.annotate(f"{dr.capitalize()}\nrank {v['geo']['added_rank_abs']} / {v['geo']['n_players_mod']}", xy=(c.x, c.y), xycoords="data", xytext=pos[dr], textcoords="figure fraction", fontsize=6.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=BLUE, lw=0.9), arrowprops=dict(arrowstyle="-", color=INK, lw=1.0))
ax.set_axis_off(); ax.set_aspect("equal"); fig.text(0.5, 0.955, "Chicago — 5 tracts held out", ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
fig.savefig(f"{R}/figures/stab_panel_chicago.png", dpi=600, facecolor="white"); plt.close(fig)
