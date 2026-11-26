import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from city_data import load_city
from geosmile_stability import holdout_size, boundary_cluster
R = str(_paths.P1); BLUE, INK = "#1E88E5", "#111827"
d = load_city("seattle"); coords = d.X[d.spatial_columns].to_numpy(float); size = holdout_size(len(d.X), 100)
pub = pd.read_csv(str(_paths.CITY / "outputs" / "seattle" / "stability_boundary_holdout.csv"), dtype={"anchor_unit": str}); pub = pub[pub["anchor_policy"] == "unimportant"].set_index("direction")
uid = d.unit_id.astype(str).reset_index(drop=True); RANK = {"east": 47, "north": 56, "west": 37, "south": 34}   # added-player rank (Seattle stability table)
fig, ax = plt.subplots(figsize=(2.6, 3.2)); ax.scatter(coords[:, 0], coords[:, 1], s=1.2, color="#D1D5DB", linewidths=0, rasterized=True)
pos = {"north": (0.58, 0.68), "east": (0.58, 0.82), "west": (0.02, 0.42), "south": (0.02, 0.20)}
for dr in ("north", "east", "south", "west"):
    anchor = int(np.flatnonzero(uid.to_numpy() == pub.loc[dr, "anchor_unit"])[0]); held = boundary_cluster(coords, dr, size, anchor=anchor)
    ax.scatter(coords[held, 0], coords[held, 1], s=9, color=BLUE, linewidths=0); c = coords[held].mean(0)
    ax.annotate(f"{dr.capitalize()}\nrank {RANK[dr]} / 101", xy=tuple(c), xycoords="data", xytext=pos[dr], textcoords="figure fraction", fontsize=6.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=BLUE, lw=0.9), arrowprops=dict(arrowstyle="-", color=INK, lw=1.0))
ax.set_axis_off(); ax.set_aspect("equal"); fig.text(0.5, 0.955, f"Seattle — {size} sales held out", ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
fig.savefig(f"{_paths.FIG}/stab_panel_seattle.png", dpi=600, facecolor="white"); plt.close(fig)
