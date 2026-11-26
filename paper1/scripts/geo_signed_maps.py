"""Signed GeoSensitivity maps for Chicago (160 KMeans groups) and Seattle (100 KMeans groups), seed 42.

GeoSensitivity is reported in the keep orientation, -(relocation coefficient): positive (pink)
means keeping the unit at its true location raises the expected prediction relative to
relocating it to a random donor, negative (blue) lowers it. The diverging scale is centred at 0
(Hull-style palette) and spans the full coefficient range. Hull's signed map is
hull_geo_signed_map.py; the unsigned magnitude maps for all three cities are
geo_magnitude_maps.py.

Writes figures/geosens_signed_{chicago,seattle}.{png,pdf}.

    py -3.13 geo_signed_maps.py
"""
import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figure_style as fs
import geosmile_eval as ev
from city_data import load_city

R = str(_paths.P1)
FIG = _paths.FIG
LAB = r"Signed GeoSensitivity $-\widehat\beta^{G}$ (effect of keeping true location)"


def foot(unit, lo, hi):
    return (f"One signed Ridge coefficient per Geo player ({unit}); seed 42, N=4000, M=10, mean-prediction response. "
            f"Values run {lo:+.4f} to {hi:+.4f}. Positive (pink) = keeping the player's true location raises the expected "
            "prediction (= minus the relocation coefficient). Conditional on the donor design; not causal.")


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def keep_coefficients(city, k):
    c = pd.read_csv(f"{R}/out/{city}_s42_geo_coef.csv" if city == "seattle" else f"{R}/out/{city}_k{k}_s42_geo_coef.csv",
                    dtype={"unit": str}).set_index("unit")["coef"]
    return -c                                     # keep orientation


cmap = fs.HULL_DIVERGING

# ---------------- Chicago ----------------
d = load_city("chicago")
uid = d.unit_id.astype(str).to_numpy()
c = keep_coefficients("chicago", 160)
g = pd.Series(ev.kmeans_spatial_groups(d.X, d.spatial_columns, 160, 42)).astype(str)
vals = g.map(c).to_numpy()
assert not np.isnan(vals).any()
lo, hi = float(c.min()), float(c.max())
norm = mc.TwoSlopeNorm(vmin=lo, vcenter=0, vmax=hi)
with fs.hull_style():
    fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE["chicago"])
    fs.draw_units(ax, "chicago", pd.DataFrame({"unit_id": uid}), vals, cmap, norm, edge_width=0.05)
    fs.add_basemap(ax, "chicago")
    ax.set_axis_off()
    ax.set_title("Chicago — signed GeoSensitivity", fontsize=12, fontweight="bold", color=fs.INK, pad=8)
    fs.hull_colorbar(fig, ax, cmap, norm, LAB)
    fs.add_footer(fig, ax, foot("160 KMeans groups of tracts, drawn on member tracts", lo, hi))
    save(fig, "geosens_signed_chicago")
print("chicago", round(lo, 4), round(hi, 4))

# ---------------- Seattle ----------------
d = load_city("seattle")
X = d.X
c = keep_coefficients("seattle", 100)
g = pd.Series(ev.kmeans_spatial_groups(X, d.spatial_columns, 100, 42)).astype(str)
vals = g.map(c).to_numpy()
assert not np.isnan(vals).any(), "unmatched Seattle groups"
lo, hi = float(c.min()), float(c.max())
norm = mc.TwoSlopeNorm(vmin=lo, vcenter=0, vmax=hi)
units = pd.DataFrame({"UTM_X": X["UTM_X"].to_numpy(), "UTM_Y": X["UTM_Y"].to_numpy()})
with fs.hull_style():
    fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE["seattle"])
    fs.draw_units(ax, "seattle", units, vals, cmap, norm)
    fs.add_basemap(ax, "seattle")
    ax.set_axis_off()
    ax.set_title("Seattle — signed GeoSensitivity", fontsize=12, fontweight="bold", color=fs.INK, pad=8)
    fs.hull_colorbar(fig, ax, cmap, norm, LAB)
    fs.add_footer(fig, ax, foot("100 KMeans groups of sales; each sale is drawn in its group's value", lo, hi))
    save(fig, "geosens_signed_seattle")
print("seattle", round(lo, 4), round(hi, 4))
