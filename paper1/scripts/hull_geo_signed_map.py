"""Signed Hull Geo coefficient map (seed 42), beta_keep orientation
(positive = keeping the true location raises the expected prediction). Diverging pink/blue scale
centred at 0, following the same HULL_DIVERGING + signed_norm convention used for the Seattle and
Chicago maps (geo_signed_maps.py). Saved as hull_geo_signed_map.png/.pdf in the figures directory.
"""
import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import figure_style as fs
from hull_boundaries import load_boundaries

R = str(_paths.P1)
OUT = str(_paths.FIG)

h = pd.read_csv(f"{R}/out/hull_s42_geo_coef.csv", dtype={"unit": str})
h["keep"] = -h["coef"]  # keep-orientation: beta_keep = -beta_relocate (see the README method note)

b, meta = load_boundaries(list(h["unit"]))
b = b.to_crs("EPSG:27700").merge(h[["unit", "keep"]], left_on="lsoa21cd", right_on="unit")
assert len(b) == len(h), (len(b), len(h))

norm = fs.signed_norm(b["keep"].to_numpy())
lo, hi = float(h["keep"].min()), float(h["keep"].max())

import contextily as ctx
with fs.hull_style():
    fig, ax = plt.subplots(figsize=(8.5, 9.0))
    b.plot(column="keep", cmap=fs.HULL_DIVERGING, norm=norm, edgecolor="white", linewidth=0.12, ax=ax)
    try:
        ctx.add_basemap(ax, crs="EPSG:27700", source=ctx.providers.Esri.WorldGrayCanvas, attribution_size=5, zorder=0, alpha=0.55)
    except Exception as e:
        print("hull basemap failed", e)
    ax.set_axis_off()
    ax.set_title("Hull — signed Geo coefficient", fontsize=12, fontweight="bold", color=fs.INK, pad=8)
    fs.hull_colorbar(fig, ax, fs.HULL_DIVERGING, norm, r"Signed Geo coefficient $\beta_{\mathrm{keep}}$ (effect of keeping true location)")
    note = (f"One signed Ridge coefficient per LSOA (168). Seed 42, N=4000, M=10, fixed-support mean target; "
            f"beta runs {lo:+.4f} to {hi:+.4f}. Sign convention: positive (pink) = "
            "keeping the LSOA's true location raises the expected prediction (= minus the relocation "
            "coefficient). Not causal. Source: ONS LSOA 2021 BGC.")
    fs.add_footer(fig, ax, note)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/hull_geo_signed_map.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
print("saved hull_geo_signed_map.png / hull_geo_signed_map.pdf; range", round(lo, 5), round(hi, 5))
