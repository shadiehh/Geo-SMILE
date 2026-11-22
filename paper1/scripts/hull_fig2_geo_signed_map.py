"""fig2: Signed Hull Geo coefficient map (SMILE-aligned estimand, seed 42), beta_keep orientation
(positive = keeping the true location raises the expected prediction). Diverging pink/blue scale
centred at 0, following the same HULL_DIVERGING + signed_norm convention used for Chicago's
geo_map.py. Saved as fig2.png/.pdf into the thesis chapter's Figs folder.
"""
import sys
sys.path.append(r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle")
sys.path.append(r"D:\GEO SMILE CODE\Geo-SMILE\hull\core")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import figure_style as fs
from hull_boundaries import load_boundaries

R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"
OUT = r"D:\GEO SMILE CODE\thesis_chapter4_paper1_update\Chapter4\Figs"

h = pd.read_csv(f"{R}/out/hull_s42_geo_coef.csv", dtype={"unit": str})
h["keep"] = -h["coef"]  # keep-orientation: beta_keep = -beta_relocate (see Section 5.5 method note)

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
    ax.set_title("Hull — signed Geo coefficient (SMILE-aligned)", fontsize=12, fontweight="bold", color=fs.INK, pad=8)
    fs.hull_colorbar(fig, ax, fs.HULL_DIVERGING, norm, r"Signed Geo coefficient $\beta_{\mathrm{keep}}$ (effect of keeping true location)")
    note = (f"One signed Ridge coefficient per LSOA (168). Seed 42, N=4000, M=10, fixed-support mean target; "
            f"beta runs {lo:+.4f} to {hi:+.4f}. Sign convention as in Paper 2 / Shapley: positive (pink) = "
            "keeping the LSOA's true location raises the expected prediction (= minus the relocation "
            "coefficient). Not causal. Source: ONS LSOA 2021 BGC.")
    fs.add_footer(fig, ax, note)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig2.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
print("saved fig2.png / fig2.pdf; range", round(lo, 5), round(hi, 5))
