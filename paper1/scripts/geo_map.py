"""Signed Geo coefficient maps for the SMILE-aligned rebuild (Chicago, seed 42). Hull-style choropleth, diverging scale centred at 0, basemap kept."""
import sys; sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle", r"D:\GEO SMILE CODE\seattle_weighted_rerun_preserved", r"D:\GEO SMILE CODE\Geo-SMILE-GeoShapley-3City\code"]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc, numpy as np, pandas as pd
import figure_style as fs, geosmile_eval as ev
from city_data import load_city
R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"; d = load_city("chicago"); uid = d.unit_id.astype(str).to_numpy()
designs = {"tract795": ("chicago_s42_geo_coef.csv", None), "kmeans160": ("chicago_k160_s42_geo_coef.csv", 160), "kmeans100": ("chicago_k100_s42_geo_coef.csv", 100)}
for name, (f, K) in designs.items():
    c = pd.read_csv(f"{R}/out/{f}", dtype={"unit": str}).set_index("unit")["coef"] * -1.0   # keep-orientation: -(relocation coefficient); exact for ridge with free intercept
    if K is None: beta = pd.Series(c.reindex(uid).to_numpy(), index=uid)
    else:
        g = pd.Series(ev.kmeans_spatial_groups(d.X, d.spatial_columns, K, 42)).astype(str).to_numpy()
        beta = pd.Series(pd.Series(g).map(c).to_numpy(), index=uid)
    assert not beta.isna().any(), name
    lo, hi = float(c.min()), float(c.max()); cmap = fs.HULL_DIVERGING; norm = mc.TwoSlopeNorm(vmin=lo, vcenter=0, vmax=hi)
    u = pd.DataFrame({"unit_id": uid})
    with fs.hull_style():
        fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE["chicago"])
        fs.draw_units(ax, "chicago", u, beta.to_numpy(), cmap, norm, edge_width=0.12 if K is None else 0.05)
        fs.add_basemap(ax, "chicago"); ax.set_axis_off()
        ax.set_title("Chicago — signed Geo coefficient (SMILE-aligned)" + ("" if K is None else f", {K} KMeans groups"), fontsize=12, fontweight="bold", color=fs.INK, pad=8)
        fs.hull_colorbar(fig, ax, cmap, norm, r"Signed Geo coefficient $\beta$ (effect of keeping true location)")
        note = ("One signed Ridge coefficient per " + ("census tract (795)." if K is None else f"KMeans spatial group ({K}), drawn on member tracts.") +
                f" Seed 42, N=4000, M=10, fixed-support mean target; beta runs {lo:+.4f} to {hi:+.4f}. Sign convention as in Paper 2 / Shapley: positive (pink) = keeping the unit's true location raises the mean prediction (= minus the relocation coefficient). Not causal. Test weighted R2 in results JSON.")
        fs.add_footer(fig, ax, note)
        for ext in ("png", "pdf"):
            try: fig.savefig(f"{R}/figures/chicago_geo_coef_map_{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
            except PermissionError: fig.savefig(f"{R}/figures/chicago_geo_coef_map_{name}_keep.{ext}", dpi=300, bbox_inches="tight", facecolor="white"); print("locked, saved _keep variant", name, ext)
        plt.close(fig)
    print(name, "saved", round(lo, 4), round(hi, 4))
