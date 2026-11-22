"""GeoSensitivity MAGNITUDE maps (red sequential): |Geo coefficient| of the SMILE-aligned estimand, seed 42. One scale per city, full range, no sign."""
import sys
sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle", r"D:\GEO SMILE CODE\seattle_weighted_rerun_preserved", r"D:\GEO SMILE CODE\Geo-SMILE-GeoShapley-3City\code"]
sys.path.append(r"D:\GEO SMILE CODE\Geo-SMILE\hull\core")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc, numpy as np, pandas as pd
import figure_style as fs, geosmile_eval as ev
from city_data import load_city
R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"; cmap = fs.GEO_SENS_CMAP; LAB = r"GeoSensitivity magnitude $|\beta|$"
def finish(fig, ax, city, vals, note, title, stem, extent_basemap=None):
    norm = mc.Normalize(vmin=0, vmax=float(vals.max()))
    return norm
def save(fig, stem):
    fig.savefig(f"{R}/figures/{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    try: fig.savefig(f"{R}/figures/{stem}.pdf", bbox_inches="tight", facecolor="white")
    except PermissionError: fig.savefig(f"{R}/figures/{stem}_new.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
def foot(unit): return (f"|beta| of the SMILE-aligned Geo coefficient ({unit}); seed 42, N=4000, M=10, fixed-support mean target. Lighter = smaller, darker = larger magnitude; "
                        "the sign (direction of the prediction change) is not shown. Square-root colour scale spanning 0 to the maximum (monotone; ticks show |beta|). Not causal.")
# ---------------- Chicago (160 KMeans groups) ----------------
d = load_city("chicago"); uid = d.unit_id.astype(str).to_numpy()
c = pd.read_csv(f"{R}/out/chicago_k160_s42_geo_coef.csv", dtype={"unit": str}).set_index("unit")["coef"].abs()
g = pd.Series(ev.kmeans_spatial_groups(d.X, d.spatial_columns, 160, 42)).astype(str)
vals = g.map(c).to_numpy(); assert not np.isnan(vals).any(); norm = mc.PowerNorm(0.5, vmin=0, vmax=float(c.max()))
with fs.hull_style():
    fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE["chicago"]); fs.draw_units(ax, "chicago", pd.DataFrame({"unit_id": uid}), vals, cmap, norm, edge_width=0.05)
    fs.add_basemap(ax, "chicago"); ax.set_axis_off(); ax.set_title("Chicago — GeoSensitivity magnitude", fontsize=12, fontweight="bold", color=fs.INK, pad=8)
    fs.hull_colorbar(fig, ax, cmap, norm, LAB); fs.add_footer(fig, ax, foot("160 KMeans groups of tracts")); save(fig, "geosens_magnitude_chicago")
print("chicago", float(c.max()))
# ---------------- Seattle (100 KMeans groups, sales as points) ----------------
d = load_city("seattle"); X = d.X
c = pd.read_csv(f"{R}/out/seattle_s42_geo_coef.csv", dtype={"unit": str}).set_index("unit")["coef"].abs()
g = pd.Series(ev.kmeans_spatial_groups(X, d.spatial_columns, 100, 42)).astype(str)
vals = g.map(c).to_numpy(); print("seattle nan", int(np.isnan(vals).sum()), "units match", len(set(g) & set(c.index)), "of", len(c))
units = pd.DataFrame({"UTM_X": X["UTM_X"].to_numpy(), "UTM_Y": X["UTM_Y"].to_numpy()}); norm = mc.PowerNorm(0.5, vmin=0, vmax=float(np.nanmax(vals)))
with fs.hull_style():
    fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE["seattle"]); fs.draw_units(ax, "seattle", units, vals, cmap, norm)
    fs.add_basemap(ax, "seattle"); ax.set_axis_off(); ax.set_title("Seattle — GeoSensitivity magnitude", fontsize=12, fontweight="bold", color=fs.INK, pad=8)
    fs.hull_colorbar(fig, ax, cmap, norm, LAB); fs.add_footer(fig, ax, foot("100 KMeans groups of sales, each sale drawn in its group's value")); save(fig, "geosens_magnitude_seattle")
# ---------------- Hull (168 LSOAs) ----------------
import geopandas as gpd, contextily as ctx
from hull_boundaries import load_boundaries
h = pd.read_csv(f"{R}/out/hull_s42_geo_coef.csv", dtype={"unit": str}); h["mag"] = h["coef"].abs()
b, _ = load_boundaries(list(h["unit"])); b = b.to_crs("EPSG:27700").merge(h[["unit", "mag"]], left_on="lsoa21cd", right_on="unit"); assert len(b) == len(h)
norm = mc.PowerNorm(0.5, vmin=0, vmax=float(h["mag"].max()))
with fs.hull_style():
    fig, ax = plt.subplots(figsize=(8.5, 9.0)); b.plot(column="mag", cmap=cmap, norm=norm, edgecolor="white", linewidth=0.12, ax=ax)
    try: ctx.add_basemap(ax, crs="EPSG:27700", source=ctx.providers.Esri.WorldGrayCanvas, attribution_size=5, zorder=0, alpha=0.55)
    except Exception as e: print("hull basemap failed", e)
    ax.set_axis_off(); ax.set_title("Hull — GeoSensitivity magnitude", fontsize=12, fontweight="bold", color=fs.INK, pad=8)
    fs.hull_colorbar(fig, ax, cmap, norm, LAB); fs.add_footer(fig, ax, foot("168 LSOAs") + " Source: ONS LSOA 2021 BGC."); save(fig, "geosens_magnitude_hull")
print("hull", float(h["mag"].max()))
