"""Signed location attribution, Geo-SMILE vs Li's benchmarks, as one 2 x 2 figure.

SHAP-based benchmark on the left, Geo-SMILE on the right in both rows. Top row, Seattle (16,581 sales):
GeoShapley phi_GEO beside the Geo-SMILE Location Feature Effect (coordinate-included Feature branch,
joint location player). Bottom row, Chicago (795 tracts): Li (2022) TreeSHAP phi_X + phi_Y beside the
Geo-SMILE Location Feature Effect. Each row shares one
symmetric diverging scale, capped at the 98th percentile of |value| over both panels of the row, so the
pair is comparable in level as well as pattern. Statistics in the row labels are computed here.
Reads saved outputs only. Writes outputs/location_comparison/location_pairs.png/.pdf. Not causal.
    py -3.13 location_pairs_figure.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

import figure_style as fs  # noqa: E402

OUT = fs.OUT / "location_comparison"


def stats(a: np.ndarray, b: np.ndarray) -> str:
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    return (f"Pearson r = {pearsonr(a, b)[0]:.3f}, Spearman ρ = {spearmanr(a, b)[0]:.3f}, "
            f"sign agreement {100 * np.mean(np.sign(a) == np.sign(b)):.1f}%")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sea = pd.read_csv(fs.OUT / "seattle" / "units_explanations.csv", dtype={"unit_id": str},
                      usecols=["unit_id", "UTM_X", "UTM_Y", "feature_b__location"])
    gsh = pd.read_csv(fs.OUT / "seattle" / "geoshapley" / "geoshapley_values.csv", dtype={"unit_id": str},
                      usecols=["unit_id", "geo_intrinsic"])
    sea = sea.merge(gsh, on="unit_id", how="left")
    chi = pd.read_csv(fs.OUT / "chicago" / "units_explanations.csv", dtype={"unit_id": str},
                      usecols=["unit_id", "feature_b__location"]).drop_duplicates("unit_id")
    shap = pd.read_csv(fs.OUT / "chicago" / "shap" / "treeshap_values.csv", dtype={"unit_id": str},
                       usecols=["unit_id", "L_loc"])
    chi = chi.merge(shap, on="unit_id", how="left")

    rows = [
        ("seattle", sea[["unit_id", "UTM_X", "UTM_Y"]],
         [(sea["geo_intrinsic"].to_numpy(float), "GeoShapley $\\phi_{\\mathrm{GEO}}$\n(joint location effect)"),
          (sea["feature_b__location"].to_numpy(float), "Geo-SMILE Location Feature Effect\n(joint location player)")],
         "Seattle — 16,581 sales", "Location attribution (log$_{10}$ price)"),
        ("chicago", chi[["unit_id"]],
         [(chi["L_loc"].to_numpy(float), "Li (2022) TreeSHAP $\\phi_X+\\phi_Y$\n(summed coordinates)"),
          (chi["feature_b__location"].to_numpy(float), "Geo-SMILE Location Feature Effect\n(joint location player)")],
         "Chicago — 795 census tracts", "Location attribution (log trips)"),
    ]

    with fs.hull_style():
        fig = plt.figure(figsize=(11.0, 17.0))
        grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.045], height_ratios=[1.12, 1.0],
                                hspace=0.22, wspace=0.04, left=0.02, right=0.93, top=0.935, bottom=0.05)
        for r, (city, units, panels, heading, label) in enumerate(rows):
            # one symmetric scale per row: the pair is compared on the same values
            norm = fs.signed_norm(np.concatenate([v[np.isfinite(v)] for v, _ in panels]), pct=98)
            row_axes = []
            for c, (values, title) in enumerate(panels):
                ax = fig.add_subplot(grid[r, c])
                row_axes.append(ax)
                fs.draw_units(ax, city, units, values, fs.HULL_DIVERGING, norm,
                              **({"edge_width": 0.12} if city == "chicago" else {}))
                fs.add_basemap(ax, city)
                ax.set_axis_off()
                ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=5)
            cax = fig.add_subplot(grid[r, 2])
            bar = fig.colorbar(plt.cm.ScalarMappable(cmap=fs.HULL_DIVERGING, norm=norm), cax=cax)
            bar.set_label(f"{label}; shared scale", fontsize=9, color=fs.INK_MUTED)
            pos = cax.get_position()
            for ax in row_axes:
                ax.apply_aspect()
            top = max(ax.get_position().y1 for ax in row_axes)
            fig.text(0.475, top + 0.032, heading, ha="center", fontsize=13.5, fontweight="bold", color=fs.INK)
            fig.text(0.475, pos.y0 - 0.012, stats(panels[0][0], panels[1][0]), ha="center", va="top",
                     fontsize=9.5, color=fs.INK_MUTED)
            cax.set_position([pos.x0, pos.y0 + 0.15 * (pos.y1 - pos.y0), pos.width, 0.7 * (pos.y1 - pos.y0)])
        fig.text(0.475, 0.012, "Same fitted XGBoost model within each city. Each row shares one symmetric scale "
                 "(98th percentile of |value| over both panels). Pink raises and blue lowers the prediction relative "
                 "to each method's own baseline. Not causal effects.", ha="center", fontsize=8.5, color=fs.INK_MUTED,
                 wrap=True)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"location_pairs.{ext}", dpi=fs.MAP_DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"saved {OUT / 'location_pairs.png'}")


if __name__ == "__main__":
    main()
