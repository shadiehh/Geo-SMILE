"""chapter4_chicago_feature_effects.py -- Li (2022)-style feature-effect plots for Chicago,
each paired with the Geo-SMILE plot of the same feature.

Li's 2022 Chicago study reads each feature's effect off a SHAP dependence plot: the
feature's value on x, its attribution on y, with the spread across tracts visible. Those
plots are reproduced here from OUR fitted XGBoost rather than copied from the paper, so
the left panel and the right panel explain the same model over the same 795 tracts and
any difference between them is a difference of method.

One PNG (and PDF) per player, two panels sharing a y-axis:
    left    Li (2022) TreeSHAP  phi_i          (outputs/chicago/shap/treeshap_values.csv)
    right   Geo-SMILE coordinate-excluded local coefficient

Attributions are converted to % change in trips (the Chicago target is log1p, so
% = 100*expm1(v)), matching the convention of the pipeline's partial-dependence figures.

Run: py -3.13 chapter4_chicago_feature_effects.py
Writes outputs/chicago/chapter4_figs/feature_effects/chi_fe_<player>.png/.pdf
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figure_style as fs  # noqa: E402
from city_data import load_city  # noqa: E402
from figures_pipeline import CityFigures  # noqa: E402

CITY = "chicago"
SRC = fs.OUT / CITY
DEST = SRC / "chapter4_figs" / "feature_effects"
# 150 mm = the thesis text width, so three pairs stack on one page at 1:1 scale.
WIDTH_IN = 150 / 25.4
TEXT_PT = 11.0
POINT = "#2196F3"


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    units = pd.read_csv(SRC / "units_explanations.csv", dtype={"unit_id": str})
    shap = pd.read_csv(SRC / "shap" / "treeshap_values.csv", dtype={"unit_id": str})
    shap = shap.set_index("unit_id").loc[units["unit_id"]].reset_index()
    X = load_city(CITY).X.reset_index(drop=True)
    players = [c[len("feature_a__"):] for c in units.columns
               if c.startswith("feature_a__") and not c.endswith("local_r2")]
    if len(X) != len(units):
        raise ValueError(f"{len(X)} feature rows against {len(units)} explained tracts")
    return units, shap, X, players


def panel(ax, x, y, label: str, title: str) -> None:
    ax.axhline(0, color="black", linestyle=":", linewidth=1.0, zorder=1)
    ax.scatter(x, y, s=12, color=POINT, edgecolors="white", linewidths=0.3, alpha=0.9,
               rasterized=True, zorder=3)
    grid, mean, lo, hi = CityFigures._trend(x, y)
    ax.fill_between(grid, lo, hi, color="lightgray", alpha=0.6, linewidth=0, zorder=2.5)
    ax.plot(grid, mean, color="red", linestyle="--", linewidth=1.5, zorder=4)
    ax.set_xlabel(label, fontsize=TEXT_PT)
    ax.set_title(title, fontsize=TEXT_PT, fontweight="bold", color=fs.INK, pad=5)


def feature_effect_pairs() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    units, shap, X, players = load()
    axis_label, to_pct = fs.TARGET_PERCENT[CITY]
    sizes = {"font.size": TEXT_PT, "axes.labelsize": TEXT_PT, "axes.titlesize": TEXT_PT,
             "xtick.labelsize": TEXT_PT * 0.85, "ytick.labelsize": TEXT_PT * 0.85}

    for player in players:
        x = X[player].to_numpy(dtype=float)
        left = to_pct(shap[f"phi__{player}"].to_numpy(dtype=float))
        right = to_pct(units[f"feature_a__{player}"].to_numpy(dtype=float))
        # One y-range over both panels: the comparison is about level as well as shape, and
        # per-panel autoscaling would hide a difference in magnitude.
        lo, hi = min(left.min(), right.min()), max(left.max(), right.max())
        pad = 0.06 * (hi - lo if hi > lo else 1.0)

        with fs.hull_style(), plt.rc_context(sizes):
            fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.6), sharey=True)
            panel(axes[0], x, left, fs.PLAYER_LABELS.get(player, player),
                  "(A) Li (2022) TreeSHAP")
            panel(axes[1], x, right, fs.PLAYER_LABELS.get(player, player),
                  "(B) Geo-SMILE local coefficient")
            axes[0].set_ylabel(axis_label, fontsize=TEXT_PT)
            axes[0].set_ylim(min(lo, 0.0) - pad, max(hi, 0.0) + pad)
            fs.tight(fig)
            out = DEST / f"chi_fe_{player}.png"
            fig.savefig(out, dpi=fs.MAP_DPI, facecolor="white")
            fig.savefig(out.with_suffix(".pdf"), facecolor="white")
            plt.close(fig)
        print(f"Saved: {out.name}  (y-range {lo:+.1f}% to {hi:+.1f}%)")

    (DEST / "README.txt").write_text(
        "Li (2022)-style feature-effect plots for Chicago, each paired with the Geo-SMILE\n"
        "plot of the same feature. Both panels explain the same fitted XGBoost over the same\n"
        "795 tracts; the TreeSHAP panel is recomputed here, not copied from the paper.\n"
        "Attributions are % change in trips (target is log1p, so % = 100*expm1(v)).\n"
        "Red dashed: penalised-spline GAM (GCV) or per-value mean, with a 95% band.\n"
        "Generated by chapter4_chicago_feature_effects.py.\n", encoding="utf-8")


if __name__ == "__main__":
    feature_effect_pairs()
