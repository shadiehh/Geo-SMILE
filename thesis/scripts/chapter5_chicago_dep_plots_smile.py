"""Chapter 5 fig19/fig20/fig21: Chicago feature-effect plots, Li (2022) TreeSHAP (A) against
Geo-SMILE (B).

Per-player panels with a trend line and 95% band, three players per page, grouped as in the
chapter (trip and built environment, land use and access, sociodemographic). Geo-SMILE
values are the local coefficients of the coordinate-excluded Feature branch.

    py -3.13 chapter5_chicago_dep_plots_smile.py
"""
from __future__ import annotations

import _tpaths  # noqa: F401
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figure_style as fs  # noqa: E402


def _trend(x: np.ndarray, y: np.ndarray):
    """Smooth trend with a 95% band, as in Li (2024) Fig. 9.

    Few distinct feature values: per-value means with a 95% confidence interval, joined by
    lines. Otherwise: a penalised cubic B-spline GAM (statsmodels) with the penalty chosen by
    GCV, and its 95% mean confidence band.
    """
    from statsmodels.gam.api import BSplines, GLMGam

    levels = np.unique(x)
    if len(levels) <= 12:
        stats = pd.DataFrame({"x": x, "y": y}).groupby("x")["y"].agg(["mean", "std", "count"])
        half = 1.96 * stats["std"].fillna(0.0) / np.sqrt(stats["count"])
        grid = stats.index.to_numpy(dtype=float)
        return grid, stats["mean"].to_numpy(), (stats["mean"] - half).to_numpy(), (stats["mean"] + half).to_numpy()

    smoother = BSplines(x.reshape(-1, 1), df=[10], degree=[3])
    best = None
    for alpha in np.logspace(-2, 9, 12):
        fit = GLMGam(y, exog=np.ones((len(y), 1)), smoother=smoother, alpha=np.array([alpha])).fit()
        if best is None or fit.gcv < best.gcv:
            best = fit
    # Trend only where the data support it: a spline through the last handful of extreme
    # units swings wildly. Every point is still plotted.
    lo_x, hi_x = np.percentile(x, [0.5, 99.5])
    grid = np.linspace(lo_x, hi_x, 200)
    frame = best.get_prediction(exog=np.ones((len(grid), 1)), exog_smooth=grid.reshape(-1, 1)).summary_frame(alpha=0.05)
    return grid, frame["mean"].to_numpy(), frame["mean_ci_lower"].to_numpy(), frame["mean_ci_upper"].to_numpy()


FEATCI = _tpaths.DATA / "paper1_out"
V3 = _tpaths.DATA / "units"
CITY = "chicago"
TREESHAP = _tpaths.DATA / "treeshap" / "treeshap_values.csv"
DEST = _tpaths.FIG / "chapter5_chicago_dep_plots_smile"
WIDTH_IN = 170 / 25.4
TEXT_PT = 10.5
POINT = "#2196F3"

GROUPS = [
    ("fig19", "Trip and built-environment predictors",
     ["TripMiles_mean", "network_den", "pct_share"]),
    ("fig20", "Land-use and access predictors",
     ["log_population_den", "pct_no_vehicle", "job_entropy"]),
    ("fig21", "Sociodemographic predictors",
     ["pct_18to34", "pct_white", "pct_bachelorORhigher"]),
]


def load():
    import geo_operator_adequacy as ga

    data, model, frame = ga.setup("chicago")
    loc = pd.read_csv(FEATCI / "chicago_s42_feature_coef_local.csv").drop(columns=["Unnamed: 0"], errors="ignore")
    assert len(loc) == len(data.X)
    shap = pd.read_csv(TREESHAP, dtype={"unit_id": str})
    units = pd.read_csv(V3 / "chicago" / "units.csv",
                        dtype={"unit_id": str})
    assert len(units) == len(data.X)
    shap = shap.set_index("unit_id").loc[units["unit_id"]].reset_index()
    return data.X.reset_index(drop=True), loc, shap


def panel(ax, x, y, label, title):
    ax.axhline(0, color="black", linestyle=":", linewidth=1.0, zorder=1)
    ax.scatter(x, y, s=10, color=POINT, edgecolors="white", linewidths=0.3, alpha=0.85,
               rasterized=True, zorder=3)
    grid, mean, lo, hi = _trend(x, y)
    ax.fill_between(grid, lo, hi, color="lightgray", alpha=0.6, linewidth=0, zorder=2.5)
    ax.plot(grid, mean, color="red", linestyle="--", linewidth=1.4, zorder=4)
    ax.set_xlabel(label, fontsize=TEXT_PT)
    ax.set_title(title, fontsize=TEXT_PT, fontweight="bold", color=fs.INK, pad=4)


def build_group(name, title, players, X, loc, shap):
    axis_label, to_pct = fs.TARGET_PERCENT[CITY]
    sizes = {"font.size": TEXT_PT, "axes.labelsize": TEXT_PT, "axes.titlesize": TEXT_PT,
             "xtick.labelsize": TEXT_PT * 0.85, "ytick.labelsize": TEXT_PT * 0.85}
    with fs.hull_style(), plt.rc_context(sizes):
        fig, axes = plt.subplots(len(players), 2, figsize=(WIDTH_IN, 2.6 * len(players)), sharey=False)
        for row, player in enumerate(players):
            x = X[player].to_numpy(dtype=float)
            left = to_pct(shap[f"phi__{player}"].to_numpy(dtype=float))
            right = to_pct(loc[player].to_numpy(dtype=float))
            lo, hi = min(left.min(), right.min()), max(left.max(), right.max())
            pad = 0.06 * (hi - lo if hi > lo else 1.0)
            panel(axes[row, 0], x, left, fs.PLAYER_LABELS.get(player, player), "(A) Li (2022) TreeSHAP" if row == 0 else "")
            panel(axes[row, 1], x, right, fs.PLAYER_LABELS.get(player, player), "(B) Geo-SMILE local coefficient" if row == 0 else "")
            axes[row, 0].set_ylabel(axis_label, fontsize=TEXT_PT)
            for c in (0, 1):
                axes[row, c].set_ylim(min(lo, 0.0) - pad, max(hi, 0.0) + pad)
        fig.suptitle(title, fontsize=TEXT_PT + 1, fontweight="bold", color=fs.INK, y=1.0)
        fs.tight(fig)
        fig.savefig(DEST / f"{name}.png", dpi=fs.MAP_DPI, facecolor="white")
        fig.savefig(DEST / f"{name}.pdf", facecolor="white")
        plt.close(fig)
    print(f"Saved {name}")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    X, loc, shap = load()
    for name, title, players in GROUPS:
        build_group(name, title, players, X, loc, shap)



if __name__ == "__main__":
    main()
