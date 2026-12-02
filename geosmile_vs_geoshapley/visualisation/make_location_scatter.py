"""Figure 4: both Geo-SMILE location channels against the GeoShapley location player.

3 cities (rows) x 3 columns:
  1. Location Feature Effect  vs  phi_GEO                         (plain)
  2. Location Feature Effect  vs  phi_GEO + 1/2 sum synergy       (matched)
  3. GeoSensitivity (Geo branch)  vs  |phi_GEO + 1/2 sum synergy| (matched magnitude)
Columns 1-2 show the signed per-unit channel; column 3 shows the magnitude-like Geo branch.
Each panel: scatter, 1:1 line (cols 1-2), Pearson r. Current per-player random-donor design.
Hull at LSOA level (168), Chicago at tract level (795), Seattle at sale level (16,581).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

PKG = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG.parent
OUT = PKG / "results" / "cross_case_comparison"
RESULTS = PKG / "results"
CANON_DATA = REPO_ROOT / "case_studies" / "_shared" / "case_data"  # reused: byte-identical to this module's prior local copy, verified at vendoring time
HULL_ALL = RESULTS / "hull"
CS = RESULTS / "seattle"
sys.path.insert(0, str(REPO_ROOT / "case_studies" / "_shared"))  # reused from the root repository
import figure_style as fs  # noqa: E402
BLUE, PINK, INK = fs.ACCENT, fs.SECOND, fs.INK


def hull():
    d = pd.read_csv(HULL_ALL / "row_level_comparison.csv")
    g = d.groupby("lsoa21cd")[["smile__location", "geo_intrinsic", "geo_plus_half_synergy"]].mean()
    gs = pd.read_csv(HULL_ALL / "geo_per_player.csv").set_index("lsoa21cd")["geo_coefficient"]
    j = g.join(gs.rename("gsens")).dropna()
    return (j["smile__location"].to_numpy(), j["geo_intrinsic"].to_numpy(),
            j["geo_plus_half_synergy"].to_numpy(),
            j["gsens"].to_numpy(), np.abs(j["geo_plus_half_synergy"].to_numpy()))


def chicago():
    # NOT REPRODUCIBLE from this repo's vendored data: a Chicago "k50 random-donor per-player"
    # GeoSensitivity file was never found anywhere in the author's working tree (searched
    # exhaustively at vendoring time) -- Chicago's adopted design uses the median operator, not
    # random-donor k50, so this looks like an experiment that was never completed. make_3x3_maps.py
    # covers the same comparison (as maps rather than scatter plots) and does not have this gap.
    u = pd.read_csv(RESULTS / "chicago" / "units_explanations.csv", dtype={"unit_id": str})
    g = pd.read_csv(CANON_DATA / "geoshapley" / "chicago" / "geoshapley_values.csv", dtype={"unit_id": str})
    inter = [c for c in g.columns if c.startswith("geo_intera__")]
    g["matched"] = g["geo_intrinsic"] + 0.5 * g[inter].to_numpy().sum(axis=1)
    gs = pd.read_csv(CS / "per_player_response" / "chicago_k50" / "geo_per_player.csv")
    gs["unit_id"] = gs["player"].astype(str)
    m = u.merge(g[["unit_id", "geo_intrinsic", "matched"]], on="unit_id").merge(
        gs[["unit_id", "coefficient"]], on="unit_id")
    return (m["feature_b__location"].to_numpy(), m["geo_intrinsic"].to_numpy(), m["matched"].to_numpy(),
            m["coefficient"].to_numpy(), np.abs(m["matched"].to_numpy()))


def seattle():
    u = pd.read_csv(RESULTS / "seattle" / "units_explanations.csv", dtype={"unit_id": str})
    g = pd.read_csv(CANON_DATA / "geoshapley" / "seattle" / "geoshapley_values.csv", dtype={"unit_id": str})
    inter = [c for c in g.columns if c.startswith("geo_intera__")]
    matched = g["geo_intrinsic"].to_numpy() + 0.5 * g[inter].to_numpy().sum(axis=1)
    coef = pd.read_csv(RESULTS / "seattle" / "geo_per_player_G100.csv").set_index("player")["coefficient"]
    # GeoSensitivity is one coefficient per group (100); compare it to the group-mean |matched|
    grp = pd.DataFrame({"g": u["geo_group"].astype(str), "mabs": np.abs(matched)})
    gm = grp.groupby("g")["mabs"].mean()
    gsens_g = coef.loc[gm.index].to_numpy()
    return (u["feature_b__location"].to_numpy(), g["geo_intrinsic"].to_numpy(), matched,
            gsens_g, gm.to_numpy())


CITIES = [("Hull", hull), ("Seattle", seattle), ("Chicago", chicago)]
COLS = [r"Location Feature Effect vs. $\phi_{\mathrm{GEO}}$",
        r"Location Feature Effect vs. $\phi_{\mathrm{GEO}}^{+}$",
        r"GeoSensitivity vs. $|\phi_{\mathrm{GEO}}^{+}|$"]


def panel(ax, x, y, one_to_one):
    n = len(y)
    ax.scatter(x, y, s=min(max(2, int(6000 / max(n, 1))), 12), c=BLUE,
               alpha=0.4 if n > 2000 else 0.8, linewidths=0, rasterized=True)
    if one_to_one:
        lo = min(np.nanmin(x), np.nanmin(y)); hi = max(np.nanmax(x), np.nanmax(y))
        ax.plot([lo, hi], [lo, hi], "--", color=INK, linewidth=0.8, alpha=0.6)
    xl = np.percentile(x, [1, 99]); yl = np.percentile(y, [1, 99])
    ax.set_xlim(xl[0] - 0.08 * (xl[1] - xl[0] + 1e-9), xl[1] + 0.08 * (xl[1] - xl[0] + 1e-9))
    ax.set_ylim(yl[0] - 0.08 * (yl[1] - yl[0] + 1e-9), yl[1] + 0.08 * (yl[1] - yl[0] + 1e-9))
    r = pearsonr(x, y)[0]
    ax.text(0.05, 0.93, f"$r={r:.3f}$", transform=ax.transAxes, fontsize=13, va="top",
            color=(PINK if r < 0 else INK), fontweight="bold")
    ax.tick_params(labelsize=8.5, colors=fs.INK_MUTED)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main():
    fig, axes = plt.subplots(3, 3, figsize=(14, 13))
    for r, (name, loader) in enumerate(CITIES):
        yloc, phi, matched, gsens, mabs = loader()
        panel(axes[r, 0], phi, yloc, True)
        panel(axes[r, 1], matched, yloc, True)
        panel(axes[r, 2], mabs, gsens, False)
        axes[r, 0].set_ylabel(name, fontsize=15, color=INK, fontweight="bold")
        if r == 0:
            for c in range(3):
                axes[0, c].set_title(COLS[c], fontsize=11.5, color=INK, pad=10)
    fig.suptitle("Geo-SMILE's two location channels against GeoShapley's location player",
                 fontsize=15, fontweight="bold", color=INK, y=0.999)
    fig.text(0.5, 0.005, "Columns 1--2: signed Location Feature Effect (1:1 dashed). "
             "Column 3: magnitude-like GeoSensitivity. Pearson $r$ per panel.",
             ha="center", fontsize=8, color=fs.INK_MUTED)
    fig.tight_layout(rect=(0, 0.015, 1, 0.98))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"location_agreement_scatter.{ext}", dpi=200, facecolor="white", bbox_inches="tight")
    print("wrote location_agreement_scatter.{png,pdf}")


if __name__ == "__main__":
    main()
