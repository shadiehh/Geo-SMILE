"""Seattle Geo branch: is KMeans aggregation what breaks the random-donor operator?

Model as published (geo_operator_adequacy.setup: XGBoost, seed 42, 16,581 sales). Not causal.

A. Point level, random real-location donors. Each sale is moved, alone, to the coordinates of K = 100
   random other sales (all other inputs kept). Single-point GeoSensitivity = mean |relocated - original
   prediction| over the draws (the W1 between the original prediction and the K relocated ones).
   Is it meaningful without aggregation?
     reliability     Spearman between two independent 50-draw halves; noise-based reliability
                     1 - mean(SE^2) / var(sensitivity)
     displacement    Spearman with the mean distance actually moved and with distance to the median point
     structure       Moran's I (8-nearest-neighbour weights); share of variance between KMeans groups
                     (eta^2) at each G of the sweep, i.e. what each aggregation keeps
     agreement       Spearman with the Feature-B location player (signed, |.|), GeoShapley phi_GEO (|.|),
                     and the prediction level
     direction       share of sales whose prediction rises on relocation
B. Spatial-support sweep, G = 100, 250, 500, 1000 KMeans groups (geosmile_eval.kmeans_spatial_groups,
   seed 42), operator unchanged from the failed run: each masked group's rows go to the centroid of a
   random other group, K = 50 draws, W1 on the masked rows, package coalitions (5-10% of groups) and
   kernel-weighted Ridge. Every row's prediction at every centroid is precomputed once, so responses are
   exact table look-ups; the donor streams are those of geo_operator_adequacy.donor_pool, so G = 100
   reproduces its K = 50 run. Per G:
     fidelity        held-out R2 at N = 4,000 (and N = 10,000, to separate budget from support)
     noise ceiling   correlation of the response with a replicate under an independent donor stream
                     (the R2 any surrogate could reach if the response were perfectly additive)
     displacement    Spearman of the coefficient with centroid-to-median distance (adequacy definition)
                     and with the expected donor displacement
     additivity      200 coalitions stratified by size; R(C) with 200 donor draws, single-group responses
                     exact over all donors; R/M (M = row-weighted mean of the singles) is the primary ratio,
                     because pooled W1 is average-like and R/S (S = sum) falls as ~1/|C| by construction,
                     which would confound a sweep in which |C| grows with G
     agreement       Spearman of the coefficient with the group mean of the point-level sensitivity
Writes outputs/seattle_support_sweep/.
    py -3.13 seattle_support_sweep.py [--parts points sweep]
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

import figure_style as fs  # noqa: E402
import geo_operator_adequacy as ga  # noqa: E402
import geosmile_eval as ev  # noqa: E402
from geosmile.enums import Branch  # noqa: E402
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation, selection_bounds  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "outputs" / "seattle_support_sweep"
PUB = ROOT / "outputs" / "seattle"
CITY, SEED = "seattle", 42
K_PT, K, K_ADD, N, N_MAX, N_REP, N_ADD = 100, 50, 200, 4000, 10000, 1000, 200
GRID = (100, 250, 500, 1000)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def w1_rows(orig_sorted: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """W1 between one sample and each row of `pred` (equal sizes, uniform weights)."""
    return np.abs(np.sort(pred, axis=-1) - orig_sorted).mean(axis=-1)


class Base:
    def __init__(self) -> None:
        self.data, self.model, frame = ga.setup(CITY)
        ex = ga.explainer(self.data, self.model, frame)
        ctx = ex.context
        self.cols = list(ctx.model_input.columns)
        self.cix = [self.cols.index(c) for c in ctx.spatial_columns]
        self.xv = ctx.model_input.to_numpy(float)
        self.xy = self.xv[:, self.cix]
        self.orig = np.asarray(ctx.predictions, float)
        self.median = ex.baseline[list(ctx.spatial_columns)].to_numpy(float)
        self.predict_fn = ex.explainer.model.predict
        self.n = len(self.xv)

    def predict_at(self, xy: np.ndarray) -> np.ndarray:
        """Predictions with every row's coordinates replaced by `xy` (one point or one per row)."""
        arr = self.xv.copy()
        arr[:, self.cix] = xy
        return np.asarray(self.predict_fn(pd.DataFrame(arr, columns=self.cols)), float)

    def groups(self, g: int) -> np.ndarray:
        return np.asarray(ev.kmeans_spatial_groups(self.data.X, self.data.spatial_columns, g, SEED))


# ------------------------------------------------------------------ A. point level

def part_points(b: Base, out: Path) -> pd.DataFrame:
    t0 = time.time()
    rng = np.random.default_rng(SEED + 11)
    idx = np.arange(b.n)
    donors = rng.integers(b.n - 1, size=(K_PT, b.n))
    donors += donors >= idx
    diff = np.empty((b.n, K_PT))
    for k in range(K_PT):
        diff[:, k] = b.predict_at(b.xy[donors[k]]) - b.orig
    log(f"points: {K_PT} real-location donors per sale in {(time.time() - t0) / 60:.1f} min")
    absd = np.abs(diff)
    sens = absd.mean(axis=1)
    half_a, half_b = absd[:, :K_PT // 2].mean(axis=1), absd[:, K_PT // 2:].mean(axis=1)
    se2 = absd.var(axis=1, ddof=1) / K_PT
    moved = np.hypot(*(b.xy[:, None, :] - b.xy[donors.T]).transpose(2, 0, 1)).mean(axis=1)
    to_median = np.hypot(*(b.xy - b.median).T)

    u = pd.read_csv(PUB / "units_explanations.csv")
    if not np.allclose(u[["UTM_X", "UTM_Y"]].to_numpy(float), b.xy):
        raise ValueError("units_explanations.csv is not in model row order")
    gsh = pd.read_csv(PUB / "geoshapley" / "geoshapley_values.csv", usecols=["unit_id", "geo_intrinsic"])
    gsh = u[["unit_id"]].merge(gsh, on="unit_id", how="left")["geo_intrinsic"].to_numpy(float)
    loc = u["feature_b__location"].to_numpy(float)

    pts = pd.DataFrame({"unit_id": u["unit_id"], "UTM_X": b.xy[:, 0], "UTM_Y": b.xy[:, 1], "sensitivity": sens,
                        "signed_shift": diff.mean(axis=1), "share_draws_up": (diff > 0).mean(axis=1),
                        "half_a": half_a, "half_b": half_b, "se": np.sqrt(se2), "mean_distance_moved": moved,
                        "distance_to_median_point": to_median, "prediction": b.orig, "location_effect": loc,
                        "geoshapley_phi_geo": gsh, "published_median_point_geo": u["geo_sensitivity"]})
    for g in GRID:
        pts[f"group_G{g}"] = b.groups(g)
    pts.to_csv(out / "point_sensitivity.csv", index=False)

    r_half = float(spearmanr(half_a, half_b)[0])
    p_half = float(pearsonr(half_a, half_b)[0])

    def eta2(groups: np.ndarray) -> float:
        s = pd.Series(sens)
        between = s.groupby(groups).transform("mean")
        return float(((between - s.mean()) ** 2).sum() / ((s - s.mean()) ** 2).sum())

    moran = {}
    try:
        from esda.moran import Moran
        from libpysal.weights import KNN
        w = KNN.from_array(b.xy, k=8)
        w.transform = "r"
        m = Moran(sens, w, permutations=99)
        moran = {"moran_I_knn8": float(m.I), "moran_p_sim": float(m.p_sim)}
    except Exception as exc:  # optional
        log(f"  Moran's I skipped ({type(exc).__name__}: {exc})")

    summary = {
        "n_sales": int(b.n), "K": K_PT,
        "sensitivity_median": float(np.median(sens)), "sensitivity_p90": float(np.percentile(sens, 90)),
        "sensitivity_max": float(sens.max()),
        "reliability_split_half_spearman": r_half,
        "reliability_split_half_spearman_brown": 2 * p_half / (1 + p_half),
        "reliability_noise": float(1 - se2.mean() / sens.var(ddof=1)),
        "displacement_spearman_distance_moved": float(spearmanr(sens, moved)[0]),
        "displacement_spearman_distance_to_median": float(spearmanr(sens, to_median)[0]),
        **moran,
        "eta2_between_groups": {f"G{g}": eta2(pts[f"group_G{g}"].to_numpy()) for g in GRID},
        "spearman_location_effect_signed": float(spearmanr(sens, loc)[0]),
        "spearman_location_effect_abs": float(spearmanr(sens, np.abs(loc))[0]),
        "spearman_geoshapley_abs": float(spearmanr(sens, np.abs(gsh), nan_policy="omit")[0]),
        "spearman_geoshapley_signed": float(spearmanr(sens, gsh, nan_policy="omit")[0]),
        "spearman_prediction": float(spearmanr(sens, b.orig)[0]),
        "spearman_published_median_point_geo": float(spearmanr(sens, u["geo_sensitivity"])[0]),
        "share_sales_mean_shift_up": float((diff.mean(axis=1) > 0).mean()),
        "mean_share_draws_minority_direction": float(np.minimum((diff > 0).mean(axis=1), (diff <= 0).mean(axis=1)).mean()),
    }
    (out / "point_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("points: " + json.dumps(summary, indent=1))

    with fs.hull_style():
        fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE[CITY])
        norm = fs.geo_norm(sens)
        fs.draw_units(ax, CITY, pts[["unit_id", "UTM_X", "UTM_Y"]], sens, fs.GEO_SENS_CMAP, norm)
        try:
            fs.add_basemap(ax, CITY)
        except Exception as exc:  # tiles are optional
            log(f"  basemap skipped ({type(exc).__name__})")
        ax.set_axis_off()
        ax.set_title("Seattle — single-sale GeoSensitivity, real-location donors", fontsize=11.5,
                     fontweight="bold", color=fs.INK, pad=8)
        fs.hull_colorbar(fig, ax, fs.GEO_SENS_CMAP, norm, "Mean |prediction shift| on relocation (log price)")
        fs.add_footer(fig, ax, fs.map_footer(CITY, b.n, (
            f"Each sale moved alone to the coordinates of {K_PT} random other sales; all other inputs kept. "
            f"Split-half Spearman {r_half:.2f}. Scale capped at the 98th percentile. Not causal effects.")))
        for ext in ("png", "pdf"):
            fig.savefig(out / f"sea_point_geo_sensitivity.{ext}", dpi=fs.MAP_DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    del diff, absd
    gc.collect()
    return pts


# ------------------------------------------------------------------ B. support sweep

def run_g(b: Base, g: int, pts: pd.DataFrame | None, out: Path) -> dict:
    t0 = time.time()
    frame = b.data.X.assign(geo_group=b.groups(g))
    ex = ga.explainer(b.data, b.model, frame)
    gx, ctx = ex.explainer, ex.context
    units = ctx.units
    L, r2p, names = units.n_players, units.row_to_player, units.names
    xy = ctx.model_input[list(ctx.spatial_columns)].to_numpy(float)
    if not np.allclose(xy, b.xy):
        raise ValueError("row order differs between explainers")
    cent = np.vstack([xy[r2p == i].mean(axis=0) for i in range(L)])
    table = np.empty((b.n, L))
    for d in range(L):
        table[:, d] = b.predict_at(cent[d])
    log(f"G = {g}: {L} groups, look-up table in {(time.time() - t0) / 60:.1f} min")
    rows_of = [np.flatnonzero(r2p == i) for i in range(L)]
    nrows = np.array([len(r) for r in rows_of])

    bounds = selection_bounds(L, None, None, gx.config.geo_selection_fraction, gx.config.geo_selection_floor)
    masks = SpatialCoalitionPerturbation(units, ctx.spatial_columns, ctx.baseline, bounds).generate(
        N_MAX, np.random.default_rng(SEED))

    def responses(seed_offset: int, n: int, k: int) -> np.ndarray:
        drng = np.random.default_rng(SEED + seed_offset)
        y = np.empty(n)
        for j in range(n):
            sel = np.flatnonzero(masks[j])
            rows = np.flatnonzero(np.isin(r2p, sel))
            pos = np.searchsorted(sel, r2p[rows])
            dd = drng.integers(L - 1, size=(k, len(sel)))
            dd += dd >= sel
            y[j] = float(w1_rows(np.sort(b.orig[rows]), table[rows[None, :], dd[:, pos]]).mean())
        return y

    y = responses(7_000_003, N_MAX, K)
    y_rep = responses(9_000_011, N_REP, K)
    noise_r = float(pearsonr(y[:N_REP], y_rep)[0])

    def fit(n: int):
        return gx._fit(ctx, Branch.GEO, masks[:n], y[:n], names, n, SEED, None)

    res = fit(N)
    res_big = fit(N_MAX)
    imp = res.importance.set_index("player")
    coef = imp.loc[names, "score"].astype(float).to_numpy()
    to_median = np.hypot(*(cent - b.median).T)
    pair = np.hypot(cent[:, None, 0] - cent[None, :, 0], cent[:, None, 1] - cent[None, :, 1])
    exp_disp = pair.sum(axis=1) / (L - 1)
    log(f"G = {g}: R2 {res.fidelity['R2']:.4f} (N = {N}), {res_big.fidelity['R2']:.4f} (N = {N_MAX}), "
        f"noise ceiling r {noise_r:.3f}")

    # additivity
    single = np.empty(L)
    for i in range(L):
        r = rows_of[i]
        others = np.delete(np.arange(L), i)
        single[i] = float(w1_rows(np.sort(b.orig[r]), table[r][:, others].T).mean())
    arng = np.random.default_rng(SEED + 5)
    sizes = masks[:N].sum(axis=1)
    pick = []
    for _, idx in pd.Series(np.arange(N)).groupby(sizes):
        pick += list(arng.choice(idx.to_numpy(), size=min(len(idx), max(1, round(N_ADD * len(idx) / N))), replace=False))
    pick = sorted(pick)[:N_ADD]
    drng = np.random.default_rng(SEED + 13)
    add = []
    for j in pick:
        sel = np.flatnonzero(masks[j])
        rows = np.flatnonzero(np.isin(r2p, sel))
        pos = np.searchsorted(sel, r2p[rows])
        dd = drng.integers(L - 1, size=(K_ADD, len(sel)))
        dd += dd >= sel
        pred = table[rows[None, :], dd[:, pos]]
        R = float(w1_rows(np.sort(b.orig[rows]), pred).mean())
        change = pd.Series((pred - b.orig[rows]).mean(axis=0)).groupby(r2p[rows]).mean()
        up = int((change > 0).sum())
        M = float(np.average(single[sel], weights=nrows[sel]))
        add.append({"coalition": int(j), "size": len(sel), "R": R, "S": float(single[sel].sum()), "M": M,
                    "R_over_M": R / M, "R_over_S": R / single[sel].sum(),
                    "sign_mixing": min(up, len(sel) - up) / len(sel)})
    add = pd.DataFrame(add)
    add.to_csv(out / f"additivity_G{g}.csv", index=False)

    row = {"G": g, "rows_per_group_median": float(np.median(nrows)), "groups_masked": f"{bounds[0]}-{bounds[1]}",
           "R2_N4000": res.fidelity["R2"], "weighted_R2_N4000": res.fidelity["Weighted_R2"],
           "R2_N10000": res_big.fidelity["R2"], "best_kernel": res.surrogate.best_kernel,
           "noise_ceiling_r": noise_r,
           "displacement_rho_median_point": float(spearmanr(coef, to_median)[0]),
           "displacement_rho_expected_donor": float(spearmanr(coef, exp_disp)[0]),
           "additivity_R_over_M_median": float(add.R_over_M.median()),
           "additivity_R_over_M_IQR": f"{add.R_over_M.quantile(.25):.3f}-{add.R_over_M.quantile(.75):.3f}",
           "additivity_R_over_S_median": float(add.R_over_S.median()),
           "spearman_R_vs_M": float(spearmanr(add.R, add.M)[0]),
           "mean_sign_mixing": float(add.sign_mixing.mean()),
           "spearman_single_group_response": float(spearmanr(coef, single)[0]),
           "minutes": (time.time() - t0) / 60}
    if pts is not None:
        point_mean = pts["sensitivity"].groupby(r2p).mean().reindex(range(L)).to_numpy()
        row["spearman_point_sensitivity_group_mean"] = float(spearmanr(coef, point_mean)[0])
    pd.DataFrame({"player": names, "coefficient": coef, "single_group_response": single,
                  "distance_to_median_point": to_median, "expected_donor_displacement": exp_disp,
                  "rows": nrows}).to_csv(out / f"geo_G{g}.csv", index=False)
    if g == 100:
        adq = json.loads((ROOT / "outputs" / "geo_operator_adequacy" / CITY / "adequacy.json").read_text())
        ref = next(r for r in adq["random_donor"]["k_table"] if r["K"] == K)["fidelity_R2"]
        row["reproduces_adequacy_K50_R2"] = f"{ref:.6f} vs {res.fidelity['R2']:.6f}"
        log(f"  G = 100 reproduction: adequacy K = 50 R2 {ref:.6f}, here {res.fidelity['R2']:.6f}")
    log(f"G = {g}: {json.dumps({k: v for k, v in row.items() if k != 'G'}, default=float)}")
    del table
    gc.collect()
    return row


def sweep_figure(tab: pd.DataFrame, out: Path) -> None:
    with fs.hull_style():
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        axes[0].plot(tab.G, tab.R2_N4000, marker="o", color=fs.INK, label="surrogate R², N = 4,000")
        axes[0].plot(tab.G, tab.R2_N10000, marker="s", color=fs.vs.PINK, label="surrogate R², N = 10,000")
        axes[0].plot(tab.G, tab.noise_ceiling_r, marker="^", linestyle="--", color=fs.MUTED_MARK, label="noise ceiling")
        axes[0].set_ylabel("R²")
        axes[0].set_title("Fidelity", fontsize=10)
        axes[0].legend(frameon=False, fontsize=8)
        axes[1].plot(tab.G, tab.displacement_rho_median_point, marker="o", color=fs.INK, label="to median point")
        axes[1].plot(tab.G, tab.displacement_rho_expected_donor, marker="s", color=fs.vs.PINK, label="expected donor move")
        axes[1].axhspan(-0.2, 0.2, color=fs.BORDER, alpha=0.4, linewidth=0)
        axes[1].set_ylabel("Spearman ρ")
        axes[1].set_title("Displacement bias (band: |ρ| ≤ 0.2)", fontsize=10)
        axes[1].legend(frameon=False, fontsize=8)
        axes[2].plot(tab.G, tab.additivity_R_over_M_median, marker="o", color=fs.INK, label="R / M (primary)")
        axes[2].plot(tab.G, tab.additivity_R_over_S_median, marker="s", color=fs.vs.PINK, label="R / S")
        axes[2].axhline(1, color=fs.BORDER, linestyle="--", linewidth=1)
        axes[2].set_ylabel("Median ratio")
        axes[2].set_title("Additivity", fontsize=10)
        axes[2].legend(frameon=False, fontsize=8)
        for ax in axes:
            ax.set_xscale("log")
            ax.set_xticks(list(tab.G), [str(v) for v in tab.G])
            ax.set_xlabel("KMeans groups G")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"sea_support_sweep.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", default=["points", "sweep"], choices=["points", "sweep"])
    ap.add_argument("--grid", nargs="+", type=int, default=list(GRID))
    a = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    b = Base()
    pts = None
    if "points" in a.parts:
        pts = part_points(b, DEST)
    elif (DEST / "point_sensitivity.csv").exists():
        pts = pd.read_csv(DEST / "point_sensitivity.csv")
    if "sweep" in a.parts:
        rows = []
        for g in a.grid:
            rows.append(run_g(b, g, pts, DEST))
            pd.DataFrame(rows).to_csv(DEST / "support_sweep.csv", index=False)
        tab = pd.DataFrame(rows)
        sweep_figure(tab, DEST)
        log("sweep:\n" + tab.drop(columns=["minutes"]).to_string(index=False))


if __name__ == "__main__":
    main()
