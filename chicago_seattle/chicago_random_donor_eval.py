"""Chicago Geo branch with random-donor relocation: the full N = 4,000 evaluation.

The operator-adequacy test (geo_operator_adequacy.py) failed Chicago's median-point Geo branch on
reference robustness (min Spearman -0.14 against the 0.8 threshold) and chose random donors with
K = 50 by the Hull rule. That run only selected K. This script produces the Geo branch under that
operator with every evaluation the published branches carry.

Design: the published pipeline's model (XGBoost, seed 42), 795 tract players and coalition sizes;
each masked tract's rows get the centroid of a random OTHER tract, redrawn for every coalition,
draw and tract; response = mean over K = 50 draws of W1 on the masked rows; kernel-weighted Ridge
(alpha = 1), 60/20/20 split, kernel by validation R2. The operator is donor_pool from
geo_operator_adequacy.py with N as a parameter, so N = 4,000 reproduces its K = 50 run exactly.

Stages (each writes its files and is skipped when they exist):
  pool         10,000 coalitions, seed 42; N = 4,000 prefix = the explanation; fidelity, kernels,
               surrogate families, budget sweep over prefixes (coalitions and donor draws are
               drawn one coalition at a time, so a prefix is what a separate run at N draws)
  consistency  seeds 42, 52, 62, 72, 82 (the pipeline's), N = 4,000
  intervention top-20 / bottom-20 / 1,000 random 20-sets relocated by the same operator
  single       single-unit shift: each tract relocated alone to all 794 other centroids
  stability    boundary hold-out at the four tracts of the published (quiet-anchor) runs;
               model retrained without the tract, baseline vs tract added back as a player
  figures      GeoSensitivity maps and diagnostics plots
  summary      summary.csv / summary.json

Writes outputs/chicago_random_donor/ (nothing existing is overwritten). Not causal.
    py -3.13 chicago_random_donor_eval.py [--stages pool consistency ...]
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr, wasserstein_distance  # noqa: E402

import figure_style as fs  # noqa: E402
import geosmile_eval as ev  # noqa: E402
from geo_operator_adequacy import explainer, setup  # noqa: E402
from geosmile import GeoSMILE  # noqa: E402
from geosmile.enums import Branch  # noqa: E402
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation, selection_bounds  # noqa: E402
from models import fit_black_box  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "outputs" / "chicago_random_donor"
CITY, SEED, N, K, N_MAX = "chicago", 42, 4000, 50, 10000
BUDGETS = (1000, 2000, 3000, 4000, 5000, 7500, 10000)
CONS_SEEDS = (42, 52, 62, 72, 82)
TOP, N_RANDOM = 20, 1000
STAGES = ("pool", "consistency", "intervention", "single", "stability", "figures", "summary")


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def centroids(ex: GeoSMILE) -> np.ndarray:
    units = ex.context.units
    xy = ex.context.model_input[list(ex.context.spatial_columns)].to_numpy(float)
    return np.vstack([xy[units.row_to_player == i].mean(axis=0) for i in range(units.n_players)])


def draw_pool(ex: GeoSMILE, cent: np.ndarray, n: int, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """geo_operator_adequacy.donor_pool with the budget as a parameter: masks and responses."""
    gx, ctx = ex.explainer, ex.context
    units = ctx.units
    bounds = selection_bounds(units.n_players, None, None, gx.config.geo_selection_fraction, gx.config.geo_selection_floor)
    pert = SpatialCoalitionPerturbation(units, ctx.spatial_columns, ctx.baseline, bounds)
    masks = pert.generate(n, np.random.default_rng(seed))
    drng = np.random.default_rng(seed + 7_000_003)
    cols = list(ctx.model_input.columns)
    cix = [cols.index(c) for c in ctx.spatial_columns]
    xv = ctx.model_input.to_numpy(float)
    r2p, L = units.row_to_player, units.n_players
    responses = np.zeros(n)
    for j, mask in enumerate(masks):
        sel = np.flatnonzero(mask)
        rows = np.flatnonzero(np.isin(r2p, sel))
        base, owner, blocks = xv[rows], r2p[rows], []
        for _ in range(k):
            donor = {}
            for s in sel:
                d = drng.integers(L - 1)
                donor[s] = d + (d >= s)
            p = base.copy()
            p[:, cix] = cent[[donor[o] for o in owner]]
            blocks.append(p)
        pred = np.asarray(gx.model.predict(pd.DataFrame(np.vstack(blocks), columns=cols)), float).reshape(k, len(rows))
        responses[j] = float(np.mean([wasserstein_distance(ctx.predictions[rows], pred[i]) for i in range(k)]))
        if (j + 1) % 1000 == 0:
            log(f"    {j + 1:,}/{n:,} coalitions")
    return masks, responses


def fit(ex: GeoSMILE, masks: np.ndarray, responses: np.ndarray, seed: int):
    ctx = ex.context
    return ex.explainer._fit(ctx, Branch.GEO, masks, responses, ctx.units.names, len(masks), seed, None)


def relocate_response(ex: GeoSMILE, cent: np.ndarray, players: np.ndarray, k: int, rng) -> float:
    """Mean over k donor draws of W1 on the rows of `players` (the intervention operator)."""
    ctx = ex.context
    cols = list(ctx.model_input.columns)
    cix = [cols.index(c) for c in ctx.spatial_columns]
    r2p, L = ctx.units.row_to_player, ctx.units.n_players
    rows = np.flatnonzero(np.isin(r2p, players))
    base, owner, blocks = ctx.model_input.to_numpy(float)[rows], r2p[rows], []
    for _ in range(k):
        donor = {s: (d := rng.integers(L - 1)) + (d >= s) for s in players}
        p = base.copy()
        p[:, cix] = cent[[donor[o] for o in owner]]
        blocks.append(p)
    pred = np.asarray(ex.explainer.model.predict(pd.DataFrame(np.vstack(blocks), columns=cols)), float).reshape(k, len(rows))
    return float(np.mean([wasserstein_distance(ctx.predictions[rows], pred[i]) for i in range(k)]))


def importance(result) -> pd.DataFrame:
    imp = result.importance.reset_index(drop=True)
    return imp.assign(rank=np.arange(1, len(imp) + 1))


# ------------------------------------------------------------------ stages

def stage_pool(ex, cent, out: Path) -> None:
    t0 = time.time()
    log(f"pool: {N_MAX:,} coalitions, K = {K}, seed {SEED}")
    masks, responses = draw_pool(ex, cent, N_MAX, K, SEED)
    np.savez_compressed(out / "pool_10000.npz", masks=masks, responses=responses)
    log(f"  drawn in {(time.time() - t0) / 60:.1f} min")

    res = fit(ex, masks[:N], responses[:N], SEED)
    s = res.surrogate
    importance(res).to_csv(out / "geo_importance.csv", index=False)
    pd.DataFrame([{"kernel": kn, "val_R2": v, "chosen": kn == s.best_kernel}
                  for kn, v in s.validation_r2_by_kernel.items()]).to_csv(out / "kernel_selection.csv", index=False)
    pd.DataFrame([s.fidelity]).assign(best_kernel=s.best_kernel, sigma=s.sigma).to_csv(out / "fidelity.csv", index=False)
    log(f"  N = {N}: R2 {s.fidelity['R2']:.4f}, weighted {s.fidelity['Weighted_R2']:.4f}, kernel {s.best_kernel}")

    adequacy = ROOT / "outputs" / "geo_operator_adequacy" / CITY / "geo_random_donor_K50.csv"
    if adequacy.exists():
        prev = pd.read_csv(adequacy, dtype={"player": str}).set_index("player")["coefficient"]
        cur = importance(res).set_index("player")["coefficient"]
        log(f"  max |coef - adequacy K=50 run| = {float((cur - prev.loc[cur.index]).abs().max()):.2e}")

    ev.surrogate_comparison(s.masks, s.responses, s.distances, s.best_kernel, s.sigma, seed=SEED).to_csv(
        out / "surrogate_comparison.csv", index=False)

    rows = []
    for n in BUDGETS:
        r = fit(ex, masks[:n], responses[:n], SEED)
        rows.append({"N": n, "n_train": int(0.6 * n), "best_kernel": r.surrogate.best_kernel,
                     "test_R2": r.fidelity["R2"], "test_weighted_R2": r.fidelity["Weighted_R2"],
                     "spearman_with_N4000": float(spearmanr(r.coefficients, res.coefficients)[0]),
                     "top20_overlap_with_N4000": len(set(importance(r).head(TOP)["player"]) & set(importance(res).head(TOP)["player"]))})
        log(f"  budget N = {n:>6,}: test R2 {rows[-1]['test_R2']:.4f}")
    pd.DataFrame(rows).to_csv(out / "budget_sweep.csv", index=False)


def stage_consistency(ex, cent, out: Path) -> None:
    runs = {SEED: pd.read_csv(out / "geo_importance.csv", dtype={"player": str}).set_index("player")["coefficient"]}
    for s in CONS_SEEDS:
        if s in runs:
            continue
        t0 = time.time()
        m, r = draw_pool(ex, cent, N, K, s)
        runs[s] = importance(fit(ex, m, r, s)).set_index("player")["coefficient"]
        log(f"  consistency seed {s}: {(time.time() - t0) / 60:.1f} min")
    players = sorted(runs[SEED].index)
    mat = np.array([runs[s].loc[players].to_numpy() for s in CONS_SEEDS])
    pd.DataFrame(mat.T, index=players, columns=[f"seed_{s}" for s in CONS_SEEDS]).rename_axis("player").to_csv(
        out / "consistency_runs.csv")
    sd = mat.std(axis=0, ddof=1)
    pd.DataFrame({"player": players, "mean_coefficient": mat.mean(0), "sd": sd}).to_csv(
        out / "consistency_per_player.csv", index=False)
    rank, score, jac = [], [], []
    for i, j in combinations(range(len(CONS_SEEDS)), 2):
        a, b = mat[i], mat[j]
        rank.append(spearmanr(a, b)[0])
        score.append(pearsonr(a, b)[0])
        ta, tb = set(np.flatnonzero(a >= np.percentile(a, 80))), set(np.flatnonzero(b >= np.percentile(b, 80)))
        jac.append(len(ta & tb) / len(ta | tb))
    coef = runs[SEED]
    rank20 = coef.sort_values(ascending=False).iloc[TOP - 1]
    summary = {"seeds": list(CONS_SEEDS), "sd_mean": float(sd.mean()), "sd_max": float(sd.max()),
               "sd_max_over_rank20_coefficient": float(sd.max() / rank20),
               "rank_spearman_mean": float(np.mean(rank)), "score_pearson_mean": float(np.mean(score)),
               "top_20pct_jaccard_mean": float(np.mean(jac))}
    (out / "consistency.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"  consistency: rank rho {summary['rank_spearman_mean']:.3f}, top-20% Jaccard {summary['top_20pct_jaccard_mean']:.3f}")


def stage_intervention(ex, cent, out: Path) -> None:
    imp = pd.read_csv(out / "geo_importance.csv", dtype={"player": str})
    index = {p: i for i, p in enumerate(ex.context.units.names)}
    order = imp["player"].map(index).to_numpy()
    rng = np.random.default_rng(SEED)
    top = relocate_response(ex, cent, order[:TOP], K, rng)
    bottom = relocate_response(ex, cent, order[-TOP:], K, rng)
    L = ex.context.units.n_players
    rand = np.array([relocate_response(ex, cent, rng.choice(L, TOP, replace=False), K, rng) for _ in range(N_RANDOM)])
    lo, hi = np.percentile(rand, [2.5, 97.5])
    res = {"k": TOP, "K": K, "top_response": top, "bottom_response": bottom, "random_mean": float(rand.mean()),
           "random_ci95_low": float(lo), "random_ci95_high": float(hi), "top_over_random_mean": top / float(rand.mean()),
           "empirical_p": (1 + int(np.sum(rand >= top))) / (N_RANDOM + 1), "n_random": N_RANDOM}
    (out / "intervention.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.Series(rand, name="random_response").to_csv(out / "intervention_random_sets.csv", index=False)
    log(f"  intervention: top {top:.4f}, random {rand.mean():.4f} [{lo:.4f}, {hi:.4f}], bottom {bottom:.4f}, p {res['empirical_p']:.4f}")


def stage_single(ex, cent, out: Path) -> None:
    ctx = ex.context
    cols = list(ctx.model_input.columns)
    cix = [cols.index(c) for c in ctx.spatial_columns]
    r2p, L, names = ctx.units.row_to_player, ctx.units.n_players, ctx.units.names
    xv = ctx.model_input.to_numpy(float)
    shift = np.zeros(L)
    for i in range(L):
        rows = np.flatnonzero(r2p == i)
        donors = np.delete(np.arange(L), i)
        block = np.repeat(xv[rows][None], len(donors), axis=0)
        block[:, :, cix] = cent[donors][:, None, :]
        pred = np.asarray(ex.explainer.model.predict(pd.DataFrame(block.reshape(-1, len(cols)), columns=cols)), float)
        pred = pred.reshape(len(donors), len(rows))
        shift[i] = float(np.mean([wasserstein_distance(ctx.predictions[rows], pred[d]) for d in range(len(donors))]))
    imp = pd.read_csv(out / "geo_importance.csv", dtype={"player": str}).set_index("player")
    t = pd.DataFrame({"player": names, "single_unit_shift": shift}).set_index("player")
    t["coefficient"] = imp.loc[t.index, "coefficient"]
    t["abs_coefficient"] = t["coefficient"].abs()
    t.reset_index().to_csv(out / "single_unit_shift.csv", index=False)
    res = {"spearman_signed_coefficient": float(spearmanr(t["coefficient"], t["single_unit_shift"])[0]),
           "spearman_abs_coefficient": float(spearmanr(t["abs_coefficient"], t["single_unit_shift"])[0]),
           "shift_median": float(np.median(shift)), "shift_p90": float(np.percentile(shift, 90)),
           "shift_max": float(shift.max())}
    (out / "single_unit_shift.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log(f"  single-unit shift: rho(signed coef) {res['spearman_signed_coefficient']:.3f}, rho(|coef|) {res['spearman_abs_coefficient']:.3f}")


def stage_stability(data, out: Path) -> None:
    published = pd.read_csv(ROOT / "outputs" / CITY / "stability_boundary_holdout.csv", dtype={"anchor_unit": str})
    published = published[published["anchor_policy"] == "unimportant"].set_index("direction")
    path = out / "stability_runs.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    tract = data.unit_id.astype(str).reset_index(drop=True)
    for direction, row in published.iterrows():
        if len(done) and direction in set(done["direction"]):
            continue
        t0 = time.time()
        held = np.flatnonzero(tract.to_numpy() == row["anchor_unit"])
        keep = np.setdiff1d(np.arange(len(data.X)), held)
        X_keep, y_keep = data.X.iloc[keep].reset_index(drop=True), data.y.iloc[keep].reset_index(drop=True)
        X_held, y_held = data.X.iloc[held].reset_index(drop=True), data.y.iloc[held].reset_index(drop=True)
        model = fit_black_box("xgboost", X_keep, y_keep, SEED)
        added = f"added_{direction}"
        base_frame = X_keep.assign(geo_group=tract.iloc[keep].to_numpy())
        mod_frame = pd.concat([base_frame, X_held.assign(geo_group=added)], ignore_index=True)
        common = dict(feature_columns=data.players, spatial_columns=data.spatial_columns, model=model,
                      spatial_unit_id="geo_group", seed=SEED)
        base = GeoSMILE(X=base_frame, y=y_keep, **common)
        mod = GeoSMILE(X=mod_frame, y=pd.concat([y_keep, y_held], ignore_index=True), baseline=base.baseline, **common)
        rb = fit(base, *draw_pool(base, centroids(base), N, K, SEED), SEED)
        rm = fit(mod, *draw_pool(mod, centroids(mod), N, K, SEED), SEED)
        ib, im = importance(rb), importance(rm)
        tb, tm = set(ib.head(TOP)["player"]), set(im.head(TOP)["player"])
        shared = ib["player"][ib["player"].isin(im["player"])]
        rho = float(spearmanr(ib.set_index("player").loc[shared, "score"], im.set_index("player").loc[shared, "score"])[0])
        rank = int(im.loc[im["player"] == added, "rank"].iloc[0])
        rec = {"direction": direction, "heldout_tract": row["anchor_unit"],
               "geo_jaccard_top20": len(tb & tm) / len(tb | tm), "geo_spearman": rho,
               "geo_added_rank": rank, "geo_n_players": len(im),
               "geo_added_coefficient": float(im.loc[im["player"] == added, "coefficient"].iloc[0]),
               "top20_retained": len(tb & tm) / TOP,
               "published_median_point_added_rank": int(row["geo_added_rank"]),
               "fidelity_baseline_R2": rb.fidelity["R2"], "fidelity_modified_R2": rm.fidelity["R2"],
               "minutes": round((time.time() - t0) / 60, 1)}
        done = pd.concat([done, pd.DataFrame([rec])], ignore_index=True)
        done.to_csv(path, index=False)
        pd.concat([ib.assign(run="baseline"), im.assign(run="modified")]).assign(direction=direction).to_csv(
            out / f"stability_rankings_{direction}.csv", index=False)
        log(f"  stability {direction}: Jaccard {rec['geo_jaccard_top20']:.3f}, rho {rho:.3f}, added rank {rank}/{len(im)} "
            f"({rec['minutes']} min)")


def stage_figures(data, ex, out: Path) -> None:
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    imp = pd.read_csv(out / "geo_importance.csv", dtype={"player": str}).set_index("player")
    med = pd.read_csv(ROOT / "outputs" / CITY / "geo" / "global_importance.csv", dtype={"player": str}).set_index("player")
    single = pd.read_csv(out / "single_unit_shift.csv", dtype={"player": str}).set_index("player")
    units = pd.DataFrame({"unit_id": data.unit_id.astype(str).to_numpy()})
    rd = units["unit_id"].map(imp["coefficient"]).to_numpy()
    mp = units["unit_id"].map(med["coefficient"]).to_numpy()
    footer_rd = (f"One coefficient per census tract (795 geo players). Random-donor relocation: each masked tract moves to "
                 f"the centroid of a random other tract, K = {K} draws, N = {N:,} coalitions. {fs.GEO_SENS_NOTE} "
                 f"Coefficients run {np.nanmin(rd):+.4f} to {np.nanmax(rd):+.4f}. Not causal effects.")

    def one_map(values, title, path, footer, highlight=None):
        with fs.hull_style():
            fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE[CITY])
            norm = fs.geo_norm(values)
            fs.draw_units(ax, CITY, units, values, fs.GEO_SENS_CMAP, norm, edge_width=0.12)
            if highlight is not None:
                geom = fs.unit_geometry(CITY).set_index("unit_id").loc[highlight]
                geom.boundary.plot(ax=ax, color=fs.INK, linewidth=1.1)
                pts = geom.geometry.centroid
                for r, (pid, p) in enumerate(zip(highlight, pts), 1):
                    ax.annotate(str(r), (p.x, p.y), fontsize=6.5, ha="center", va="center", color="white",
                                fontweight="bold")
            fs.add_basemap(ax, CITY)
            ax.set_axis_off()
            ax.set_title(title, fontsize=12, fontweight="bold", color=fs.INK, pad=8)
            fs.hull_colorbar(fig, ax, fs.GEO_SENS_CMAP, norm, fs.GEO_SENS_LABEL)
            fs.add_footer(fig, ax, fs.map_footer(CITY, len(units), footer))
            fig.savefig(path.with_suffix(".png"), dpi=fs.MAP_DPI, bbox_inches="tight", facecolor="white")
            fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
            plt.close(fig)
        log(f"  saved {path.name}")

    one_map(rd, "Chicago — GeoSensitivity, random donors", figs / "chi_geo_sensitivity_random_donor", footer_rd)
    top20 = list(imp.sort_values("coefficient", ascending=False).head(TOP).index)
    one_map(rd, "Chicago — top 20 tracts, random donors", figs / "chi_geo_top20_random_donor",
            footer_rd + " Outlined and numbered: the 20 highest-ranked tracts.", highlight=top20)

    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 8.2))
        for ax, values, title in ((axes[0], mp, "Median point (published)"), (axes[1], rd, f"Random donors (K = {K})")):
            norm = fs.geo_norm(values)
            fs.draw_units(ax, CITY, units, values, fs.GEO_SENS_CMAP, norm, edge_width=0.1)
            fs.add_basemap(ax, CITY)
            ax.set_axis_off()
            ax.set_title(title, fontsize=11.5, fontweight="bold", color=fs.INK)
            fs.hull_colorbar(fig, ax, fs.GEO_SENS_CMAP, norm, fs.GEO_SENS_LABEL, shrink=0.6)
        rho = spearmanr(mp, rd)[0]
        fs.add_footer(fig, axes[0], f"Same model, players, coalitions and surrogate; only the relocation target differs. "
                      f"Spearman between the two rankings {rho:+.2f}. Each panel has its own scale. Not causal effects.")
        fig.savefig(figs / "chi_geo_median_vs_random_donor.png", dpi=fs.MAP_DPI, bbox_inches="tight", facecolor="white")
        fig.savefig(figs / "chi_geo_median_vs_random_donor.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)

    budget = pd.read_csv(out / "budget_sweep.csv")
    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        axes[0].scatter(single["coefficient"], single["single_unit_shift"], s=9, color=fs.vs.PINK, alpha=0.6, linewidths=0)
        axes[0].set_xlabel("GeoSensitivity coefficient (signed)")
        axes[0].set_ylabel("Single-unit shift (W1, log trips)")
        r = spearmanr(single["coefficient"], single["single_unit_shift"])[0]
        axes[0].set_title(f"Coalition ranking vs single-unit shift (ρs = {r:.2f})", fontsize=10)
        axes[1].plot(budget["N"], budget["test_R2"], marker="o", color=fs.INK)
        axes[1].axvline(N, color=fs.BORDER, linestyle="--", linewidth=1)
        axes[1].set_xlabel("Perturbation budget N")
        axes[1].set_ylabel("Held-out test R²")
        axes[1].set_title("Fidelity by budget", fontsize=10)
        fig.tight_layout()
        fig.savefig(figs / "chi_random_donor_diagnostics.png", dpi=200, bbox_inches="tight", facecolor="white")
        fig.savefig(figs / "chi_random_donor_diagnostics.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    log("  saved comparison and diagnostics figures")


def stage_summary(data, ex, cent, out: Path) -> None:
    imp = pd.read_csv(out / "geo_importance.csv", dtype={"player": str}).set_index("player")
    med = pd.read_csv(ROOT / "outputs" / CITY / "geo" / "global_importance.csv", dtype={"player": str}).set_index("player")
    fid = pd.read_csv(out / "fidelity.csv").iloc[0].to_dict()
    cons = json.loads((out / "consistency.json").read_text())
    inter = json.loads((out / "intervention.json").read_text())
    single = json.loads((out / "single_unit_shift.json").read_text())
    stab = pd.read_csv(out / "stability_runs.csv")
    budget = pd.read_csv(out / "budget_sweep.csv")
    adequacy = json.loads((ROOT / "outputs" / "geo_operator_adequacy" / CITY / "adequacy.json").read_text())

    names = ex.context.units.names
    median_pt = ex.baseline[list(ex.context.spatial_columns)].to_numpy(float)
    dist = pd.Series(np.hypot(*(cent - median_pt).T), index=names)
    coef = imp.loc[names, "coefficient"]
    moran = {}
    try:
        from esda.moran import Moran
        from libpysal.weights import Queen

        geom = fs.unit_geometry(CITY).set_index("unit_id").loc[names].reset_index()
        w = Queen.from_dataframe(geom, use_index=False, silence_warnings=True)
        w.transform = "r"
        m = Moran(coef.to_numpy(), w, permutations=999)
        moran = {"moran_I": float(m.I), "moran_p_sim": float(m.p_sim)}
    except Exception as exc:  # optional: the summary stands without it
        log(f"  Moran's I skipped ({type(exc).__name__})")

    res = {
        "design": {"operator": "random donor", "K": K, "N": N, "players": len(names), "seed": SEED,
                   "best_kernel": fid["best_kernel"], "sigma": fid["sigma"]},
        "fidelity": {k: fid[k] for k in ("R2", "Weighted_R2", "MAE", "WMAE", "RMSE", "WRMSE")},
        "consistency": cons,
        "stability_mean": {c: float(stab[c].mean()) for c in ("geo_jaccard_top20", "geo_spearman", "geo_added_rank", "top20_retained")},
        "stability_added_rank_range": [int(stab["geo_added_rank"].min()), int(stab["geo_added_rank"].max())],
        "intervention": inter,
        "single_unit_shift": single,
        "operator_checks": {"displacement_spearman": float(spearmanr(coef, dist.loc[names])[0]),
                            "displacement_spearman_median_point": adequacy["displacement"]["spearman_signed"],
                            "spearman_with_median_point": float(spearmanr(coef, med.loc[names, "coefficient"])[0]),
                            "top20_overlap_with_median_point": len(set(imp.sort_values("coefficient", ascending=False).head(TOP).index)
                                                                   & set(med.sort_values("coefficient", ascending=False).head(TOP).index)),
                            "k_selection": adequacy["random_donor"]["k_table"]},
        "budget_sweep": budget.to_dict("records"),
        "spatial": {**moran, "coefficient_min": float(coef.min()), "coefficient_max": float(coef.max()),
                    "share_negative": float((coef < 0).mean())},
    }
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    flat = [("Fidelity", "test R2", fid["R2"]), ("Fidelity", "test weighted R2", fid["Weighted_R2"]),
            ("Fidelity", "WMAE", fid["WMAE"]), ("Fidelity", "WRMSE", fid["WRMSE"]),
            ("Consistency", "mean coefficient SD", cons["sd_mean"]), ("Consistency", "max coefficient SD", cons["sd_max"]),
            ("Consistency", "rank Spearman", cons["rank_spearman_mean"]), ("Consistency", "top-20% Jaccard", cons["top_20pct_jaccard_mean"]),
            *[("Stability", f"mean {c}", v) for c, v in res["stability_mean"].items()],
            ("Intervention", "top-20 W1", inter["top_response"]), ("Intervention", "random mean", inter["random_mean"]),
            ("Intervention", "bottom-20 W1", inter["bottom_response"]), ("Intervention", "empirical p", inter["empirical_p"]),
            ("Single-unit shift", "Spearman with signed coefficient", single["spearman_signed_coefficient"]),
            ("Operator", "displacement Spearman", res["operator_checks"]["displacement_spearman"]),
            ("Operator", "Spearman with median-point ranking", res["operator_checks"]["spearman_with_median_point"]),
            *[("Budget", f"test R2 at N = {int(r['N'])}", r["test_R2"]) for r in res["budget_sweep"]],
            *[("Spatial", k, v) for k, v in moran.items()]]
    pd.DataFrame(flat, columns=["Category", "Metric", "Value"]).to_csv(out / "summary.csv", index=False)
    log(f"summary written: {out / 'summary.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    a = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    data, model, frame = setup(CITY)
    ex = explainer(data, model, frame)
    cent = centroids(ex)
    log(f"Chicago random-donor Geo branch: {ex.context.units.n_players} players, N = {N}, K = {K}")
    done = {"pool": "budget_sweep.csv", "consistency": "consistency.json", "intervention": "intervention.json",
            "single": "single_unit_shift.json"}
    for stage in a.stages:
        if stage in done and (DEST / done[stage]).exists():
            log(f"{stage}: already complete")
            continue
        log(f"--- {stage}")
        if stage == "pool":
            stage_pool(ex, cent, DEST)
        elif stage == "consistency":
            stage_consistency(ex, cent, DEST)
        elif stage == "intervention":
            stage_intervention(ex, cent, DEST)
        elif stage == "single":
            stage_single(ex, cent, DEST)
        elif stage == "stability":
            stage_stability(data, DEST)
        elif stage == "figures":
            stage_figures(data, ex, DEST)
        elif stage == "summary":
            stage_summary(data, ex, cent, DEST)


if __name__ == "__main__":
    main()
