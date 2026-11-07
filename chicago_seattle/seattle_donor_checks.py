"""Seattle random-donor Geo branch: is the low fidelity sampling noise or a non-additive response?

Model, groups and coalitions exactly as the published Seattle Geo branch (geosmile_pipeline: XGBoost,
seed 42, 100 KMeans groups, 4,000 package coalitions, kernel-weighted Ridge alpha = 1, 60/20/20 split),
via geo_operator_adequacy.setup/explainer. Nothing published is changed.

0. The K = 50 random-donor run (geo_operator_adequacy.donor_pool) redrew donors independently for every
   perturbation, every draw and every masked group (one RNG stream; nothing fixed or reused).
1. Exhaustive fixed-donor run. For j = 1..99, every masked group g is moved to the centroid of group
   (g + j) mod 100, so across the 99 steps each masked group visits every other group exactly once; the
   response is the mean W1 over the 99 steps, a deterministic function of the mask. Fidelity, 5-seed
   consistency (seeds 100-104), displacement rho, agreement with the K = 50 and median-point rankings.
2. Additivity. 200 coalitions from the seed-42 pool, stratified by coalition size. R(C) = response with
   C masked together; S(C) = sum of single-group responses R({g}) (same operator). Under the exhaustive
   donor operator and the median-point operator. Sign mixing: share of masked groups whose mean
   prediction moves in the minority direction. Because W1 over pooled rows is an intensive (average-
   like) quantity, the row-weighted mean of the single responses, M(C), is reported beside S(C).

Writes outputs/seattle_donor_checks/. Not causal.
"""
from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wasserstein_distance

import geo_operator_adequacy as ga
from geosmile.enums import Branch
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation, selection_bounds

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "outputs" / "seattle_donor_checks"
ADQ = ROOT / "outputs" / "geo_operator_adequacy" / "seattle"
N, SEED, CONS, N_ADD = 4000, 42, tuple(range(100, 105)), 200


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


data, model, frame = ga.setup("seattle")
ex = ga.explainer(data, model, frame)
gx, ctx = ex.explainer, ex.context
units = ctx.units
L = units.n_players
X = ctx.model_input
COLS = list(X.columns)
CIX = [COLS.index(c) for c in ctx.spatial_columns]
XV = X.to_numpy(float)
ORIG = np.asarray(ctx.predictions, float)
R2P = units.row_to_player
ROWS = [np.flatnonzero(R2P == g) for g in range(L)]
CENT = np.vstack([XV[r][:, CIX].mean(axis=0) for r in ROWS])
MEDIAN = ex.baseline[list(ctx.spatial_columns)].to_numpy(float)
BOUNDS = selection_bounds(L, None, None, gx.config.geo_selection_fraction, gx.config.geo_selection_floor)


def predict(rows: np.ndarray) -> np.ndarray:
    return np.asarray(gx.model.predict(pd.DataFrame(rows, columns=COLS)), float)


def masks_for(seed: int) -> np.ndarray:
    return SpatialCoalitionPerturbation(units, ctx.spatial_columns, ctx.baseline, BOUNDS).generate(N, np.random.default_rng(seed))


def exhaustive(sel: np.ndarray) -> tuple[float, dict]:
    """Mean W1 over the 99 cyclic donor steps; also each group's mean prediction change."""
    aff = np.concatenate([ROWS[g] for g in sel])
    owner = np.concatenate([np.full(len(ROWS[g]), g) for g in sel])
    blocks = []
    for j in range(1, L):
        p = XV[aff].copy()
        p[:, CIX] = CENT[(owner + j) % L]
        blocks.append(p)
    pred = predict(np.vstack(blocks)).reshape(L - 1, len(aff))
    r = float(np.mean([wasserstein_distance(ORIG[aff], pred[i]) for i in range(L - 1)]))
    change = {int(g): float((pred[:, owner == g] - ORIG[aff][owner == g]).mean()) for g in sel}
    return r, change


def median_point(sel: np.ndarray) -> tuple[float, dict]:
    aff = np.concatenate([ROWS[g] for g in sel])
    owner = np.concatenate([np.full(len(ROWS[g]), g) for g in sel])
    p = XV[aff].copy()
    p[:, CIX] = MEDIAN
    pred = predict(p)
    change = {int(g): float((pred[owner == g] - ORIG[aff][owner == g]).mean()) for g in sel}
    return float(wasserstein_distance(ORIG[aff], pred)), change


def pool(seed: int):
    masks = masks_for(seed)
    y = np.array([exhaustive(np.flatnonzero(m))[0] for m in masks])
    res = gx._fit(ctx, Branch.GEO, masks, y, units.names, N, seed, None)
    return res, masks, y


def score(res) -> pd.Series:
    return res.importance.set_index("player")["score"].astype(float)


def top(s: pd.Series, k: int = 20) -> set:
    return set(s.sort_values(ascending=False).head(k).index)


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res, masks, y = pool(SEED)
    ex_rank = score(res)
    res.importance.to_csv(DEST / "geo_exhaustive_99donors.csv", index=False)
    log(f"exhaustive pool seed {SEED}: R2 = {res.fidelity['R2']:.4f} ({(time.time() - t0) / 60:.1f} min)")
    runs = []
    for s in CONS:
        r, *_ = pool(s)
        runs.append(score(r))
        log(f"consistency seed {s} done")
    mat = pd.concat(runs, axis=1)
    cons = {"rank_spearman_mean": float(np.mean([spearmanr(mat.iloc[:, a], mat.iloc[:, b])[0] for a, b in combinations(range(5), 2)])),
            "mean_sd": float(mat.std(axis=1, ddof=1).mean())}

    names = units.names
    dist = pd.Series(np.hypot(*(CENT - MEDIAN).T), index=names)
    med = pd.read_csv(ADQ / "geo_median_point.csv", dtype={"player": str}).set_index("player")["score"]
    k50 = pd.read_csv(ADQ / "geo_random_donor_K50.csv", dtype={"player": str}).set_index("player")["score"]
    adq = json.loads((ADQ / "adequacy.json").read_text())
    k50_cons = next(r for r in adq["random_donor"]["k_table"] if r["K"] == 50)["consistency_rank_rho"]
    med_cons = pd.read_csv(ROOT / "outputs" / "seattle" / "geo" / "metrics.csv")
    med_cons = med_cons[med_cons.Metric.str.contains("rank", case=False) & med_cons.Category.str.contains("onsist", case=False)]

    def agree(a, b):
        return f"{spearmanr(a.loc[b.index], b)[0]:.3f} / {len(top(a) & top(b))}"
    fid = res.fidelity
    summary = pd.DataFrame({
        "Median point (published)": {"Fidelity R2": adq["geo_fidelity_median_point"]["R2"], "Weighted R2": adq["geo_fidelity_median_point"]["Weighted_R2"],
                                     "MAE": adq["geo_fidelity_median_point"]["MAE"], "WRMSE": adq["geo_fidelity_median_point"]["WRMSE"],
                                     "Consistency rank rho": (float(med_cons.Value.iloc[0]) if len(med_cons) else np.nan),
                                     "Displacement rho": float(spearmanr(med.loc[names], dist)[0]),
                                     "rho / top-20 vs median point": "1 / 20", "rho / top-20 vs K=50 donor": agree(med, k50),
                                     "rho / top-20 vs exhaustive": agree(med, ex_rank)},
        "Random donor, K = 50": {"Fidelity R2": adq["random_donor"]["fidelity_K50"]["R2"], "Weighted R2": adq["random_donor"]["fidelity_K50"]["Weighted_R2"],
                                 "MAE": adq["random_donor"]["fidelity_K50"]["MAE"], "WRMSE": adq["random_donor"]["fidelity_K50"]["WRMSE"],
                                 "Consistency rank rho": k50_cons, "Displacement rho": float(spearmanr(k50.loc[names], dist)[0]),
                                 "rho / top-20 vs median point": agree(k50, med), "rho / top-20 vs K=50 donor": "1 / 20",
                                 "rho / top-20 vs exhaustive": agree(k50, ex_rank)},
        "Exhaustive, 99 donors": {"Fidelity R2": fid["R2"], "Weighted R2": fid["Weighted_R2"], "MAE": fid["MAE"], "WRMSE": fid["WRMSE"],
                                  "Consistency rank rho": cons["rank_spearman_mean"], "Displacement rho": float(spearmanr(ex_rank.loc[names], dist)[0]),
                                  "rho / top-20 vs median point": agree(ex_rank, med), "rho / top-20 vs K=50 donor": agree(ex_rank, k50),
                                  "rho / top-20 vs exhaustive": "1 / 20"},
    })
    summary.loc["Consistency mean SD", "Exhaustive, 99 donors"] = cons["mean_sd"]
    summary.to_csv(DEST / "summary_designs.csv")

    # 2. additivity
    rng = np.random.default_rng(SEED)
    sizes = masks.sum(axis=1)
    pick = []
    for sz, idx in pd.Series(np.arange(N)).groupby(sizes):
        n_take = int(round(N_ADD * len(idx) / N))
        pick += list(rng.choice(idx.to_numpy(), size=min(n_take, len(idx)), replace=False))
    pick = sorted(pick)[:N_ADD] if len(pick) >= N_ADD else sorted(pick + list(rng.choice(np.setdiff1d(np.arange(N), pick), N_ADD - len(pick), replace=False)))
    single = {"donor": {}, "median": {}}
    for g in range(L):
        single["donor"][g], dch = exhaustive(np.array([g]))
        single["median"][g], mch = median_point(np.array([g]))
        single.setdefault("donor_change", {})[g] = dch[g]
        single.setdefault("median_change", {})[g] = mch[g]
    nrows = np.array([len(r) for r in ROWS])
    rows = []
    for j in pick:
        sel = np.flatnonzero(masks[j])
        for op, fn in (("donor", exhaustive), ("median", median_point)):
            R, change = fn(sel)
            S = sum(single[op][g] for g in sel)
            Mw = float(np.average([single[op][g] for g in sel], weights=nrows[sel]))
            up = sum(v > 0 for v in change.values())
            rows.append({"coalition": int(j), "size": len(sel), "operator": op, "R": R, "S": S, "M_rowweighted": Mw,
                         "R_over_S": R / S, "R_over_M": R / Mw, "sign_mixing": min(up, len(sel) - up) / len(sel)})
    add = pd.DataFrame(rows)
    add.to_csv(DEST / "additivity_coalitions.csv", index=False)
    tab = []
    for op, a in add.groupby("operator"):
        q = a["R_over_S"].quantile([.25, .5, .75])
        qm = a["R_over_M"].quantile([.25, .5, .75])
        tab.append({"operator": op, "size": "all", "n": len(a), "pearson_R_S": pearsonr(a.R, a.S)[0], "spearman_R_S": spearmanr(a.R, a.S)[0],
                    "median_R_over_S": q[.5], "IQR_R_over_S": f"{q[.25]:.3f}-{q[.75]:.3f}",
                    "median_R_over_M": qm[.5], "IQR_R_over_M": f"{qm[.25]:.3f}-{qm[.75]:.3f}",
                    "spearman_mixing_vs_R_over_S": spearmanr(a.sign_mixing, a.R_over_S)[0],
                    "spearman_mixing_vs_R_over_M": spearmanr(a.sign_mixing, a.R_over_M)[0], "mean_sign_mixing": a.sign_mixing.mean()})
        for sz, b in a.groupby("size"):
            tab.append({"operator": op, "size": int(sz), "n": len(b), "median_R_over_S": b.R_over_S.median(),
                        "IQR_R_over_S": f"{b.R_over_S.quantile(.25):.3f}-{b.R_over_S.quantile(.75):.3f}",
                        "median_R_over_M": b.R_over_M.median(), "mean_sign_mixing": b.sign_mixing.mean()})
    tab = pd.DataFrame(tab)
    tab.to_csv(DEST / "additivity_table.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (op, title) in zip(axes, (("donor", "Exhaustive random donor (99 donors)"), ("median", "Median point"))):
        a = add[add.operator == op]
        sc = ax.scatter(a.S, a.R, c=a["size"], cmap="viridis", s=18)
        lim = [0, max(a.S.max(), a.R.max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=1, label="R = S (additive)")
        ax.set_xlabel("S(C) = sum of single-group responses")
        ax.set_ylabel("R(C) = coalition response")
        r = tab[(tab.operator == op) & (tab["size"] == "all")].iloc[0]
        ax.set_title(f"{title}\nPearson {r.pearson_R_S:.2f}, median R/S {r.median_R_over_S:.2f}", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        fig.colorbar(sc, ax=ax, label="coalition size")
    fig.tight_layout()
    fig.savefig(DEST / "additivity_scatter.png", dpi=200, facecolor="white")
    plt.close(fig)

    donor_all = tab[(tab.operator == "donor") & (tab["size"] == "all")].iloc[0]
    r2, rho = fid["R2"], cons["rank_spearman_mean"]
    if r2 >= 0.80 and rho >= 0.80:
        branch = "A: exhaustive random-donor branch adopted as Seattle's primary Geo branch"
    elif r2 < 0.80 and donor_all.median_R_over_S < 0.7:
        branch = "B: non-additive response; Seattle reports no valid Geo ranking; median-point surface shown only as a reference-relative gradient"
    else:
        branch = "C: in between; numbers reported, no further variants"
    out = {"q0_donor_draws": "redrawn independently for every perturbation, every draw and every masked group (one RNG stream); nothing fixed per player or reused",
           "exhaustive": {"fidelity": fid, "consistency": cons}, "decision_branch": branch,
           "median_R_over_S_donor": float(donor_all.median_R_over_S), "median_R_over_M_donor": float(donor_all.median_R_over_M),
           "elapsed_min": (time.time() - t0) / 60}
    (DEST / "decision.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(summary.to_string()); print(tab.round(3).to_string(index=False)); print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
