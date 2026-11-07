"""Seattle per-player Geo branch (random donors, G = 100): the table entries the paper reports for the
other branches, computed for this design.

Design as seattle_per_player_fast.py (look-up engine, donor_pool streams, K = 50, per-player W1,
kernel-weighted Ridge alpha = 1, 60/20/20 split). One pool of 10,000 coalitions (seed 42); the
N = 4,000 prefix is the explanation (checked against outputs/seattle_per_player/geo_per_player_G100.csv).

  fidelity       R2, weighted R2, MAE, WMAE, RMSE, WRMSE on the held-out test coalitions
  budget         test R2 refitted on prefixes N = 1,000 ... 10,000
  surrogates     geosmile_eval.surrogate_comparison on the N = 4,000 pool (deployed kernel and sigma)
  consistency    the pipeline's seeds 42, 52, 62, 72, 82; per-player coefficient SD (mean, max) and
                 geosmile_eval.consistency_metrics on the signed coefficients (as the Geo branch ranks)
  intervention   top-20 / bottom-20 vs 1,000 random 20-sets matched on sale rows (best of 40), per-player
                 response, same streams as seattle_per_player_fast.Engine.intervention; 95% interval
Writes outputs/seattle_per_player/tables/. Not causal.
    py -3.13 seattle_per_player_tables.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import geosmile_eval as ev
from geosmile import split_masks
from geosmile.enums import Branch
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation
from seattle_per_player_fast import DEST as PP, Engine, N_RANDOM, TOP
from seattle_support_sweep import Base

DEST = PP / "tables"
SEED, G, N, N_MAX = 42, 100, 4000, 10000
BUDGETS = (1000, 2000, 3000, 4000, 5000, 7500, 10000)
CONS_SEEDS = (42, 52, 62, 72, 82)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    b = Base()
    eng = Engine(b, G)
    names = [str(p) for p in eng.names]

    def pool(seed: int, n: int):
        masks = SpatialCoalitionPerturbation(eng.units, eng.ctx.spatial_columns, eng.ctx.baseline, eng.bounds).generate(
            n, np.random.default_rng(seed))
        drng = np.random.default_rng(seed + 7_000_003)
        y = np.array([eng.respond(np.flatnonzero(m), drng)[1] for m in masks])
        return masks, y

    def fit(masks, y, seed):
        return eng.gx._fit(eng.ctx, Branch.GEO, masks, y, eng.names, len(masks), seed, None)

    def coef(res) -> pd.Series:
        s = res.importance.set_index("player")["score"].astype(float)
        s.index = s.index.astype(str)
        return s.loc[names]

    masks, y = pool(SEED, N_MAX)
    res = fit(masks[:N], y[:N], SEED)
    saved = pd.read_csv(PP / f"geo_per_player_G{G}.csv", dtype={"player": str}).set_index("player")["coefficient"]
    saved.index = saved.index.astype(str)
    log(f"N = {N} prefix reproduces the adopted run: max |diff| = {float((coef(res) - saved.loc[names]).abs().max()):.2e}")
    fid = {k: float(v) for k, v in res.fidelity.items()}
    fid.update(best_kernel=res.surrogate.best_kernel, sigma=float(res.surrogate.sigma))
    log(f"fidelity: {fid}")

    budget = []
    for n in BUDGETS:
        r = res if n == N else fit(masks[:n], y[:n], SEED)
        budget.append({"N": n, "test_R2": float(r.fidelity["R2"]), "test_weighted_R2": float(r.fidelity["Weighted_R2"]),
                       "spearman_with_N4000": float(spearmanr(coef(r), coef(res))[0])})
        log(f"  budget N = {n}: R2 {budget[-1]['test_R2']:.4f}")

    s = res.surrogate
    surr = ev.surrogate_comparison(s.masks, s.responses, s.distances, s.best_kernel, s.sigma, seed=SEED)
    log("surrogates:\n" + surr[["role", "surrogate", "r2", "weighted_r2"]].to_string(index=False))

    runs = {SEED: coef(res)}
    for sd in CONS_SEEDS:
        if sd not in runs:
            m, yy = pool(sd, N)
            runs[sd] = coef(fit(m, yy, sd))
    mat = np.vstack([runs[sd].to_numpy() for sd in CONS_SEEDS])
    sd_player = mat.std(axis=0, ddof=1)
    cons = {"sd_mean": float(sd_player.mean()), "sd_max": float(sd_player.max()),
            **ev.consistency_metrics(mat, top_pct=20.0, signed=True)}
    log(f"consistency: {cons}")

    # intervention, as Engine.intervention, with the random-set interval
    order = coef(res).sort_values(ascending=False).index
    pos = {nm: i for i, nm in enumerate(names)}
    top_, bot_ = np.array([pos[p] for p in order[:TOP]]), np.array([pos[p] for p in order[-TOP:]])
    rng, drng = np.random.default_rng(SEED), np.random.default_rng(SEED + 11)
    target = eng.n[top_].sum()

    def sample():
        cands = [rng.choice(eng.L, TOP, replace=False) for _ in range(40)]
        return min(cands, key=lambda c: abs(eng.n[c].sum() - target))
    t = eng.respond(top_, drng)[1]
    bo = eng.respond(bot_, drng)[1]
    rand = np.array([eng.respond(sample(), drng)[1] for _ in range(N_RANDOM)])
    lo, hi = np.percentile(rand, [2.5, 97.5])
    inter = {"k": TOP, "top": float(t), "random_mean": float(rand.mean()), "random_ci95": [float(lo), float(hi)],
             "bottom": float(bo), "p": float((np.sum(rand >= t) + 1) / (N_RANDOM + 1)),
             "top_over_random": float(t / rand.mean()), "bottom_over_random": float(bo / rand.mean())}
    log(f"intervention: {inter}")

    out = {"fidelity": fid, "budget": budget, "consistency": cons, "intervention": inter,
           "surrogates": surr.to_dict("records")}
    (DEST / "seattle_per_player_tables.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    pd.DataFrame(budget).to_csv(DEST / "budget_sweep.csv", index=False)
    surr.to_csv(DEST / "surrogate_comparison.csv", index=False)
    log(f"written: {DEST}")


if __name__ == "__main__":
    main()
