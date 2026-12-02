"""Per-player Geo response vs pooled W1, Hull random-donor design (check; nothing published is changed).

Same model (30 predictors + BNG easting/northing, XGBoost, seed 42), operator (random donor, K = 50),
coalitions (N = 4,000, 5-10 LSOAs, seed 42), random streams, kernels, weighted Ridge and split as
geo_random_donor_eval.py, so the pooled values reproduce outputs/geo_random_donor_design/. Per-player
response: for each masked LSOA, W1 between its own original and relocated predictions, averaged over
the K draws; coalition response = mean over masked LSOAs weighted by their number of observations.
Both responses come from the same relocated predictions.

For both: fidelity (N = 4,000), consistency (seeds 100-104), four-direction stability (one real
neighbouring LSOA added), intervention (top/bottom vs 1,000 population/area-matched random 20-sets),
Spearman/top-20 with the pooled and the single-LSOA shift rankings, displacement rho, expert map 1
top-20 with hypergeometric p. Writes outputs/per_player_response/. Not causal.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Hull code lives in role folders (core/, experiments/, ...); put them all on the path.
# Vendored under pipeline/hull/{core,experiments,evaluation,figures} (the "legacy" role folder
# from the author's original working tree was never needed by anything this pipeline imports,
# so it was not vendored).
_HULL = _Path(__file__).resolve().parents[3] / "case_studies" / "hull"  # reused from the root repository
_sys.path[:0] = [str(_HULL / _d) for _d in ('core', 'experiments', 'evaluation', 'figures') if str(_HULL / _d) not in _sys.path]

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

import hull_geo_area_data_eval as ev
from eval_by_n_perturb import dehghani_fidelity, load_cached_neighbors
from geo_random_donor_eval import Ctx, fit, setup
from geosmile_hull_twobranch import SPATIAL_COLUMNS, apply_kernel
from hull_aligned_design_eval import geo_accuracy
from hull_boundary_neighbors import expand_panel

# Fixed copy of `Geo-SMILE/hull/experiments/hull_per_player_response.py`. Two changes, both
# forced by the file having moved out of the repo, neither touching the method:
#   * `_HULL` above, pinned instead of derived from __file__, so the imports resolve
#   * `DEST` below, so the original's outputs folder (which still holds the aborted run's
#     `geo_pooled.csv` / `geo_per_player.csv`) is not written over
# `ROOT` stays pinned at the hull repo so every INPUT path below -- the published single-LSOA
# shifts, the panel, the cached neighbours -- still resolves to the real data.
#
# WHY THIS SCRIPT IS THE METHODOLOGY ARM, and `hull_coalition_5_10/` is not. That folder's
# script descends from `hull_geoshapley_benchmark.py` and inherited two constraints that
# exist only to satisfy GeoShapley:
#   * margin output space, because GeoShapleyTreeExplainer supports model_output="raw" only
#   * 10 feature predictors, because it enumerates the exact powerset of players
# This script has neither. It responds on `Ctx.predict` -> plain `model.predict` (SMILE's
# convention) and builds the model from `geo_random_donor_eval.setup`, whose
# `choose_feature_players` takes every non-spatial numeric column -- Hull's published 30
# predictors. Coalitions are already 5-10 (`int(rng.integers(5, 11))`), N=4,000, K=50.
# It also computes the four-direction stability hold-out, the one criterion that was never
# a selection criterion and is currently measured in Chicago alone.
#
# It has never run to completion: the repo's `per_player_response/hull_k50/` has the two
# coefficient CSVs written right after the main pool and no `results.json`.
# Points at the author's original hull repo's own outputs/ tree (never vendored: this script's
# function "has never run to completion" per the note above, so its one dependent input --
# outputs/geo_random_donor_design/... -- was out of scope for this pass).
ROOT = Path(r"D:\GEO SMILE CODE\Geo-SMILE\hull")
DEST = Path(__file__).resolve().parents[2] / "outputs" / "hull_k50"
N, K, SEED, CONS = 4000, 50, 42, tuple(range(100, 105))
DIRS = ("north", "east", "south", "west")


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


class Ctx2(Ctx):
    def respond(self, sel, rng, k: int) -> tuple[float, float]:
        aff = np.concatenate([self.idx[s] for s in sel])
        owner = np.concatenate([np.full(len(self.idx[s]), s) for s in sel])
        base, blocks, L = self.x[aff], [], len(self.lsoas)
        for _ in range(k):                      # identical draw order to Ctx.response
            p = base.copy()
            pos = 0
            for s in sel:
                donor = rng.integers(L - 1)
                donor += donor >= s
                p[pos:pos + len(self.idx[s]), self.cix] = self.cent[donor]
                pos += len(self.idx[s])
            blocks.append(p)
        pred = self.predict(np.vstack(blocks)).reshape(k, len(aff))
        o = self.orig[aff]
        pooled = float(np.mean([wasserstein_distance(o, pred[j]) for j in range(k)]))
        per = [np.mean([wasserstein_distance(o[owner == s], pred[j][owner == s]) for j in range(k)]) for s in sel]
        return pooled, float(np.average(per, weights=[len(self.idx[s]) for s in sel]))

    def pool2(self, n: int, seed: int, k: int, kernel: str | None = None):
        rng, drng = np.random.default_rng(seed), np.random.default_rng(seed + 7_000_003)
        xrng = np.random.default_rng(seed + 1_000_003)
        L, nc = len(self.lsoas), self.n_core
        M, Y = np.zeros((n, L), np.int8), np.zeros((n, 2))
        for j in range(n):
            n_sel = int(rng.integers(5, 11))
            sel = list(rng.choice(nc, size=n_sel, replace=False))
            sel += [nc + e for e in range(L - nc) if xrng.random() < n_sel / nc]
            M[j, sel] = 1
            Y[j] = self.respond(sel, drng, k)
        d = M[:, :nc].sum(1) / nc
        order = rng.permutation(n)
        tr, va, trva = order[:int(.6 * n)], order[int(.6 * n):int(.8 * n)], order[:int(.8 * n)]
        sigma = max(float(np.median(d[tr])), 1 / nc)
        out = {}
        for i, name in enumerate(("pooled", "per_player")):
            y = Y[:, i]
            sc = {kk: r2_score(y[va], Ridge(alpha=1.0).fit(M[tr], y[tr], sample_weight=apply_kernel(d[tr], kk, sigma)).predict(M[va]))
                  for kk in ("rbf", "laplace", "inverse")}
            best = kernel or max(sc, key=sc.get)
            r = Ridge(alpha=1.0).fit(M[trva], y[trva], sample_weight=apply_kernel(d[trva], best, sigma))
            coef = pd.DataFrame({"lsoa21cd": self.lsoas.astype(str), "geo_coefficient": r.coef_})
            coef["geo_abs_coefficient"] = coef["geo_coefficient"].abs()
            coef["geo_score"] = coef["geo_coefficient"]
            out[name] = {"coef": coef, "fidelity": dehghani_fidelity(M, y, d), "kernel": best}
        return out


class Responder2:
    def __init__(self, ctx: Ctx2, which: int):
        self.ctx, self.which, self.rng = ctx, which, np.random.default_rng(SEED + 11)
        self.pos = {c: i for i, c in enumerate(ctx.lsoas)}

    def __call__(self, lsoas) -> float:
        return self.ctx.respond([self.pos[str(c)] for c in lsoas], self.rng, K)[self.which]


def series(coef: pd.DataFrame) -> pd.Series:
    return coef.set_index("lsoa21cd")["geo_coefficient"]


def top(s: pd.Series, k: int = 20) -> set:
    return set(s.sort_values(ascending=False).head(k).index)


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    panel, cols, split, hull, names, refs, rules = setup()
    model = fit("xgboost", panel, cols, split)
    ctx = Ctx2(model, panel, cols, hull)
    main_pool = ctx.pool2(N, SEED, K)
    for n, r in main_pool.items():
        r["coef"].to_csv(DEST / f"geo_{n}.csv", index=False)
    log(f"main pool ({(time.time() - t0) / 60:.1f} min): pooled R2 {main_pool['pooled']['fidelity']['R2']:.4f} "
        f"(published 0.9296), per-player R2 {main_pool['per_player']['fidelity']['R2']:.4f}")
    cons = {"pooled": [], "per_player": []}
    for s in CONS:
        r = ctx.pool2(N, s, K)
        for n in cons:
            cons[n].append(series(r[n]["coef"]))
        log(f"  consistency seed {s} done")
    neighbors, extra = load_cached_neighbors()
    stab = {"pooled": {}, "per_player": {}}
    for d in DIRS:
        code = str(neighbors.loc[neighbors["direction"] == d, "lsoa21cd"].iloc[0])
        exp = expand_panel(panel, extra[extra["lsoa21cd"].astype(str) == code])
        r = Ctx2(model, exp, cols, hull, [code]).pool2(N, SEED, K)
        for n in stab:
            b, m = series(main_pool[n]["coef"]), series(r[n]["coef"])
            ranked = m.sort_values(ascending=False)
            stab[n][d] = {"lsoa21cd": code, "jaccard": len(top(b) & top(m)) / len(top(b) | top(m)),
                          "spearman": float(spearmanr(b, m.loc[b.index])[0]), "added_rank": int(ranked.index.get_loc(code) + 1)}
        log(f"  stability {d}: pooled J={stab['pooled'][d]['jaccard']:.3f} per-player J={stab['per_player'][d]['jaccard']:.3f}")
    single = pd.read_csv(ROOT / "outputs" / "geo_random_donor_design" / "xgboost" / "geo_coefficients_N4000.csv").set_index("lsoa21cd")["exact_w1"]
    cent = pd.DataFrame(ctx.cent, index=ctx.lsoas.astype(str), columns=SPATIAL_COLUMNS)
    med = panel.loc[split[0], SPATIAL_COLUMNS].median().to_numpy(float)
    dist = pd.Series(np.hypot(*(cent.to_numpy() - med).T), index=cent.index)
    res = {"city": "hull", "operator": "random donor", "K": K}
    for i, n in enumerate(("pooled", "per_player")):
        s = series(main_pool[n]["coef"])
        mat = pd.concat(cons[n], axis=1)
        acc = geo_accuracy(main_pool[n]["coef"], refs["map1"])
        res[n] = {"fidelity": main_pool[n]["fidelity"],
                  "consistency": {"rank_spearman_mean": float(np.mean([spearmanr(mat.iloc[:, a], mat.iloc[:, b])[0] for a, b in combinations(range(5), 2)])),
                                  "mean_sd": float(mat.std(axis=1, ddof=1).mean())},
                  "stability": {**stab[n], "jaccard_mean": float(np.mean([stab[n][d]["jaccard"] for d in DIRS])),
                                "spearman_mean": float(np.mean([stab[n][d]["spearman"] for d in DIRS]))},
                  "intervention": ev.faithfulness(Responder2(ctx, i), main_pool[n]["coef"], SEED),
                  "vs_pooled": {"spearman": float(spearmanr(s, series(main_pool["pooled"]["coef"]).loc[s.index])[0]),
                                "top20_overlap": len(top(s) & top(series(main_pool["pooled"]["coef"])))},
                  "vs_single_player_shift": {"spearman": float(spearmanr(s.loc[single.index], single)[0]), "top20_overlap": len(top(s) & top(single))},
                  "displacement_rho": float(spearmanr(s.loc[dist.index], dist)[0]),
                  "expert_map1": {"top20_inside": acc["intersection"], "p_hypergeom": acc["p_hypergeom"], "lift": acc["lift"]}}
        log(f"  {n}: intervention done")
    res["elapsed_min"] = (time.time() - t0) / 60
    (DEST / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    log(f"hull done in {res['elapsed_min']:.1f} min")


if __name__ == "__main__":
    main()
