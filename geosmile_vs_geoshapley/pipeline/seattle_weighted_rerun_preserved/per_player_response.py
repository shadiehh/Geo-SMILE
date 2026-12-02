"""Per-player Geo response vs pooled W1, Chicago and Seattle (check; nothing published is changed).

Pooled response (as used): W1 between the original and relocated predictions of ALL masked players'
rows together, averaged over the donor draws. Per-player response (new): for each masked player g, W1
between g's own original and relocated predictions, averaged over the draws; the coalition response is
the mean over g weighted by g's number of observations. Both are computed from the same relocated
predictions in one pass, so every comparison uses identical coalitions and donors.

Operators (as currently chosen): Chicago random donor, K = 50 (same random streams as
geo_operator_adequacy.donor_pool, which reproduces its pooled fidelity); Seattle exhaustive 99 donors
(cyclic donor steps, as seattle_donor_checks) and random donor K = 50 for comparison. Model, players,
coalitions (package, N = 4,000, seed 42), kernels, weighted Ridge and split as the published Geo branch.

Per city and operator, for both responses: fidelity; consistency (seeds 100-104); four-direction
stability by boundary hold-out (geosmile_stability procedure, edge anchor, model retrained without the
cluster, cluster added back as one player); intervention top/bottom vs 1,000 random 20-sets matched on
observation count; Spearman/top-20 with the pooled ranking and with the single-player shift ranking;
displacement rho. Writes outputs/per_player_response/<city>_<operator>/. Not causal.

    python per_player_response.py --run chicago_k50 seattle_exhaustive seattle_k50
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

import geo_operator_adequacy as ga
import geosmile_stability as gs
from geosmile import GeoSMILE
from geosmile.enums import Branch
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation, selection_bounds
from geosmile_eval import kmeans_spatial_groups
from models import fit_black_box

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "outputs" / "per_player_response"
N, SEED, TOP, N_RANDOM = 4000, 42, 20, 1000
CONS = tuple(range(100, 105))
DIRS = ("north", "south", "east", "west")
RUNS = {"chicago_k50": ("chicago", "random", 50), "seattle_exhaustive": ("seattle", "exhaustive", None),
        "seattle_k50": ("seattle", "random", 50)}


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


class Engine:
    """One explained frame: rows, players, centroids and the donor operator."""

    def __init__(self, ex: GeoSMILE, operator: str, k: int | None):
        self.ex, self.gx, self.ctx = ex, ex.explainer, ex.context
        u = self.ctx.units
        self.units, self.L, self.names = u, u.n_players, u.names
        X = self.ctx.model_input
        self.cols = list(X.columns)
        self.cix = [self.cols.index(c) for c in self.ctx.spatial_columns]
        self.xv = X.to_numpy(float)
        self.orig = np.asarray(self.ctx.predictions, float)
        self.rows = [np.flatnonzero(u.row_to_player == g) for g in range(self.L)]
        self.n = np.array([len(r) for r in self.rows])
        self.cent = np.vstack([self.xv[r][:, self.cix].mean(axis=0) for r in self.rows])
        self.operator, self.k = operator, k
        self.bounds = selection_bounds(self.L, None, None, self.gx.config.geo_selection_fraction, self.gx.config.geo_selection_floor)

    def predict(self, a: np.ndarray) -> np.ndarray:
        return np.asarray(self.gx.model.predict(pd.DataFrame(a, columns=self.cols)), float)

    def masks(self, seed: int) -> np.ndarray:
        return SpatialCoalitionPerturbation(self.units, self.ctx.spatial_columns, self.ctx.baseline, self.bounds).generate(
            N, np.random.default_rng(seed))

    def respond(self, sel, drng) -> tuple[float, float]:
        """(pooled, per-player) response of one coalition."""
        sel = np.asarray(sel)
        aff = np.concatenate([self.rows[g] for g in sel])
        owner = np.concatenate([np.full(self.n[g], g) for g in sel])
        if self.operator == "exhaustive":
            steps = [(owner + j) % self.L for j in range(1, self.L)]
        else:  # same draw order as geo_operator_adequacy.donor_pool
            steps = []
            for _ in range(self.k):
                donor = {}
                for s in sel:
                    d = drng.integers(self.L - 1)
                    donor[s] = d + (d >= s)
                steps.append(np.array([donor[o] for o in owner]))
        blocks = []
        for dst in steps:
            p = self.xv[aff].copy()
            p[:, self.cix] = self.cent[dst]
            blocks.append(p)
        pred = self.predict(np.vstack(blocks)).reshape(len(steps), len(aff))
        o = self.orig[aff]
        pooled = float(np.mean([wasserstein_distance(o, pred[i]) for i in range(len(steps))]))
        seg = {g: owner == g for g in sel}
        per_g = [np.mean([wasserstein_distance(o[seg[g]], pred[i][seg[g]]) for i in range(len(steps))]) for g in sel]
        return pooled, float(np.average(per_g, weights=self.n[sel]))

    def pool(self, seed: int, kernel: str | None = None):
        masks = self.masks(seed)
        drng = np.random.default_rng(seed + 7_000_003)
        y = np.array([self.respond(np.flatnonzero(m), drng) for m in masks])
        out = {}
        for i, name in enumerate(("pooled", "per_player")):
            res = self.gx._fit(self.ctx, Branch.GEO, masks, y[:, i], self.names, N, seed, None)
            out[name] = res
        return out

    def singles(self) -> pd.Series:
        """Single-player shift: the operator's response with only g masked (pooled = per-player here)."""
        if self.operator == "exhaustive":
            vals = [self.respond([g], None)[0] for g in range(self.L)]
        else:  # exact expectation over all other players
            vals = []
            for g in range(self.L):
                r = self.rows[g]
                blocks = []
                for d in range(self.L):
                    if d != g:
                        p = self.xv[r].copy()
                        p[:, self.cix] = self.cent[d]
                        blocks.append(p)
                pred = self.predict(np.vstack(blocks)).reshape(self.L - 1, len(r))
                vals.append(float(np.mean([wasserstein_distance(self.orig[r], pred[i]) for i in range(self.L - 1)])))
        return pd.Series(vals, index=self.names)

    def intervention(self, ranking: pd.Series, which: int, seed: int) -> dict:
        """Top/bottom/random 20-sets, random sets matched on observation count (best of 40)."""
        pos = {nm: i for i, nm in enumerate(self.names)}
        order = [pos[p] for p in ranking.sort_values(ascending=False).index]
        top_, bot_ = order[:TOP], order[-TOP:]
        rng = np.random.default_rng(seed)
        drng = np.random.default_rng(seed + 11)
        target = self.n[top_].sum()

        def sample():
            best, score = None, np.inf
            for _ in range(40):
                c = rng.choice(self.L, TOP, replace=False)
                s = abs(self.n[c].sum() - target)
                if s < score:
                    best, score = c, s
            return best
        resp = lambda s: self.respond(s, drng)[which]
        t, b = resp(top_), resp(bot_)
        rand = np.array([resp(sample()) for _ in range(N_RANDOM)])
        lo, hi = np.percentile(rand, [2.5, 97.5])
        return {"top": t, "bottom": b, "random_mean": float(rand.mean()), "random_ci95": [float(lo), float(hi)],
                "top_minus_random": float(t - rand.mean()), "p": float((np.sum(rand >= t) + 1) / (N_RANDOM + 1))}


def score(res) -> pd.Series:
    return res.importance.set_index("player")["score"].astype(float)


def top(s: pd.Series, k: int = TOP) -> set:
    return set(s.sort_values(ascending=False).head(k).index)


def stability(data, operator, k, base_scores: dict) -> dict:
    """Boundary hold-out (geosmile_stability.run_direction, Geo only, edge anchor) with this operator."""
    coords = data.X[data.spatial_columns].to_numpy(float)
    size = gs.holdout_size(len(data.X), data.n_geo_groups)
    out = {"pooled": {}, "per_player": {}}
    for d in DIRS:
        anchor, _ = gs.anchor_band(coords, d, importance=None, size=size, frac=gs.BOUNDARY_FRAC, widen=gs.QUIET_FRACS)
        held = gs.boundary_cluster(coords, d, size, anchor=anchor)
        keep = np.setdiff1d(np.arange(len(data.X)), held)
        Xk, yk = data.X.iloc[keep].reset_index(drop=True), data.y.iloc[keep].reset_index(drop=True)
        Xh, yh = data.X.iloc[held].reset_index(drop=True), data.y.iloc[held].reset_index(drop=True)
        model = fit_black_box("xgboost", Xk, yk, SEED)
        bf = Xk.assign(geo_group=(Xk.index.astype(str).to_numpy() if data.n_geo_groups is None
                                  else kmeans_spatial_groups(Xk, data.spatial_columns, data.n_geo_groups, SEED)))
        added = f"added_{d}"
        mf = pd.concat([bf, Xh.assign(geo_group=added)], ignore_index=True)
        common = dict(feature_columns=data.players, spatial_columns=data.spatial_columns, model=model, spatial_unit_id="geo_group", seed=SEED)
        base = GeoSMILE(X=bf, y=yk, **common)
        mod = GeoSMILE(X=mf, y=pd.concat([yk, yh], ignore_index=True), baseline=base.baseline, **common)
        rb, rm = Engine(base, operator, k).pool(SEED), Engine(mod, operator, k).pool(SEED)
        for name in out:
            b, m = score(rb[name]), score(rm[name])
            common_p = b.index.intersection(m.index)
            hit = m.sort_values(ascending=False).index.get_loc(added) + 1
            out[name][d] = {"jaccard": len(top(b) & top(m)) / len(top(b) | top(m)),
                            "spearman": float(spearmanr(b.loc[common_p], m.loc[common_p])[0]),
                            "added_rank": int(hit), "n_players": int(len(m))}
        log(f"    stability {d}: pooled J={out['pooled'][d]['jaccard']:.3f} per-player J={out['per_player'][d]['jaccard']:.3f}")
    for name in out:
        out[name]["jaccard_mean"] = float(np.mean([out[name][d]["jaccard"] for d in DIRS]))
        out[name]["spearman_mean"] = float(np.mean([out[name][d]["spearman"] for d in DIRS]))
    return out


def run(key: str) -> dict:
    city, operator, k = RUNS[key]
    dest = DEST / key
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data, model, frame = ga.setup(city)
    eng = Engine(ga.explainer(data, model, frame), operator, k)
    main = eng.pool(SEED)
    scores = {n: score(r) for n, r in main.items()}
    for n, r in main.items():
        r.importance.to_csv(dest / f"geo_{n}.csv", index=False)
    log(f"{key}: main pool done ({(time.time() - t0) / 60:.1f} min); pooled R2 {main['pooled'].fidelity['R2']:.4f}, "
        f"per-player R2 {main['per_player'].fidelity['R2']:.4f}")
    cons_runs = {"pooled": [], "per_player": []}
    for s in CONS:
        r = eng.pool(s)
        for n in cons_runs:
            cons_runs[n].append(score(r[n]))
        log(f"  consistency seed {s} done")
    single = eng.singles()
    single.rename("single_player_shift").to_csv(dest / "single_player_shift.csv")
    median_pt = eng.ex.baseline[list(eng.ctx.spatial_columns)].to_numpy(float)
    dist = pd.Series(np.hypot(*(eng.cent - median_pt).T), index=eng.names)
    res = {"city": city, "operator": operator, "K": k}
    for i, n in enumerate(("pooled", "per_player")):
        mat = pd.concat(cons_runs[n], axis=1)
        s = scores[n]
        res[n] = {"fidelity": main[n].fidelity,
                  "consistency": {"rank_spearman_mean": float(np.mean([spearmanr(mat.iloc[:, a], mat.iloc[:, b])[0]
                                                                       for a, b in combinations(range(5), 2)])),
                                  "mean_sd": float(mat.std(axis=1, ddof=1).mean())},
                  "intervention": eng.intervention(s, i, SEED),
                  "vs_pooled": {"spearman": float(spearmanr(s.loc[scores["pooled"].index], scores["pooled"])[0]),
                                "top20_overlap": len(top(s) & top(scores["pooled"]))},
                  "vs_single_player_shift": {"spearman": float(spearmanr(s.loc[single.index], single)[0]),
                                             "top20_overlap": len(top(s) & top(single))},
                  "displacement_rho": float(spearmanr(s.loc[dist.index], dist)[0])}
        log(f"  {n}: intervention done")
    (dest / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    stab = stability(data, operator, k, scores)
    for n in ("pooled", "per_player"):
        res[n]["stability"] = stab[n]
    res["elapsed_min"] = (time.time() - t0) / 60
    (dest / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    log(f"{key} done in {res['elapsed_min']:.1f} min")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", nargs="+", default=list(RUNS), choices=list(RUNS))
    a = ap.parse_args()
    for key in a.run:
        run(key)


if __name__ == "__main__":
    main()
