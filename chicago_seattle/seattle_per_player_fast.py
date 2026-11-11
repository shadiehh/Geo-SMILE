"""Seattle random-donor Geo branch: pooled vs per-player response, on the look-up engine.

per_player_response.py asks the right question but predicts every relocation live (about 10-20 h per
Seattle run). This answers it with the precomputed tables of seattle_support_sweep.py (every row's
prediction at every group centroid), same model, KMeans groups, package coalitions, donor streams
(geo_operator_adequacy.donor_pool order, so the pooled G = 100 run reproduces the K = 50 adequacy run),
kernel-weighted Ridge and split.

  pooled       W1 between original and relocated predictions of all masked rows together, mean over K = 50
  per-player   for each masked group, W1 between its own original and relocated predictions; row-weighted
               mean over the masked groups, mean over K. Sorting within groups makes this the mean |diff|
               of the within-group-sorted rows, computed in one vectorised step.

Per G in 100, 250, 500, 1000 and per response: fidelity (N = 4,000), consistency (seeds 100-104),
intervention (top-20 / bottom-20 vs 1,000 random 20-sets matched on rows, best of 40, same response),
displacement rho (centroid to median point; expected donor move), Spearman / top-20 with the exact
single-group shift, with the group mean of single-sale sensitivity (seattle_support_sweep part A) and
with the group mean of |GeoShapley phi_GEO|. Boundary hold-out stability is not run here.
Writes outputs/seattle_per_player/. Not causal.
    py -3.13 seattle_per_player_fast.py [--grid 100 250 500 1000]
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import geo_operator_adequacy as ga
from geosmile.enums import Branch
from per_player_design import fit_per_player
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation, selection_bounds
from seattle_support_sweep import GRID, Base, w1_rows
from seattle_support_sweep import DEST as SWEEP

DEST = SWEEP.parent / "seattle_per_player"
SEED, N, K, TOP, N_RANDOM = 42, 4000, 50, 20, 1000
CONS = tuple(range(100, 105))
RESP = ("pooled", "per_player")


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


class Engine:
    def __init__(self, b: Base, g: int) -> None:
        self.b = b
        ex = ga.explainer(b.data, b.model, b.data.X.assign(geo_group=b.groups(g)))
        self.gx, self.ctx = ex.explainer, ex.context
        u = self.ctx.units
        self.units, self.L, self.names, self.r2p = u, u.n_players, u.names, u.row_to_player
        self.rows = [np.flatnonzero(self.r2p == i) for i in range(self.L)]
        self.n = np.array([len(r) for r in self.rows])
        self.cent = np.vstack([b.xy[r].mean(axis=0) for r in self.rows])
        self.table = np.empty((b.n, self.L))
        for d in range(self.L):
            self.table[:, d] = b.predict_at(self.cent[d])
        self.bounds = selection_bounds(self.L, None, None, self.gx.config.geo_selection_fraction,
                                       self.gx.config.geo_selection_floor)
        self.span = float(np.ptp(np.concatenate([b.orig, self.table.ravel()]))) + 1.0

    def respond(self, sel: np.ndarray, drng, k: int = K) -> tuple[float, float]:
        sel = np.sort(np.asarray(sel))
        rows = np.flatnonzero(np.isin(self.r2p, sel))
        pos = np.searchsorted(sel, self.r2p[rows])
        dd = drng.integers(self.L - 1, size=(k, len(sel)))
        dd += dd >= sel
        pred = self.table[rows[None, :], dd[:, pos]]
        o = self.b.orig[rows]
        pooled = float(w1_rows(np.sort(o), pred).mean())
        off = pos * self.span  # sort within groups: segments stay contiguous and aligned
        per = float(np.abs(np.sort(pred + off, axis=1) - np.sort(o + off)).mean())
        return pooled, per

    def pool(self, seed: int):
        masks = SpatialCoalitionPerturbation(self.units, self.ctx.spatial_columns, self.ctx.baseline,
                                             self.bounds).generate(N, np.random.default_rng(seed))
        drng = np.random.default_rng(seed + 7_000_003)
        y = np.array([self.respond(np.flatnonzero(m), drng) for m in masks])
        # pooled W1 couples groups (binary masks, as Hull/Chicago); per-player is separable -> weighted design
        return {r: (self.gx._fit(self.ctx, Branch.GEO, masks, y[:, i], self.names, N, seed, None) if r == "pooled"
                    else fit_per_player(self.gx, self.ctx, masks, y[:, i], self.names, seed))
                for i, r in enumerate(RESP)}

    def singles(self) -> np.ndarray:
        out = np.empty(self.L)
        for i, r in enumerate(self.rows):
            others = np.delete(np.arange(self.L), i)
            out[i] = float(w1_rows(np.sort(self.b.orig[r]), self.table[r][:, others].T).mean())
        return out

    def intervention(self, ranking: pd.Series, which: int, seed: int) -> dict:
        pos = {nm: i for i, nm in enumerate(self.names)}
        order = [pos[p] for p in ranking.sort_values(ascending=False).index]
        top_, bot_ = np.array(order[:TOP]), np.array(order[-TOP:])
        rng, drng = np.random.default_rng(seed), np.random.default_rng(seed + 11)
        target = self.n[top_].sum()

        def sample():
            cands = [rng.choice(self.L, TOP, replace=False) for _ in range(40)]
            return min(cands, key=lambda c: abs(self.n[c].sum() - target))
        t, bo = self.respond(top_, drng)[which], self.respond(bot_, drng)[which]
        rand = np.array([self.respond(sample(), drng)[which] for _ in range(N_RANDOM)])
        return {"top": t, "bottom": bo, "random_mean": float(rand.mean()),
                "top_over_random": float(t / rand.mean()), "bottom_over_random": float(bo / rand.mean()),
                "p_top": float((np.sum(rand >= t) + 1) / (N_RANDOM + 1))}


def score(res) -> pd.Series:
    return res.importance.set_index("player")["score"].astype(float)


def top(s: pd.Series) -> set:
    return set(s.sort_values(ascending=False).head(TOP).index)


def run_g(b: Base, g: int, pts: pd.DataFrame) -> list[dict]:
    t0 = time.time()
    eng = Engine(b, g)
    names = pd.Index(eng.names)
    main = eng.pool(SEED)
    cons = {r: [] for r in RESP}
    for s in CONS:
        p = eng.pool(s)
        for r in RESP:
            cons[r].append(score(p[r]))
    single = pd.Series(eng.singles(), index=names)
    point = pd.Series(pts["sensitivity"].groupby(eng.r2p).mean().reindex(range(eng.L)).to_numpy(), index=names)
    gsh = pd.Series(pts["geoshapley_phi_geo"].abs().groupby(eng.r2p).mean().reindex(range(eng.L)).to_numpy(), index=names)
    to_median = pd.Series(np.hypot(*(eng.cent - b.median).T), index=names)
    pair = np.hypot(eng.cent[:, None, 0] - eng.cent[None, :, 0], eng.cent[:, None, 1] - eng.cent[None, :, 1])
    exp_disp = pd.Series(pair.sum(axis=1) / (eng.L - 1), index=names)
    out = []
    for i, r in enumerate(RESP):
        s = score(main[r]).loc[names]
        mat = pd.concat(cons[r], axis=1)
        inter = eng.intervention(s, i, SEED)
        row = {"G": g, "response": r, "R2": main[r].fidelity["R2"], "weighted_R2": main[r].fidelity["Weighted_R2"],
               "consistency_rank_rho": float(np.mean([spearmanr(mat.iloc[:, a], mat.iloc[:, c])[0]
                                                      for a, c in combinations(range(len(CONS)), 2)])),
               "consistency_mean_sd": float(mat.std(axis=1, ddof=1).mean()),
               "displacement_rho_median_point": float(spearmanr(s, to_median)[0]),
               "displacement_rho_expected_donor": float(spearmanr(s, exp_disp)[0]),
               "rho_single_group_shift": float(spearmanr(s, single)[0]), "top20_single_group_shift": len(top(s) & top(single)),
               "rho_point_sensitivity_mean": float(spearmanr(s, point)[0]),
               "rho_geoshapley_abs_mean": float(spearmanr(s, gsh, nan_policy="omit")[0]),
               **{f"intervention_{k}": v for k, v in inter.items()}}
        if r == "per_player":
            row["rho_with_pooled"] = float(spearmanr(s, score(main["pooled"]).loc[names])[0])
        out.append(row)
        score(main[r]).rename("coefficient").to_csv(DEST / f"geo_{r}_G{g}.csv")
    single.rename("single_group_shift").to_csv(DEST / f"single_group_shift_G{g}.csv")
    log(f"G = {g} done in {(time.time() - t0) / 60:.1f} min")
    for row in out:
        log("  " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
    del eng
    gc.collect()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", nargs="+", type=int, default=list(GRID))
    a = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    b = Base()
    pts = pd.read_csv(SWEEP / "point_sensitivity.csv")
    rows = []
    for g in a.grid:
        rows += run_g(b, g, pts)
        pd.DataFrame(rows).to_csv(DEST / "pooled_vs_per_player.csv", index=False)
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    log("\n" + tab.set_index(["G", "response"]).T.to_string(float_format=lambda x: f"{x:.3f}"))
    (DEST / "summary.json").write_text(json.dumps(rows, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
