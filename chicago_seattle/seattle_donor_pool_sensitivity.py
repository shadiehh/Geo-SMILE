"""Seattle per-player random-donor Geo branch (G = 100): how much does the donor pool matter?

Fixed: model, 100 KMeans groups, package coalitions (N = 4,000, seed 42), K = 50 draws per coalition,
per-player W1 response, kernel-weighted Ridge (seattle_per_player_fast.py). Only the set of locations a
masked group may be moved to, and their probabilities, change:

  uniform       centroid of any other group, equal probability (the adopted design; baseline)
  real          one of 1,000 real sale locations (sampled once, seed 42) outside the group
  size_weighted centroid of another group, probability proportional to its number of sales
  near          centroid of one of the 20 nearest groups
  far           centroid of any group except the 20 nearest
  half_A/half_B groups split at random into two halves; donors only from half A (resp. B), self excluded
  north/south   donors only from groups whose centroid lies north (resp. south) of the median northing

Per pool: fidelity, Spearman and top-20 overlap with the baseline ranking, displacement rho (centroid to
median point; expected distance moved under that pool), Spearman with the group mean of single-sale
sensitivity and of |GeoShapley phi_GEO|, and the intervention ratio top-20 / random under that pool.
Pairs half_A/half_B and north/south are compared with each other directly. Writes
outputs/seattle_per_player/donor_pool/. Not causal.
    py -3.13 seattle_donor_pool_sensitivity.py
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import figure_style as fs  # noqa: E402
from per_player_design import fit_per_player  # noqa: E402
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation  # noqa: E402
from seattle_per_player_fast import DEST as PP, Engine  # noqa: E402
from seattle_support_sweep import DEST as SWEEP, Base  # noqa: E402

DEST = PP / "donor_pool"
SEED, G, N, K, TOP, N_RANDOM, M_REAL, NEAR = 42, 100, 4000, 50, 20, 1000, 1000, 20


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    b = Base()
    eng = Engine(b, G)
    L, r2p, names = eng.L, eng.r2p, [str(p) for p in eng.names]
    cent = eng.cent

    # candidate locations: columns 0..L-1 = group centroids, L..L+M-1 = real sale locations
    rng = np.random.default_rng(SEED)
    real_idx = np.sort(rng.choice(b.n, M_REAL, replace=False))
    t0 = time.time()
    real_tab = np.column_stack([b.predict_at(b.xy[i]) for i in real_idx])
    table = np.hstack([eng.table, real_tab])
    locs = np.vstack([cent, b.xy[real_idx]])
    log(f"real-location table in {(time.time() - t0) / 60:.1f} min")
    span = float(np.ptp(np.concatenate([b.orig, table.ravel()]))) + 1.0

    dist_cc = np.hypot(cent[:, None, 0] - cent[None, :, 0], cent[:, None, 1] - cent[None, :, 1])
    nearest = np.argsort(dist_cc, axis=1)[:, 1:NEAR + 1]
    halves = np.random.default_rng(SEED + 1).permutation(L)
    half_a = np.zeros(L, bool)
    half_a[halves[: L // 2]] = True
    north = cent[:, 1] > np.median(cent[:, 1])
    sizes = eng.n.astype(float)

    def pool_of(kind: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per group: (candidate columns, probabilities)."""
        out = []
        for g in range(L):
            others = np.delete(np.arange(L), g)
            if kind == "uniform":
                c, w = others, None
            elif kind == "real":
                c, w = L + np.flatnonzero(r2p[real_idx] != g), None
            elif kind == "size_weighted":
                c, w = others, sizes[others]
            elif kind == "near":
                c, w = nearest[g], None
            elif kind == "far":
                c, w = np.setdiff1d(others, nearest[g]), None
            elif kind in ("half_A", "half_B"):
                keep = half_a if kind == "half_A" else ~half_a
                c, w = np.setdiff1d(np.flatnonzero(keep), [g]), None
            elif kind in ("north", "south"):
                keep = north if kind == "north" else ~north
                c, w = np.setdiff1d(np.flatnonzero(keep), [g]), None
            p = np.full(len(c), 1 / len(c)) if w is None else w / w.sum()
            out.append((c, p))
        return out

    masks = SpatialCoalitionPerturbation(eng.units, eng.ctx.spatial_columns, eng.ctx.baseline, eng.bounds).generate(
        N, np.random.default_rng(SEED))

    def respond(sel, drng, pools) -> float:
        rows = np.flatnonzero(np.isin(r2p, sel))
        pos = np.searchsorted(sel, r2p[rows])
        dd = np.empty((K, len(sel)), int)
        for i, g in enumerate(sel):
            c, p = pools[g]
            dd[:, i] = c[np.minimum(np.searchsorted(np.cumsum(p), drng.random(K)), len(c) - 1)]
        pred = table[rows[None, :], dd[:, pos]]
        o = b.orig[rows]
        off = pos * span
        return float(np.abs(np.sort(pred + off, axis=1) - np.sort(o + off)).mean())

    pts = pd.read_csv(SWEEP / "point_sensitivity.csv")
    point = pts["sensitivity"].groupby(r2p).mean().to_numpy()
    gsh = pts["geoshapley_phi_geo"].abs().groupby(r2p).mean().to_numpy()
    to_median = np.hypot(*(cent - b.median).T)

    kinds = ("uniform", "real", "size_weighted", "near", "far", "half_A", "half_B", "north", "south")
    scores, rows = {}, []
    for kind in kinds:
        t0 = time.time()
        pools = pool_of(kind)
        drng = np.random.default_rng(SEED + 7_000_003)
        y = np.array([respond(np.flatnonzero(m), drng, pools) for m in masks])
        res = fit_per_player(eng.gx, eng.ctx, masks, y, eng.names, SEED)
        s = res.importance.set_index("player")["score"].astype(float)
        s.index = s.index.astype(str)
        s = s.loc[names]
        scores[kind] = s
        moved = np.array([float(np.sum(p * np.hypot(*(locs[c] - cent[g]).T))) for g, (c, p) in enumerate(pools)])
        # intervention under this pool
        order = np.argsort(-s.to_numpy())
        irng, idr = np.random.default_rng(SEED), np.random.default_rng(SEED + 11)
        target = eng.n[order[:TOP]].sum()

        def sample():
            cands = [np.sort(irng.choice(L, TOP, replace=False)) for _ in range(40)]
            return min(cands, key=lambda c: abs(eng.n[c].sum() - target))
        top_r = respond(np.sort(order[:TOP]), idr, pools)
        rand = np.array([respond(sample(), idr, pools) for _ in range(N_RANDOM)])
        base = scores["uniform"]
        rows.append({"pool": kind, "R2": res.fidelity["R2"],
                     "rho_vs_uniform": float(spearmanr(s, base)[0]),
                     "top20_vs_uniform": len(set(s.nlargest(TOP).index) & set(base.nlargest(TOP).index)),
                     "displacement_rho_median_point": float(spearmanr(s, to_median)[0]),
                     "displacement_rho_distance_moved": float(spearmanr(s, moved)[0]),
                     "mean_distance_moved_km": float(np.average(moved, weights=eng.n) / 1000),
                     "rho_single_sale": float(spearmanr(s, point)[0]),
                     "rho_geoshapley_abs": float(spearmanr(s, gsh)[0]),
                     "intervention_top_over_random": float(top_r / rand.mean()),
                     "intervention_p": float((np.sum(rand >= top_r) + 1) / (N_RANDOM + 1))})
        log(f"{kind}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in rows[-1].items() if k != "pool")
            + f" ({(time.time() - t0) / 60:.1f} min)")

    tab = pd.DataFrame(rows)
    tab.to_csv(DEST / "donor_pool_sensitivity.csv", index=False)
    pd.DataFrame(scores).to_csv(DEST / "coefficients_by_pool.csv")
    pairs = {}
    for a, c in (("half_A", "half_B"), ("north", "south"), ("near", "far")):
        pairs[f"{a}_vs_{c}"] = {"spearman": float(spearmanr(scores[a], scores[c])[0]),
                                "top20_overlap": len(set(scores[a].nlargest(TOP).index) & set(scores[c].nlargest(TOP).index))}
    (DEST / "pairs.json").write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    log("pairs: " + json.dumps(pairs))
    corr = pd.DataFrame(scores).corr(method="spearman")
    corr.to_csv(DEST / "spearman_matrix.csv")

    with fs.hull_style():
        fig, ax = plt.subplots(figsize=(6.6, 5.6))
        im = ax.imshow(corr.to_numpy(), cmap=fs.GEO_SENS_CMAP, vmin=min(0, corr.to_numpy().min()), vmax=1)
        ax.set_xticks(range(len(kinds)), kinds, rotation=45, ha="right")
        ax.set_yticks(range(len(kinds)), kinds)
        for i in range(len(kinds)):
            for j in range(len(kinds)):
                v = corr.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.7 else fs.INK)
        fig.colorbar(im, ax=ax, label="Spearman between rankings", shrink=0.8)
        ax.set_title("Seattle per-player Geo ranking under nine donor pools", fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(DEST / f"sea_donor_pool_spearman.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    pd.set_option("display.width", 250)
    log("\n" + tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
