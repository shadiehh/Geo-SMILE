"""Coordinate-included Feature branch (Paper 2 / GeoShapley comparison), SMILE-aligned
(protocol_frozen.json). Adds a single joint "location" player spanning both coordinate
columns, masked/jittered on the same terms as every other Feature player (no column is
held fixed), reusing core_run.py's exact fitting/evaluation machinery.

usage: py -3.13 core_run_coord_included.py <city> <seed>
Writes out/<city>_s<seed>_featci_{results.json,arrays.npz,coef_global.csv,coef_local.csv}.
"""
from __future__ import annotations
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
HERE = Path(__file__).resolve().parent
PKG = HERE.parent  # geosmile_vs_geoshapley/
REPO_ROOT = PKG.parent
OUT = PKG / "outputs" / "coord_included_chicago_seattle"
# Reuses the canonical geosmile package and case_studies/_shared/ from the root repository.
CANON_SHARED = str(REPO_ROOT / "case_studies" / "_shared")
sys.path[:0] = [CANON_SHARED]
import geo_operator_adequacy as ga  # noqa
import per_player_response as ppr  # noqa
from geosmile_variants import batched_local_coefficients  # noqa
from sklearn.linear_model import Ridge
import os as _os
N, M, S2, ALPHA = int(_os.environ.get("NBUDGET", 4000)), 10, 0.1, 1.0
CFG_HASH = hashlib.sha256((PKG / "configs" / "protocol_frozen.json").read_bytes()).hexdigest()
log = ppr.log
ppr.N = N


def wr2(y, yh, w):
    w = np.clip(w, 1e-12, None); return float(1 - np.sum(w * (y - yh) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))


def fidelity(y, yh, w):
    e = y - yh; we = np.average(np.abs(e), weights=w)
    return {"wR2": wr2(y, yh, w), "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)), "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "WMAE": float(we), "WRMSE": float(np.sqrt(np.average(e ** 2, weights=w))), "bias": float(e.mean()),
            "resid_q": [float(q) for q in np.quantile(e, [.01, .05, .25, .5, .75, .95, .99])]}


def split(masks, seed):
    uniq, gid = np.unique(masks, axis=0, return_inverse=True); gid = gid.ravel()
    perm = np.random.default_rng(seed).permutation(len(uniq)); a, b = int(.6 * len(uniq)), int(.8 * len(uniq))
    part = np.empty(len(uniq), int); part[perm[:a]], part[perm[a:b]], part[perm[b:]] = 0, 1, 2
    rp = part[gid]; I = [np.flatnonzero(rp == k) for k in range(3)]
    sets = [{tuple(r) for r in masks[i]} for i in I]
    ov = [len(sets[0] & sets[1]), len(sets[0] & sets[2]), len(sets[1] & sets[2])]
    assert sum(ov) == 0, ov
    return I, rp, {"distinct_masks": int(len(uniq)), "rows": [len(i) for i in I], "shared_masks": ov}


def fit_eval(X, y, D, I, tag, players, extra, seed):
    tr, va, te = I; trva = np.concatenate([tr, va])
    sig = float(np.median(D[tr])); w = np.exp(-(D ** 2) / sig ** 2)
    r = Ridge(alpha=ALPHA).fit(X[tr], y[tr], sample_weight=w[tr])
    fid = {k: fidelity(y[i], r.predict(X[i]), w[i]) for k, i in (("train", tr), ("validation", va), ("test", te))}
    rf = Ridge(alpha=ALPHA).fit(X[trva], y[trva], sample_weight=w[trva])
    pred_all = rf.predict(X)
    ess = float(w[tr].sum() ** 2 / (w[tr] ** 2).sum())
    Xc = X[trva] - np.average(X[trva], axis=0, weights=w[trva]); sv = np.linalg.svd(np.sqrt(w[trva])[:, None] * Xc, compute_uv=False)
    res = {"tag": tag, "seed": seed, "config_hash": CFG_HASH, "n_players": len(players), "sigma_train_median": sig,
           "D_quantiles": [float(q) for q in np.quantile(D, [0, .05, .25, .5, .75, .95, 1])], "corr_D_vs_mask_fraction": float(np.corrcoef(D, 1 - X.mean(1))[0, 1]),
           "w_quantiles": [float(q) for q in np.quantile(w, [0, .05, .25, .5, .75, .95, 1])], "ESS_train": ess, "n_train": len(tr),
           "fidelity": fid, "design": {"rank": int(np.linalg.matrix_rank(X[trva])), "cond_weighted_centered": float(sv[0] / max(sv[-1], 1e-300)),
                                       "max_abs_offdiag_corr": float(np.abs(np.corrcoef(X[trva].T) - np.eye(len(players))).max()) if len(players) > 1 else 0.0},
           "intercept": float(rf.intercept_), "coef_summary": {"min": float(rf.coef_.min()), "max": float(rf.coef_.max()), "sd": float(rf.coef_.std()),
                                                               "frac_positive": float((rf.coef_ > 0).mean())}, **extra}
    return res, rf, w, pred_all


def feature_branch_coord_included(eng, data, seed, rng):
    """Feature branch with an extra joint 'location' player spanning both coordinate
    columns. No column is held fixed: location is masked (median-set) and jittered on
    the same terms as every other player."""
    cols, xv = eng.cols, eng.xv; n, d = xv.shape; mu, s = xv.mean(0), xv.std(0); z = lambda a: (a - mu) / s
    med = np.array([float(eng.ex.baseline[c]) for c in cols])
    base_players = list(data.players); pidx = [cols.index(p) for p in base_players]
    cix = list(eng.cix)
    players = base_players + ["location"]
    groups = [[i] for i in pidx] + [cix]  # one column-index list per player; location spans both coordinate columns
    all_idx = [i for g in groups for i in g]
    P = len(groups)

    def noise():
        e = np.zeros((M, n, d))
        e[:, :, all_idx] = S2 * s[all_idx] * rng.standard_normal((M, n, len(all_idx)))
        return e

    ref = xv[None] + noise(); zref = z(ref); refc = {c: np.sort(zref[:, :, c].ravel()) for c in all_idx}
    masks = rng.binomial(1, .5, size=(N, P)).astype(np.int8); masks[0, :] = 1
    Yl = np.zeros((N, n)); D = np.zeros(N); t0 = time.time()
    for j in range(N):
        pt = xv.copy()
        for q in range(P):
            if masks[j, q] == 0:
                for c in groups[q]:
                    pt[:, c] = med[c]
        samp = pt[None] + noise()
        Yl[j] = eng.predict(samp.reshape(-1, d)).reshape(M, n).mean(0); zs = z(samp)
        D[j] = sum(wasserstein_distance(refc[c], zs[:, :, c].ravel()) for c in all_idx)
        if (j + 1) % 1000 == 0:
            log(f"  featci {j+1}/{N} {(time.time()-t0)/60:.1f} min")
    y = Yl.mean(1); I, rp, sp = split(masks, seed); X = masks.astype(float)
    res, rf, w, pa = fit_eval(X, y, D, I, "featci", players, {"split": sp, "M": M, "N": N, "predictors": players}, seed)
    trva = np.concatenate(I[:2]); cl = batched_local_coefficients(X[trva], w[trva], ALPHA, Yl[trva])
    ids = np.asarray(eng.names).astype(str)[np.asarray(eng.units.row_to_player)]
    pd.DataFrame(cl, columns=players, index=ids).to_csv(OUT / f"{CITY}_s{seed}_featci_coef_local.csv")
    pd.Series(rf.coef_, index=players).to_csv(OUT / f"{CITY}_s{seed}_featci_coef_global.csv", header=["coef"])
    res["local_coef"] = {p: {"mean": float(cl[:, k].mean()), "sd": float(cl[:, k].std()), "frac_pos": float((cl[:, k] > 0).mean())} for k, p in enumerate(players)}
    res["global_coef"] = dict(zip(players, map(float, rf.coef_)))
    np.savez_compressed(OUT / f"{CITY}_s{seed}_featci_arrays.npz", masks=masks, y=y, D=D, w=w, pred=pa, part=rp)
    return res


if __name__ == "__main__":
    CITY, seed = sys.argv[1], int(sys.argv[2])
    data, model, frame = ga.setup(CITY)
    if CITY == "chicago":
        import geosmile_eval as ev
        K = 160; frame = frame.copy()
        frame["geo_group"] = ev.kmeans_spatial_groups(data.X, data.spatial_columns, K, 42); CITY = f"{CITY}_k{K}"
    eng = ppr.Engine(ga.explainer(data, model, frame), "random", 50)
    t0 = time.time()
    r = feature_branch_coord_included(eng, data, seed, np.random.default_rng(seed))
    r["minutes"] = (time.time() - t0) / 60
    (OUT / f"{CITY}_s{seed}_featci_results.json").write_text(json.dumps(r, indent=1, default=float))
    log(f"{CITY} featci s{seed} done: test wR2 {r['fidelity']['test']['wR2']:.4f}; location coef {r['global_coef']['location']:+.5f}")
