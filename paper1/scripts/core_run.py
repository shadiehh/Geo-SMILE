"""SMILE-aligned core run (protocol_frozen.json). usage: py -3.13 core_run.py <city> <seed> [feature geo]
Both branches, group split by distinct mask, sigma from training distances, train+val refit for coefficients.
Writes out/<city>_s<seed>_{feature,geo}_{results.json,arrays.npz,coef_global.csv,coef_local.csv}."""
from __future__ import annotations
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
R = Path(r"D:\GEO SMILE CODE\paper1_smile_rebuild"); OUT = R / "out"
CS = r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle"; PRE = r"D:\GEO SMILE CODE\seattle_weighted_rerun_preserved"
sys.path[:0] = [CS, PRE, r"D:\GEO SMILE CODE\Geo-SMILE-GeoShapley-3City\code"]
import geo_operator_adequacy as ga  # noqa
import per_player_response as ppr  # noqa
from geosmile_variants import batched_local_coefficients  # noqa
from sklearn.linear_model import Ridge
import os as _os
N, M, S2, ALPHA = int(_os.environ.get("NBUDGET", 4000)), 10, 0.1, 1.0
CFG_HASH = hashlib.sha256((R / "config" / "protocol_frozen.json").read_bytes()).hexdigest()
log = ppr.log
ppr.N = N   # Engine.masks reads the module-level N: honour NBUDGET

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

def fit_eval(X, y, D, I, tag, players, extra, seed, Yloc=None, ids=None):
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

def feature_branch(eng, data, seed, rng):
    cols, xv = eng.cols, eng.xv; n, d = xv.shape; mu, s = xv.mean(0), xv.std(0); z = lambda a: (a - mu) / s
    med = np.array([float(eng.ex.baseline[c]) for c in cols]); players = list(data.players); pidx = [cols.index(p) for p in players]; P = len(players)
    cix = list(eng.cix)
    noise = lambda: (lambda e: (e.__setitem__((slice(None), slice(None), pidx), S2 * s[pidx] * rng.standard_normal((M, n, P))), e)[1])(np.zeros((M, n, d)))
    ref = xv[None] + noise(); zref = z(ref); refc = {c: np.sort(zref[:, :, c].ravel()) for c in pidx}
    masks = rng.binomial(1, .5, size=(N, P)).astype(np.int8); masks[0, :] = 1
    Yl = np.zeros((N, n)); D = np.zeros(N); t0 = time.time()
    for j in range(N):
        pt = xv.copy()
        for q in range(P):
            if masks[j, q] == 0: pt[:, pidx[q]] = med[pidx[q]]
        samp = pt[None] + noise()
        assert np.array_equal(samp[:, :, cix], np.broadcast_to(xv[:, cix], (M, n, len(cix))))
        Yl[j] = eng.predict(samp.reshape(-1, d)).reshape(M, n).mean(0); zs = z(samp)
        D[j] = sum(wasserstein_distance(refc[c], zs[:, :, c].ravel()) for c in pidx)
        if (j + 1) % 1000 == 0: log(f"  feature {j+1}/{N} {(time.time()-t0)/60:.1f} min")
    y = Yl.mean(1); I, rp, sp = split(masks, seed); X = masks.astype(float)
    res, rf, w, pa = fit_eval(X, y, D, I, "feature", players, {"split": sp, "M": M, "N": N, "predictors": players,
                      "per_column_marginal_W1_mean": {cols[c]: None for c in pidx}}, seed)
    # local coefficients (train+val refit)
    trva = np.concatenate(I[:2]); cl = batched_local_coefficients(X[trva], w[trva], ALPHA, Yl[trva])
    ids = np.asarray(eng.names).astype(str)[np.asarray(eng.units.row_to_player)]
    pd.DataFrame(cl, columns=players, index=ids).to_csv(OUT / f"{CITY}_s{seed}_feature_coef_local.csv")
    pd.Series(rf.coef_, index=players).to_csv(OUT / f"{CITY}_s{seed}_feature_coef_global.csv", header=["coef"])
    res["local_coef"] = {p: {"mean": float(cl[:, k].mean()), "sd": float(cl[:, k].std()), "frac_pos": float((cl[:, k] > 0).mean())} for k, p in enumerate(players)}
    res["global_coef"] = dict(zip(players, map(float, rf.coef_)))
    res["reference_mean_check"] = {"mean_pred_unperturbed_row0": float(y[0]), "intercept": res["intercept"], "mean_target": float(y.mean())}
    np.savez_compressed(OUT / f"{CITY}_s{seed}_feature_arrays.npz", masks=masks, y=y, D=D, w=w, pred=pa, part=rp)
    return res

def geo_branch(eng, seed, rng_unused):
    cols, xv, L = eng.cols, eng.xv, eng.L; n, d = xv.shape; mu, s = xv.mean(0), xv.std(0); z = lambda a: (a - mu) / s
    cix = list(eng.cix); cent = eng.cent; masks = eng.masks(seed); drng = np.random.default_rng(seed + 7_000_003)
    rg = np.random.default_rng(seed + 11)
    ref_c = [np.sort(z(xv[None] + 0 * xv[None])[:, :, c].ravel()) for c in cix]   # replaced below by jittered reference
    refn = xv[None] + np.concatenate([np.zeros((M, n, d - len(cix))), np.zeros((M, n, len(cix)))], 2)
    refn = np.repeat(xv[None], M, 0).copy(); refn[:, :, cix] += S2 * s[cix] * rg.standard_normal((M, n, len(cix)))
    ref_c = [np.sort(z(refn)[:, :, c].ravel()) for c in cix]
    y = np.zeros(N); D = np.zeros(N); t0 = time.time(); j0 = 0
    import pickle; ck = OUT / f"ckpt_{CITY}_s{seed}_geo.pkl"      # checkpoint/resume for long (N>4000) runs; the generator state is saved with it
    if N > 4000 and ck.exists():
        c = pickle.load(open(ck, "rb")); j0 = c["j"]; y[:j0] = c["y"][:j0]; D[:j0] = c["D"][:j0]; drng.bit_generator.state = c["state"]; log(f"  geo resumed at {j0}/{N}")
    for j, m in enumerate(masks):
        if j < j0: continue
        if N > 4000 and j > j0 and j % 500 == 0: pickle.dump({"j": j, "y": y, "D": D, "state": drng.bit_generator.state}, open(ck, "wb"))
        sel = np.flatnonzero(m); aff = np.concatenate([eng.rows[g] for g in sel]); owner = np.concatenate([np.full(eng.n[g], g) for g in sel]); sm, cz = [], []
        for _ in range(M):
            donor = {}
            for g in sel:
                dd = drng.integers(L - 1); donor[g] = dd + (dd >= g)
            p = xv.copy(); p[np.ix_(aff, cix)] = cent[np.array([donor[o] for o in owner])]
            p[:, cix] += S2 * s[cix] * drng.standard_normal((n, len(cix))); sm.append(p); cz.append(z(p)[:, cix])
        y[j] = eng.predict(np.vstack(sm)).reshape(M, n).mean(); cz = np.stack(cz)
        D[j] = sum(wasserstein_distance(ref_c[k], cz[:, :, k].ravel()) for k in range(len(cix)))
        if (j + 1) % 1000 == 0: log(f"  geo {j+1}/{N} {(time.time()-t0)/60:.1f} min")
    I, rp, sp = split(masks, seed); X = masks.astype(float); names = np.asarray(eng.names).astype(str)
    res, rf, w, pa = fit_eval(X, y, D, I, "geo", list(names), {"split": sp, "M": M, "N": N, "target_sd": float(y.std()), "visits_per_unit": {"min": int(masks.sum(0).min()), "max": int(masks.sum(0).max())},
                                                              "group_sizes": {"min": int(np.min(eng.n)), "max": int(np.max(eng.n))}}, seed)
    res["coef_scale_note"] = "coefficient ~ (n_g/n) x mean per-row change under fixed-support mean target; NOT multiplied by n"
    pd.DataFrame({"unit": names, "coef": rf.coef_, "n_rows": np.asarray(eng.n)}).to_csv(OUT / f"{CITY}_s{seed}_geo_coef.csv", index=False)
    np.savez_compressed(OUT / f"{CITY}_s{seed}_geo_arrays.npz", masks=masks, y=y, D=D, w=w, pred=pa, part=rp)
    return res

if __name__ == "__main__":
    CITY, seed = sys.argv[1], int(sys.argv[2]); CITY = CITY + (f"_N{N}" if N != 4000 else ""); which = sys.argv[3:] or ["feature", "geo"]
    import os
    data, model, frame = ga.setup(sys.argv[1])
    if os.environ.get("KGROUPS"):
        import geosmile_eval as ev
        K = int(os.environ["KGROUPS"]); frame = frame.copy()
        frame["geo_group"] = ev.kmeans_spatial_groups(data.X, data.spatial_columns, K, 42); CITY = f"{CITY}_k{K}"
    eng = ppr.Engine(ga.explainer(data, model, frame), "random", 50)
    for b in which:
        t0 = time.time()
        r = feature_branch(eng, data, seed, np.random.default_rng(seed)) if b == "feature" else geo_branch(eng, seed, None)
        r["minutes"] = (time.time() - t0) / 60
        (OUT / f"{CITY}_s{seed}_{b}_results.json").write_text(json.dumps(r, indent=1, default=float))
        log(f"{CITY} {b} s{seed} done: test wR2 {r['fidelity']['test']['wR2']:.4f}")
