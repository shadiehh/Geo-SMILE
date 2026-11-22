"""SMILE-aligned core run for HULL (protocol_frozen.json + amendments). usage: py -3.13 hull_core_run.py <seed> [feature geo]
Hull design: 30 published predictors (Feature, Bernoulli(1/2) masks, coordinates excluded), 168 LSOAs (Geo, coalitions of 5-10 LSOAs,
random-donor relocation of all rows of the LSOA, coordinate columns jittered). Explained rows = temporal test split. Response scale = counts
(model.predict, Poisson link inside the model)."""
from __future__ import annotations
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.linear_model import Ridge
R = Path(r"D:\GEO SMILE CODE\paper1_smile_rebuild"); OUT = R / "out"
_HULL = Path(r"D:\GEO SMILE CODE\Geo-SMILE\hull")
sys.path[:0] = [str(_HULL / d) for d in ("core", "experiments", "evaluation", "figures", "legacy")] + [r"D:\GEO SMILE CODE\Geo-SMILE-GeoShapley-3City\code"]
from geo_random_donor_eval import Ctx, fit, setup  # noqa
from geosmile_hull_twobranch import SPATIAL_COLUMNS  # noqa
from geosmile_variants import batched_local_coefficients  # noqa
import os as _os
N, M, S2, ALPHA = int(_os.environ.get("NBUDGET", 4000)), 10, 0.1, 1.0
TAG = "hull" + (f"_N{N}" if N != 4000 else "")
CFG_HASH = hashlib.sha256((R / "config" / "protocol_frozen.json").read_bytes()).hexdigest()
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def wr2(y, yh, w):
    w = np.clip(w, 1e-12, None); return float(1 - np.sum(w * (y - yh) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))
def fidelity(y, yh, w):
    e = y - yh
    return {"wR2": wr2(y, yh, w), "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)), "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "WMAE": float(np.average(np.abs(e), weights=w)), "WRMSE": float(np.sqrt(np.average(e ** 2, weights=w))), "bias": float(e.mean()),
            "resid_q": [float(q) for q in np.quantile(e, [.01, .05, .25, .5, .75, .95, .99])]}
def split(masks, seed):
    uniq, gid = np.unique(masks, axis=0, return_inverse=True); gid = gid.ravel()
    perm = np.random.default_rng(seed).permutation(len(uniq)); a, b = int(.6 * len(uniq)), int(.8 * len(uniq))
    part = np.empty(len(uniq), int); part[perm[:a]], part[perm[a:b]], part[perm[b:]] = 0, 1, 2
    rp = part[gid]; I = [np.flatnonzero(rp == k) for k in range(3)]
    sets = [{tuple(r) for r in masks[i]} for i in I]; ov = [len(sets[0] & sets[1]), len(sets[0] & sets[2]), len(sets[1] & sets[2])]
    assert sum(ov) == 0, ov
    return I, rp, {"distinct_masks": int(len(uniq)), "rows": [len(i) for i in I], "shared_masks": ov}
def fit_eval(X, y, D, I, tag, players, extra, seed):
    tr, va, te = I; trva = np.concatenate([tr, va]); sig = float(np.median(D[tr])); w = np.exp(-(D ** 2) / sig ** 2)
    r = Ridge(alpha=ALPHA).fit(X[tr], y[tr], sample_weight=w[tr]); fid = {k: fidelity(y[i], r.predict(X[i]), w[i]) for k, i in (("train", tr), ("validation", va), ("test", te))}
    rf = Ridge(alpha=ALPHA).fit(X[trva], y[trva], sample_weight=w[trva]); ess = float(w[tr].sum() ** 2 / (w[tr] ** 2).sum())
    Xc = X[trva] - np.average(X[trva], axis=0, weights=w[trva]); sv = np.linalg.svd(np.sqrt(w[trva])[:, None] * Xc, compute_uv=False)
    res = {"tag": tag, "seed": seed, "config_hash": CFG_HASH, "n_players": len(players), "sigma_train_median": sig,
           "D_quantiles": [float(q) for q in np.quantile(D, [0, .05, .25, .5, .75, .95, 1])], "corr_D_vs_mask_fraction": float(np.corrcoef(D, 1 - X.mean(1))[0, 1]),
           "w_quantiles": [float(q) for q in np.quantile(w, [0, .05, .25, .5, .75, .95, 1])], "ESS_train": ess, "n_train": len(tr), "fidelity": fid,
           "design": {"rank": int(np.linalg.matrix_rank(X[trva])), "cond_weighted_centered": float(sv[0] / max(sv[-1], 1e-300)),
                      "max_abs_offdiag_corr": float(np.abs(np.corrcoef(X[trva].T) - np.eye(len(players))).max())},
           "intercept": float(rf.intercept_), "coef_summary": {"min": float(rf.coef_.min()), "max": float(rf.coef_.max()), "sd": float(rf.coef_.std()), "frac_positive": float((rf.coef_ > 0).mean())}, **extra}
    return res, rf, w, rf.predict(X)

def main():
    seed = int(sys.argv[1]); which = sys.argv[2:] or ["feature", "geo"]
    panel, cols, spl, hull, names, refs, rules = setup()
    model = fit("xgboost", panel, cols, spl); ctx = Ctx(model, panel, cols, hull)
    xv = ctx.x; n, d = xv.shape; mu, s = xv.mean(0), xv.std(0); z = lambda a: (a - mu) / s
    cix = [cols.index(c) for c in SPATIAL_COLUMNS]; pidx = [i for i in range(d) if i not in cix]; players = [cols[i] for i in pidx]; P = len(pidx)
    med = np.median(xv, axis=0); L = len(ctx.lsoas)
    meta = {"n_rows_explained": n, "n_lsoas": L, "n_predictors": P, "rows_per_lsoa": [int(min(map(len, ctx.idx))), int(max(map(len, ctx.idx)))]}
    log(f"Hull ctx: {meta}")
    for b in which:
        t0 = time.time(); rng = np.random.default_rng(seed)
        if b == "feature":
            def noise():
                e = np.zeros((M, n, d)); e[:, :, pidx] = S2 * s[pidx] * rng.standard_normal((M, n, P)); return e
            ref = xv[None] + noise(); zr = z(ref); refc = {c: np.sort(zr[:, :, c].ravel()) for c in pidx}
            masks = rng.binomial(1, .5, size=(N, P)).astype(np.int8); masks[0, :] = 1; Yl = np.zeros((N, n)); D = np.zeros(N)
            for j in range(N):
                pt = xv.copy()
                for q in range(P):
                    if masks[j, q] == 0: pt[:, pidx[q]] = med[pidx[q]]
                samp = pt[None] + noise(); assert np.array_equal(samp[:, :, cix], np.broadcast_to(xv[:, cix], (M, n, len(cix))))
                Yl[j] = ctx.predict(samp.reshape(-1, d)).reshape(M, n).mean(0); zs = z(samp)
                D[j] = sum(wasserstein_distance(refc[c], zs[:, :, c].ravel()) for c in pidx)
                if (j + 1) % 1000 == 0: log(f"  hull feature {j+1}/{N} {(time.time()-t0)/60:.1f} min")
            y = Yl.mean(1); I, rp, sp = split(masks, seed); X = masks.astype(float)
            res, rf, w, pa = fit_eval(X, y, D, I, "feature", players, {"split": sp, "M": M, "N": N, "predictors": players, **meta}, seed)
            trva = np.concatenate(I[:2]); cl = batched_local_coefficients(X[trva], w[trva], ALPHA, Yl[trva])
            pd.DataFrame(cl, columns=players).to_csv(OUT / f"{TAG}_s{seed}_feature_coef_local.csv", index=False)
            pd.Series(rf.coef_, index=players).to_csv(OUT / f"{TAG}_s{seed}_feature_coef_global.csv", header=["coef"])
            res["local_coef"] = {p: {"mean": float(cl[:, k].mean()), "sd": float(cl[:, k].std()), "frac_pos": float((cl[:, k] > 0).mean())} for k, p in enumerate(players)}
            res["global_coef"] = dict(zip(players, map(float, rf.coef_)))
            res["reference_mean_check"] = {"mean_pred_unperturbed_row0": float(y[0]), "intercept": res["intercept"], "mean_target": float(y.mean())}
            np.savez_compressed(OUT / f"{TAG}_s{seed}_feature_arrays.npz", masks=masks, y=y, D=D, w=w, pred=pa, part=rp)
        else:
            rg = np.random.default_rng(seed + 11); drng = np.random.default_rng(seed + 7_000_003); crng = np.random.default_rng(seed + 3)
            refn = np.repeat(xv[None], M, 0).copy(); refn[:, :, cix] += S2 * s[cix] * rg.standard_normal((M, n, len(cix)))
            ref_c = [np.sort(z(refn)[:, :, c].ravel()) for c in cix]
            masks = np.zeros((N, L), np.int8)
            for j in range(N): masks[j, crng.choice(L, size=int(crng.integers(5, 11)), replace=False)] = 1
            y = np.zeros(N); D = np.zeros(N)
            for j, m in enumerate(masks):
                sel = np.flatnonzero(m); aff = np.concatenate([ctx.idx[g] for g in sel]); owner = np.concatenate([np.full(len(ctx.idx[g]), g) for g in sel]); sm, cz = [], []
                for _ in range(M):
                    donor = {}
                    for g in sel:
                        dd = drng.integers(L - 1); donor[g] = dd + (dd >= g)
                    p = xv.copy(); p[np.ix_(aff, cix)] = ctx.cent[np.array([donor[o] for o in owner])]
                    p[:, cix] += S2 * s[cix] * drng.standard_normal((n, len(cix))); sm.append(p); cz.append(z(p)[:, cix])
                y[j] = ctx.predict(np.vstack(sm)).reshape(M, n).mean(); cz = np.stack(cz)
                D[j] = sum(wasserstein_distance(ref_c[k], cz[:, :, k].ravel()) for k in range(len(cix)))
                if (j + 1) % 1000 == 0: log(f"  hull geo {j+1}/{N} {(time.time()-t0)/60:.1f} min")
            I, rp, sp = split(masks, seed); X = masks.astype(float); nm = np.asarray(ctx.lsoas).astype(str)
            res, rf, w, pa = fit_eval(X, y, D, I, "geo", list(nm), {"split": sp, "M": M, "N": N, "target_sd": float(y.std()), "coalition_size": [5, 10],
                                      "visits_per_unit": {"min": int(masks.sum(0).min()), "max": int(masks.sum(0).max())}, **meta}, seed)
            res["coef_scale_note"] = "relocation coefficient; keep-orientation = minus; ~ (n_g/n) x mean per-row change (n_g=4)"
            pd.DataFrame({"unit": nm, "coef": rf.coef_, "n_rows": [len(i) for i in ctx.idx]}).to_csv(OUT / f"{TAG}_s{seed}_geo_coef.csv", index=False)
            np.savez_compressed(OUT / f"{TAG}_s{seed}_geo_arrays.npz", masks=masks, y=y, D=D, w=w, pred=pa, part=rp)
        res["minutes"] = (time.time() - t0) / 60
        (OUT / f"{TAG}_s{seed}_{b}_results.json").write_text(json.dumps(res, indent=1, default=float)); log(f"hull {b} s{seed} done: test wR2 {res['fidelity']['test']['wR2']:.4f}")

if __name__ == "__main__":
    main()
