"""Hull stability: one REAL neighbouring LSOA (cached north/east/south/west neighbours outside Hull) is added to the explained set, black box fixed,
baseline medians / standardisation fixed from the baseline run (paper1/config/protocol.json, stability). usage: hull_stability.py [feature geo]"""
import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wasserstein_distance
import hull_core_run as hc
from hull_core_run import *  # noqa
from eval_by_n_perturb import load_cached_neighbors
from hull_boundary_neighbors import expand_panel
branches = [a for a in sys.argv[1:] if a in ("feature", "geo")] or ["feature", "geo"]; SEED = 42; DIRS = ("north", "east", "south", "west")
panel, cols, spl, hull, names, refs, rules = setup(); model = fit("xgboost", panel, cols, spl); base = Ctx(model, panel, cols, hull)
cix = [cols.index(c) for c in SPATIAL_COLUMNS]; pidx = [i for i in range(len(cols)) if i not in cix]; players = [cols[i] for i in pidx]; P = len(pidx)
x0 = base.x; mu, s = x0.mean(0), x0.std(0); med = np.median(x0, axis=0)          # FIXED from the baseline explained set
z = lambda a: (a - mu) / s
def run(ctx, b, tag):
    xv = ctx.x; n, d = xv.shape; L = len(ctx.lsoas); rng = np.random.default_rng(SEED)
    if b == "feature":
        def noise():
            e = np.zeros((M, n, d)); e[:, :, pidx] = S2 * s[pidx] * rng.standard_normal((M, n, P)); return e
        zr = z(xv[None] + noise()); refc = {c: np.sort(zr[:, :, c].ravel()) for c in pidx}
        masks = rng.binomial(1, .5, size=(N, P)).astype(np.int8); masks[0, :] = 1; y = np.zeros(N); D = np.zeros(N)
        for j in range(N):
            pt = xv.copy()
            for q in range(P):
                if masks[j, q] == 0: pt[:, pidx[q]] = med[pidx[q]]
            sm = pt[None] + noise(); y[j] = ctx.predict(sm.reshape(-1, d)).mean(); zs = z(sm)
            D[j] = sum(wasserstein_distance(refc[c], zs[:, :, c].ravel()) for c in pidx)
        I, rp, sp = split(masks, SEED); res, rf, w, pa = fit_eval(masks.astype(float), y, D, I, "feature", players, {"split": sp}, SEED); return res, dict(zip(players, rf.coef_))
    rg = np.random.default_rng(SEED + 11); drng = np.random.default_rng(SEED + 7_000_003); crng = np.random.default_rng(SEED + 3)
    refn = np.repeat(xv[None], M, 0).copy(); refn[:, :, cix] += S2 * s[cix] * rg.standard_normal((M, n, len(cix))); ref_c = [np.sort(z(refn)[:, :, c].ravel()) for c in cix]
    masks = np.zeros((N, L), np.int8)
    for j in range(N): masks[j, crng.choice(L, size=int(crng.integers(5, 11)), replace=False)] = 1
    y = np.zeros(N); D = np.zeros(N)
    for j, m in enumerate(masks):
        sel = np.flatnonzero(m); aff = np.concatenate([ctx.idx[g] for g in sel]); owner = np.concatenate([np.full(len(ctx.idx[g]), g) for g in sel]); sm, cz = [], []
        for _ in range(M):
            dn = {}
            for g in sel:
                dd = drng.integers(L - 1); dn[g] = dd + (dd >= g)
            p = xv.copy(); p[np.ix_(aff, cix)] = ctx.cent[np.array([dn[o] for o in owner])]; p[:, cix] += S2 * s[cix] * drng.standard_normal((n, len(cix))); sm.append(p); cz.append(z(p)[:, cix])
        y[j] = ctx.predict(np.vstack(sm)).reshape(M, n).mean(); cz = np.stack(cz); D[j] = sum(wasserstein_distance(ref_c[k], cz[:, :, k].ravel()) for k in range(len(cix)))
    I, rp, sp = split(masks, SEED); res, rf, w, pa = fit_eval(masks.astype(float), y, D, I, "geo", list(ctx.lsoas.astype(str)), {"split": sp}, SEED); return res, pd.Series(-rf.coef_, index=ctx.lsoas.astype(str))
def topj(a, b, k): A, B = set(a[:k]), set(b[:k]); return len(A & B) / len(A | B)
neighbors, extra = load_cached_neighbors(); path = OUT / "stability_hull.json"; done = json.load(open(path)) if path.exists() else {}
base_res = {}
for b in branches:
    t0 = time.time(); base_res[b] = run(base, b, "base"); log(f"hull base {b} done {(time.time()-t0)/60:.1f} min")
for dr in DIRS:
    code = str(neighbors.loc[neighbors["direction"] == dr, "lsoa21cd"].iloc[0]); exp = expand_panel(panel, extra[extra["lsoa21cd"].astype(str) == code])
    ctx = Ctx(model, exp, cols, hull, [code]); rec = done.get(dr, {"direction": dr, "added_lsoa": code, "n_rows_added": int(len(ctx.idx[-1]))})
    for b in branches:
        res, coef = run(ctx, b, dr); rb, cb = base_res[b]
        if b == "feature":
            ps = list(cb); xb = np.array([cb[p] for p in ps]); xm = np.array([coef[p] for p in ps])
            out = {"spearman": float(spearmanr(xb, xm)[0]), "top3_jaccard_abs": topj(list(np.array(ps)[np.argsort(-np.abs(xb))]), list(np.array(ps)[np.argsort(-np.abs(xm))]), 3)}
        else:
            sh = cb.index.intersection(coef.index); ob = list(cb.abs().sort_values(ascending=False).index); om = list(coef.abs().sort_values(ascending=False).index)
            sb = list(cb.sort_values(ascending=False).index); sm_ = list(coef.sort_values(ascending=False).index)
            out = {"spearman_signed_shared": float(spearmanr(cb[sh], coef[sh])[0]), "spearman_abs_shared": float(spearmanr(cb[sh].abs(), coef[sh].abs())[0]),
                   "top20_jaccard_abs": topj(ob, om, 20), "top20_retention_abs": len(set(ob[:20]) & set(om[:20])) / 20, "top20_jaccard_signed": topj(sb, sm_, 20),
                   "added_rank_abs": int(om.index(code) + 1), "n_players_mod": len(om), "added_beta_keep": float(coef[code])}
        out["fidelity_test_wR2"] = [rb["fidelity"]["test"]["wR2"], res["fidelity"]["test"]["wR2"]]; rec[b] = out
    done[dr] = rec; path.write_text(json.dumps(done, indent=1)); log(f"hull stability {dr}: {json.dumps(rec)[:300]}")
