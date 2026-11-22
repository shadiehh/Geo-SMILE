"""Intervention-impact-by-N sweep (SMILE-aligned estimand), Hull. Reuses intervention.py's
model/geo_D/feat_D machinery but re-derives top/bottom coefficients at each N via a cheap Ridge
refit on the cached N=10,000 coalition arrays (same trick as budget_table.py / hull_accuracy_by_n.py).
The 200 random comparison sets are evaluated ONCE (they don't depend on N's own ranking) and reused
at every N -- only the 2 top/bottom forward-model evaluations are repeated per N.
"""
import sys, json
sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\hull\%s" % d for d in ("core", "experiments", "evaluation", "figures", "legacy")]
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from geo_random_donor_eval import Ctx, fit, setup
from geosmile_hull_twobranch import SPATIAL_COLUMNS

R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"; OUT = R + "/out"
GRID = [1000, 2000, 3000, 4000, 5000, 7500, 10000]
Rd, NR, S2 = 50, 200, 0.1

panel, cols, spl, hull, names, refs, rules = setup()
ctx = Ctx(fit("xgboost", panel, cols, spl), panel, cols, hull)
xv = ctx.x; cix = [cols.index(c) for c in SPATIAL_COLUMNS]; pidx = [i for i in range(len(cols)) if i not in cix]
players = [cols[i] for i in pidx]; rows, cent, predict = ctx.idx, ctx.cent, ctx.predict
med = np.median(xv, axis=0); n, d = xv.shape; L = len(rows)
rng = np.random.default_rng(2026); base = predict(xv).mean()

def refit_coef(npz_path, N, seed=42):
    a = np.load(npz_path)
    m, y, D = a["masks"][:N].astype(float), a["y"][:N], a["D"][:N]
    u, g = np.unique(m, axis=0, return_inverse=True); g = g.ravel()
    p = np.random.default_rng(seed).permutation(len(u))
    nb, nc = int(.6 * len(u)), int(.8 * len(u))
    part = np.empty(len(u), int); part[p[:nb]], part[p[nb:nc]], part[p[nc:]] = 0, 1, 2
    rp = part[g]; trval = np.flatnonzero(rp != 2); sg = np.median(D[np.flatnonzero(rp == 0)])
    w = np.exp(-D ** 2 / sg ** 2)
    return Ridge(alpha=1).fit(m[trval], y[trval], sample_weight=w[trval]).coef_

def geo_D(sel):
    aff = np.concatenate([rows[g] for g in sel]); owner = np.concatenate([np.full(len(rows[g]), g) for g in sel]); out = []
    for _ in range(Rd):
        p = xv.copy(); dn = {}
        for g in sel:
            dd = rng.integers(L - 1); dn[g] = dd + (dd >= g)
        p[np.ix_(aff, cix)] = cent[np.array([dn[o] for o in owner])]; out.append(p)
    return float(predict(np.vstack(out)).reshape(Rd, n).mean() - base)

def feat_D(sel):
    p = xv.copy()
    for q in sel: p[:, pidx[q]] = med[pidx[q]]
    return float(predict(p).mean() - base)

# Random comparison sets: computed ONCE, independent of N's own coefficient ranking.
L_feat_k = int(np.ceil(.3 * len(players))); L_geo_k = int(np.ceil(.1 * L))
rnd_feat = np.array([feat_D(rng.choice(len(players), L_feat_k, replace=False)) for _ in range(NR)])
rnd_geo = np.array([geo_D(rng.choice(L, L_geo_k, replace=False)) for _ in range(NR)])
print("random sets done: feature k=", L_feat_k, "geo k=", L_geo_k)

out = {"k_feature": L_feat_k, "k_geo": L_geo_k, "random_abs_mean_feature": float(np.abs(rnd_feat).mean()),
       "random_abs_mean_geo": float(np.abs(rnd_geo).mean()), "by_n": {}}
for N in GRID:
    fc = refit_coef(f"{OUT}/hull_N10000_s42_feature_arrays.npz", N)
    o = np.argsort(-np.abs(fc)); top_f, bot_f = o[:L_feat_k], o[-L_feat_k:]
    top_feat_D = feat_D(top_f); bot_feat_D = feat_D(bot_f)

    gc = -refit_coef(f"{OUT}/hull_N10000_s42_geo_arrays.npz", N)  # beta_keep = -beta_relocate
    oa = np.argsort(-np.abs(gc)); top_g, bot_g = oa[:L_geo_k], oa[-L_geo_k:]
    top_geo_D = geo_D(top_g); bot_geo_D = geo_D(bot_g)

    out["by_n"][N] = {
        "feature": {"top_abs": top_feat_D, "bottom_abs": bot_feat_D},
        "geo": {"top_abs": top_geo_D, "bottom_abs": bot_geo_D},
    }
    print(N, "feature top/bottom:", round(top_feat_D, 4), round(bot_feat_D, 4),
          "geo top/bottom:", round(top_geo_D, 4), round(bot_geo_D, 4))

json.dump(out, open(f"{OUT}/hull_intervention_by_n.json", "w"), indent=1)
print("saved hull_intervention_by_n.json")
