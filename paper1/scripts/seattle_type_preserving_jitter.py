"""Seattle categorical-jitter check: does zeroing the Feature-branch secondary jitter on
Seattle's binary/ordinal predictors (waterfront, view, grade, condition) change the fitted
coefficients, relative to jittering all columns alike?

The RNG consumption sequence is that of core_run.py's feature_branch (same calls to
rng.standard_normal / rng.binomial in the same order), so the N=4000 coalition masks are
identical to the primary run and only the jitter rule on the categorical/ordinal columns
differs.

    py -3.13 seattle_type_preserving_jitter.py
"""
import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.linear_model import Ridge

import geo_operator_adequacy as ga
import per_player_response as ppr

R = _paths.P1
OUT = _paths.OUT
N, M, S2, ALPHA, SEED = 4000, 10, 0.1, 1.0, 42
CATEGORICAL = {"waterfront", "view", "grade", "condition"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def wr2(y, yh, w):
    w = np.clip(w, 1e-12, None)
    return float(1 - np.sum(w * (y - yh) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))


def split(masks, seed):
    uniq, gid = np.unique(masks, axis=0, return_inverse=True); gid = gid.ravel()
    perm = np.random.default_rng(seed).permutation(len(uniq)); a, b = int(.6 * len(uniq)), int(.8 * len(uniq))
    part = np.empty(len(uniq), int); part[perm[:a]], part[perm[a:b]], part[perm[b:]] = 0, 1, 2
    return [np.flatnonzero(part[gid] == k) for k in range(3)]


data, model, frame = ga.setup("seattle")
eng = ppr.Engine(ga.explainer(data, model, frame), "random", 50)
cols, xv = eng.cols, eng.xv
n, d = xv.shape
mu, s = xv.mean(0), xv.std(0)
z = lambda a: (a - mu) / s
med = np.array([float(eng.ex.baseline[c]) for c in cols])
players = list(data.players)
pidx = [cols.index(p) for p in players]
P = len(players)
cix = list(eng.cix)
cat_pos = [i for i, p in enumerate(players) if p in CATEGORICAL]  # positions within pidx/players

rng = np.random.default_rng(SEED)


def noise_full():
    e = np.zeros((M, n, d))
    e[:, :, pidx] = S2 * s[pidx] * rng.standard_normal((M, n, P))
    return e


def noise_type_preserving():
    e = noise_full()
    e[:, :, [pidx[k] for k in cat_pos]] = 0.0
    return e


for label, noise in (("primary (jitter all)", noise_full), ("type-preserving (no jitter on categorical/ordinal)", noise_type_preserving)):
    rng2 = np.random.default_rng(SEED)
    globals()["rng"] = rng2
    ref = xv[None] + noise(); zref = z(ref)
    refc = {c: np.sort(zref[:, :, c].ravel()) for c in pidx}
    masks = rng2.binomial(1, .5, size=(N, P)).astype(np.int8); masks[0, :] = 1
    Yl = np.zeros((N, n)); D = np.zeros(N); t0 = time.time()
    for j in range(N):
        pt = xv.copy()
        for q in range(P):
            if masks[j, q] == 0:
                pt[:, pidx[q]] = med[pidx[q]]
        samp = pt[None] + noise()
        Yl[j] = eng.predict(samp.reshape(-1, d)).reshape(M, n).mean(0)
        zs = z(samp)
        D[j] = sum(wasserstein_distance(refc[c], zs[:, :, c].ravel()) for c in pidx)
        if (j + 1) % 1000 == 0:
            log(f"  {label}: {j + 1}/{N} ({(time.time() - t0) / 60:.1f} min)")
    y = Yl.mean(1)
    I = split(masks, SEED)
    X = masks.astype(float)
    tr, va, te = I
    trva = np.concatenate([tr, va])
    sig = float(np.median(D[tr])); w = np.exp(-(D ** 2) / sig ** 2)
    r = Ridge(alpha=ALPHA).fit(X[tr], y[tr], sample_weight=w[tr])
    test_wr2 = wr2(y[te], r.predict(X[te]), w[te])
    rf = Ridge(alpha=ALPHA).fit(X[trva], y[trva], sample_weight=w[trva])
    coef = pd.Series(rf.coef_, index=players)
    coef.to_csv(OUT / f"seattle_typejitter_{'full' if 'all' in label else 'typepreserving'}_coef.csv")
    print(f"\n== {label} == test weighted R2: {test_wr2:.4f}")
    print(coef.sort_values(key=np.abs, ascending=False).round(5))

full = pd.read_csv(OUT / "seattle_typejitter_full_coef.csv", index_col=0)["0"]
tp = pd.read_csv(OUT / "seattle_typejitter_typepreserving_coef.csv", index_col=0)["0"]
print("\n== Comparison (primary jitter vs type-preserving) ==")
cmp = pd.DataFrame({"jitter_all": full, "type_preserving": tp})
cmp["abs_diff"] = (cmp["jitter_all"] - cmp["type_preserving"]).abs()
cmp["rank_jitter_all"] = cmp["jitter_all"].abs().rank(ascending=False)
cmp["rank_type_preserving"] = cmp["type_preserving"].abs().rank(ascending=False)
print(cmp.round(5))
print("\nSpearman rank correlation (|coef|):",
      cmp["jitter_all"].abs().corr(cmp["type_preserving"].abs(), method="spearman"))
print("Pearson correlation (signed coef):", cmp["jitter_all"].corr(cmp["type_preserving"]))
