"""Hull stability: the expanded-reference ('mod') computation for one of the north, east
or south directions, both branches, with the full per-player coefficient vector written
to disk. The direction is sys.argv[1]; one direction is processed per invocation so that
memory stays bounded.
Writes:
  out/stab_hull_{direction}_mod_s42_feature_coef.csv
  out/stab_hull_{direction}_mod_s42_geo_coef.csv

    py -3.13 hull_stability_coefs_nes.py north
    py -3.13 hull_stability_coefs_nes.py east
    py -3.13 hull_stability_coefs_nes.py south
"""
import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import sys, time
import numpy as np, pandas as pd
import hull_core_run as hc
from hull_core_run import *  # noqa  (setup, fit, Ctx, SPATIAL_COLUMNS, fit_eval, split, N, M, S2, OUT, log)
from eval_by_n_perturb import load_cached_neighbors
from hull_boundary_neighbors import expand_panel
from scipy.stats import wasserstein_distance

SEED = 42
direction = sys.argv[1]
assert direction in ("north", "east", "south"), direction

panel, cols, spl, hull, names, refs, rules = setup()
model = fit("xgboost", panel, cols, spl)
base = Ctx(model, panel, cols, hull)
cix = [cols.index(c) for c in SPATIAL_COLUMNS]
pidx = [i for i in range(len(cols)) if i not in cix]
players = [cols[i] for i in pidx]
P = len(pidx)
x0 = base.x
mu, s = x0.mean(0), x0.std(0)
med = np.median(x0, axis=0)
z = lambda a: (a - mu) / s


def run(ctx, b):
    xv = ctx.x
    n, d = xv.shape
    L = len(ctx.lsoas)
    rng = np.random.default_rng(SEED)
    if b == "feature":
        def noise():
            e = np.zeros((M, n, d))
            e[:, :, pidx] = S2 * s[pidx] * rng.standard_normal((M, n, P))
            return e
        zr = z(xv[None] + noise())
        refc = {c: np.sort(zr[:, :, c].ravel()) for c in pidx}
        masks = rng.binomial(1, .5, size=(N, P)).astype(np.int8)
        masks[0, :] = 1
        y = np.zeros(N)
        D = np.zeros(N)
        t0 = time.time()
        for j in range(N):
            pt = xv.copy()
            for q in range(P):
                if masks[j, q] == 0:
                    pt[:, pidx[q]] = med[pidx[q]]
            sm = pt[None] + noise()
            y[j] = ctx.predict(sm.reshape(-1, d)).mean()
            zs = z(sm)
            D[j] = sum(wasserstein_distance(refc[c], zs[:, :, c].ravel()) for c in pidx)
            if (j + 1) % 1000 == 0:
                log(f"  mod feature {j + 1}/{N} {(time.time() - t0) / 60:.1f} min")
        I, rp, sp = split(masks, SEED)
        res, rf, w, pa = fit_eval(masks.astype(float), y, D, I, "feature", players, {"split": sp}, SEED)
        return dict(zip(players, rf.coef_))
    rg = np.random.default_rng(SEED + 11)
    drng = np.random.default_rng(SEED + 7_000_003)
    crng = np.random.default_rng(SEED + 3)
    refn = np.repeat(xv[None], M, 0).copy()
    refn[:, :, cix] += S2 * s[cix] * rg.standard_normal((M, n, len(cix)))
    ref_c = [np.sort(z(refn)[:, :, c].ravel()) for c in cix]
    masks = np.zeros((N, L), np.int8)
    for j in range(N):
        masks[j, crng.choice(L, size=int(crng.integers(5, 11)), replace=False)] = 1
    y = np.zeros(N)
    D = np.zeros(N)
    t0 = time.time()
    for j, m in enumerate(masks):
        sel = np.flatnonzero(m)
        aff = np.concatenate([ctx.idx[g] for g in sel])
        owner = np.concatenate([np.full(len(ctx.idx[g]), g) for g in sel])
        sm, cz = [], []
        for _ in range(M):
            dn = {}
            for g in sel:
                dd = drng.integers(L - 1)
                dn[g] = dd + (dd >= g)
            p = xv.copy()
            p[np.ix_(aff, cix)] = ctx.cent[np.array([dn[o] for o in owner])]
            p[:, cix] += S2 * s[cix] * drng.standard_normal((n, len(cix)))
            sm.append(p)
            cz.append(z(p)[:, cix])
        y[j] = ctx.predict(np.vstack(sm)).reshape(M, n).mean()
        cz = np.stack(cz)
        D[j] = sum(wasserstein_distance(ref_c[k], cz[:, :, k].ravel()) for k in range(len(cix)))
        if (j + 1) % 1000 == 0:
            log(f"  mod geo {j + 1}/{N} {(time.time() - t0) / 60:.1f} min")
    I, rp, sp = split(masks, SEED)
    res, rf, w, pa = fit_eval(masks.astype(float), y, D, I, "geo", list(ctx.lsoas.astype(str)), {"split": sp}, SEED)
    return pd.Series(-rf.coef_, index=ctx.lsoas.astype(str))  # beta_keep = -beta_relocate


neighbors, extra = load_cached_neighbors()

code = str(neighbors.loc[neighbors["direction"] == direction, "lsoa21cd"].iloc[0])
exp = expand_panel(panel, extra[extra["lsoa21cd"].astype(str) == code])
ctx = Ctx(model, exp, cols, hull, [code])
log(f"{direction} added LSOA: {code}, n_rows_added={len(ctx.idx[-1])}")

t0 = time.time()
feat_mod = run(ctx, "feature")
pd.Series(feat_mod).to_csv(f"{OUT}/stab_hull_{direction}_mod_s42_feature_coef.csv", header=["coef"])
log(f"{direction} mod feature done {(time.time() - t0) / 60:.1f} min")

t0 = time.time()
geo_mod = run(ctx, "geo")
geo_mod.to_csv(f"{OUT}/stab_hull_{direction}_mod_s42_geo_coef.csv", header=["coef"])
log(f"{direction} mod geo done {(time.time() - t0) / 60:.1f} min")

print("DONE", direction, code)
