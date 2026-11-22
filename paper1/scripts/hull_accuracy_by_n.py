"""ATT-accuracy-by-N sweep (SMILE-aligned estimand), reusing the cached N=10,000 seed-42
coalition arrays (masks/y/D) so each smaller N is a cheap Ridge refit on a prefix slice --
no new model evaluations. Mirrors hull_accuracy.py's reference sets and metric definitions
exactly, just applied at each N instead of only at the N=4,000 coefficient CSVs.
"""
import sys
sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\hull\%s" % d for d in ("core", "experiments", "evaluation", "figures", "legacy")]
import numpy as np, pandas as pd, json
from sklearn.linear_model import Ridge
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score
from geo_random_donor_eval import setup

R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"
GRID = [1000, 2000, 3000, 4000, 5000, 7500, 10000]

panel, cols, spl, hull, names, refs, rules = setup()
ref_geo = set(refs["map1"]) & set(hull)
fm = pd.read_csv(r"D:\GEO SMILE CODE\Geo-SMILE\hull\outputs\geosmile_hull_expert_alignment_merged_feature.csv")
ref_feat = set(fm.loc[fm["expert_top10_reference"] == 1, "feature"].astype(str))

cix_names = None  # feature branch players = all 30 predictor columns used in hull_core_run (cols minus spatial)

def refit_coef(npz_path, N, seed=42):
    a = np.load(npz_path)
    m, y, D = a["masks"][:N].astype(float), a["y"][:N], a["D"][:N]
    u, g = np.unique(m, axis=0, return_inverse=True); g = g.ravel()
    p = np.random.default_rng(seed).permutation(len(u))
    nb, nc = int(.6 * len(u)), int(.8 * len(u))
    part = np.empty(len(u), int); part[p[:nb]], part[p[nb:nc]], part[p[nc:]] = 0, 1, 2
    rp = part[g]
    trval = np.flatnonzero(rp != 2)
    sg = np.median(D[np.flatnonzero(rp == 0)])
    w = np.exp(-D ** 2 / sg ** 2)
    r = Ridge(alpha=1).fit(m[trval], y[trval], sample_weight=w[trval])
    return r.coef_

def feat_metrics(coef_abs_series):
    c = coef_abs_series
    n, k = len(c), 10
    top = set(c.sort_values(ascending=False).head(k).index)
    tp = len(top & ref_feat); tn = n - len(top | ref_feat)
    lab = np.array([int(i in ref_feat) for i in c.index])
    return {"n": n, "k": k, "Intersection": tp, "Accuracy": tp / k,
            "ATT AUROC": roc_auc_score(lab, c.to_numpy()), "p_hypergeom": float(hypergeom.sf(tp - 1, n, len(ref_feat), k))}

def geo_metrics(coef_abs_series):
    c = coef_abs_series
    n, k = len(c), 20
    top = set(c.sort_values(ascending=False).head(k).index)
    tp = len(top & ref_geo); tn = n - len(top | ref_geo)
    lab = np.array([int(i in ref_geo) for i in c.index])
    return {"n": n, "k": k, "Intersection": tp, "Accuracy": tp / k,
            "ATT AUROC": roc_auc_score(lab, c.to_numpy()), "p_hypergeom": float(hypergeom.sf(tp - 1, n, len(ref_geo), k))}

# players, in the SAME column order as hull_core_run.py's `players` list for feature branch
from geosmile_hull_twobranch import SPATIAL_COLUMNS
pidx = [i for i in range(len(cols)) if cols[i] not in SPATIAL_COLUMNS]
players = [cols[i] for i in pidx]

lsoas = None
rows = {"Feature": {}, "Geo": {}}
for N in GRID:
    fc = refit_coef(f"{R}/out/hull_N10000_s42_feature_arrays.npz", N)
    fser = pd.Series(np.abs(fc), index=players)
    rows["Feature"][N] = feat_metrics(fser)

    gc = refit_coef(f"{R}/out/hull_N10000_s42_geo_arrays.npz", N)
    if lsoas is None:
        # LSOA order: same as ctx.lsoas in hull_core_run -- recover from existing N=4000 geo coef csv index
        lsoas = pd.read_csv(f"{R}/out/hull_s42_geo_coef.csv", dtype={"unit": str})["unit"].astype(str).to_numpy()
    gser = pd.Series(np.abs(gc), index=lsoas)
    rows["Geo"][N] = geo_metrics(gser)

out = {br: {str(N): rows[br][N] for N in GRID} for br in rows}
json.dump(out, open(f"{R}/out/hull_accuracy_by_n.json", "w"), indent=1)
for br in rows:
    print(br, {N: (rows[br][N]["Intersection"], round(rows[br][N]["Accuracy"], 4)) for N in GRID})
