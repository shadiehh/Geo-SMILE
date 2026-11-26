"""Perturbation-budget sweep on a fixed split. One 60/20/20 split is fixed from the
branch's saved pool; surrogates are refitted on a growing prefix of the training rows
(in the order the pool was drawn) and scored on the fixed validation partition
throughout. Budgets: 1,000 to 10,000 coalitions.

usage: py -3.13 budget_sweep_validation.py
"""
import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge

OUT = _paths.OUT

BREAKPOINTS = {
    ("seattle", "feature"): [16, 35, 55, 74, 94, 113, 133, 153],
    ("chicago", "feature"): [18, 59, 100, 141, 182, 223, 264, 306],
    ("seattle", "geo"): [200, 514, 829, 1143, 1457, 1771, 2086, 2400],
    ("chicago", "geo"): [1590, 1705, 1821, 1937, 2052, 2168, 2284, 2400],
}
FILES = {
    ("seattle", "feature"): "seattle_s42_feature_arrays.npz",
    ("chicago", "feature"): "chicago_s42_feature_arrays.npz",
    ("seattle", "geo"): "seattle_s42_geo_arrays.npz",
    ("chicago", "geo"): "chicago_k160_s42_geo_arrays.npz",
}


def wr2(y, yh, w):
    w = np.clip(w, 1e-12, None)
    return float(1 - np.sum(w * (y - yh) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))


def sweep(city, branch):
    a = np.load(OUT / FILES[(city, branch)])
    masks, y, w, part = a["masks"].astype(float), a["y"], a["w"], a["part"]
    tr_all = np.flatnonzero(part == 0)
    va = np.flatnonzero(part == 1)
    results = []
    for n in BREAKPOINTS[(city, branch)]:
        tr = tr_all[:n]
        r = Ridge(alpha=1.0).fit(masks[tr], y[tr], sample_weight=w[tr])
        results.append(wr2(y[va], r.predict(masks[va]), w[va]))
    return results


if __name__ == "__main__":
    for key in (("seattle", "feature"), ("chicago", "feature"), ("seattle", "geo"), ("chicago", "geo")):
        vals = sweep(*key)
        print(key, ["%.4f" % v for v in vals])
