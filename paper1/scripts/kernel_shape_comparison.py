"""Kernel-shape comparison (RBF/Gaussian, Laplace, inverse) under the input-marginal
Wasserstein locality distance D, for Seattle and Chicago, both branches. Mirrors
geosmile.surrogate.kernels.apply_kernel (same three formulas, median-training-distance
bandwidth floored at 1/n_players). Weighted Ridge is fitted on the training partition
(part==0) and weighted R^2 is scored on the validation partition (part==1).

    py -3.13 kernel_shape_comparison.py
"""
import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

O = str(_paths.OUT) + "/"
MIN_SIGMA = 1e-12


def apply_kernel(d, kind, sigma):
    sigma = max(float(sigma), MIN_SIGMA)
    if kind == "rbf":
        return np.exp(-((d / sigma) ** 2))
    if kind == "laplace":
        return np.exp(-(d / sigma))
    return 1.0 / (1.0 + d / sigma)


def wr2(y, yh, w):
    w = np.clip(w, 1e-12, None)
    return float(1 - np.sum(w * (y - yh) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))


src = {
    ("Seattle", "Feature"): "seattle_s42_feature",
    ("Seattle", "Geo"): "seattle_s42_geo",
    ("Chicago", "Feature"): "chicago_s42_feature",
    ("Chicago", "Geo"): "chicago_k160_s42_geo",
}
kernels = ["rbf", "laplace", "inverse"]

rows = []
for (case, br), f in src.items():
    a = np.load(O + f + "_arrays.npz")
    X, y, D, part = a["masks"].astype(float), a["y"], a["D"], a["part"]
    tr, va = part == 0, part == 1
    n_players = X.shape[1]
    sigma = max(float(np.median(D[tr])), 1.0 / n_players)
    for k in kernels:
        w = apply_kernel(D, k, sigma)
        m = Ridge(alpha=1.0).fit(X[tr], y[tr], sample_weight=w[tr])
        p = m.predict(X[va])
        rows.append({"case": case, "branch": br, "kernel": k, "sigma": sigma, "val_weighted_R2": wr2(y[va], p, w[va])})

df = pd.DataFrame(rows)
df.to_csv(str(_paths.TABLES / "kernel_shape_comparison.csv"), index=False)
pv = df.pivot_table(index="kernel", columns=["case", "branch"], values="val_weighted_R2").reindex(kernels)
pv = pv[[("Seattle", "Feature"), ("Seattle", "Geo"), ("Chicago", "Feature"), ("Chicago", "Geo")]]
print(pv.round(4).to_string())
print()
print(df[["case", "branch", "sigma"]].drop_duplicates().to_string())
