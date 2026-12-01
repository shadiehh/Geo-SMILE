"""Surrogate-family comparison including the non-linear candidates and the
unweighted/unregularised controls, for Seattle and Chicago. The cached coalition arrays
(masks, y, w, part) written by the core run are refitted on the same N=4000 pool, with the
model definitions and hyperparameters of
geosmile.evaluation.surrogate_benchmark.surrogate_comparison and the train(part==0) /
test(part==2) split used for the linear rows of surrogate_table.py.

    py -3.13 surrogate_table_full.py
"""
import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import time
import numpy as np, pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, LinearRegression, PoissonRegressor, Ridge, TweedieRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

O = str(_paths.OUT) + "/"
SEED = 42
ELASTIC_NET_WEAK = 0.01


def wr2(y, yh, w):
    w = np.clip(w, 1e-12, None)
    return float(1 - np.sum(w * (y - yh) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))


def r2(y, yh):
    return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))


def unit_scale(estimator):
    return TransformedTargetRegressor(regressor=estimator, transformer=StandardScaler(with_mean=False), check_inverse=False)


src = {
    ("Seattle", "Feature"): "seattle_s42_feature",
    ("Seattle", "Geo"): "seattle_s42_geo",
    ("Chicago", "Feature"): "chicago_s42_feature",
    ("Chicago", "Geo"): "chicago_k160_s42_geo",
}

# (label, role, factory, weighted) -- role/label/hyperparameters match surrogate_benchmark.py exactly.
models = [
    ("Elastic net (weak)", "candidate", lambda: unit_scale(ElasticNet(alpha=ELASTIC_NET_WEAK, l1_ratio=0.5, max_iter=20000)), True),
    ("Random forest", "candidate", lambda: RandomForestRegressor(n_estimators=300, max_depth=8, random_state=SEED, n_jobs=1), True),
    ("Hist. grad. boosting", "candidate", lambda: HistGradientBoostingRegressor(max_depth=4, random_state=SEED), True),
    ("Kernel ridge (RBF)", "candidate", lambda: KernelRidge(kernel="rbf", alpha=1.0), True),
    ("Tweedie GLM", "candidate", lambda: unit_scale(TweedieRegressor(power=1.5, alpha=0.0, max_iter=20000)), True),
    ("Poisson GLM", "candidate", lambda: unit_scale(PoissonRegressor(alpha=0.0, max_iter=20000)), True),
    ("Unweighted OLS", "control", lambda: LinearRegression(), False),
    ("Shallow tree", "control", lambda: DecisionTreeRegressor(max_depth=3, random_state=SEED), False),
]

rows = []
for (case, br), f in src.items():
    a = np.load(O + f + "_arrays.npz")
    X, y, w, part = a["masks"].astype(float), a["y"], a["w"], a["part"]
    tr, te = part == 0, part == 2
    t0 = time.time()
    for label, role, mk, weighted in models:
        m = mk()
        if weighted:
            m.fit(X[tr], y[tr], sample_weight=w[tr])
        else:
            m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        rows.append({"case": case, "branch": br, "surrogate": label, "role": role,
                     "test_plain_R2": r2(y[te], p), "test_weighted_R2": wr2(y[te], p, w[te])})
    # Ridge alpha=0 is weighted OLS -- already computed in surrogate_families.csv, not refit here.
    print(f"{case} {br}: {time.time() - t0:.1f}s for {len(models)} models")

df = pd.DataFrame(rows)
df.to_csv(str(_paths.TABLES / "surrogate_families_full.csv"), index=False)
pv = df.pivot_table(index="surrogate", columns=["case", "branch"], values="test_weighted_R2").reindex([m[0] for m in models])
print(pv.round(4).to_string())
