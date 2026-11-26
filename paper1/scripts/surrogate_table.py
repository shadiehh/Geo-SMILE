import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, LinearRegression, BayesianRidge
O = str(_paths.OUT) + "/"
def wr2(y, yh, w):
    w = np.clip(w, 1e-12, None); return float(1 - np.sum(w * (y - yh) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))
def r2(y, yh): return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
src = {("Hull", "Feature"): "hull_s42_feature", ("Hull", "Geo"): "hull_s42_geo", ("Seattle", "Feature"): "seattle_s42_feature", ("Seattle", "Geo"): "seattle_s42_geo",
       ("Chicago", "Feature"): "chicago_s42_feature", ("Chicago", "Geo"): "chicago_k160_s42_geo"}
models = [("Weighted Ridge (deployed)", lambda: Ridge(alpha=1), True), ("Weighted OLS", lambda: LinearRegression(), True), ("Bayesian ridge", lambda: BayesianRidge(), True),
          ("Linear regression (OLS)", lambda: LinearRegression(), False), ("Ridge (unweighted)", lambda: Ridge(alpha=1), False)]
rows = []
for (case, br), f in src.items():
    a = np.load(O + f + "_arrays.npz"); X, y, w, part = a["masks"].astype(float), a["y"], a["w"], a["part"]; tr, te = part == 0, part == 2
    for name, mk, weighted in models:
        m = mk().fit(X[tr], y[tr], sample_weight=w[tr] if weighted else None); p = m.predict(X[te])
        rows.append({"case": case, "branch": br, "surrogate": name, "test_weighted_R2": wr2(y[te], p, w[te]), "test_plain_R2": r2(y[te], p)})
df = pd.DataFrame(rows); df.to_csv(str(_paths.TABLES / "surrogate_families.csv"), index=False)
pv = df.pivot_table(index="surrogate", columns=["case", "branch"], values="test_weighted_R2").reindex([m[0] for m in models])[[("Hull", "Feature"), ("Hull", "Geo"), ("Seattle", "Feature"), ("Seattle", "Geo"), ("Chicago", "Feature"), ("Chicago", "Geo")]]
print(pv.round(4).to_string())
tex = ["\begin{table}[htbp!]\centering",
 "\caption{Held-out $R^2$ by linear surrogate model and case (weighted $R^2$ on the held-out coalitions, seed 42, $N=4{,}000$; Chicago Geo uses the 160-group design).}\label{tab:surrogates}",
 "\begin{tabular}{lrrrrrr}\toprule", "& \multicolumn{2}{c}{Hull} & \multicolumn{2}{c}{Seattle} & \multicolumn{2}{c}{Chicago}\\\\", "Surrogate & Feature & Geo & Feature & Geo & Feature & Geo\\\midrule"]
for n, r in pv.iterrows(): tex.append(n + " & " + " & ".join(f"{v:.4f}" for v in r.values) + "\\\\")
tex[-1] += "\bottomrule"; tex += ["\end{tabular}\end{table}", "\FloatBarrier"]
open(str(_paths.TABLES / "surrogate_families.tex"), "w", encoding="utf-8").write("\n".join(tex)); print("\n".join(tex))
