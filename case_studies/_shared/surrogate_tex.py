import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import pandas as pd
df = pd.read_csv(str(_paths.TABLES / "surrogate_families.csv"))
order = ["Weighted Ridge (deployed)", "Weighted OLS", "Bayesian ridge", "Linear regression (OLS)", "Ridge (unweighted)"]
cols = [("Hull", "Feature"), ("Hull", "Geo"), ("Seattle", "Feature"), ("Seattle", "Geo"), ("Chicago", "Feature"), ("Chicago", "Geo")]
pv = df.pivot_table(index="surrogate", columns=["case", "branch"], values="test_weighted_R2").reindex(order)[cols]
L = [r"\begin{table}[htbp!]\centering",
     r"\caption{Held-out $R^2$ by linear surrogate model and case (weighted $R^2$ on the held-out coalitions, seed 42, $N=4{,}000$; Chicago Geo uses the 160-group design).}\label{tab:surrogates}",
     r"\begin{tabular}{lrrrrrr}\toprule",
     r"& \multicolumn{2}{c}{Hull} & \multicolumn{2}{c}{Seattle} & \multicolumn{2}{c}{Chicago}\\",
     r"Surrogate & Feature & Geo & Feature & Geo & Feature & Geo\\midrule"]
for n, r in pv.iterrows(): L.append(n + " & " + " & ".join(f"{v:.4f}" for v in r.values) + r"\\")
L[-1] += r"\bottomrule"; L += [r"\end{tabular}\end{table}", r"\FloatBarrier"]
open(str(_paths.TABLES / "surrogate_families.tex"), "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
