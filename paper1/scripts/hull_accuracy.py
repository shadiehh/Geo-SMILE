import sys
sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\hull\%s" % d for d in ("core", "experiments", "evaluation", "figures", "legacy")]
import numpy as np, pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from geo_random_donor_eval import setup
R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"
panel, cols, spl, hull, names, refs, rules = setup(); ref_geo = set(refs["map1"]) & set(hull)
fm = pd.read_csv(r"D:\GEO SMILE CODE\Geo-SMILE\hull\outputs\geosmile_hull_expert_alignment_merged_feature.csv"); ref_feat = set(fm.loc[fm["expert_top10_reference"] == 1, "feature"].astype(str))
def feat(seed):
    c = pd.read_csv(f"{R}/out/hull_s{seed}_feature_coef_global.csv", index_col=0)["coef"].abs(); assert ref_feat <= set(c.index), ref_feat - set(c.index)
    c = c[c.index.isin(set(fm["feature"].astype(str)) | set(c.index))]; n, k = len(c), 10; top = set(c.sort_values(ascending=False).head(k).index); tp = len(top & ref_feat); tn = n - len(top | ref_feat)
    lab = np.array([int(i in ref_feat) for i in c.index]); pred = np.array([int(i in top) for i in c.index])
    return {"n": n, "Reference size": len(ref_feat), "k": k, "Intersection": tp, "Accuracy": tp / k, "Chance accuracy": len(ref_feat) / n, "Lift": (tp / k) / (len(ref_feat) / n),
            "ATT ACC": (tp + tn) / n, "ATT F1": f1_score(lab, pred), "ATT AUROC": roc_auc_score(lab, c.to_numpy()), "Precision@k": tp / k, "Recall@k": tp / len(ref_feat), "Jaccard@k": tp / len(top | ref_feat),
            "p_hypergeom": float(hypergeom.sf(tp - 1, n, len(ref_feat), k))}
def geo(seed):
    c = pd.read_csv(f"{R}/out/hull_s{seed}_geo_coef.csv", dtype={"unit": str}).set_index("unit")["coef"].abs(); n, k = len(c), 20; top = set(c.sort_values(ascending=False).head(k).index); tp = len(top & ref_geo); tn = n - len(top | ref_geo)
    lab = np.array([int(i in ref_geo) for i in c.index])
    return {"n": n, "Reference size": len(ref_geo), "k": k, "Intersection": tp, "Accuracy": tp / k, "Chance accuracy": len(ref_geo) / n, "Lift": (tp / k) / (len(ref_geo) / n),
            "ATT ACC": (tp + tn) / n, "ATT F1": 2 * tp / (len(ref_geo) + k), "ATT AUROC": roc_auc_score(lab, c.to_numpy()), "Precision@k": tp / k, "Recall@k": tp / len(ref_geo), "Jaccard@k": tp / len(top | ref_geo),
            "p_hypergeom": float(hypergeom.sf(tp - 1, n, len(ref_geo), k))}
S = [42, 7, 123, 2024, 31415]; F = {s: feat(s) for s in S}; G = {s: geo(s) for s in S}
t = pd.DataFrame({"Feature": F[42], "Geo": G[42]}); t.to_csv(f"{R}/tables/hull_accuracy_primary.csv")
rb = pd.DataFrame({f"Feature_s{s}": F[s] for s in S} | {f"Geo_s{s}": G[s] for s in S}); rb.to_csv(f"{R}/tables/hull_accuracy_5seeds.csv")
print(t.to_string()); print(); print("5-seed intersection Feature", [F[s]["Intersection"] for s in S], "Geo", [G[s]["Intersection"] for s in S]); print("AUROC Feature", [round(F[s]["ATT AUROC"], 3) for s in S], "Geo", [round(G[s]["ATT AUROC"], 3) for s in S])
print("ref feat", sorted(ref_feat))
fmt = lambda v, d: f"{v:.{d}f}"
rows = [("$n$", "n", 0), ("Reference size", "Reference size", 0), ("$k$", "k", 0), ("Intersection", "Intersection", 0), ("Accuracy", "Accuracy", 4), ("Chance accuracy", "Chance accuracy", 4), ("Lift", "Lift", 2), ("ATT ACC", "ATT ACC", 4), ("ATT F1", "ATT F1", 4), ("ATT AUROC", "ATT AUROC", 4), ("Precision@$k$", "Precision@k", 4), ("Recall@$k$", "Recall@k", 4), ("Jaccard@$k$", "Jaccard@k", 4)]
L = [r"\begin{table}[H]", r"\centering", r"\caption{Primary ATT accuracy at the final $N=4{,}000$ design (SMILE-aligned estimand, seed 42). Feature: top 10 predictors by $|\beta|$ against the 10-predictor reference. Geo: top 20 LSOAs by $|\beta|$ against the 58 LSOAs in the expert-highlighted regions.}", r"\label{tab:hull_att_accuracy_primary}", r"\small", r"\begin{tabular}{lcc}", r"\toprule", r"Metric & Feature & Geo \\", r"\midrule"]
for lab_, key, d in rows: L.append(f"{lab_} & {fmt(F[42][key], d)} & {fmt(G[42][key], d)} " + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]; open(f"{R}/tables/hull_accuracy_primary.tex", "w", encoding="utf-8").write("\n".join(L))
