"""Five-seed consistency of the coefficients (seeds 42, 7, 123, 2024, 31415) for Chicago and Hull.

Per branch: pairwise Spearman/Pearson of the coefficient vectors, top-k Jaccard (by |coef| and by signed
coef), across-seed standard deviation (mean and maximum over players) and sign agreement. Writes
tables/consistency_5seeds.csv.

    py -3.13 consistency.py
"""
import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import numpy as np, pandas as pd, json, itertools
from scipy.stats import spearmanr
S=[42,7,123,2024,31415]; rows=[]
def jac(a,b,k):
    A=set(np.argsort(-a)[:k]); B=set(np.argsort(-b)[:k]); return len(A&B)/len(A|B)
def summ(city,branch,mats,kfrac):
    V=np.array(mats); k=max(1,int(np.ceil(kfrac*V.shape[1]))); pr=list(itertools.combinations(range(len(S)),2))
    sp=[spearmanr(V[i],V[j])[0] for i,j in pr]; pe=[np.corrcoef(V[i],V[j])[0,1] for i,j in pr]
    ja=[jac(np.abs(V[i]),np.abs(V[j]),k) for i,j in pr]; js=[jac(V[i],V[j],k) for i,j in pr]
    sd=V.std(0,ddof=1); rows.append(dict(city=city,branch=branch,n_players=V.shape[1],seeds=len(S),spearman_mean=np.mean(sp),spearman_min=np.min(sp),pearson_mean=np.mean(pe),
        topk=k,jaccard_abs_mean=np.mean(ja),jaccard_signed_top_mean=np.mean(js),mean_sd_across_seeds=sd.mean(),max_sd=sd.max(),sd_over_coef_range=sd.mean()/(V.mean(0).max()-V.mean(0).min()),
        sign_agreement_all_seeds=float(np.mean(np.all(np.sign(V)==np.sign(V[0]),axis=0)))))
for city,fp,gp in (("chicago","chicago_s{}_feature","chicago_k160_s{}_geo"),("hull","hull_s{}_feature","hull_s{}_geo")):
    summ(city,"feature_global",[pd.read_csv(f"{_paths.OUT}/{fp.format(s)}_coef_global.csv",index_col=0)["coef"].to_numpy() for s in S],0.3)
    summ(city,"geo_keep_orientation",[-pd.read_csv(f"{_paths.OUT}/{gp.format(s)}_coef.csv")["coef"].to_numpy() for s in S],0.1)
    # local Feature coefficients: mean over predictors of the cross-seed row-level Pearson correlation
    loc = [pd.read_csv(f"{_paths.OUT}/{fp.format(s)}_coef_local.csv", index_col=0 if city == "chicago" else None).to_numpy() for s in S]
    pr = list(itertools.combinations(range(len(S)), 2))
    r = [np.mean([np.corrcoef(loc[i][:, k], loc[j][:, k])[0, 1] for k in range(loc[0].shape[1])]) for i, j in pr]
    rows.append(dict(city=city, branch="feature_local_row_level", n_players=loc[0].shape[1], seeds=len(S), pearson_mean=float(np.mean(r)), spearman_min=float(np.min(r))))
df=pd.DataFrame(rows); df.to_csv(str(_paths.TABLES / "consistency_5seeds.csv"),index=False); print(df.round(3).to_string())
