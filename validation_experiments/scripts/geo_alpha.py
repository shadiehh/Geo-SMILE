import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import numpy as np, json, sys
from sklearn.linear_model import Ridge
def wr2(y,yh,w):
    w=np.clip(w,1e-12,None); return float(1-np.sum(w*(y-yh)**2)/np.sum(w*(y-np.average(y,weights=w))**2))
city,seed=sys.argv[1],int(sys.argv[2])
a=np.load(f"{_paths.OUT}/{city}_s{seed}_geo_arrays.npz"); X=a["masks"].astype(float); y=a["y"]; D=a["D"]; rp=a["part"]
tr,va,te=[np.flatnonzero(rp==k) for k in range(3)]; sg=np.median(D[tr]); w=np.exp(-D**2/sg**2); rows={}
for al in (1,10,100,1000):
    r=Ridge(alpha=al).fit(X[tr],y[tr],sample_weight=w[tr]); rows[al]={k:wr2(y[i],r.predict(X[i]),w[i]) for k,i in (("train",tr),("validation",va))}
best=max(rows,key=lambda k:(rows[k]["validation"],-k)); r=Ridge(alpha=best).fit(X[tr],y[tr],sample_weight=w[tr])
tv=np.concatenate([tr,va]); rf=Ridge(alpha=best).fit(X[tv],y[tv],sample_weight=w[tv])
res={"seed":seed,"grid":rows,"selected_alpha":best,"test_wR2":wr2(y[te],r.predict(X[te]),w[te]),"coef_sd":float(rf.coef_.std()),"coef_range":[float(rf.coef_.min()),float(rf.coef_.max())]}
json.dump(res,open(f"{_paths.OUT}/{city}_s{seed}_geo_alpha_selected.json","w"),indent=1); print(json.dumps(res))
