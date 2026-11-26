import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import numpy as np, json, sys
from sklearn.linear_model import Ridge
def wr2(y,yh,w):
    w=np.clip(w,1e-12,None); return 1-np.sum(w*(y-yh)**2)/np.sum(w*(y-np.average(y,weights=w))**2)
city,seed=sys.argv[1],sys.argv[2]
a=np.load(f"{_paths.OUT}/{city}_s{seed}_geo_arrays.npz"); X=a["masks"].astype(float); y=a["y"]; D=a["D"]
u,g=np.unique(a["masks"],axis=0,return_inverse=True); g=g.ravel(); out=[]
for ss in range(100):
    p=np.random.default_rng(ss).permutation(len(u)); A,B=int(.6*len(u)),int(.8*len(u)); part=np.empty(len(u),int); part[p[:A]],part[p[A:B]],part[p[B:]]=0,1,2
    rp=part[g]; tr,te=np.flatnonzero(rp==0),np.flatnonzero(rp==2); sg=np.median(D[tr]); w=np.exp(-D**2/sg**2)
    r=Ridge(alpha=1).fit(X[tr],y[tr],sample_weight=w[tr]); out.append((wr2(y[te],r.predict(X[te]),w[te]),ss))
v=np.array([o[0] for o in out]); print("split seeds 0-99: mean %.3f sd %.3f min %.3f median %.3f max %.3f (best split seed %d)"%(v.mean(),v.std(),v.min(),np.median(v),v.max(),max(out)[1]))
json.dump({"test_wR2_by_split_seed":v.tolist()},open(f"{_paths.OUT}/{city}_s{seed}_geo_resplit.json","w"))
