import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.linear_model import Ridge
O = _paths.OUT; GRID = [1000, 2000, 3000, 4000, 5000, 7500, 10000]
def wr2(y, yh, w):
    w = np.clip(w, 1e-12, None); return float(1 - np.sum(w * (y - yh) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))
def at(masks, y, D, N, seed=42):
    m, y, D = masks[:N], y[:N], D[:N]; u, g = np.unique(m, axis=0, return_inverse=True); g = g.ravel()
    p = np.random.default_rng(seed).permutation(len(u)); a, b = int(.6 * len(u)), int(.8 * len(u)); part = np.empty(len(u), int); part[p[:a]], part[p[a:b]], part[p[b:]] = 0, 1, 2; rp = part[g]
    tr, te = np.flatnonzero(rp == 0), np.flatnonzero(rp == 2); sg = np.median(D[tr]); w = np.exp(-D ** 2 / sg ** 2); X = m.astype(float)
    r = Ridge(alpha=1).fit(X[tr], y[tr], sample_weight=w[tr]); return wr2(y[te], r.predict(X[te]), w[te]), int(len(u))
rows = []
for case, fpre, gpre in (("Hull", "hull_N10000", "hull_N10000"), ("Seattle", "seattle_N10000", "seattle_N10000"), ("Chicago", "chicago_N10000_k160", "chicago_N10000_k160")):
    for br, pre in (("Feature", fpre), ("Geo", gpre)):
        f = O / f"{pre}_s42_{br.lower()}_arrays.npz"
        if not f.exists(): rows.append({"case": case, "branch": br, **{str(n): None for n in GRID}, "status": "output not found"}); continue
        a = np.load(f); r = {str(n): at(a["masks"], a["y"], a["D"], n)[0] for n in GRID}; r["distinct_masks_at_10000"] = at(a["masks"], a["y"], a["D"], 10000)[1]
        rows.append({"case": case, "branch": br, **r, "status": "COMPUTED"})
df = pd.DataFrame(rows); df.to_csv(str(_paths.TABLES / "budget_table.csv"), index=False); print(df.round(3).to_string())
