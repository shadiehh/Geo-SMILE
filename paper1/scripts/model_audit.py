import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import sys, json, hashlib, numpy as np, pandas as pd
from pathlib import Path
import geo_operator_adequacy as ga
from models import black_box_splits
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
rows = []
h = lambda a: hashlib.sha256(np.ascontiguousarray(np.asarray(a, float)).tobytes()).hexdigest()[:16]
for city in ("chicago", "seattle"):
    data, model, frame = ga.setup(city); X, y = data.X, data.y
    Xf,Xv,Xt,yf,yv,yt = black_box_splits(X, y, 42)
    out = {"city": city, "n_rows": len(X), "n_columns": X.shape[1], "players": list(data.players), "n_players": len(data.players), "n_geo_groups": int(frame["geo_group"].nunique()),
           "X_hash": h(X.to_numpy()), "y_hash": h(y), "y_mean": float(np.mean(y)), "y_sd": float(np.std(y)),
           "median_baseline": {c: float(np.median(X[c])) for c in X.columns}}
    pr = np.asarray(model.predict(Xt)).ravel(); yt = np.asarray(yt)
    out.update({"n_fit": len(Xf), "n_val": len(Xv), "n_test": len(Xt), "test_R2": float(r2_score(yt, pr)), "test_MAE": float(mean_absolute_error(yt, pr)), "test_RMSE": float(mean_squared_error(yt, pr) ** .5),
                "all_rows_R2_explained_population": float(r2_score(np.asarray(y), np.asarray(model.predict(X)).ravel()))})
    rows.append(out); print(city, {k: v for k, v in out.items() if k not in ("median_baseline", "players")})
json.dump(rows, open(str(_paths.OUT / "model_audit_chi_sea.json"), "w"), indent=1, default=str)
