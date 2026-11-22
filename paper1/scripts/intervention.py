"""Intervention faithfulness (definitions predeclared in config/protocol_amendment2_design_and_endpoints.json). usage: intervention.py <city> [R]
Geo: relocate k=ceil(10%) of units to random donors (R draws); D(S) = mean over explained rows of f(after)-f(before). Feature: set k=ceil(30%) predictors
to the median; D(S) = mean prediction change. Sets: top-k by |beta|, bottom-k by |beta|, top-k by signed beta_keep, bottom-k by signed beta_keep, 200 random k-sets.
Seed-42 coefficients."""
import sys, json, os
from pathlib import Path
import numpy as np, pandas as pd
R0 = Path(r"D:\GEO SMILE CODE\paper1_smile_rebuild"); OUT = R0 / "out"
city = sys.argv[1]; Rd = int(sys.argv[2]) if len(sys.argv) > 2 else 50; NR = 200; S2 = 0.1
if city == "hull":
    H = Path(r"D:\GEO SMILE CODE\Geo-SMILE\hull")
    sys.path[:0] = [str(H / d) for d in ("core", "experiments", "evaluation", "figures", "legacy")]
    from geo_random_donor_eval import Ctx, fit, setup
    from geosmile_hull_twobranch import SPATIAL_COLUMNS
    panel, cols, spl, hull, names, refs, rules = setup(); ctx = Ctx(fit("xgboost", panel, cols, spl), panel, cols, hull)
    xv = ctx.x; cix = [cols.index(c) for c in SPATIAL_COLUMNS]; pidx = [i for i in range(len(cols)) if i not in cix]; players = [cols[i] for i in pidx]
    rows, cent, predict = ctx.idx, ctx.cent, ctx.predict; med = np.median(xv, axis=0)
    gcoef = -pd.read_csv(OUT / "hull_s42_geo_coef.csv")["coef"].to_numpy(); fcoef = pd.read_csv(OUT / "hull_s42_feature_coef_global.csv", index_col=0)["coef"].to_numpy()
else:
    sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle", r"D:\GEO SMILE CODE\seattle_weighted_rerun_preserved", r"D:\GEO SMILE CODE\Geo-SMILE-GeoShapley-3City\code"]
    import geo_operator_adequacy as ga, per_player_response as ppr
    data, model, frame = ga.setup(city); tag = city; gf = f"{city}_s42_geo_coef.csv"
    if city == "chicago":
        import geosmile_eval as ev
        frame = frame.copy(); frame["geo_group"] = ev.kmeans_spatial_groups(data.X, data.spatial_columns, 160, 42); gf = "chicago_k160_s42_geo_coef.csv"
    eng = ppr.Engine(ga.explainer(data, model, frame), "random", 50)
    xv = eng.xv; cols = eng.cols; cix = list(eng.cix); players = list(data.players); pidx = [cols.index(p) for p in players]
    rows, cent, predict = eng.rows, eng.cent, eng.predict; med = np.array([float(eng.ex.baseline[c]) for c in cols])
    cg = pd.read_csv(OUT / gf, dtype={"unit": str}).set_index("unit")["coef"]; gcoef = -cg.reindex(np.asarray(eng.names).astype(str)).to_numpy()
    fcoef = pd.read_csv(OUT / f"{city}_s42_feature_coef_global.csv", index_col=0)["coef"].to_numpy()
n, d = xv.shape; L = len(rows); rng = np.random.default_rng(2026); base = predict(xv).mean()

def geo_D(sel):
    aff = np.concatenate([rows[g] for g in sel]); owner = np.concatenate([np.full(len(rows[g]), g) for g in sel]); out = []
    for _ in range(Rd):
        p = xv.copy(); dn = {}
        for g in sel:
            dd = rng.integers(L - 1); dn[g] = dd + (dd >= g)
        p[np.ix_(aff, cix)] = cent[np.array([dn[o] for o in owner])]; out.append(p)
    return float(predict(np.vstack(out)).reshape(Rd, n).mean() - base)

def feat_D(sel):
    p = xv.copy()
    for q in sel: p[:, pidx[q]] = med[pidx[q]]
    return float(predict(p).mean() - base)

def run(coef, k, D, nunits):
    a = np.abs(coef); o = np.argsort(-a); s = np.argsort(-coef)
    sets = {"top_abs": o[:k], "bottom_abs": o[-k:], "top_signed": s[:k], "bottom_signed": s[-k:]}
    res = {n_: D(v) for n_, v in sets.items()}
    rnd = np.array([D(rng.choice(nunits, k, replace=False)) for _ in range(NR)]); res["random_mean"] = float(rnd.mean()); res["random_abs_mean"] = float(np.abs(rnd).mean())
    res["random_abs_q95"] = float(np.quantile(np.abs(rnd), .95)); res["random_q025_q975"] = [float(np.quantile(rnd, .025)), float(np.quantile(rnd, .975))]
    res["k"] = int(k); res["magnitude_hyp_top>random>bottom"] = bool(abs(res["top_abs"]) > res["random_abs_mean"] > abs(res["bottom_abs"]))
    res["frac_random_abs_below_top"] = float((np.abs(rnd) < abs(res["top_abs"])).mean())
    res["signed_hyp_top_signed<0_and_bottom_signed>0"] = bool(res["top_signed"] < 0 < res["bottom_signed"])
    return res
out = {"city": city, "R": Rd, "n_random_sets": NR, "baseline_mean_pred": float(base),
       "geo": run(gcoef, int(np.ceil(.1 * L)), geo_D, L), "feature": run(fcoef, int(np.ceil(.3 * len(players))), feat_D, len(players))}
(OUT / f"{city}_intervention.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
