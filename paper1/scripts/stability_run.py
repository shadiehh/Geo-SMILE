"""Boundary hold-out stability, SMILE-aligned estimand (config/protocol_amendment3_stability.json). usage: stability_run.py <city> [branches: feature geo] [directions...]"""
import sys, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path[:0] = [r"D:\GEO SMILE CODE\paper1_smile_rebuild\scripts"]
import core_run as cr   # sets paths, imports ga/ppr
import geo_operator_adequacy as ga, per_player_response as ppr
import geosmile_eval as ev
from city_data import load_city
from models import fit_black_box
from geosmile_stability import holdout_size, boundary_cluster
R = Path(r"D:\GEO SMILE CODE\paper1_smile_rebuild"); OUT = R / "out"; CS = Path(r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle")
city = sys.argv[1]; args = sys.argv[2:]; branches = [a for a in args if a in ("feature", "geo")] or ["feature", "geo"]; dirs = [a for a in args if a not in ("feature", "geo")] or ["north", "south", "east", "west"]
data = load_city(city); G = 160 if city == "chicago" else data.n_geo_groups; SEED = 42
pub = pd.read_csv(CS / "outputs" / city / "stability_boundary_holdout.csv", dtype={"anchor_unit": str}); pub = pub[pub["anchor_policy"] == "unimportant"].set_index("direction")
coords = data.X[data.spatial_columns].to_numpy(float); uid = data.unit_id.astype(str).reset_index(drop=True); size = holdout_size(len(data.X), G)
path = OUT / f"stability_{city}.json"; done = json.load(open(path)) if path.exists() else {}
def mk(frame, y, model, baseline=None):
    d = SimpleNamespace(X=frame, y=y, players=data.players, spatial_columns=data.spatial_columns)
    return ppr.Engine(ga.explainer(d, model, frame, baseline=baseline), "random", 50), d
def topj(a, b, k): A, B = set(a[:k]), set(b[:k]); return len(A & B) / len(A | B)
for dr in dirs:
    if dr in done and all(b in done[dr] for b in branches): continue
    t0 = time.time(); anchor = int(np.flatnonzero(uid.to_numpy() == pub.loc[dr, "anchor_unit"])[0])
    held = boundary_cluster(coords, dr, size, anchor=anchor); keep = np.setdiff1d(np.arange(len(data.X)), held)
    Xk, yk = data.X.iloc[keep].reset_index(drop=True), data.y.iloc[keep].reset_index(drop=True); Xh, yh = data.X.iloc[held].reset_index(drop=True), data.y.iloc[held].reset_index(drop=True)
    model = fit_black_box("xgboost", Xk, yk, SEED); added = f"added_{dr}"
    bf = Xk.assign(geo_group=ev.kmeans_spatial_groups(Xk, data.spatial_columns, G, SEED)); mf = pd.concat([bf, Xh.assign(geo_group=added)], ignore_index=True)
    eb, db = mk(bf, yk, model); em, dm = mk(mf, pd.concat([yk, yh], ignore_index=True), model, baseline=eb.ex.baseline)
    rec = done.get(dr, {"direction": dr, "anchor_unit": pub.loc[dr, "anchor_unit"], "n_heldout": int(len(held)), "n_retained": int(len(keep))})
    for b in branches:
        res = {}
        for run, eng, d in (("base", eb, db), ("mod", em, dm)):
            cr.CITY = f"stab_{city}_{dr}_{run}"
            res[run] = cr.feature_branch(eng, d, SEED, np.random.default_rng(SEED)) if b == "feature" else cr.geo_branch(eng, SEED, None)
        if b == "feature":
            gb, gm = res["base"]["global_coef"], res["mod"]["global_coef"]; ps = list(gb); xb = np.array([gb[p] for p in ps]); xm = np.array([gm[p] for p in ps])
            out = {"spearman": float(spearmanr(xb, xm)[0]), "top3_jaccard_abs": topj(list(np.array(ps)[np.argsort(-np.abs(xb))]), list(np.array(ps)[np.argsort(-np.abs(xm))]), 3)}
        else:
            cb = pd.read_csv(OUT / f"stab_{city}_{dr}_base_s{SEED}_geo_coef.csv", dtype={"unit": str}).set_index("unit")["coef"] * -1
            cm = pd.read_csv(OUT / f"stab_{city}_{dr}_mod_s{SEED}_geo_coef.csv", dtype={"unit": str}).set_index("unit")["coef"] * -1
            sh = cb.index.intersection(cm.index); ob = list(cb.abs().sort_values(ascending=False).index); om = list(cm.abs().sort_values(ascending=False).index)
            sb = list(cb.sort_values(ascending=False).index); sm = list(cm.sort_values(ascending=False).index)
            out = {"spearman_signed_shared": float(spearmanr(cb[sh], cm[sh])[0]), "spearman_abs_shared": float(spearmanr(cb[sh].abs(), cm[sh].abs())[0]),
                   "top20_jaccard_abs": topj(ob, om, 20), "top20_retention_abs": len(set(ob[:20]) & set(om[:20])) / 20, "top20_jaccard_signed": topj(sb, sm, 20),
                   "added_rank_abs": int(om.index(added) + 1), "n_players_mod": len(om), "added_beta_keep": float(cm[added])}
        out["fidelity_test_wR2"] = [res["base"]["fidelity"]["test"]["wR2"], res["mod"]["fidelity"]["test"]["wR2"]]; rec[b] = out
    rec["minutes"] = rec.get("minutes", 0) + (time.time() - t0) / 60; done[dr] = rec; path.write_text(json.dumps(done, indent=1)); cr.log(f"stability {city} {dr}: {json.dumps({b: rec[b] for b in branches})[:300]}")
