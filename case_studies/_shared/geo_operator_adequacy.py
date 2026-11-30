"""Geo-operator adequacy test for Seattle and Chicago (median-point Geo branch).

Thresholds, fixed before running:
  reference robustness  Spearman >= 0.8 between the median-point Geo ranking and the ranking under
                        EVERY alternative reference point;
  displacement bias     |Spearman(Geo coefficient, distance from player centroid to median point)| <= 0.2.
A city keeps the median point only if it meets both; otherwise its Geo branch is rerun with random
donors (each masked unit's rows moved to the centroid of a random other unit; mean response over K
draws), with K chosen by the Hull rule (smallest K in 5/10/20/50 with fidelity and 5-seed rank
consistency within 0.005 of the best K and Spearman >= 0.99 with K = 50).

Everything else is the published pipeline (geosmile_pipeline.run_data): city_data.load_city,
the XGBoost black box (models.fit_black_box, seed 42), Seattle's 100 KMeans groups and Chicago's 795
tracts, N = 4,000, seed 42, the package's coalition sizes, W1 response on masked rows and kernel-
weighted Ridge surrogate; Geo players ranked by the signed coefficient (the package's ``score``).
The median-point run is first checked against outputs/<city>/geo/global_importance.csv.

  1. Reference robustness: masked coordinates moved instead to the four (25th/75th percentile x,
     25th/75th percentile y) combinations of the row coordinates, each snapped to the nearest player
     centroid; Spearman and top-20 overlap with the median-point ranking.
  2. Displacement bias: Spearman of each player's Geo coefficient with the distance from its centroid
     to the median point.
  3. Reference neutrality: the model's prediction for the typical observation (column medians, i.e.
     the masking baseline, located at the median point) and its percentile among player-level mean
     predictions.

Writes outputs/geo_operator_adequacy/ (nothing existing is overwritten). Not causal.
    python geo_operator_adequacy.py [--city seattle chicago]
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore, spearmanr, wasserstein_distance

import geosmile_eval as ev
from city_data import load_city
from geosmile import GeoSMILE
from geosmile.enums import Branch
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation
from geosmile.perturbation.spatial import selection_bounds
from models import fit_black_box

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "outputs" / "geo_operator_adequacy"
SEED, N, N_GROUPS, TOP = 42, 4000, 100, 20
RHO_MIN, DISP_MAX = 0.8, 0.2
K_GRID, K_SEEDS = (5, 10, 20, 50), tuple(range(100, 105))
HULL = {"reference_rho_range": "0.25-0.53", "displacement_rho_median_point": 0.22, "displacement_rho_random_donor": -0.01}


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def setup(city: str):
    data = load_city(city)
    model = fit_black_box("xgboost", data.X, data.y, SEED)
    n_groups = data.n_geo_groups
    if n_groups is None:
        frame = data.X.assign(geo_group=data.unit_id.astype(str).to_numpy())
    else:
        frame = data.X.assign(geo_group=ev.kmeans_spatial_groups(data.X, data.spatial_columns, n_groups, SEED))
    return data, model, frame


def explainer(data, model, frame, baseline=None) -> GeoSMILE:
    return GeoSMILE(X=frame, y=data.y, feature_columns=data.players, spatial_columns=data.spatial_columns,
                    model=model, spatial_unit_id="geo_group", seed=SEED, baseline=baseline)


def ranking(result) -> pd.Series:
    imp = result.importance
    return imp.set_index("player")["score"].astype(float)


def top(s: pd.Series, k: int = TOP) -> set:
    return set(s.sort_values(ascending=False).head(k).index)


def donor_pool(ex: GeoSMILE, centroids: np.ndarray, k: int, seed: int):
    """Random-donor Geo branch on the package's coalitions; surrogate fit by the package."""
    gx = ex.explainer
    ctx = ex.context
    units = ctx.units
    bounds = selection_bounds(units.n_players, None, None, gx.config.geo_selection_fraction, gx.config.geo_selection_floor)
    pert = SpatialCoalitionPerturbation(units, ctx.spatial_columns, ctx.baseline, bounds)
    masks = pert.generate(N, np.random.default_rng(seed))
    drng = np.random.default_rng(seed + 7_000_003)
    X = ctx.model_input
    cols = list(X.columns)
    cix = [cols.index(c) for c in ctx.spatial_columns]
    xv = X.to_numpy(float)
    r2p = units.row_to_player
    L = units.n_players
    responses = np.zeros(N)
    for j, mask in enumerate(masks):
        sel = np.flatnonzero(mask)
        rows = np.flatnonzero(np.isin(r2p, sel))
        base = xv[rows]
        owner = r2p[rows]
        blocks = []
        for _ in range(k):
            donor = {}
            for s in sel:
                d = drng.integers(L - 1)
                donor[s] = d + (d >= s)
            p = base.copy()
            p[:, cix] = centroids[[donor[o] for o in owner]]
            blocks.append(p)
        pred = np.asarray(gx.model.predict(pd.DataFrame(np.vstack(blocks), columns=cols)), float).reshape(k, len(rows))
        responses[j] = float(np.mean([wasserstein_distance(ctx.predictions[rows], pred[i]) for i in range(k)]))
    return gx._fit(ctx, Branch.GEO, masks, responses, units.names, N, seed, None)


def run_city(city: str) -> dict:
    out = DEST / city
    out.mkdir(parents=True, exist_ok=True)
    data, model, frame = setup(city)
    sc = data.spatial_columns
    t0 = time.time()
    base_ex = explainer(data, model, frame)
    base = base_ex.explain_geo_branch(N, seed=SEED)
    med_rank = ranking(base)
    published = pd.read_csv(ROOT / "outputs" / city / "geo" / "global_importance.csv", dtype={"player": str}).set_index("player")["score"]
    repro = float(spearmanr(med_rank.loc[published.index], published)[0])
    log(f"{city}: median-point Geo reproduced, Spearman with published = {repro:.4f} ({(time.time() - t0) / 60:.1f} min)")
    base.importance.to_csv(out / "geo_median_point.csv", index=False)

    units = base_ex.context.units
    rows_xy = base_ex.context.model_input[sc].to_numpy(float)
    names = units.names
    cent = np.vstack([rows_xy[units.row_to_player == i].mean(axis=0) for i in range(units.n_players)])
    cent_df = pd.DataFrame(cent, index=names, columns=sc)
    median_pt = base_ex.baseline[sc].to_numpy(float)

    # 1. reference robustness
    q = {p: np.percentile(rows_xy, p, axis=0) for p in (25, 75)}
    refs = []
    for px in (25, 75):
        for py in (25, 75):
            target = np.array([q[px][0], q[py][1]])
            nearest = int(np.argmin(np.hypot(*(cent - target).T)))
            bl = base_ex.baseline.copy()
            bl[sc] = cent[nearest]
            alt = ranking(explainer(data, model, frame, baseline=bl).explain_geo_branch(N, seed=SEED))
            rho = float(spearmanr(alt.loc[med_rank.index], med_rank)[0])
            refs.append({"reference": f"x P{px}, y P{py}", "snapped_to_player": names[nearest],
                         **{f"target_{c}": float(v) for c, v in zip(sc, target)},
                         **{f"point_{c}": float(v) for c, v in zip(sc, cent[nearest])},
                         "distance_from_median_point": float(np.hypot(*(cent[nearest] - median_pt))),
                         "spearman_with_median_point": rho, "top20_overlap": len(top(alt) & top(med_rank))})
            alt.rename("score").to_csv(out / f"geo_reference_x{px}_y{py}.csv")
            log(f"  reference x P{px}, y P{py} -> {names[nearest]}: rho = {rho:.3f}, top-20 overlap {refs[-1]['top20_overlap']}")
    refs = pd.DataFrame(refs)
    refs.to_csv(out / "reference_robustness.csv", index=False)

    # 2. displacement bias
    dist = pd.Series(np.hypot(*(cent - median_pt).T), index=names)
    disp = float(spearmanr(med_rank.loc[names], dist)[0])
    disp_abs = float(spearmanr(med_rank.loc[names].abs(), dist)[0])

    # 3. reference neutrality
    typical = base_ex.baseline[base_ex.context.model_input.columns].to_frame().T.astype(float)
    pred_typ = float(np.asarray(model.predict(typical), float)[0])
    player_mean = pd.Series(base_ex.context.predictions).groupby(units.row_to_player).mean()
    pct = float(percentileofscore(player_mean.to_numpy(), pred_typ))

    min_rho = float(refs["spearman_with_median_point"].min())
    passes = {"reference_robustness": bool(min_rho >= RHO_MIN), "displacement": bool(abs(disp) <= DISP_MAX)}
    res = {"city": city, "players": units.n_players, "reproduction_spearman_with_published": repro,
           "median_point": dict(zip(sc, map(float, median_pt))),
           "reference_robustness": {"min_spearman": min_rho, "max_spearman": float(refs["spearman_with_median_point"].max()),
                                    "threshold": RHO_MIN, "pass": passes["reference_robustness"]},
           "displacement": {"spearman_signed": disp, "spearman_abs_coefficient": disp_abs, "threshold": DISP_MAX,
                            "pass": passes["displacement"]},
           "neutrality": {"prediction_typical_at_median_point": pred_typ, "percentile_among_player_means": pct,
                          "player_mean_prediction_median": float(player_mean.median()),
                          "player_mean_prediction_range": [float(player_mean.min()), float(player_mean.max())]},
           "decision": "keep median point" if all(passes.values()) else "rerun with random donors",
           "geo_fidelity_median_point": base.fidelity}
    (out / "adequacy.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    log(f"{city}: min reference rho {min_rho:.3f}, displacement rho {disp:.3f}, neutrality percentile {pct:.1f} -> {res['decision']}")

    if res["decision"] == "rerun with random donors":
        res["random_donor"] = random_donor(city, out, base_ex, cent, med_rank, dist)
        (out / "adequacy.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    return res


def random_donor(city, out, ex, cent, med_rank, dist) -> dict:
    rows, coefs = [], {}
    for k in K_GRID:
        t0 = time.time()
        r = donor_pool(ex, cent, k, SEED)
        runs = [ranking(donor_pool(ex, cent, k, s)) for s in K_SEEDS]
        mat = pd.concat(runs, axis=1)
        rho = [spearmanr(mat.iloc[:, a], mat.iloc[:, b])[0] for a, b in combinations(range(len(runs)), 2)]
        coefs[k] = ranking(r)
        rows.append({"K": k, "fidelity_R2": r.fidelity["R2"], "consistency_rank_rho": float(np.mean(rho)),
                     "minutes": (time.time() - t0) / 60})
        log(f"  {city} random donor K={k}: R2={r.fidelity['R2']:.4f} consistency rho={rows[-1]['consistency_rank_rho']:.3f} "
            f"({rows[-1]['minutes']:.1f} min)")
        if k == max(K_GRID):
            r.importance.to_csv(out / "geo_random_donor_K50.csv", index=False)
            fid50 = r.fidelity
    t = pd.DataFrame(rows)
    t["rho_with_K50"] = [float(spearmanr(coefs[k].loc[coefs[50].index], coefs[50])[0]) for k in t["K"]]
    ok = t[(t.fidelity_R2 >= t.fidelity_R2.max() - 0.005) & (t.consistency_rank_rho >= t.consistency_rank_rho.max() - 0.005)
           & (t.rho_with_K50 >= 0.99)]
    k_star = int(ok["K"].min()) if len(ok) else int(max(K_GRID))
    t["chosen"] = t["K"] == k_star
    t.to_csv(out / "random_donor_k_selection.csv", index=False)
    chosen = coefs[k_star]
    pd.DataFrame({"player": chosen.index, "score": chosen.values}).sort_values("score", ascending=False).to_csv(
        out / f"geo_random_donor_K{k_star}_ranking.csv", index=False)
    return {"chosen_K": k_star, "k_table": t.to_dict("records"),
            "spearman_with_median_point": float(spearmanr(chosen.loc[med_rank.index], med_rank)[0]),
            "top20_overlap_with_median_point": len(top(chosen) & top(med_rank)),
            "displacement_spearman": float(spearmanr(chosen.loc[dist.index], dist)[0]),
            "fidelity_K50": fid50}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", nargs="+", default=["seattle", "chicago"])
    a = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    results = {c: run_city(c) for c in a.city}
    rows = [{"city": "Hull (existing)", "min_reference_rho": "0.25 (range 0.25-0.53)", "displacement_rho": "0.22 median point / -0.01 random donor",
             "neutrality_percentile": "", "decision": "random donor adopted"}]
    for c, r in results.items():
        rows.append({"city": c.capitalize(), "min_reference_rho": round(r["reference_robustness"]["min_spearman"], 3),
                     "displacement_rho": round(r["displacement"]["spearman_signed"], 3),
                     "neutrality_percentile": round(r["neutrality"]["percentile_among_player_means"], 1),
                     "decision": r["decision"] + (f" (K = {r['random_donor']['chosen_K']})" if "random_donor" in r else "")})
    pd.DataFrame(rows).to_csv(DEST / "summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
