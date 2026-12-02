"""Fidelity / consistency / stability for the Hull 10-player (spatial_gain9) model, both branches.

The comparison arm (run_comparison_arm.py) reports only FIDELITY for each branch of this model.
This fills in the other two methodology criteria so the 10-player comparison model carries the same
trio the 30-predictor methodology model does (hull_methodology_arm.py), and the paper can say the
operator holds on the very model used for the GeoShapley comparison, not only on the larger one.

SAME MODEL, SAME SCALE. Refit XGBoost count:poisson on the 9 spatial_gain9 features + 2 BNG
coordinates; responses on model.predict (counts). This is the second Hull black box, not the
30-predictor one -- see project note; both must be labelled.

GEO BRANCH (168 LSOA players, random donor K=50, N=4,000). Computed by reusing
`hull_methodology_arm.Ctx2` verbatim, so fidelity/consistency/stability are produced by the exact
code that reproduced the published 0.9296 / 0.9045 on the 30-predictor model -- only the model and
its feature columns differ. Consistency = mean pairwise rank Spearman and mean per-LSOA SD over
seeds 100-104. Stability = add one REAL external LSOA per cardinal direction, model unchanged
(Hull's gentler no-refit protocol), top-20 Jaccard and Spearman of the 168-LSOA ranking.

FEATURE BRANCH (coordinate-included: 9 features + 1 joint location player, median-point baseline,
all 1,024 coalitions enumerated -- no sampling, so "N sweep" does not apply to this branch). The
branch's native players are only 10, so top-20 of 10 is trivially the whole set; instead -- per the
user's choice -- consistency and stability are measured on the PER-LSOA LOCAL coefficients: for
each player the per-observation local Ridge coefficient is averaged to one value per LSOA (168),
giving the same granularity as the Geo branch. Each metric is computed per player over those 168
LSOA values and then averaged across the 10 players. The joint location player is reported on its
own line as well, since it is the spatial quantity of interest.

Stability for the feature branch keeps the model AND the train-median baseline fixed (no refit,
Hull protocol); the external LSOA only enlarges the explained set.

Reads only; writes outputs/spatial_gain9/trio_both_branches.json and .csv. Not causal.
Run SOLO -- this machine has 3.8 GB RAM and concurrent jobs OOM (see project note).

    py -3.13 eval_hull_10player_trio.py
"""
from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]  # geosmile_vs_geoshapley/
REPO_ROOT = PKG.parent
HULL_CORE = REPO_ROOT / "case_studies" / "hull" / "core"  # reused from the root repository
HULL_PANEL = HERE / "reference_data" / "hull_lsoa_month_panel_with_covariates.csv"
OUT = PKG / "outputs" / "spatial_gain9"
SEED, N, K = 42, 4000, 50
CONS = tuple(range(100, 105))
DIRS = ("north", "east", "south", "west")

sys.path.insert(0, str(HERE))  # hull_methodology_arm.py is colocated here
sys.path.insert(0, str(HULL_CORE))
# marm imports set up the Geo-SMILE/hull path and give Ctx2 (the random-donor engine with both the
# pooled and per-player response); its main() is guarded so nothing runs on import.
import hull_methodology_arm as marm  # noqa: E402
from eval_by_n_perturb import load_cached_neighbors  # noqa: E402
from hull_boundary_neighbors import expand_panel  # noqa: E402
from geosmile_hull_twobranch import (  # noqa: E402
    SPATIAL_COLUMNS, apply_kernel, make_model, metrics, temporal_split,
)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_panel() -> pd.DataFrame:
    panel = pd.read_csv(HULL_PANEL)
    panel["month"] = pd.to_datetime(panel["month"])
    return panel.sort_values(["month", "lsoa21cd"]).reset_index(drop=True)


def refit(panel, players):
    cols = players + SPATIAL_COLUMNS
    y = "target_next_month_crime"
    tr, va, te = temporal_split(panel)
    model = make_model(SEED)
    model.fit(panel.loc[tr, cols], panel.loc[tr, y],
              eval_set=[(panel.loc[va, cols], panel.loc[va, y])], verbose=False)
    m = metrics(panel.loc[te, y], model.predict(panel.loc[te, cols]))
    return model, cols, (tr, va, te), m


def series(coef: pd.DataFrame) -> pd.Series:
    return coef.set_index("lsoa21cd")["geo_coefficient"]


def top(s: pd.Series, k: int = 20) -> set:
    return set(s.sort_values(ascending=False).head(k).index)


def pair_consistency(mat: pd.DataFrame) -> dict:
    """Mean pairwise rank Spearman and mean per-row SD over the seed columns -- marm's definition."""
    rr = [spearmanr(mat.iloc[:, a], mat.iloc[:, b])[0] for a, b in combinations(range(mat.shape[1]), 2)]
    return {"rank_spearman_mean": float(np.mean(rr)), "mean_sd": float(mat.std(axis=1, ddof=1).mean())}


# ---------------------------------------------------------------------------
# Geo branch -- reuse Ctx2 exactly as the methodology arm does
# ---------------------------------------------------------------------------

def geo_trio(model, panel, cols, hull, neighbors, extra) -> dict:
    base = marm.Ctx2(model, panel, cols, hull).pool2(N, SEED, K)
    log(f"  geo fidelity: pooled R2={base['pooled']['fidelity']['R2']:.4f} "
        f"per-player R2={base['per_player']['fidelity']['R2']:.4f}")

    cons = {"pooled": [], "per_player": []}
    for s in CONS:
        r = marm.Ctx2(model, panel, cols, hull).pool2(N, s, K)
        for n in cons:
            cons[n].append(series(r[n]["coef"]))
        log(f"    geo consistency seed {s} done")

    stab = {"pooled": {}, "per_player": {}}
    for d in DIRS:
        code = str(neighbors.loc[neighbors["direction"] == d, "lsoa21cd"].iloc[0])
        exp = expand_panel(panel, extra[extra["lsoa21cd"].astype(str) == code])
        r = marm.Ctx2(model, exp, cols, hull, [code]).pool2(N, SEED, K)
        for n in stab:
            b, m = series(base[n]["coef"]), series(r[n]["coef"])
            ranked = m.sort_values(ascending=False)
            stab[n][d] = {"jaccard": len(top(b) & top(m)) / len(top(b) | top(m)),
                          "spearman": float(spearmanr(b, m.loc[b.index])[0]),
                          "added_rank": int(ranked.index.get_loc(code) + 1)}
        log(f"    geo stability {d}: per-player J={stab['per_player'][d]['jaccard']:.3f} "
            f"rho={stab['per_player'][d]['spearman']:.4f}")

    out = {}
    for n in ("pooled", "per_player"):
        mat = pd.concat(cons[n], axis=1)
        out[n] = {
            "fidelity_R2": float(base[n]["fidelity"]["R2"]),
            "consistency": pair_consistency(mat),
            "stability": {**stab[n],
                          "jaccard_mean": float(np.mean([stab[n][d]["jaccard"] for d in DIRS])),
                          "spearman_mean": float(np.mean([stab[n][d]["spearman"] for d in DIRS]))},
        }
    return out


# ---------------------------------------------------------------------------
# Feature branch -- coordinate-included, per-LSOA local coefficients
# ---------------------------------------------------------------------------

def feature_branch(model, panel, cols, players, baseline, test_mask, seed):
    """Exhaustive 1,024-coalition coordinate-included branch; returns per-LSOA local coef per player.

    Identical masking/kernel path to run_comparison_arm.coordinate_included_branch, parameterised by
    seed (the only randomness is the coalition train/val/test split and the per-row local Ridge,
    both seed-driven) and by test_mask (so the external-LSOA stability rows can be added).
    """
    all_players = players + ["location"]
    frame = panel.loc[test_mask, cols].reset_index(drop=True)
    n_obs, P = len(frame), len(all_players)
    masks = np.array([[(i >> j) & 1 for j in range(P)] for i in range(2 ** P)], dtype=np.int8)
    base_vec = baseline[cols].to_numpy(float)
    col_of = {c: i for i, c in enumerate(cols)}
    spatial_idx = [col_of[c] for c in SPATIAL_COLUMNS]
    x = frame.to_numpy(float)

    original = np.asarray(model.predict(frame), float)
    responses = np.zeros(len(masks))
    local_y = np.zeros((len(masks), n_obs), dtype=np.float32)
    for i, mask in enumerate(masks):
        p = x.copy()
        for j, player in enumerate(all_players):
            if mask[j]:
                continue
            if player == "location":
                p[:, spatial_idx] = base_vec[spatial_idx]
            else:
                p[:, col_of[player]] = base_vec[col_of[player]]
        pred = np.asarray(model.predict(pd.DataFrame(p, columns=cols)), float)
        local_y[i] = pred - original
        responses[i] = wasserstein_distance(original, pred)

    d = 1.0 - masks.mean(axis=1)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(masks))
    a, b = int(.6 * len(order)), int(.8 * len(order))
    tr, va, te = order[:a], order[a:b], order[b:]
    sigma = max(float(np.median(d[tr])), 1 / P)
    sc = {kk: r2_score(responses[va], Ridge(alpha=1.0).fit(
        masks[tr], responses[tr], sample_weight=apply_kernel(d[tr], kk, sigma)).predict(masks[va]))
        for kk in ("rbf", "laplace", "inverse")}
    best = max(sc, key=sc.get)
    glob = Ridge(alpha=1.0).fit(masks[order[:b]], responses[order[:b]],
                                sample_weight=apply_kernel(d[order[:b]], best, sigma))
    test_r2 = float(r2_score(responses[te], glob.predict(masks[te])))

    w = np.clip(apply_kernel(d[tr], best, sigma), 1e-8, None)
    local = np.zeros((n_obs, P), dtype=np.float32)
    for i in range(n_obs):
        local[i] = Ridge(alpha=1.0).fit(masks[tr], local_y[tr, i], sample_weight=w).coef_
    lf = pd.DataFrame(local, columns=all_players)
    lf["lsoa21cd"] = panel.loc[test_mask, "lsoa21cd"].astype(str).to_numpy()
    per_lsoa = {p: lf.groupby("lsoa21cd")[p].mean() for p in all_players}
    return per_lsoa, test_r2, best


def feature_trio(model, panel, cols, players, baseline, splits, neighbors, extra) -> dict:
    all_players = players + ["location"]
    _, _, te = splits
    base, base_r2, best = feature_branch(model, panel, cols, players, baseline, te, SEED)
    log(f"  feature fidelity: surrogate test R2={base_r2:.4f} (kernel={best})")

    # consistency: recompute per seed, per player rank rho over the 168 per-LSOA values
    per_seed = {}
    for s in CONS:
        per_seed[s], _, _ = feature_branch(model, panel, cols, players, baseline, te, s)
        log(f"    feature consistency seed {s} done")
    cons_player = {}
    for p in all_players:
        mat = pd.concat([per_seed[s][p] for s in CONS], axis=1)
        cons_player[p] = pair_consistency(mat)

    # stability: add one external LSOA per direction, model + baseline fixed, recompute
    stab_player = {p: {} for p in all_players}
    for dname in DIRS:
        code = str(neighbors.loc[neighbors["direction"] == dname, "lsoa21cd"].iloc[0])
        exp = expand_panel(panel, extra[extra["lsoa21cd"].astype(str) == code])
        _, _, te_exp = temporal_split(exp)
        mod, _, _ = feature_branch(model, exp, cols, players, baseline, te_exp, SEED)
        for p in all_players:
            bsers, msers = base[p], mod[p]
            shared = bsers.index.intersection(msers.index)
            stab_player[p][dname] = {
                "jaccard": len(top(bsers) & top(msers)) / len(top(bsers) | top(msers)),
                "spearman": float(spearmanr(bsers.loc[shared], msers.loc[shared])[0]),
            }
        log(f"    feature stability {dname} done (added {code})")

    def avg(d_player, field, sub=None):
        vals = [(d_player[p][field] if sub is None else d_player[p][field][sub]) for p in all_players]
        return float(np.mean(vals))

    def avg_dir(field):
        return float(np.mean([np.mean([stab_player[p][dn][field] for dn in DIRS]) for p in all_players]))

    out = {
        "fidelity_R2": base_r2,
        "n_coalitions": int(2 ** len(all_players)), "enumeration": "exhaustive",
        "consistency": {
            "rank_spearman_mean_over_players": avg(cons_player, "rank_spearman_mean"),
            "mean_sd_over_players": avg(cons_player, "mean_sd"),
            "location_player": cons_player["location"],
        },
        "stability": {
            "jaccard_mean_over_players": avg_dir("jaccard"),
            "spearman_mean_over_players": avg_dir("spearman"),
            "location_player": {
                "jaccard_mean": float(np.mean([stab_player["location"][dn]["jaccard"] for dn in DIRS])),
                "spearman_mean": float(np.mean([stab_player["location"][dn]["spearman"] for dn in DIRS])),
            },
        },
        "per_player_consistency": cons_player,
        "per_player_stability": {p: stab_player[p] for p in all_players},
    }
    return out


def main() -> None:
    t0 = time.time()
    players = json.loads((OUT.parent / "player_selection_spatial_gain9.json").read_text(
        encoding="utf-8"))["chosen"]
    panel = load_panel()
    model, cols, splits, m = refit(panel, players)
    baseline = panel.loc[splits[0], cols].median()
    hull = sorted(panel["lsoa21cd"].astype(str).unique())
    neighbors, extra = load_cached_neighbors()
    log(f"spatial_gain9 refit: test R2={m['r2']:.3f} MAE={m['mae']:.3f}; {len(players)}+1 players")

    geo = geo_trio(model, panel, cols, hull, neighbors, extra)
    feat = feature_trio(model, panel, cols, players, baseline, splits, neighbors, extra)

    res = {"city": "hull", "model": "spatial_gain9 10-player refit", "players": players,
           "model_test_metrics": m, "N": N, "K": K, "seeds": list(CONS), "directions": list(DIRS),
           "geo_branch": geo, "feature_branch": feat,
           "protocol_note": "Geo stability and Feature stability both add one real external LSOA per "
                            "direction with the model unchanged (Hull no-refit protocol); not "
                            "comparable to Chicago/Seattle which refit. Feature branch coalitions are "
                            "exhaustive (1,024), so N=4,000 applies to the Geo branch only.",
           "elapsed_min": (time.time() - t0) / 60}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "trio_both_branches.json").write_text(json.dumps(res, indent=2, default=float),
                                                 encoding="utf-8")

    rows = []
    for n in ("pooled", "per_player"):
        g = geo[n]
        rows.append({"branch": f"geo ({n})", "fidelity_R2": g["fidelity_R2"],
                     "consistency_rho": g["consistency"]["rank_spearman_mean"],
                     "stability_rho": g["stability"]["spearman_mean"],
                     "stability_J": g["stability"]["jaccard_mean"]})
    rows.append({"branch": "feature (per-player avg)", "fidelity_R2": feat["fidelity_R2"],
                 "consistency_rho": feat["consistency"]["rank_spearman_mean_over_players"],
                 "stability_rho": feat["stability"]["spearman_mean_over_players"],
                 "stability_J": feat["stability"]["jaccard_mean_over_players"]})
    rows.append({"branch": "feature (location player)", "fidelity_R2": feat["fidelity_R2"],
                 "consistency_rho": feat["consistency"]["location_player"]["rank_spearman_mean"],
                 "stability_rho": feat["stability"]["location_player"]["spearman_mean"],
                 "stability_J": feat["stability"]["location_player"]["jaccard_mean"]})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "trio_both_branches.csv", index=False)

    print(f"\n{'=' * 92}\nHull 10-player (spatial_gain9): fidelity / consistency / stability, "
          f"both branches\n{'=' * 92}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved to {OUT}")
    log(f"done in {res['elapsed_min']:.1f} min")


if __name__ == "__main__":
    main()
