"""Four-direction boundary stability for the Geo branch: Chicago (159x5 balanced) and Seattle (100).

WHY THIS EXISTS. Stability is the only one of the three criteria that was never used to select
anything -- K=50, per-player aggregation and the coalition bounds were all chosen on fidelity or
consistency -- so it is the criterion that carries independent weight for the mutual-operator
claim. It was measured in Hull only. `per_player_response.stability()` already implements the
protocol for Chicago and Seattle, but it refuses to be useful for Chicago's balanced players:
when `data.n_geo_groups is None` it rebuilds the 795 one-tract players, whose per-player W1 is the
degenerate |a-b| at n=1, i.e. a different estimand from everything else we report.

WHAT MAKES IT BALANCED-AWARE. The original blocker was that holding out a boundary band leaves a
tract count not divisible by five. It dissolves once the hold-out is one PLAYER's worth rather
than one ROW's worth: 795 - 5 = 790 = 158 x 5 exactly. So `--city chicago` holds out five tracts,
re-partitions the retained 790 into 158 balanced groups, and adds the held cluster back as a
single player -- 159 players again, every one of them five tracts, same estimand as the main run.
Seattle needs no such care (holdout_size = mean group size = 166 rows) and runs the stock rule.

WHAT THE NUMBER MEANS, and how it differs from Hull's. Both ask "does the top-20 survive a change
at the boundary", but they cannot be the same operation, and the reason is data, not design:

    Hull            adds a REAL LSOA from outside the study area, model unchanged
    Chicago/Seattle holds out a boundary band, REFITS XGBoost on the remainder, adds it back

Chicago and Seattle have no external units -- the city is the dataset -- so an added player can
only come from a hold-out, and without the refit those rows would still be in the model's training
data and the test would be trivially easy. The consequence is that these two numbers are strictly
HARSHER than Hull's: they carry model-refit variance as well as explainer instability. Hull's
top-20 Jaccard came out at 1.000 in all four directions (the added LSOA never enters the top 20),
so it is at a ceiling and the discriminating quantity there is the Spearman. Report the two
protocols as what they are; do not average them into one "three-city stability" figure.

The baseline is recomputed on the retained rows, not taken from the main pool, so baseline and
modified share one grouping and one masking baseline and the comparison is like-for-like.

    py -3.13 stability_geo_branch.py --city chicago
    py -3.13 stability_geo_branch.py --city seattle
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Reuses the canonical geosmile package and case_studies/_shared/ from the root repository
# (shared chicago/seattle driver code: geo_operator_adequacy, geosmile_stability, geosmile_eval,
# models, per_player_response, city_data) rather than a local copy -- see ../README.md.
REPO_ROOT = Path(__file__).resolve().parents[2]
CANON_SHARED = REPO_ROOT / "case_studies" / "_shared"
# chicago_balanced_per_player.py is specific to this comparison (the balanced 159x5-tract
# partition used only here), not part of the canonical package.
BALANCED = Path(__file__).resolve().parent.parent / "case_studies" / "chicago"
sys.path.insert(0, str(CANON_SHARED))
sys.path.insert(0, str(BALANCED))

import geo_operator_adequacy as ga  # noqa: E402
import geosmile_stability as gs  # noqa: E402
import per_player_response as pp  # noqa: E402
from geosmile import GeoSMILE  # noqa: E402
from geosmile_eval import kmeans_spatial_groups  # noqa: E402
from models import fit_black_box  # noqa: E402

import chicago_balanced_per_player as cb  # noqa: E402  (reuses the published balanced partition)

OUT = Path(__file__).resolve().parents[1] / "outputs"
RESPONSES = ("pooled", "per_player")
DIRS = ("north", "south", "east", "west")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def grouping(city: str, data):
    """(label function, hold-out size, expected player count) for a city.

    The label function is applied to the RETAINED rows in each direction, and to the full frame
    for the main pool, so baseline and modified always share one partition.
    """
    if city == "chicago":
        per = cb.PER_GROUP

        def labels(X: pd.DataFrame) -> np.ndarray:
            coords = X[data.spatial_columns].to_numpy(float)
            if len(coords) % per:
                raise SystemExit(f"{len(coords)} rows is not divisible by {per}; "
                                 "the hold-out must be one player's worth")
            lab, _, _ = cb.balanced_groups(coords, per=per)
            return np.array([f"c{g:03d}" for g in lab])

        return labels, per, len(data.X) // per

    def labels(X: pd.DataFrame) -> np.ndarray:
        return kmeans_spatial_groups(X, data.spatial_columns, data.n_geo_groups, pp.SEED)

    return labels, gs.holdout_size(len(data.X), data.n_geo_groups), data.n_geo_groups


def run_direction(data, direction: str, labels, size: int, operator: str, k: int) -> dict:
    """Hold out one boundary cluster, refit, add it back as one player, compare the rankings."""
    coords = data.X[data.spatial_columns].to_numpy(float)
    anchor, _ = gs.anchor_band(coords, direction, importance=None, size=size,
                               frac=gs.BOUNDARY_FRAC, widen=gs.QUIET_FRACS)
    held = gs.boundary_cluster(coords, direction, size, anchor=anchor)
    keep = np.setdiff1d(np.arange(len(data.X)), held)
    Xk, yk = data.X.iloc[keep].reset_index(drop=True), data.y.iloc[keep].reset_index(drop=True)
    Xh, yh = data.X.iloc[held].reset_index(drop=True), data.y.iloc[held].reset_index(drop=True)

    model = fit_black_box("xgboost", Xk, yk, pp.SEED)
    bf = Xk.assign(geo_group=labels(Xk))
    added = f"added_{direction}"
    mf = pd.concat([bf, Xh.assign(geo_group=added)], ignore_index=True)
    common = dict(feature_columns=data.players, spatial_columns=data.spatial_columns,
                  model=model, spatial_unit_id="geo_group", seed=pp.SEED)
    base = GeoSMILE(X=bf, y=yk, **common)
    mod = GeoSMILE(X=mf, y=pd.concat([yk, yh], ignore_index=True), baseline=base.baseline, **common)
    rb = pp.Engine(base, operator, k).pool(pp.SEED)
    rm = pp.Engine(mod, operator, k).pool(pp.SEED)

    out = {}
    for name in RESPONSES:
        b, m = pp.score(rb[name]), pp.score(rm[name])
        shared = b.index.intersection(m.index)
        out[name] = {
            "jaccard": len(pp.top(b) & pp.top(m)) / len(pp.top(b) | pp.top(m)),
            "spearman": float(spearmanr(b.loc[shared], m.loc[shared])[0]),
            "added_rank": int(m.sort_values(ascending=False).index.get_loc(added) + 1),
            "n_players_baseline": int(len(b)), "n_players_modified": int(len(m)),
            "n_shared": int(len(shared)),
        }
    log(f"  {direction}: pooled J={out['pooled']['jaccard']:.3f} rho={out['pooled']['spearman']:.4f} "
        f"| per-player J={out['per_player']['jaccard']:.3f} rho={out['per_player']['spearman']:.4f} "
        f"| added rank {out['per_player']['added_rank']}/{out['per_player']['n_players_modified']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=("chicago", "seattle"), required=True)
    ap.add_argument("--operator", default="random")
    ap.add_argument("--k-draws", type=int, default=50)
    ap.add_argument("--n-perturb", type=int, default=pp.N)
    ap.add_argument("--dirs", nargs="+", default=list(DIRS), choices=list(DIRS))
    args = ap.parse_args()
    pp.N = args.n_perturb                      # the Engine reads the module-level budget
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    data, _, _ = ga.setup(args.city)
    labels, size, n_players = grouping(args.city, data)
    log(f"{args.city}: {len(data.X):,} rows, {n_players} players, hold-out {size} rows "
        f"(one player's worth), {args.operator} donor K={args.k_draws}, N={pp.N:,}")

    per_dir = {d: run_direction(data, d, labels, size, args.operator, args.k_draws) for d in args.dirs}

    res = {"city": args.city, "operator": args.operator, "K": args.k_draws, "n_perturb": pp.N,
           "players": n_players, "holdout_rows": size, "directions": list(args.dirs),
           "protocol": "boundary hold-out, XGBoost refit on the retained rows, held cluster added "
                       "back as one player; baseline recomputed on the retained rows",
           "differs_from_hull": "Hull adds a real external LSOA and does NOT refit the model, so "
                                "Hull's figure is the gentler test; these two carry model-refit "
                                "variance as well. Do not pool the three into one number.",
           "top_k": pp.TOP}
    for name in RESPONSES:
        res[name] = {**{d: per_dir[d][name] for d in args.dirs},
                     "jaccard_mean": float(np.mean([per_dir[d][name]["jaccard"] for d in args.dirs])),
                     "spearman_mean": float(np.mean([per_dir[d][name]["spearman"] for d in args.dirs]))}
    res["elapsed_min"] = (time.perf_counter() - t0) / 60

    (OUT / f"stability_{args.city}.json").write_text(json.dumps(res, indent=2, default=float),
                                                     encoding="utf-8")
    rows = [{"city": args.city, "response": n, "direction": d, **per_dir[d][n]}
            for n in RESPONSES for d in args.dirs]
    pd.DataFrame(rows).to_csv(OUT / f"stability_{args.city}.csv", index=False)

    print(f"\n{'=' * 96}\n{args.city}: four-direction boundary stability, Geo branch, "
          f"{args.operator} donor K={args.k_draws}\n{'=' * 96}")
    summary = pd.DataFrame([{"response": n, "jaccard_mean": res[n]["jaccard_mean"],
                             "spearman_mean": res[n]["spearman_mean"]} for n in RESPONSES])
    print(summary.to_string(index=False, float_format=lambda v: f"{v: .4f}"))
    print(f"\nSaved to {OUT}")
    log(f"done in {res['elapsed_min']:.1f} min")


if __name__ == "__main__":
    main()
