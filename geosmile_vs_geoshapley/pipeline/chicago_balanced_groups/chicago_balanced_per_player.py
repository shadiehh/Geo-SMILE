"""Chicago Geo branch, random donor, on 159 balanced players of exactly 5 tracts each.

WHY A NEW PLAYER SET. Published Chicago uses one player per census tract: 795 players, one row
each. At one row per player the per-player Wasserstein response degenerates -- `W1([a],[b])` is
exactly `|a-b|` -- so Chicago's per-player arm is a mean absolute prediction shift while Hull's
(28 rows/player) and Seattle's (165.8) are genuine distributional distances. That makes the
three cities' per-player numbers different estimands, which a single shared relocation operator
cannot be claimed from.

795 = 159 x 5 exactly, so the fix is a partition into 159 groups of exactly five tracts:
every player then has a real five-point empirical distribution and the estimand matches the
other two cities. Plain k-means at k=159 does NOT do this -- it leaves 6 singletons and 18
groups of <=2 -- so the groups are built by a size-constrained optimal assignment instead
(see `balanced_groups`).

WHAT IS HELD TO THE PUBLISHED DESIGN. Everything except the player definition:
N=4,000 coalitions, K=50 donor draws, donors uniform over the other players excluding self
from `default_rng(seed + 7_000_003)`, coalitions from `default_rng(seed)`, Wasserstein-1,
and the package's own kernel-weighted Ridge surrogate via `Engine.pool`. Masked per coalition
is the package's 5-10% rule, which at 159 players gives 8-16 -- against Hull's 8-17, so the
coalition rule is now shared too.

COMPACTNESS IS THE COST, and it is reported rather than hidden: forcing equal sizes stretches
the sparse edges of the city. The median group's radius is barely affected but a short tail is
much worse than plain k-means. `group_centroids` carries `mean_radius_m` per group so the
distribution can go in the paper.

    py -3.13 chicago_balanced_per_player.py                 # fidelity + consistency
    py -3.13 chicago_balanced_per_player.py --stability     # adds the boundary hold-out
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans

CITY_CODE = Path(__file__).resolve().parent.parent / "chicago_seattle"
PER_PLAYER = Path(__file__).resolve().parent.parent / "seattle_weighted_rerun_preserved"
sys.path.insert(0, str(CITY_CODE))
sys.path.insert(0, str(PER_PLAYER))

import geo_operator_adequacy as ga  # noqa: E402
import per_player_response as pp  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
RESPONSES = ("pooled", "per_player")
K_DRAWS = 50
PER_GROUP = 5
CONS = tuple(range(100, 105))   # the project's consistency seeds


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def balanced_groups(coords: np.ndarray, per: int = PER_GROUP, seed: int = pp.SEED):
    """Partition rows into equal-size spatial groups, globally distance-optimal given the sizes.

    k-means fixes the centroids, then each centroid is replicated `per` times and a full
    assignment problem is solved, so no row is placed by a greedy tie-break. Constrained
    Lloyd iterations then recentre and reassign until the labels stop moving.
    """
    n = len(coords)
    if n % per:
        raise SystemExit(f"{n} rows is not divisible by {per}")
    k = n // per
    slots = np.repeat(np.arange(k), per)
    centres = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(coords).cluster_centers_
    labels = None
    for _ in range(8):
        cost = np.linalg.norm(coords[:, None, :] - centres[None, slots, :], axis=2)
        new = slots[linear_sum_assignment(cost)[1]]
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        centres = np.vstack([coords[labels == g].mean(0) for g in range(k)])
    sizes = np.bincount(labels, minlength=k)
    if not (sizes == per).all():
        raise SystemExit(f"unbalanced: sizes {sizes.min()}-{sizes.max()}")
    radius = np.array([np.linalg.norm(coords[labels == g] - centres[g], axis=1).mean()
                       for g in range(k)])
    return labels, centres, radius


def pairwise(coefs: dict[int, pd.Series]) -> dict:
    """The project's consistency statistics, over every unordered pair of seeds."""
    seeds = sorted(coefs)
    rho, pear, jac = [], [], []
    for a, b in combinations(seeds, 2):
        ca, cb = coefs[a], coefs[b].loc[coefs[a].index]
        rho.append(spearmanr(ca, cb)[0])
        pear.append(pearsonr(ca, cb)[0])
        # top 20 per cent by SIGNED value, as `x >= quantile(0.8)` -- the project's definition
        ta = set(ca.index[ca >= ca.quantile(0.8)])
        tb = set(cb.index[cb >= cb.quantile(0.8)])
        jac.append(len(ta & tb) / len(ta | tb))
    stack = np.vstack([coefs[s].to_numpy() for s in seeds])
    sd = stack.std(axis=0, ddof=1)
    return {"n_seeds": len(seeds), "n_pairs": len(rho),
            "rank_spearman_mean": float(np.mean(rho)),
            "rank_spearman_min": float(np.min(rho)),
            "score_pearson_mean": float(np.mean(pear)),
            "top20pct_jaccard_mean": float(np.mean(jac)),
            "top20pct_jaccard_min": float(np.min(jac)),
            "mean_sd": float(np.mean(sd)), "median_sd": float(np.median(sd))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perturb", type=int, default=pp.N)
    ap.add_argument("--k-draws", type=int, default=K_DRAWS)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(CONS))
    ap.add_argument("--stability", action="store_true")
    args = ap.parse_args()
    pp.N = args.n_perturb          # Engine reads the module-level budget
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    data, model, _ = ga.setup("chicago")
    coords = data.X[data.spatial_columns].to_numpy(float)
    log(f"chicago: {len(coords)} tracts, {data.n_geo_groups=}")

    labels, centres, radius = balanced_groups(coords)
    names = np.array([f"c{g:03d}" for g in labels])
    k = len(centres)
    log(f"balanced players: {k} groups x {PER_GROUP} tracts; "
        f"radius p50/p95/max = {np.percentile(radius,50):.0f}/"
        f"{np.percentile(radius,95):.0f}/{radius.max():.0f} m")

    frame = data.X.assign(geo_group=names)
    ex = ga.explainer(data, model, frame)
    eng = pp.Engine(ex, "random", args.k_draws)
    lo, hi = eng.bounds
    log(f"coalitions: {args.n_perturb:,} masking {lo}-{hi} of {eng.L} players, K={args.k_draws}"
        f"  (Hull 8-17 of 168, Seattle 5-10 of 100)")
    if eng.L != k:
        raise SystemExit(f"player count mismatch: engine {eng.L} vs groups {k}")

    # --- displacement references: the two geometries a coefficient must NOT just track -------
    median_point = np.median(coords, axis=0)
    dist_median = pd.Series(np.linalg.norm(eng.cent - median_point, axis=1), index=eng.names)
    pair = np.linalg.norm(eng.cent[:, None, :] - eng.cent[None, :, :], axis=2)
    dist_donor = pd.Series(pair.sum(1) / (len(pair) - 1), index=eng.names)

    # --- main pool ---------------------------------------------------------------------------
    main_res = eng.pool(pp.SEED)
    scores = {n: pp.score(r) for n, r in main_res.items()}
    log(f"main pool done ({(time.perf_counter()-t0)/60:.1f} min); " + "; ".join(
        f"{n} R2 {main_res[n].fidelity['R2']:.4f}" for n in RESPONSES))

    singles = eng.singles()
    log("single-player shift (exact over all other players) done")

    # --- consistency: reseed coalitions, donors and the surrogate split only ------------------
    coefs = {n: {} for n in RESPONSES}
    for s in args.seeds:
        res = eng.pool(s)
        for n in RESPONSES:
            coefs[n][s] = pp.score(res[n])
        log(f"  consistency seed {s} done")

    rows = []
    for n in RESPONSES:
        c = scores[n]
        row = {"city": "chicago_balanced", "response": n, "players": eng.L,
               "rows_per_player": PER_GROUP, "K": args.k_draws, "n_perturb": args.n_perturb,
               "masked_low": lo, "masked_high": hi}
        row.update({f"fidelity_{kk.replace(' ', '_')}": v
                    for kk, v in main_res[n].fidelity.items()})
        row.update(pairwise(coefs[n]))
        row["displacement_rho_median_point"] = float(spearmanr(c, dist_median.loc[c.index])[0])
        row["displacement_rho_expected_donor"] = float(spearmanr(c, dist_donor.loc[c.index])[0])
        row["rho_single_player_shift"] = float(spearmanr(c, singles.loc[c.index])[0])
        rows.append(row)
    table = pd.DataFrame(rows)
    table["rho_pooled_vs_per_player"] = float(
        spearmanr(scores["pooled"], scores["per_player"].loc[scores["pooled"].index])[0])

    if args.stability:
        # `per_player_response.stability` re-derives players from `data.n_geo_groups`, which is
        # None for Chicago, so it would quietly rebuild the 795 one-tract players and report a
        # number for a DIFFERENT player set than everything above. Refuse rather than mislead.
        # A balanced-aware version also has to decide group sizes on a hold-out: dropping a
        # boundary band leaves a tract count that is generally not divisible by five.
        raise SystemExit(
            "--stability is not wired up: per_player_response.stability() would rebuild the "
            "795 one-tract players, not these 159 balanced ones. Needs a balanced-aware "
            "hold-out that handles a non-divisible remainder.")

    pd.DataFrame({"unit_id": data.X.index.astype(str), "geo_group": names}).to_csv(
        OUT / "chicago_geo_groups_159x5.csv", index=False)
    pd.DataFrame({"geo_group": [f"c{g:03d}" for g in range(k)], "x_coord": centres[:, 0],
                  "y_coord": centres[:, 1], "n_tracts": PER_GROUP,
                  "mean_radius_m": radius}).to_csv(
        OUT / "chicago_group_centroids_159x5.csv", index=False)
    wide = {"geo_group": scores["pooled"].index.astype(str)}
    for n in RESPONSES:
        # `pp.score` returns the importance table, which the package sorts by score, so each
        # response has its OWN index order. Reindex to pooled's order or the per-player column
        # lands against the wrong geo_group (silent, and it fakes a perfect rank agreement).
        wide[n] = scores[n].loc[scores["pooled"].index].to_numpy()
        for s in args.seeds:
            wide[f"{n}__seed{s}"] = coefs[n][s].loc[scores["pooled"].index].to_numpy()
    wide["single_player_shift"] = singles.loc[scores["pooled"].index].to_numpy()
    wide["dist_from_median_point"] = dist_median.loc[scores["pooled"].index].to_numpy()
    pd.DataFrame(wide).to_csv(OUT / "chicago_balanced_coefficients.csv", index=False)
    table.to_csv(OUT / "chicago_balanced_per_player.csv", index=False)
    (OUT / "chicago_balanced_meta.json").write_text(json.dumps({
        "players": int(eng.L), "rows_per_player": PER_GROUP, "tracts": int(len(coords)),
        "n_perturb": args.n_perturb, "k_draws": args.k_draws, "masked": [lo, hi],
        "consistency_seeds": args.seeds, "minutes": (time.perf_counter() - t0) / 60,
        "group_radius_m": {"p50": float(np.percentile(radius, 50)),
                           "p95": float(np.percentile(radius, 95)),
                           "max": float(radius.max())},
        "changed_from_published": "player definition only: 795 one-tract players -> 159 "
                                  "five-tract players, so per-player W1 is no longer the "
                                  "degenerate |a-b|; N, K, donor rule, distance and surrogate "
                                  "are the published design",
    }, indent=2), encoding="utf-8")

    print(f"\n{'=' * 100}\nChicago, random donor K={args.k_draws}, "
          f"{eng.L} balanced players x {PER_GROUP} tracts\n{'=' * 100}")
    cols = ["response", "fidelity_R2", "rank_spearman_mean", "top20pct_jaccard_mean",
            "displacement_rho_median_point", "rho_single_player_shift"]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v: .4f}"))
    print(f"\nrho(pooled, per-player) = {table['rho_pooled_vs_per_player'].iloc[0]:.4f}")
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
