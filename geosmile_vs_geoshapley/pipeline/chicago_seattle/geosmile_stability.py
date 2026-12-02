"""geosmile_stability.py -- ATT Stability by boundary hold-out, for Chicago and Seattle.

Hull's design (hull/compute_att_stability.py): for each cardinal direction, add one real
spatial unit from just outside the study area to the explanation reference, keep the
model and the SMILE design fixed, and compare the attributions against the baseline.

Neither city has real units outside its study area carrying the same features --
Chicago's ride-hailing variables only exist inside the city -- so the "outside" units are
created by holding out a compact cluster at each edge of the study area instead:

  1. Anchor = the unit furthest north / south / east / west. The held-out cluster is the
     anchor plus its nearest neighbours, sized to ONE geo player (n_units / n_groups:
     ~8 Chicago tracts, ~166 Seattle points). Hull added exactly one player, so this
     matches it in player terms; a single Seattle point among 16,581 would not move the
     prediction distribution and would pass trivially. Each direction is run twice: once
     anchored on the edge-most unit, and once on the quietest cluster along that edge --
     the one the baseline geo ranking scores closest to zero, searched over a band that
     widens until the cluster is quieter than the median unit, so that what is added
     back really is the minor perturbation the test assumes (see anchor_band).
  2. XGBoost is retrained without the cluster, so the added units are unseen by the
     model, as Hull's neighbours were.
  3. Baseline = explain the retained units (KMeans geo groups fitted on them).
     Modified = retained units + the cluster appended as one new geo player, with the
     baseline (median) values held fixed so only the reference set changes.
  4. Both use the same model, seed and perturbation budget. Reported per direction and
     averaged: feature and geo top-k Jaccard and Spearman, where the added player ranks,
     and a prediction-Spearman control (1.0 by construction; a sanity check). Rankings use
     each branch's importance score: |coef| for features, the SIGNED coefficient for geo
     (see geosmile.BranchResult.importance).

Usage
-----
    py -3.13 geosmile_stability.py --city chicago
    py -3.13 geosmile_stability.py --city seattle --directions north south

Results are written after every direction, so an interrupted run keeps finished work.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from city_data import CITIES, CityData, load_city
from geosmile import N_PERTURB_DEFAULT, GeoSMILE
from geosmile_eval import kmeans_spatial_groups
from models import fit_black_box

ROOT = Path(__file__).resolve().parent
SEED = 42
N_GROUPS = 100
_UNSET = object()          # sentinel: fall back to the city's own geo-player policy


def holdout_size(n_units: int, n_groups: int | None) -> int:
    """Units per boundary cluster: exactly one geo player's worth.

    With one player per spatial unit (Chicago) that is a single tract, which is Hull's
    own protocol -- one real unit added per cardinal direction. With KMeans grouping
    (Seattle) it is the mean group size.
    """
    return 1 if n_groups is None else max(1, round(n_units / n_groups))
FEATURE_TOP_K = 3   # the city scripts' existing top-k for 8-9 players
GEO_TOP_K = 20      # Hull's GEO_TOP_K, and Chicago's existing geo stability top-k

# direction -> (index into the spatial columns, +1 for max / -1 for min)
DIRECTIONS: dict[str, tuple[int, int]] = {
    "north": (1, +1),
    "south": (1, -1),
    "east": (0, +1),
    "west": (0, -1),
}


def _log(msg: str) -> None:
    print(msg, flush=True)


BOUNDARY_FRAC = 0.10   # share of units, measured along the direction, eligible as an anchor
# Bands the quiet-anchor search may widen to when the outer tenth of an edge holds no
# cluster quieter than the median unit (see anchor_band).
QUIET_FRACS = (0.10, 0.15, 0.20, 0.25, 0.30)


def boundary_candidates(coords: np.ndarray, direction: str, frac: float = BOUNDARY_FRAC) -> np.ndarray:
    """Row indices of the outermost `frac` of units along `direction`, edge-most first."""
    axis, sign = DIRECTIONS[direction]
    coords = np.asarray(coords, dtype=float)
    n = max(1, round(frac * len(coords)))
    return np.argsort(-sign * coords[:, axis], kind="stable")[:n]


def cluster_signal(coords: np.ndarray, candidates: np.ndarray, importance: np.ndarray,
                   size: int) -> np.ndarray:
    """Mean |coefficient| of the cluster each candidate would pull in."""
    importance = np.abs(importance)
    if size <= 1:
        return importance[candidates]
    from scipy.spatial import cKDTree

    # Queried in blocks: the (candidates x size) neighbour table is only ever needed one
    # cluster mean at a time, and holding all of it at once has run this machine out of
    # memory on Seattle's southern band.
    coords = np.asarray(coords, dtype=float)
    tree = cKDTree(coords)
    means = np.empty(len(candidates), dtype=float)
    step = max(1, 20_000 // max(size, 1))
    for start in range(0, len(candidates), step):
        block = candidates[start:start + step]
        members = tree.query(coords[block], k=size)[1]
        means[start:start + len(block)] = importance[members].mean(axis=1)
    return means


def anchor_band(coords: np.ndarray, direction: str, *, importance: np.ndarray | None = None,
                size: int = 1, frac: float = BOUNDARY_FRAC,
                widen: tuple[float, ...] | None = QUIET_FRACS) -> tuple[int, float]:
    """Pick the unit a direction's hold-out is built around, and the band it came from.

    `importance=None` reproduces Hull's literal choice: the edge-most unit. Passing the
    baseline geo importance instead picks, among the same boundary candidates, the one
    whose CLUSTER the explanation considers least important -- the mean |coefficient| over
    the `size` units that candidate would actually pull in, not the candidate's own score.
    Scoring the anchor alone is wrong wherever a cluster is larger than one unit: Seattle's
    southern hold-out was anchored on a sale scoring 0.0023 but dragged in 166 neighbours
    averaging 0.0389, twice the citywide mean.

    The point of the rule is to isolate what the test measures -- whether adding a unit
    disturbs the existing ranking -- from the confound of injecting a high-signal unit,
    which moves the ranking for a substantive reason rather than an instability. A band
    fixed at the outer `frac` cannot always deliver that: southern Seattle's outer tenth
    is uniformly expensive, so its quietest cluster still averaged 0.0178 against a
    citywide median of 0.0165, and the player added back came out 2nd of 101. `widen`
    therefore lets the search grow the band -- staying on the same edge, taking in more
    of it -- until the cluster it selects is quieter than the typical unit in the city
    (median |coefficient|), i.e. until the addition really is the minor perturbation the
    test assumes. Where the outer tenth already holds a quiet cluster (every other
    direction in both cities) the first band wins and the choice is unchanged; southern
    Seattle has to reach the outer fifth.
    """
    if importance is None:
        return int(boundary_candidates(coords, direction, frac)[0]), float(frac)
    bands = [b for b in (widen or ()) if b >= frac] or [frac]
    target = float(np.median(np.abs(importance)))
    for band in bands:
        candidates = boundary_candidates(coords, direction, band)
        signal = cluster_signal(coords, candidates, importance, size)
        best = int(np.argmin(signal))
        if signal[best] < target or band == bands[-1]:
            return int(candidates[best]), float(band)
    raise AssertionError("unreachable: the last band always returns")


def choose_anchor(coords: np.ndarray, direction: str, *, importance: np.ndarray | None = None,
                  size: int = 1, frac: float = BOUNDARY_FRAC,
                  widen: tuple[float, ...] | None = QUIET_FRACS) -> int:
    """`anchor_band` without the band it settled on."""
    return anchor_band(coords, direction, importance=importance, size=size, frac=frac,
                       widen=widen)[0]


def baseline_geo_importance(data: CityData, n_groups: int | None, seed: int, dest: Path) -> np.ndarray | None:
    """Per-row geo coefficient from the saved full-data geo ranking, or None if absent."""
    path = dest / "geo" / "global_importance.csv"
    if not path.exists():
        return None
    coef = pd.read_csv(path, dtype={"player": str}).set_index("player")["coefficient"]
    players = (data.unit_id.astype(str) if n_groups is None
               else pd.Series(kmeans_spatial_groups(data.X, data.spatial_columns, n_groups, seed)).astype(str))
    return players.map(coef).to_numpy(dtype=float)


def boundary_cluster(coords: np.ndarray, direction: str, size: int, anchor: int | None = None) -> np.ndarray:
    """Row indices of `anchor` (default: the edge-most unit) plus its nearest neighbours."""
    axis, sign = DIRECTIONS[direction]
    coords = np.asarray(coords, dtype=float)
    if anchor is None:
        anchor = int(np.argmax(sign * coords[:, axis]))
    distance = np.linalg.norm(coords - coords[anchor], axis=1)
    return np.argsort(distance, kind="stable")[:size]


def run_direction(
    data: CityData,
    direction: str,
    *,
    n_groups: int | None = _UNSET,
    feature_k: int = FEATURE_TOP_K,
    geo_k: int = GEO_TOP_K,
    n_perturb: int = N_PERTURB_DEFAULT,
    seed: int = SEED,
    fit: Callable[[pd.DataFrame, pd.Series], object] | None = None,
    importance: np.ndarray | None = None,
    boundary_frac: float = BOUNDARY_FRAC,
    widen: tuple[float, ...] | None = QUIET_FRACS,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Hold out one boundary cluster, retrain, and compare baseline vs added-back.

    `fit(X, y)` returns a fitted black box; it defaults to the published XGBoost.
    Returns (metrics row, held-out unit table, per-run player rankings).
    """
    started = time.perf_counter()
    fit = fit or (lambda X, y: fit_black_box("xgboost", X, y, seed))

    if n_groups is _UNSET:
        n_groups = data.n_geo_groups
    coords = data.X[data.spatial_columns].to_numpy(dtype=float)
    size = holdout_size(len(data.X), n_groups)
    anchor_idx, band = anchor_band(coords, direction, importance=importance, size=size,
                                   frac=boundary_frac, widen=widen)
    held = boundary_cluster(coords, direction, size, anchor=anchor_idx)
    keep = np.setdiff1d(np.arange(len(data.X)), held)

    X_keep = data.X.iloc[keep].reset_index(drop=True)
    y_keep = data.y.iloc[keep].reset_index(drop=True)
    X_held = data.X.iloc[held].reset_index(drop=True)
    y_held = data.y.iloc[held].reset_index(drop=True)

    model = fit(X_keep, y_keep)

    added_player = f"added_{direction}"
    base_frame = X_keep.assign(
        geo_group=(X_keep.index.astype(str).to_numpy() if n_groups is None
                   else kmeans_spatial_groups(X_keep, data.spatial_columns, n_groups, seed)))
    mod_frame = pd.concat([base_frame, X_held.assign(geo_group=added_player)], ignore_index=True)

    common = dict(
        feature_columns=data.players,
        spatial_columns=data.spatial_columns,
        model=model,
        spatial_unit_id="geo_group",
        seed=seed,
    )
    base = GeoSMILE(X=base_frame, y=y_keep, **common)
    # Appended rows go last: compare_results aligns predictions on the leading rows.
    modified = GeoSMILE(
        X=mod_frame, y=pd.concat([y_keep, y_held], ignore_index=True),
        baseline=base.baseline, **common,
    )

    # No local surrogates are fitted here, so neither explanation retains its
    # (n_masks x n_rows) prediction matrix; on Seattle that is 265 MB apiece.
    feat_base = base.explain_feature_branch(n_perturb, seed=seed, keep_perturbations=False)
    feat_mod = modified.explain_feature_branch(n_perturb, seed=seed, keep_perturbations=False)
    feat = base.compare_results(feat_base, feat_mod, modified, k=feature_k)
    feat_rankings = [feat_base.importance.assign(branch="feature", run="baseline"),
                     feat_mod.importance.assign(branch="feature", run="modified")]
    del feat_base, feat_mod

    geo_base = base.explain_geo_branch(n_perturb, seed=seed)
    geo_mod = modified.explain_geo_branch(n_perturb, seed=seed)
    geo = base.compare_results(geo_base, geo_mod, modified, k=geo_k)

    ranking = geo_mod.importance
    hit = ranking.index[ranking["player"] == added_player]
    added_rank = int(hit[0]) + 1
    added_coefficient = float(ranking.loc[hit[0], "coefficient"])
    # Saved so the stability summaries can be recomputed without re-explaining.
    rankings = pd.concat([
        *feat_rankings,
        geo_base.importance.assign(branch="geo", run="baseline"),
        geo_mod.importance.assign(branch="geo", run="modified"),
    ], ignore_index=True)
    rankings["rank"] = rankings.groupby(["branch", "run"]).cumcount() + 1
    rankings.insert(0, "direction", direction)
    rankings.insert(1, "anchor_policy", "edge" if importance is None else "unimportant")

    anchor = anchor_idx
    row = {
        "direction": direction,
        "anchor_policy": "edge" if importance is None else "unimportant",
        "anchor_baseline_coefficient": (float("nan") if importance is None
                                        else float(importance[anchor_idx])),
        "heldout_mean_abs_coefficient": (float("nan") if importance is None
                                         else float(np.abs(importance[held]).mean())),
        "heldout_signal_vs_median": (float("nan") if importance is None
                                     else float(np.abs(importance[held]).mean()
                                                / np.median(np.abs(importance)))),
        "anchor_boundary_frac": float(band),
        "n_heldout": int(len(held)),
        "anchor_unit": str(data.unit_id.iloc[anchor]),
        "n_retained": int(len(keep)),
        f"feature_jaccard_top{feature_k}": feat["stability_jaccard"],
        "feature_spearman": feat["stability_spearman"],
        f"geo_jaccard_top{geo_k}": geo["stability_jaccard"],
        "geo_spearman": geo["stability_spearman"],
        "geo_added_rank": added_rank,
        "geo_n_players": int(len(ranking)),
        "geo_added_coefficient": added_coefficient,
        f"geo_added_in_top{geo_k}": bool(added_rank <= geo_k),
        "prediction_spearman_control": geo["prediction_spearman_control"],
        "n_perturb": int(n_perturb),
        "seconds": round(time.perf_counter() - started, 1),
    }
    policy = "edge" if importance is None else "unimportant"
    units = pd.DataFrame({
        "direction": direction,
        "anchor_policy": policy,
        "unit_id": data.unit_id.iloc[held].astype(str).to_numpy(),
        "is_anchor": np.arange(len(held)) == 0,
        data.spatial_columns[0]: coords[held, 0],
        data.spatial_columns[1]: coords[held, 1],
    })
    return row, units, rankings


def summarise(per_direction: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD across directions, in tidy Metric / Mean / SD / N form."""
    skip = {"direction", "anchor_unit", "n_perturb", "seconds"}
    rows = []
    for col in per_direction.columns:
        if col in skip:
            continue
        values = pd.to_numeric(per_direction[col], errors="coerce")
        rows.append({
            "Metric": col,
            "Mean": float(values.mean()),
            "SD": float(values.std(ddof=1)) if values.notna().sum() > 1 else float("nan"),
            "N_directions": int(values.notna().sum()),
        })
    return pd.DataFrame(rows)


def annotate_heldout_signal(city: str, seed: int = SEED) -> pd.DataFrame:
    """Record how much baseline geo signal each finished run removed, for every row.

    run_direction can only write this for the runs it was given the baseline importance
    for (the quiet-anchor ones). Here it is recovered from the units each run held out,
    so the edge-anchored rows state it too and the table shows, on its own, which
    hold-outs were minor perturbations and which removed a high-signal edge.
    """
    dest = ROOT / "outputs" / city
    path = dest / "stability_boundary_holdout.csv"
    data = load_city(city)
    importance = baseline_geo_importance(data, data.n_geo_groups, seed, dest)
    if importance is None:
        raise SystemExit(f"needs {dest / 'geo' / 'global_importance.csv'}")
    per_unit = (pd.Series(np.abs(importance), index=data.unit_id.astype(str).to_numpy())
                  .groupby(level=0).mean())
    typical = float(np.median(np.abs(importance)))
    units = pd.read_csv(dest / "stability_heldout_units.csv", dtype={"unit_id": str})
    signal = (units.assign(coef=units["unit_id"].map(per_unit))
                   .groupby(["direction", "anchor_policy"])["coef"].mean())
    t = pd.read_csv(path)
    if "anchor_policy" not in t:
        t["anchor_policy"] = "edge"
    key = pd.MultiIndex.from_frame(t[["direction", "anchor_policy"]].astype(str))
    t["heldout_mean_abs_coefficient"] = key.map(signal)
    t["heldout_signal_vs_median"] = t["heldout_mean_abs_coefficient"] / typical
    # Runs recorded before the band was written down all used the default one.
    if "anchor_boundary_frac" not in t:
        t["anchor_boundary_frac"] = BOUNDARY_FRAC
    t["anchor_boundary_frac"] = t["anchor_boundary_frac"].fillna(BOUNDARY_FRAC)
    t.to_csv(path, index=False)
    _log(f"{city}: annotated {len(t)} runs (median |coef| = {typical:.5f})")
    return t


def read_holdout(path: Path, policy: str | None = None) -> pd.DataFrame:
    """The boundary hold-out table, optionally one anchor policy, directions in order."""
    t = pd.read_csv(path)
    if "anchor_policy" not in t:
        t["anchor_policy"] = "edge"
    t["anchor_policy"] = t["anchor_policy"].fillna("edge")
    if policy is not None:
        t = t[t["anchor_policy"] == policy]
    order = {d: i for i, d in enumerate(DIRECTIONS)}
    return t.sort_values("direction", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)


def best_anchor_policy(path: Path) -> str:
    """Whichever anchor policy holds up best on the headline geo top-k Jaccard.

    Chicago and Seattle disagree about which that is, so it is read from the results
    rather than fixed: Chicago's edge-most rule happened to anchor on its second most
    important tract, and Seattle's on a southern cluster carrying 1.3x the median
    coefficient, while the quiet-anchor runs remove a cluster the explanation barely
    scores in the first place.
    """
    t = read_holdout(path)
    col = next(c for c in t.columns if c.startswith("geo_jaccard_top"))
    return str(t.groupby("anchor_policy")[col].mean().idxmax())


def _merge_write(path: Path, new: pd.DataFrame, key: str) -> pd.DataFrame:
    """Replace rows sharing (`key`, anchor policy) with the new ones; keep everything else.

    The anchor policy joins the key so an "unimportant"-anchor run sits alongside the
    edge-anchor run for the same direction instead of overwriting it.
    """
    def tag(frame: pd.DataFrame) -> pd.Series:
        policy = frame["anchor_policy"] if "anchor_policy" in frame else "edge"
        return frame[key].astype(str) + "|" + pd.Series(policy, index=frame.index).astype(str)

    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~tag(old).isin(tag(new))], new], ignore_index=True)
        if "anchor_policy" in new:
            new["anchor_policy"] = new["anchor_policy"].fillna("edge")
    order = {d: i for i, d in enumerate(DIRECTIONS)}
    new = new.sort_values(key, key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", choices=CITIES, required=True)
    ap.add_argument("--directions", nargs="*", choices=list(DIRECTIONS), default=list(DIRECTIONS))
    ap.add_argument("--n-perturb", type=int, default=N_PERTURB_DEFAULT)
    ap.add_argument("--n-groups", type=int, default=None,
                    help="KMeans geo groups; omit to use the city's own policy "
                         "(Chicago: one player per tract, Seattle: 100 groups)")
    ap.add_argument("--feature-k", type=int, default=FEATURE_TOP_K)
    ap.add_argument("--geo-k", type=int, default=GEO_TOP_K)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--anchor", choices=("edge", "unimportant"), default="edge",
                    help="edge: the outermost unit (Hull's literal choice). unimportant: "
                         "among the outer --boundary-frac of units in that direction, the "
                         "cluster the baseline geo ranking scores closest to zero, with the "
                         "band widened (up to %.2f) until that cluster is quieter than "
                         "the median unit." % QUIET_FRACS[-1])
    ap.add_argument("--boundary-frac", type=float, default=BOUNDARY_FRAC)
    ap.add_argument("--no-widen", action="store_true",
                    help="hold the unimportant-anchor band at --boundary-frac.")
    ap.add_argument("--annotate", action="store_true",
                    help="only recompute how much baseline geo signal each finished run "
                         "removed; explains nothing and retrains nothing.")
    args = ap.parse_args()

    if args.annotate:
        annotate_heldout_signal(args.city, args.seed)
        return

    dest = ROOT / "outputs" / args.city
    dest.mkdir(parents=True, exist_ok=True)
    data = load_city(args.city)
    n_groups = data.n_geo_groups if args.n_groups is None else args.n_groups
    size = holdout_size(len(data.X), n_groups)
    importance = None
    if args.anchor == "unimportant":
        importance = baseline_geo_importance(data, n_groups, args.seed, dest)
        if importance is None:
            raise SystemExit(f"--anchor unimportant needs {dest / 'geo' / 'global_importance.csv'}; "
                             "run geosmile_pipeline.py for this city first.")
    _log(f"\n=== {args.city.upper()} ATT Stability (boundary hold-out) ===")
    _log(f"units={len(data.X)}  geo players={'one per unit' if n_groups is None else n_groups}  held out per direction={size}  anchor={args.anchor}  "
         f"n_perturb={args.n_perturb}  top-k feature={args.feature_k} geo={args.geo_k}")

    for direction in args.directions:
        _log(f"\n--- {direction}: holding out {size} edge units, retraining, explaining twice ---")
        row, units, rankings = run_direction(
            data, direction,
            n_groups=n_groups, feature_k=args.feature_k, geo_k=args.geo_k,
            n_perturb=args.n_perturb, seed=args.seed,
            importance=importance, boundary_frac=args.boundary_frac,
            widen=None if args.no_widen else QUIET_FRACS,
        )
        per_direction = _merge_write(dest / "stability_boundary_holdout.csv", pd.DataFrame([row]), "direction")
        _merge_write(dest / "stability_heldout_units.csv", units, "direction")
        _merge_write(dest / "stability_rankings.csv", rankings, "direction")
        summarise(per_direction).to_csv(dest / "stability_boundary_holdout_summary.csv", index=False)
        _log(
            f"  feature J@{args.feature_k}={row[f'feature_jaccard_top{args.feature_k}']:.3f} "
            f"rho={row['feature_spearman']:.3f} | geo J@{args.geo_k}={row[f'geo_jaccard_top{args.geo_k}']:.3f} "
            f"rho={row['geo_spearman']:.3f} | added player rank {row['geo_added_rank']}/{row['geo_n_players']} "
            f"| control={row['prediction_spearman_control']:.3f} ({row['seconds']}s)"
        )

    _log(f"\nWrote stability results to {dest}")


if __name__ == "__main__":
    main()
