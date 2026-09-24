"""geosmile_pipeline.py -- one Geo-SMILE pipeline, run identically for Chicago and Seattle.

Replaces the two ~3,100-line city scripts with a single city-agnostic pipeline on the
shared core, so both case studies follow exactly the same design and differ only in
their data. It computes and saves tables; `figures.py` / `figures_pipeline.py` draw every map and plot
from those tables without recomputing anything.

Design (see geosmile.py for the algorithm):
  * Black box: XGBoost ("Ziqi Li-style"), trained once on all features including
    coordinates, on the same split as the model-selection benchmark.
  * Explained units: every unit (all Chicago tracts / all Seattle sales).
  * Three branches over that one model:
      Feature-A  non-spatial players only (coordinates held at true values)
      Feature-B  Feature-A players + one joint "location" player masking both coordinates
      Geo        KMeans(k=100) spatial groups as players; coordinates masked per group
  * Per branch: global importance, surrogate fidelity, kernel choice, ATT faithfulness
    (top-k vs bottom-k vs random-k intervention), ATT consistency (5 seeds), convergence,
    sparsity/entropy, surrogate-family comparison, and distance-definition ablation (no
    cardinality-based checks, by design). Feature branches add per-unit local
    effects. ATT Stability is computed separately (geosmile_stability.py) and folded into
    the summary when present. ATT Accuracy is not computed: neither city has ground truth.
  * Geo-feature co-salience and a GeoShapley comparison on every unit.

Usage
-----
    py -3.13 geosmile_pipeline.py --city chicago
    py -3.13 geosmile_pipeline.py --city seattle --skip-geoshapley

Finished branches are reloaded on a rerun (pass --no-resume to recompute), so an
interrupted run continues from the last completed branch.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import geosmile_eval as ev
from city_data import CITIES, CityData, load_city
from geosmile import N_PERTURB_DEFAULT, GeoSMILE, split_masks
from models import black_box_splits, fit_black_box

ROOT = Path(__file__).resolve().parent
SEED = 42
N_GROUPS = 100
_UNSET = object()          # sentinel: fall back to the city's own geo-player policy
CONSISTENCY_SEEDS = (42, 52, 62, 72, 82)
FEATURE_TOP_K = 3
GEO_TOP_K = 20
N_RANDOM = 1000
GEOSHAPLEY_CHUNK = 1000
BRANCH_LABEL = {"feature_a": "Feature-A", "feature_b": "Feature-B", "geo": "Geo"}


def _log(msg: str) -> None:
    print(msg, flush=True)


class Timer:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def step(self, name: str):
        timer = self

        class _Step:
            def __enter__(self):
                self.t0 = time.perf_counter()
                _log(f"  - {name} ...")

            def __exit__(self, *exc):
                seconds = round(time.perf_counter() - self.t0, 1)
                timer.rows.append({"step": name, "seconds": seconds})
                _log(f"    done in {seconds}s")

        return _Step()


def _convergence_sizes(n_train: int, n_players: int) -> list[int]:
    start = min(n_train, max(10, 2 * n_players))
    return sorted({int(v) for v in np.linspace(start, n_train, 8)})


# --------------------------------------------------------------------------
# One branch
# --------------------------------------------------------------------------

def load_branch(key: str, dest: Path) -> dict | None:
    """Reload a branch that already finished, or None if it has to be (re)computed.

    metrics.csv is the last file run_branch writes, so its presence means every other
    table for the branch is complete. A branch interrupted part-way has no metrics.csv
    and is recomputed from scratch. Everything is seeded, so a reloaded branch is
    identical to a recomputed one.
    """
    out = dest / key
    if not (out / "metrics.csv").exists():
        return None
    branch = {
        "rows": pd.read_csv(out / "metrics.csv").to_dict("records"),
        "importance": pd.read_csv(out / "global_importance.csv", dtype={"player": str}),
        "effects": None,
        "local_r2": None,
    }
    if key != "geo":
        branch["effects"] = pd.read_csv(out / "local_effects.csv")
        branch["local_r2"] = pd.read_csv(out / "local_fidelity.csv")["local_r2"]
    _log(f"  - {BRANCH_LABEL[key]}: already complete, reloaded from {out}")
    return branch


def run_branch(key: str, explainer: GeoSMILE, *, n_perturb: int, seed: int, dest: Path,
               timer: Timer, resume: bool = True) -> dict:
    """Explain one branch and write its tables to dest/<key>/. Returns summary metrics."""
    if resume and (done := load_branch(key, dest)) is not None:
        return done
    out = dest / key
    out.mkdir(parents=True, exist_ok=True)
    label = BRANCH_LABEL[key]
    is_geo = key == "geo"
    k = GEO_TOP_K if is_geo else FEATURE_TOP_K

    with timer.step(f"{label}: explain ({n_perturb} requested perturbations)"):
        result = (explainer.explain_geo_branch(n_perturb, seed=seed) if is_geo
                  else explainer.explain_feature_branch(n_perturb, seed=seed))
    s = result.surrogate
    s_players = len(s.player_names)
    # Top-k and bottom-k must not overlap, or "top vs bottom" compares a set with itself.
    k = max(1, min(k, s_players // 2))
    result.importance.to_csv(out / "global_importance.csv", index=False)
    pd.DataFrame([{"kernel": kn, "val_R2": v} for kn, v in s.validation_r2_by_kernel.items()]).to_csv(
        out / "kernel_selection.csv", index=False)
    pd.DataFrame({"distance": s.distances, "response": s.responses,
                  "n_masked": (s.masks.sum(axis=1) if is_geo else s_players - s.masks.sum(axis=1))}).to_csv(
        out / "perturbation_pool.csv", index=False)

    metrics: dict[str, dict] = {
        "Setup": {
            "players": s_players,
            "distinct perturbations": int(len(s.masks)),
            "best kernel": s.best_kernel,
            "sigma": s.sigma,
        },
        "Fidelity": dict(s.fidelity),
    }

    if not is_geo:
        with timer.step(f"{label}: local per-unit effects"):
            effects, local_r2 = explainer.local_effects(result)
        effects.to_csv(out / "local_effects.csv", index=False)
        local_r2.to_frame().to_csv(out / "local_fidelity.csv", index=False)
        result.all_pert = None  # (n_masks x n_units) matrix no longer needed
        valid = local_r2.dropna()
        metrics["Local fidelity"] = {
            "median R2": float(valid.median()), "mean R2": float(valid.mean()),
            "share R2 > 0.5": float((valid > 0.5).mean()), "units with constant response": int(local_r2.isna().sum()),
        }
        metrics["Sparsity"] = {
            **{f"global {m}": v for m, v in ev.sparsity_entropy_metrics(s.coefficients).items()},
            **{f"mean-local {m}": v for m, v in ev.sparsity_entropy_metrics(effects.abs().mean()).items()},
        }
    else:
        metrics["Sparsity"] = {f"global {m}": v for m, v in ev.sparsity_entropy_metrics(s.coefficients).items()}
        effects = None

    with timer.step(f"{label}: ATT faithfulness (top/bottom/random-{k}, {N_RANDOM} draws)"):
        faith = explainer.faithfulness(result, k=k, n_random=N_RANDOM, seed=seed)
    lo, hi = faith.pop("random_ci95")
    faith.update({"random_ci95_low": lo, "random_ci95_high": hi, "k": k})
    metrics["Faithfulness (ATT)"] = faith

    with timer.step(f"{label}: ATT consistency ({len(CONSISTENCY_SEEDS)} seeds)"):
        branch_name = "geo" if is_geo else "feature"
        cons = explainer.consistency(branch_name, seeds=CONSISTENCY_SEEDS, n_perturb=n_perturb)
    cons.pop("per_player").to_csv(out / "consistency_per_player.csv", index=False)
    cons.pop("runs").to_csv(out / "consistency_runs.csv", index=False)
    cons.pop("seeds")
    metrics["Consistency (ATT)"] = cons

    if not is_geo:
        with timer.step(f"{label}: local-effect consistency ({len(CONSISTENCY_SEEDS)} seeds)"):
            flattened = []
            for run_seed in CONSISTENCY_SEEDS:
                run = explainer.explain_feature_branch(n_perturb, seed=run_seed)
                run_effects, _ = explainer.local_effects(run)
                flattened.append(run_effects.to_numpy().ravel())
                del run, run_effects
        metrics["Consistency (local effects)"] = ev.consistency_metrics(np.vstack(flattened))

    tr, va, _ = split_masks(len(s.masks), result.seed)
    ev.convergence_table(s.masks, s.responses, s.distances, s.best_kernel, s.sigma, tr, va,
                         _convergence_sizes(len(tr), s_players)).to_csv(out / "convergence.csv", index=False)

    with timer.step(f"{label}: surrogate comparison + distance ablation"):
        ev.surrogate_comparison(s.masks, s.responses, s.distances, s.best_kernel, s.sigma, seed=seed).to_csv(
            out / "surrogate_comparison.csv", index=False)
        variants = (ev.geo_distance_variants(explainer, s.masks) if is_geo
                    else ev.feature_distance_variants(explainer, s.masks))
        ev.distance_ablation_table(s.masks, s.responses, variants, tr, va).to_csv(
            out / "distance_ablation.csv", index=False)

    rows = [r for category, values in metrics.items() for r in ev.long_rows(values, label, category)]
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    return {"rows": rows, "importance": result.importance, "effects": effects,
            "local_r2": None if is_geo else local_r2}


# --------------------------------------------------------------------------
# Cross-branch products
# --------------------------------------------------------------------------

def unit_table(data: CityData, frame: pd.DataFrame, explainer: GeoSMILE, branches: dict) -> pd.DataFrame:
    """One row per unit with every map-ready quantity, so figures never recompute."""
    geo_imp = branches["geo"]["importance"].assign(player=lambda d: d["player"].astype(str)).set_index("player")
    groups = frame["geo_group"].astype(str)
    units = pd.DataFrame({
        "unit_id": data.unit_id.astype(str).to_numpy(),
        data.spatial_columns[0]: frame[data.spatial_columns[0]].to_numpy(),
        data.spatial_columns[1]: frame[data.spatial_columns[1]].to_numpy(),
        "target": data.y.to_numpy(),
        "prediction": explainer.predictions,
        "geo_group": groups.to_numpy(),
        # Signed, not |coef|: see BranchResult.importance for why magnitude misranks the
        # geo branch. Positive = masking the group's location shifts its predictions more
        # than typical; negative = less.
        "geo_sensitivity": geo_imp.loc[groups, "coefficient"].to_numpy(),
    })
    sens = units["geo_sensitivity"]
    units["geo_norm"] = (sens - sens.min()) / (sens.max() - sens.min() + 1e-12)

    for key in ("feature_a", "feature_b"):
        effects = branches[key]["effects"]
        for player in effects.columns:
            units[f"{key}__{player}"] = effects[player].to_numpy()
        units[f"{key}__local_r2"] = branches[key]["local_r2"].to_numpy()

    # Co-salience (Feature-A x geo): high only where BOTH the unit's geo sensitivity and a
    # player's local importance are high. A derived score, not an estimated interaction.
    effects_a = branches["feature_a"]["effects"]
    abs_a = effects_a.abs()
    local_norm = (abs_a - abs_a.min()) / (abs_a.max() - abs_a.min() + 1e-12)
    for player in effects_a.columns:
        cell = units["geo_norm"].to_numpy() * local_norm[player].to_numpy()
        units[f"cosal__{player}"] = cell
        # The geo factor is unsigned; any sign comes from the local effect alone.
        units[f"cosal_signed__{player}"] = cell * np.sign(effects_a[player].to_numpy())
    units["dominant_player"] = abs_a.idxmax(axis=1).to_numpy()
    return units


def _geoshapley_frame(res, unit_ids, players: list[str]) -> pd.DataFrame:
    primary = np.asarray(res.primary, dtype=float)
    geo_intera = np.asarray(res.geo_intera, dtype=float)
    frame = pd.DataFrame({"unit_id": unit_ids, "base_value": float(np.ravel(res.base_value)[0])})
    for j, player in enumerate(players):
        frame[f"primary__{player}"] = primary[:, j]
        frame[f"geo_intera__{player}"] = geo_intera[:, j]
        # Li (2024): spatially varying effect of a feature = its primary effect plus its
        # interaction with location. Raw components; no GWR smoothing applied.
        frame[f"svc__{player}"] = primary[:, j] + geo_intera[:, j]
    frame["geo_intrinsic"] = np.asarray(res.geo, dtype=float).ravel()
    return frame


def geoshapley_comparison(data: CityData, model, units: pd.DataFrame, dest: Path, seed: int,
                          timer: Timer, resume: bool = True) -> list[dict]:
    """GeoShapley on every unit, compared against Geo-SMILE on the same units."""
    out = dest / "geoshapley"
    out.mkdir(parents=True, exist_ok=True)
    n = len(data.X)
    idx = np.arange(n)
    X_gs = data.X[data.players + data.spatial_columns].reset_index(drop=True)  # coords last (GeoShapley API)

    values_path, meta_path = out / "geoshapley_values.csv", out / "geoshapley_meta.json"
    expected_ids = units["unit_id"].to_numpy()
    reuse = resume and values_path.exists()
    if reuse:  # GeoShapley depends only on the model and the units, not on any Geo-SMILE choice
        table = pd.read_csv(values_path, dtype={"unit_id": str})
        reuse = list(table["unit_id"]) == list(expected_ids)
    if reuse:
        _log(f"  - GeoShapley: reusing {values_path.name} ({len(table)} units)")
    else:
        from geoshapley import GeoShapleyTreeExplainer

        # Exact tree-path GeoShapley is computed row by row, so chunking gives identical
        # values; each chunk is checkpointed because all Seattle units take over an hour.
        chunk_dir = out / "chunks"
        chunk_dir.mkdir(exist_ok=True)
        explainer = GeoShapleyTreeExplainer(model, g=2)
        parts = []
        with timer.step(f"GeoShapley on all {n} units ({GEOSHAPLEY_CHUNK}-row chunks)"):
            for start in range(0, n, GEOSHAPLEY_CHUNK):
                stop = min(start + GEOSHAPLEY_CHUNK, n)
                chunk_path = chunk_dir / f"rows_{start:06d}_{stop:06d}.csv"
                if resume and chunk_path.exists():
                    parts.append(pd.read_csv(chunk_path, dtype={"unit_id": str}))
                    continue
                t0 = time.perf_counter()
                part = _geoshapley_frame(explainer.explain(X_gs.iloc[start:stop]), expected_ids[start:stop],
                                         data.players)
                part.to_csv(chunk_path, index=False)
                parts.append(part)
                _log(f"    rows {start:,}-{stop:,} of {n:,}: {time.perf_counter() - t0:.0f}s")
        table = pd.concat(parts, ignore_index=True)
        table.to_csv(values_path, index=False)
        meta_path.write_text(json.dumps({"method": "tree", "units": n}), encoding="utf-8")
    method = "tree"
    geo_intrinsic = table["geo_intrinsic"].to_numpy()

    sub = units.iloc[idx].reset_index(drop=True)
    corr_rows = []
    for player in data.players:
        gs_v, sm_v = table[f"svc__{player}"].to_numpy(), sub[f"feature_a__{player}"].to_numpy()
        corr_rows.append({
            "player": player,
            "signed_spearman": float(spearmanr(gs_v, sm_v)[0]),
            "signed_pearson": float(pearsonr(gs_v, sm_v)[0]),
            "abs_spearman": float(spearmanr(np.abs(gs_v), np.abs(sm_v))[0]),
            "sign_agreement": float(np.mean(np.sign(gs_v) == np.sign(sm_v))),
            "geoshapley_mean_abs": float(np.abs(gs_v).mean()),
            "geosmile_mean_abs": float(np.abs(sm_v).mean()),
        })
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(out / "geoshapley_vs_feature_a.csv", index=False)

    loc_smile = sub["feature_b__location"].to_numpy()
    location = {
        "GEO vs Feature-B location: Spearman": float(spearmanr(geo_intrinsic, loc_smile)[0]),
        "GEO vs Feature-B location: Pearson": float(pearsonr(geo_intrinsic, loc_smile)[0]),
        "GEO vs Feature-B location: sign agreement": float(np.mean(np.sign(geo_intrinsic) == np.sign(loc_smile))),
        "|GEO| vs geo-branch sensitivity: Spearman": float(spearmanr(np.abs(geo_intrinsic), sub["geo_sensitivity"])[0]),
        "|GEO| vs geo-branch sensitivity: Pearson": float(pearsonr(np.abs(geo_intrinsic), sub["geo_sensitivity"])[0]),
    }
    try:  # spatial autocorrelation of the disagreement, as in the Seattle location benchmark
        from esda.moran import Moran
        from libpysal.weights import KNN
        w = KNN.from_array(sub[data.spatial_columns].to_numpy(dtype=float), k=8)
        w.transform = "r"
        z = lambda a: (a - a.mean()) / (a.std() + 1e-12)  # noqa: E731
        moran = Moran(np.abs(z(geo_intrinsic) - z(loc_smile)), w, permutations=999)
        location.update({"Moran's I of |standardised difference|": float(moran.I),
                         "Moran's I p (permutation)": float(moran.p_sim)})
    except ImportError:
        _log("    esda/libpysal unavailable; Moran's I skipped")
    pd.DataFrame([{"metric": k, "value": v} for k, v in location.items()]).to_csv(
        out / "geoshapley_location_benchmark.csv", index=False)

    return [
        *ev.long_rows({"method": method, "units": n,
                       "mean signed Spearman vs Feature-A": float(corr["signed_spearman"].mean()),
                       "mean sign agreement vs Feature-A": float(corr["sign_agreement"].mean())},
                      "GeoShapley", "Comparison"),
        *ev.long_rows(location, "GeoShapley", "Location"),
    ]


# --------------------------------------------------------------------------

def run(city: str, *, n_perturb: int = N_PERTURB_DEFAULT, seed: int = SEED,
        skip_geoshapley: bool = False, resume: bool = True) -> None:
    run_data(load_city(city), ROOT / "outputs" / city, n_perturb=n_perturb, seed=seed,
             skip_geoshapley=skip_geoshapley, resume=resume)


def run_data(data: CityData, dest: Path, *, n_perturb: int = N_PERTURB_DEFAULT, seed: int = SEED,
             skip_geoshapley: bool = False, n_groups: int | None = _UNSET, fit=None,
             resume: bool = True) -> None:
    """Run the full pipeline on any CityData. `fit(X, y)` defaults to the published XGBoost."""
    city = data.city
    dest.mkdir(parents=True, exist_ok=True)
    timer = Timer()
    started = time.perf_counter()
    fit = fit or (lambda X, y: fit_black_box("xgboost", X, y, seed))

    _log(f"\n=== {city.upper()} Geo-SMILE pipeline ===")
    _log(f"units={len(data.X)}  players={len(data.players)}  n_perturb={n_perturb}  seed={seed}")

    with timer.step("black box: XGBoost"):
        model = fit(data.X, data.y)
        _, _, X_te, _, _, y_te = black_box_splits(data.X, data.y, seed)
        pred_te = model.predict(X_te)
        black_box = {
            "test R2": float(1 - np.sum((y_te - pred_te) ** 2) / np.sum((y_te - y_te.mean()) ** 2)),
            "test MAE": float(np.mean(np.abs(y_te - pred_te))),
            "test RMSE": float(np.sqrt(np.mean((y_te - pred_te) ** 2))),
            "test rows": int(len(X_te)),
        }

    if n_groups is _UNSET:
        n_groups = data.n_geo_groups
    if n_groups is None:
        # The spatial unit is already the player: Chicago's tracts are an areal partition,
        # so clustering them would throw away resolution the data already has.
        with timer.step(f"geo players: one per spatial unit (n={len(data.X)})"):
            frame = data.X.assign(geo_group=data.unit_id.astype(str).to_numpy())
    else:
        with timer.step(f"geo groups: KMeans k={n_groups}"):
            frame = data.X.assign(
                geo_group=ev.kmeans_spatial_groups(data.X, data.spatial_columns, n_groups, seed))

    common = dict(feature_columns=data.players, spatial_columns=data.spatial_columns, model=model,
                  spatial_unit_id="geo_group", seed=seed)
    explainer_a = GeoSMILE(X=frame, y=data.y, **common)
    explainer_b = GeoSMILE(X=frame, y=data.y, baseline=explainer_a.baseline,
                           player_groups={**{p: [p] for p in data.players}, "location": data.spatial_columns},
                           **common)

    common_run = dict(n_perturb=n_perturb, seed=seed, dest=dest, timer=timer, resume=resume)
    branches = {
        "feature_a": run_branch("feature_a", explainer_a, **common_run),
        "feature_b": run_branch("feature_b", explainer_b, **common_run),
        "geo": run_branch("geo", explainer_a, **common_run),
    }

    units = unit_table(data, frame, explainer_a, branches)
    units.to_csv(dest / "units_explanations.csv", index=False)

    rows = ev.long_rows(black_box, "Black box (XGBoost)", "Predictive")
    for branch in branches.values():
        rows += branch["rows"]
    stability = dest / "stability_boundary_holdout_summary.csv"
    if stability.exists():
        for _, r in pd.read_csv(stability).iterrows():
            metric = str(r["Metric"])
            branch = "Geo" if metric.startswith("geo_") else ("Feature-A" if metric.startswith("feature_") else "Both")
            rows.append({"Branch": branch, "Category": "Stability (ATT, boundary hold-out)",
                         "Metric": f"{metric} (mean over {int(r['N_directions'])} directions)", "Value": r["Mean"]})
    if not skip_geoshapley:
        rows += geoshapley_comparison(data, model, units, dest, seed, timer, resume=resume)

    pd.DataFrame(rows).to_csv(dest / "summary.csv", index=False)
    pd.DataFrame(timer.rows).to_csv(dest / "pipeline_timings.csv", index=False)
    (dest / "pipeline_config.json").write_text(json.dumps({
        "city": city, "seed": seed, "n_perturb": n_perturb, "n_geo_groups": n_groups,
        "consistency_seeds": list(CONSISTENCY_SEEDS), "feature_top_k": FEATURE_TOP_K, "geo_top_k": GEO_TOP_K,
        "n_random_faithfulness": N_RANDOM, "geoshapley_units": "all",
        "black_box": "xgboost", "players": data.players, "spatial_columns": data.spatial_columns,
    }, indent=2), encoding="utf-8")
    _log(f"\nFinished {city} in {round((time.perf_counter() - started) / 60, 1)} min -> {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", choices=CITIES, required=True)
    ap.add_argument("--n-perturb", type=int, default=N_PERTURB_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--skip-geoshapley", action="store_true")
    ap.add_argument("--no-resume", action="store_true",
                    help="recompute every branch instead of reloading ones that already finished")
    args = ap.parse_args()
    run(args.city, n_perturb=args.n_perturb, seed=args.seed, skip_geoshapley=args.skip_geoshapley,
        resume=not args.no_resume)


if __name__ == "__main__":
    main()
