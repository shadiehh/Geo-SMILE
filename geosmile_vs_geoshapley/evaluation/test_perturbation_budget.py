"""Does more (or fewer) perturbation coalitions change the location-player
correlation with GeoShapley? Kernel=inverse and Ridge alpha=1 held fixed
(the adopted choices); only the sampled mask budget N varies.

    py -3.13 test_perturbation_budget.py --city hull
    py -3.13 test_perturbation_budget.py --city chicago
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

_REPO_ROOT = Path(__file__).resolve().parents[2]  # repo root (geosmile_vs_geoshapley/'s parent)
sys.path.insert(0, str(_REPO_ROOT / "case_studies" / "_shared"))  # reused from the root repository (geosmile_variants)
from geosmile_variants import apply_kernel, batched_local_coefficients, _prep_hat
from run_surrogate_experiment import (
    OUT, build_all_pert, dev_confirm_split_rows, mask_pool_sampled, DEV_SEED, DEV_FRAC,
)

KERNEL, ALPHA = "inverse", 1.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def evaluate(masks: np.ndarray, all_pert: np.ndarray, original: np.ndarray, location_idx: int):
    n_players = masks.shape[1]
    distance = (n_players - masks.sum(axis=1)) / n_players
    sigma = max(float(np.median(distance)), 1.0 / n_players)
    w = apply_kernel(distance, KERNEL, sigma)
    Y = all_pert.astype(np.float64) - original[None, :]
    coefs = batched_local_coefficients(masks.astype(float), w, ALPHA, Y)
    loc_coef = coefs[:, location_idx]

    rng = np.random.default_rng(42)
    n = len(masks)
    order = rng.permutation(n)
    a, b = int(0.6 * n), int(0.8 * n)
    tr, va, te = order[:a], order[a:b], order[b:]
    trva = np.concatenate([tr, va])
    Xc, x_off, A = _prep_hat(masks[trva].astype(float), w[trva], ALPHA)
    y_off = (w[trva] @ Y[trva]) / w[trva].sum()
    Yc = Y[trva] - y_off[None, :]
    RHS = Xc.T @ (w[trva][:, None] * Yc)
    Beta = np.linalg.solve(A, RHS)
    intercept = y_off - x_off @ Beta
    pred_te = masks[te].astype(float) @ Beta + intercept[None, :]
    actual_te = Y[te]
    w_te = np.clip(w[te], 1e-8, None)
    resid = actual_te - pred_te
    ss_res = np.sum(w_te[:, None] * resid ** 2)
    mean_w = np.average(actual_te, axis=0, weights=w_te)
    ss_tot = np.sum(w_te[:, None] * (actual_te - mean_w[None, :]) ** 2)
    fid = 1.0 - ss_res / ss_tot
    return loc_coef, fid


def run_city(city: str, budgets: list[int]) -> pd.DataFrame:
    if city == "hull":
        sys.path.insert(0, str(_REPO_ROOT / "case_studies" / "hull" / "core"))  # reused from the root repository
        from hull_geoshapley_benchmark import (
            load_panel, choose_feature_players, train_joint_model, predict_margin, SPATIAL_COLUMNS,
        )
        panel = load_panel()
        players = choose_feature_players(panel)
        model, train, validation, test, _ = train_joint_model(panel, players)
        cols = players + SPATIAL_COLUMNS
        reference = panel[cols].reset_index(drop=True)
        original = predict_margin(model, reference)
        baseline = panel.loc[train, cols].median()
        all_players = players + ["location"]
        player_groups = {**{p: [p] for p in players}, "location": SPATIAL_COLUMNS}
        location_idx = all_players.index("location")
        gs_raw = pd.read_csv(
# SUPERSEDED HULL NOTE: reads the older hull_geoshapley_benchmark.py pipeline's own
# output (superseded by run_comparison_arm.py / spatial_gain9 for the headline numbers).
# Not vendored; will not resolve from a clone alone.
            r"D:\GEO SMILE CODE\Geo-SMILE-GeoShapley-3City\outputs\hull\geoshapley\geoshapley_values.csv",
            dtype={"unit_id": str})
        gs_raw["lsoa21cd"] = gs_raw["unit_id"].str.split("__").str[0]
        gs_raw["month"] = gs_raw["unit_id"].str.split("__").str[1]
        row_ids = panel["lsoa21cd"].astype(str) + "__" + panel["month"].dt.strftime("%Y-%m")
        geoshapley = gs_raw.set_index("unit_id").loc[row_ids, "geo_intrinsic"].to_numpy(dtype=float)

        def predict_fn(X):
            return predict_margin(model, X)
        n_rows = len(reference)
    else:
# EARLIER GEOSHAPLEY NOTE: this script reads geosmile_v3's own tree-explainer-era
# GeoShapley output, NOT the 2024-kernel values this module's headline comparison uses
# (see results/*/geoshapley_values.csv). Not part of this vendoring pass; left pointing
# at the author's original machine location and will not resolve from a clone alone.
        sys.path.insert(0, r"D:\GEO SMILE CODE\geosmile_v3")
        from city_data import load_city
        from models import fit_black_box
        data = load_city("chicago")
        model = fit_black_box("xgboost", data.X, data.y, seed=42)
        cols = data.players + data.spatial_columns
        reference = data.X[cols].reset_index(drop=True)
        original = np.asarray(model.predict(reference), float)
        baseline = data.X[cols].median()
        all_players = data.players + ["location"]
        player_groups = {**{p: [p] for p in data.players}, "location": data.spatial_columns}
        location_idx = all_players.index("location")
        gs = pd.read_csv(r"D:\GEO SMILE CODE\geosmile_v3\outputs\chicago\geoshapley\geoshapley_values.csv",
                          dtype={"unit_id": str})
        gs = gs.set_index("unit_id").loc[data.unit_id.astype(str)]
        geoshapley = gs["geo_intrinsic"].to_numpy(dtype=float)

        def predict_fn(X):
            return np.asarray(model.predict(X), float)
        n_rows = len(reference)

    dev_idx, confirm_idx = dev_confirm_split_rows(n_rows, DEV_SEED, DEV_FRAC)
    dev_mask = np.zeros(n_rows, dtype=bool); dev_mask[dev_idx] = True
    confirm_mask = ~dev_mask

    rows = []
    for n_budget in budgets:
        t0 = time.perf_counter()
        masks = mask_pool_sampled(n_budget, len(all_players), seed=42)
        log(f"{city}: N={n_budget} -> {len(masks)} unique masks, building pool")
        all_pert = build_all_pert(predict_fn, reference, all_players, player_groups, baseline, masks, cols)
        loc_coef, fid = evaluate(masks, all_pert, original, location_idx)
        dev_r = pearsonr(loc_coef[dev_mask], geoshapley[dev_mask])[0]
        confirm_r = pearsonr(loc_coef[confirm_mask], geoshapley[confirm_mask])[0]
        rows.append({"city": city, "N_requested": n_budget, "n_unique_masks": len(masks),
                     "dev_pearson": dev_r, "confirm_pearson": confirm_r, "fidelity_r2": fid,
                     "seconds": round(time.perf_counter() - t0, 1)})
        log(f"  N={n_budget}: confirm r={confirm_r:.3f} fidelity={fid:.3f} ({time.perf_counter() - t0:.0f}s)")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{city}_perturbation_budget_sweep.csv", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=["hull", "chicago"], required=True)
    args = ap.parse_args()
    budgets = [500, 1000, 2000, 4000, 8000] if args.city == "chicago" else [500, 1000, 2000, 4000, 6000]
    out = run_city(args.city, budgets)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
