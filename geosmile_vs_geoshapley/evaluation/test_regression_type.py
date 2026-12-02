"""Does the SURROGATE's regression family explain why Seattle's location-player
correlation with GeoShapley (0.991) is so much higher than Hull's (0.501) and
Chicago's (0.406)? Tests OLS, Ridge (the adopted choice, alpha=1), Lasso and
ElasticNet on the coordinate-included branch's "location" player, holding the
kernel fixed at inverse (the already-adopted choice) and using the SAME
sampled mask pool already in the paper -- isolating regression family as the
only varying factor. Reports both the dev/confirm-split correlation with
GeoShapley AND held-out surrogate fidelity, since a past experiment
(Stage 1, Shapley-kernel reweighting) found a lever that raised correlation
only by destroying fidelity -- any gain here needs the same check.

    py -3.13 test_regression_type.py --city hull
    py -3.13 test_regression_type.py --city chicago
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import ElasticNet, Lasso, Ridge

_REPO_ROOT = Path(__file__).resolve().parents[2]  # repo root (geosmile_vs_geoshapley/'s parent)
sys.path.insert(0, str(_REPO_ROOT / "case_studies" / "_shared"))  # reused from the root repository (geosmile_variants)
from geosmile_variants import apply_kernel
from run_surrogate_experiment import (
    OUT, build_all_pert, dev_confirm_split_rows, mask_pool_sampled, DEV_SEED, DEV_FRAC,
)

KERNEL = "inverse"  # the already-adopted choice; held fixed throughout


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def kernel_weights(masks: np.ndarray) -> np.ndarray:
    n_players = masks.shape[1]
    distance = (n_players - masks.sum(axis=1)) / n_players
    sigma = max(float(np.median(distance)), 1.0 / n_players)
    return apply_kernel(distance, KERNEL, sigma)


def run_city(city: str, configs: list[tuple[str, float]]) -> pd.DataFrame:
    if city == "hull":
        sys.path.insert(0, str(_REPO_ROOT / "case_studies" / "hull" / "core"))  # reused from the root repository
        from hull_geoshapley_benchmark import (
            load_panel, choose_feature_players, train_joint_model, predict_margin, SPATIAL_COLUMNS,
        )
        log("Hull: loading panel + refitting frozen joint model")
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
        masks = mask_pool_sampled(3000, len(all_players), seed=42)
        n_rows = len(reference)
    else:
# EARLIER GEOSHAPLEY NOTE: this script reads geosmile_v3's own tree-explainer-era
# GeoShapley output, NOT the 2024-kernel values this module's headline comparison uses
# (see results/*/geoshapley_values.csv). Not part of this vendoring pass; left pointing
# at the author's original machine location and will not resolve from a clone alone.
        sys.path.insert(0, r"D:\GEO SMILE CODE\geosmile_v3")
        from city_data import load_city
        from models import fit_black_box
        log("Chicago: loading data + refitting frozen model")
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
        masks = mask_pool_sampled(4000, len(all_players), seed=42)
        n_rows = len(reference)

    log(f"{city}: {len(masks)} masks, {n_rows} rows, building perturbation pool")
    all_pert = build_all_pert(predict_fn, reference, all_players, player_groups, baseline, masks, cols)
    weights = kernel_weights(masks)
    Y = all_pert.astype(np.float64) - original[None, :]

    n_masks = len(masks)
    rng = np.random.default_rng(42)
    order = rng.permutation(n_masks)
    a, b = int(0.6 * n_masks), int(0.8 * n_masks)
    tr, va, te = order[:a], order[a:b], order[b:]
    trva = np.concatenate([tr, va])

    dev_idx, confirm_idx = dev_confirm_split_rows(n_rows, DEV_SEED, DEV_FRAC)
    dev_mask = np.zeros(n_rows, dtype=bool); dev_mask[dev_idx] = True
    confirm_mask = ~dev_mask

    rows = []
    for model_name, alpha in configs:
        t0 = time.perf_counter()
        coef_all = np.empty((n_rows, len(all_players)))
        intercept_all = np.empty(n_rows)
        for i in range(n_rows):
            if model_name == "ols":
                m = Ridge(alpha=0.0)
            elif model_name == "ridge":
                m = Ridge(alpha=alpha)
            elif model_name == "lasso":
                m = Lasso(alpha=alpha, max_iter=5000)
            else:
                m = ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=5000)
            m.fit(masks[trva], Y[trva, i], sample_weight=weights[trva])
            coef_all[i] = m.coef_
            intercept_all[i] = m.intercept_
        loc_coef = coef_all[:, location_idx]
        dev_r = pearsonr(loc_coef[dev_mask], geoshapley[dev_mask])[0]
        confirm_r = pearsonr(loc_coef[confirm_mask], geoshapley[confirm_mask])[0]
        pred_te = masks[te] @ coef_all.T + intercept_all[None, :]  # (n_te, n_rows)
        actual_te = Y[te]
        w_te = np.clip(weights[te], 1e-8, None)
        resid = actual_te - pred_te
        ss_res = np.sum(w_te[:, None] * resid ** 2)
        mean_w = np.average(actual_te, axis=0, weights=w_te)
        ss_tot = np.sum(w_te[:, None] * (actual_te - mean_w[None, :]) ** 2)
        fid = 1.0 - ss_res / ss_tot
        rows.append({"city": city, "model": model_name, "alpha": alpha,
                     "dev_pearson": dev_r, "confirm_pearson": confirm_r, "fidelity_r2": fid,
                     "seconds": round(time.perf_counter() - t0, 1)})
        log(f"  {model_name}(alpha={alpha}): confirm r={confirm_r:.3f} fidelity={fid:.3f} "
            f"({time.perf_counter() - t0:.0f}s)")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{city}_regression_type_sweep.csv", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=["hull", "chicago"], required=True)
    args = ap.parse_args()
    configs = [
        ("ols", 0.0),
        ("ridge", 1.0),
        ("lasso", 0.001),
        ("lasso", 0.01),
        ("elasticnet", 0.001),
        ("elasticnet", 0.01),
    ]
    out = run_city(args.city, configs)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
