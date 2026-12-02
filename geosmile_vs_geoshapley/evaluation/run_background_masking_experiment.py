"""Stage 2: M1 -- background-distribution masking vs. the paper's current
single-median-point masking, for Hull and Chicago.

Unlike Stage 1 (kernel/alpha/coalition reweighting, which needed no new
predictions), this changes what gets computed: instead of masking a player to
one baseline vector, a mask's response is averaged over K reference rows
drawn from the model's own population (Chicago: drawn from the full explained
set, matching the existing median's population; Hull: drawn from the model's
TRAIN split, matching how hull_geoshapley_benchmark.py's baseline is already
defined) -- the interventional/marginal-expectation convention SHAP uses.

For a fixed mask, the K-background response is ONE enlarged predict() call
(K*n_rows stacked) rather than K separate calls, to keep the per-call
overhead that dominated Hull's Stage-1 timings from multiplying by K.

Kernel and alpha are held at the paper's current design (inverse, alpha=1.0)
throughout, specifically so M1's own effect is isolated from Stage 1's
kernel-driven, fidelity-costly result. Fidelity (held-out-mask weighted R2)
is reported alongside correlation from the start, per the fidelity check that
Stage 1 only added after the fact.

    py -3.13 run_background_masking_experiment.py --k 20 50
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[2]  # repo root (geosmile_vs_geoshapley/'s parent)

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, str(_REPO_ROOT / "case_studies" / "_shared"))  # reused from the root repository (geosmile_variants)
from geosmile_variants import apply_kernel, _prep_hat
from run_surrogate_experiment import (
    mask_pool_sampled, dev_confirm_split_rows, DEV_SEED, DEV_FRAC, OUT,
)

KERNEL, ALPHA = "inverse", 1.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_all_pert_background(predict_fn, reference: pd.DataFrame, all_players: list[str],
                               player_groups: dict[str, list[str]], backgrounds: pd.DataFrame,
                               masks: np.ndarray, cols: list[str]) -> np.ndarray:
    """(n_masks, n_rows) matrix; each mask's response averaged over all K
    rows of `backgrounds` (one enlarged predict() call per mask, not K)."""
    n_rows = len(reference)
    K = len(backgrounds)
    ref_np = reference[cols].to_numpy(dtype=float)
    bg_np = backgrounds[cols].to_numpy(dtype=float)
    col_index = {c: i for i, c in enumerate(cols)}
    all_pert = np.empty((len(masks), n_rows), dtype=np.float32)
    for i, mask in enumerate(masks):
        masked_cols = [c for j, player in enumerate(all_players) if mask[j] == 0
                       for c in player_groups[player]]
        big = np.tile(ref_np, (K, 1))  # (K*n_rows, n_cols)
        for c in masked_cols:
            j = col_index[c]
            # row block k (rows k*n_rows:(k+1)*n_rows) gets background k's value for col c
            big[:, j] = np.repeat(bg_np[:, j], n_rows)
        big_df = pd.DataFrame(big, columns=cols)
        pred = predict_fn(big_df).reshape(K, n_rows)
        all_pert[i] = pred.mean(axis=0)
        if (i + 1) % 200 == 0:
            log(f"    perturbation {i + 1}/{len(masks)} (K={K})")
    return all_pert


def fidelity(masks: np.ndarray, all_pert: np.ndarray, original: np.ndarray,
             kernel: str, alpha: float, seed: int = 42) -> float:
    n = len(masks)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    a, b = int(0.6 * n), int(0.8 * n)
    tr, va, te = order[:a], order[a:b], order[b:]
    trva = np.concatenate([tr, va])
    n_players = masks.shape[1]
    n_masked = n_players - masks.sum(axis=1)
    distance = n_masked / n_players
    if kernel == "shapley":
        kept = masks.sum(axis=1)
        w_full = apply_kernel(None, "shapley", 1.0, n_players=n_players, n_masked=kept)
    else:
        sigma = max(float(np.median(distance[trva])), 1.0 / n_players)
        w_full = apply_kernel(distance, kernel, sigma)
    Y = all_pert.astype(np.float64) - original[None, :]
    Xc, x_off, A = _prep_hat(masks[trva].astype(float), w_full[trva], alpha)
    y_off = (w_full[trva] @ Y[trva]) / w_full[trva].sum()
    Yc = Y[trva] - y_off[None, :]
    RHS = Xc.T @ (w_full[trva][:, None] * Yc)
    Beta = np.linalg.solve(A, RHS)
    intercept = y_off - x_off @ Beta

    Xte = masks[te].astype(float)
    pred = Xte @ Beta + intercept[None, :]
    actual = Y[te]
    w_te = np.clip(w_full[te], 1e-8, None)
    resid = actual - pred
    ss_res = np.sum(w_te[:, None] * resid ** 2)
    mean_w = np.average(actual, axis=0, weights=w_te)
    ss_tot = np.sum(w_te[:, None] * (actual - mean_w[None, :]) ** 2)
    return 1.0 - ss_res / ss_tot


def local_coefficients(masks: np.ndarray, all_pert: np.ndarray, original: np.ndarray,
                        kernel: str, alpha: float) -> np.ndarray:
    n_players = masks.shape[1]
    n_masked = n_players - masks.sum(axis=1)
    distance = n_masked / n_players
    if kernel == "shapley":
        kept = masks.sum(axis=1)
        w = apply_kernel(None, "shapley", 1.0, n_players=n_players, n_masked=kept)
    else:
        sigma = max(float(np.median(distance)), 1.0 / n_players)
        w = apply_kernel(distance, kernel, sigma)
    Y = all_pert.astype(np.float64) - original[None, :]
    Xc, x_off, A = _prep_hat(masks.astype(float), w, alpha)
    y_off = (w @ Y) / w.sum()
    Yc = Y - y_off[None, :]
    RHS = Xc.T @ (w[:, None] * Yc)
    Beta = np.linalg.solve(A, RHS)
    return Beta.T  # (n_rows, n_players)


# ---------------------------------------------------------------------------

def run_chicago(ks: list[int]) -> pd.DataFrame:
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
    all_players = data.players + ["location"]
    player_groups = {**{p: [p] for p in data.players}, "location": data.spatial_columns}
    location_idx = all_players.index("location")

    gs = pd.read_csv(r"D:\GEO SMILE CODE\geosmile_v3\outputs\chicago\geoshapley\geoshapley_values.csv",
                      dtype={"unit_id": str})
    gs = gs.set_index("unit_id").loc[data.unit_id.astype(str)]
    geoshapley = gs["geo_intrinsic"].to_numpy(dtype=float)

    def predict_fn(X):
        return np.asarray(model.predict(X), float)

    dev_idx, confirm_idx = dev_confirm_split_rows(len(reference), DEV_SEED, DEV_FRAC)
    dev_mask = np.zeros(len(reference), dtype=bool); dev_mask[dev_idx] = True
    confirm_mask = ~dev_mask

    masks = mask_pool_sampled(4000, len(all_players), seed=42)
    log(f"Chicago: {len(masks)} masks (same sampled budget as Stage 1 / the paper)")

    rows = []
    # K=1 baseline: the existing single-median-point design, for direct comparison.
    baseline_pt = data.X[cols].median().to_frame().T
    baseline_pt = pd.concat([baseline_pt] * 1, ignore_index=True)
    for K, backgrounds in [(1, baseline_pt)] + [
        (k, data.X[cols].sample(k, random_state=7)) for k in ks
    ]:
        log(f"Chicago: building background-masked pool, K={K}")
        all_pert = build_all_pert_background(predict_fn, reference, all_players, player_groups,
                                              backgrounds, masks, cols)
        loc_coef = local_coefficients(masks, all_pert, original, KERNEL, ALPHA)[:, location_idx]
        dev_r = pearsonr(loc_coef[dev_mask], geoshapley[dev_mask])[0]
        confirm_r = pearsonr(loc_coef[confirm_mask], geoshapley[confirm_mask])[0]
        fid = fidelity(masks, all_pert, original, KERNEL, ALPHA)
        rows.append({"city": "chicago", "K": K, "dev_pearson": dev_r, "confirm_pearson": confirm_r,
                     "fidelity_r2": fid})
        log(f"  K={K}: dev r={dev_r:.3f} confirm r={confirm_r:.3f} fidelity R2={fid:.3f}")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "chicago_background_masking_sweep.csv", index=False)
    return out


def run_seattle(ks: list[int]) -> pd.DataFrame:
    """Sanity check only: Seattle's agreement is already excellent (r=0.991);
    the priority here is confirming M1 does not DEGRADE it, not improving it."""
    sys.path.insert(0, r"D:\GEO SMILE CODE\geosmile_v3")
    from city_data import load_city
    from models import fit_black_box

    log("Seattle: loading data + refitting frozen model")
    data = load_city("seattle")
    model = fit_black_box("xgboost", data.X, data.y, seed=42)
    cols = data.players + data.spatial_columns
    reference = data.X[cols].reset_index(drop=True)
    original = np.asarray(model.predict(reference), float)
    all_players = data.players + ["location"]
    player_groups = {**{p: [p] for p in data.players}, "location": data.spatial_columns}
    location_idx = all_players.index("location")

    gs = pd.read_csv(r"D:\GEO SMILE CODE\geosmile_v3\outputs\seattle\geoshapley\geoshapley_values.csv",
                      dtype={"unit_id": str})
    gs = gs.set_index("unit_id").loc[data.unit_id.astype(str)]
    geoshapley = gs["geo_intrinsic"].to_numpy(dtype=float)

    def predict_fn(X):
        return np.asarray(model.predict(X), float)

    dev_idx, confirm_idx = dev_confirm_split_rows(len(reference), DEV_SEED, DEV_FRAC)
    dev_mask = np.zeros(len(reference), dtype=bool); dev_mask[dev_idx] = True
    confirm_mask = ~dev_mask

    masks = mask_pool_sampled(4000, len(all_players), seed=42)
    log(f"Seattle: {len(masks)} masks")

    rows = []
    baseline_pt = data.X[cols].median().to_frame().T
    for K, backgrounds in [(1, baseline_pt)] + [
        (k, data.X[cols].sample(k, random_state=7)) for k in ks
    ]:
        log(f"Seattle: building background-masked pool, K={K}")
        all_pert = build_all_pert_background(predict_fn, reference, all_players, player_groups,
                                              backgrounds, masks, cols)
        loc_coef = local_coefficients(masks, all_pert, original, KERNEL, ALPHA)[:, location_idx]
        dev_r = pearsonr(loc_coef[dev_mask], geoshapley[dev_mask])[0]
        confirm_r = pearsonr(loc_coef[confirm_mask], geoshapley[confirm_mask])[0]
        fid = fidelity(masks, all_pert, original, KERNEL, ALPHA)
        rows.append({"city": "seattle", "K": K, "dev_pearson": dev_r, "confirm_pearson": confirm_r,
                     "fidelity_r2": fid})
        log(f"  K={K}: dev r={dev_r:.3f} confirm r={confirm_r:.3f} fidelity R2={fid:.3f}")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "seattle_background_masking_sweep.csv", index=False)
    return out


def run_hull(ks: list[int]) -> pd.DataFrame:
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

    lsoas = sorted(panel["lsoa21cd"].astype(str).unique())
    rng = np.random.default_rng(DEV_SEED)
    order = rng.permutation(len(lsoas))
    cut = int(round(DEV_FRAC * len(lsoas)))
    dev_lsoas = set(np.array(lsoas)[order[:cut]])
    confirm_lsoas = set(lsoas) - dev_lsoas
    row_lsoa = panel["lsoa21cd"].astype(str).to_numpy()
    dev_mask = np.array([code in dev_lsoas for code in row_lsoa])
    confirm_mask = ~dev_mask

    masks = mask_pool_sampled(3000, len(all_players), seed=42)
    log(f"Hull: {len(masks)} masks (same sampled budget as Stage 1 / the paper)")

    rows = []
    train_pool = panel.loc[train, cols]
    baseline_pt = train_pool.median().to_frame().T
    for K, backgrounds in [(1, baseline_pt)] + [
        (k, train_pool.sample(k, random_state=7)) for k in ks
    ]:
        log(f"Hull: building background-masked pool, K={K}")
        all_pert = build_all_pert_background(predict_fn, reference, all_players, player_groups,
                                              backgrounds, masks, cols)
        loc_coef_all = local_coefficients(masks, all_pert, original, KERNEL, ALPHA)[:, location_idx]
        dev_r_row = pearsonr(loc_coef_all[dev_mask], geoshapley[dev_mask])[0]
        confirm_r_row = pearsonr(loc_coef_all[confirm_mask], geoshapley[confirm_mask])[0]
        frame = pd.DataFrame({"lsoa21cd": row_lsoa, "loc_coef": loc_coef_all, "gs": geoshapley})
        agg = frame.groupby("lsoa21cd").mean()
        dev_r_lsoa = pearsonr(agg.loc[list(dev_lsoas), "loc_coef"], agg.loc[list(dev_lsoas), "gs"])[0]
        confirm_r_lsoa = pearsonr(agg.loc[list(confirm_lsoas), "loc_coef"], agg.loc[list(confirm_lsoas), "gs"])[0]
        fid = fidelity(masks, all_pert, original, KERNEL, ALPHA)
        rows.append({"city": "hull", "K": K, "dev_pearson_row": dev_r_row, "confirm_pearson_row": confirm_r_row,
                     "dev_pearson_lsoa": dev_r_lsoa, "confirm_pearson_lsoa": confirm_r_lsoa, "fidelity_r2": fid})
        log(f"  K={K}: row confirm r={confirm_r_row:.3f}  lsoa confirm r={confirm_r_lsoa:.3f}  "
            f"fidelity R2={fid:.3f}")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "hull_background_masking_sweep.csv", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[20, 50])
    ap.add_argument("--city", choices=["chicago", "hull", "seattle", "both"], default="both")
    args = ap.parse_args()
    if args.city in ("chicago", "both"):
        chi = run_chicago(args.k)
        print(chi.to_string(index=False))
    if args.city in ("hull", "both"):
        hull = run_hull(args.k)
        print(hull.to_string(index=False))
    if args.city == "seattle":
        sea = run_seattle(args.k)
        print(sea.to_string(index=False))


if __name__ == "__main__":
    main()
