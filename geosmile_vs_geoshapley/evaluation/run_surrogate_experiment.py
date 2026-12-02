"""Stage 1 (cheap) factorial sweep over Geo-SMILE's coordinate-included
surrogate: kernel (M3) x Ridge alpha (M4) x coalition coverage (M6 --
exhaustive vs the existing sampled budget), isolating which of these three
choices (if any) explains the location-player gap against GeoShapley reported
in the paper, for Hull and Chicago.

M2 (signed response) needs no experiment: it is already how both cities'
local per-row effects are computed (geosmile.py:GeoSMILE.local_effects uses
`perturbed - original`, and Hull's coordinate_included_branch uses the same
construction) -- see the module docstring in geosmile_variants.py.

M1 (background-distribution masking) and M5 (interaction terms) are bigger,
separate experiments (new model.predict() calls / new surrogate structure)
and are NOT run here.

Protocol (matches what was asked for):
  * Frozen models: Hull and Chicago's models are refit with the exact seed/
    hyperparameters already used for the paper (bit-identical predictions,
    checked against the saved units_explanations.csv / GeoShapley cache).
  * Dev / confirmation split: Chicago splits tracts (iid rows) 70/30 at
    random (seed 123). Hull splits whole LSOAs 70/30 (seed 123) so every
    month of a given LSOA stays on one side -- no row leaks across the split
    via its own spatial unit.
  * The winning (kernel, alpha, coalition) config is chosen by DEV Pearson r
    against GeoShapley's phi_GEO, then its CONFIRMATION-split r is reported
    as the honest number (not the number used to pick it).
  * Hull reports both row-level and LSOA-aggregated r, as the paper does.

    py -3.13 run_surrogate_experiment.py
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[2]  # repo root (geosmile_vs_geoshapley/'s parent)

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(_REPO_ROOT / "case_studies" / "_shared"))  # reused from the root repository (geosmile_variants)
from geosmile_variants import apply_kernel, batched_local_coefficients, exhaustive_mask_pool

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results" / "cross_case_comparison" / "surrogate_experiment"
OUT.mkdir(parents=True, exist_ok=True)

ALPHAS = (0.1, 1.0, 3.0, 10.0)
KERNELS = ("rbf", "laplace", "inverse", "uniform", "shapley")
DEV_SEED = 123
DEV_FRAC = 0.70


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def mask_pool_sampled(n_masks: int, n_players: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    masks = rng.integers(0, 2, size=(n_masks, n_players), dtype=np.int8)
    masks[0] = 1
    masks[1] = 0
    return np.unique(masks, axis=0)


def build_all_pert(predict_fn, reference: pd.DataFrame, all_players: list[str],
                    player_groups: dict[str, list[str]], baseline: pd.Series,
                    masks: np.ndarray, cols: list[str]) -> np.ndarray:
    """(n_masks, n_rows) matrix of predictions with each mask's masked-out
    players (0 = masked) set to `baseline`. 1 = KEPT (mask_pool convention)."""
    n_rows = len(reference)
    all_pert = np.empty((len(masks), n_rows), dtype=np.float32)
    for i, mask in enumerate(masks):
        perturbed = reference.copy()
        for j, player in enumerate(all_players):
            if mask[j] == 1:
                continue
            for col in player_groups[player]:
                perturbed[col] = baseline[col]
        all_pert[i] = predict_fn(perturbed[cols])
        if (i + 1) % 500 == 0:
            log(f"    perturbation {i + 1}/{len(masks)}")
    return all_pert


def evaluate_config(masks: np.ndarray, all_pert: np.ndarray, original: np.ndarray,
                     location_idx: int, kernel: str, alpha: float) -> np.ndarray:
    """Return the per-row LOCAL coefficient for the location player under one
    (kernel, alpha) config, for every row, via the batched closed-form solve."""
    n_players = masks.shape[1]
    n_masked = n_players - masks.sum(axis=1)  # 0 = kept, so "masked out" count
    distance = n_masked / n_players
    if kernel == "shapley":
        kept = masks.sum(axis=1)  # shapley weighting is usually stated on |kept|
        w = apply_kernel(None, "shapley", 1.0, n_players=n_players, n_masked=kept)
    else:
        sigma = max(float(np.median(distance)), 1.0 / n_players)
        w = apply_kernel(distance, kernel, sigma)
    Y = all_pert.astype(np.float64) - original[None, :]
    coefs = batched_local_coefficients(masks.astype(float), w, alpha, Y)
    return coefs[:, location_idx]


def dev_confirm_split_rows(n: int, seed: int, frac: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    cut = int(round(frac * n))
    return order[:cut], order[cut:]


def run_sweep(label: str, masks: np.ndarray, all_pert: np.ndarray, original: np.ndarray,
              location_idx: int, geoshapley: np.ndarray, dev_mask: np.ndarray,
              confirm_mask: np.ndarray, coalition: str) -> pd.DataFrame:
    rows = []
    for kernel, alpha in itertools.product(KERNELS, ALPHAS):
        t0 = time.perf_counter()
        loc_coef = evaluate_config(masks, all_pert, original, location_idx, kernel, alpha)
        dev_r = pearsonr(loc_coef[dev_mask], geoshapley[dev_mask])[0]
        confirm_r = pearsonr(loc_coef[confirm_mask], geoshapley[confirm_mask])[0]
        rows.append({
            "pool": label, "coalition": coalition, "kernel": kernel, "alpha": alpha,
            "dev_pearson": dev_r, "confirm_pearson": confirm_r,
            "seconds": round(time.perf_counter() - t0, 3),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Chicago
# ---------------------------------------------------------------------------

def run_chicago() -> pd.DataFrame:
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

    dev_idx, confirm_idx = dev_confirm_split_rows(len(reference), DEV_SEED, DEV_FRAC)
    dev_mask = np.zeros(len(reference), dtype=bool); dev_mask[dev_idx] = True
    confirm_mask = ~dev_mask

    results = []
    for coalition in ("sampled", "exhaustive"):
        log(f"Chicago [{coalition}]: building perturbation pool")
        masks = (mask_pool_sampled(4000, len(all_players), seed=42) if coalition == "sampled"
                 else exhaustive_mask_pool(len(all_players)))
        log(f"  {len(masks)} masks")
        all_pert = build_all_pert(predict_fn, reference, all_players, player_groups, baseline, masks, cols)
        sweep = run_sweep("chicago", masks, all_pert, original, location_idx, geoshapley,
                          dev_mask, confirm_mask, coalition)
        results.append(sweep)
    out = pd.concat(results, ignore_index=True)
    out.to_csv(OUT / "chicago_kernel_alpha_coalition_sweep.csv", index=False)
    log(f"Chicago sweep saved ({len(out)} configs)")
    return out


# ---------------------------------------------------------------------------
# Hull
# ---------------------------------------------------------------------------

def run_hull() -> pd.DataFrame:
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

    lsoas = sorted(panel["lsoa21cd"].astype(str).unique())
    rng = np.random.default_rng(DEV_SEED)
    order = rng.permutation(len(lsoas))
    cut = int(round(DEV_FRAC * len(lsoas)))
    dev_lsoas = set(np.array(lsoas)[order[:cut]])
    row_lsoa = panel["lsoa21cd"].astype(str).to_numpy()
    dev_mask = np.array([code in dev_lsoas for code in row_lsoa])
    confirm_mask = ~dev_mask

    results = []
    for coalition in ("sampled", "exhaustive"):
        log(f"Hull [{coalition}]: building perturbation pool")
        masks = (mask_pool_sampled(3000, len(all_players), seed=42) if coalition == "sampled"
                 else exhaustive_mask_pool(len(all_players)))
        log(f"  {len(masks)} masks")
        all_pert = build_all_pert(predict_fn, reference, all_players, player_groups, baseline, masks, cols)
        sweep = run_sweep("hull_row", masks, all_pert, original, location_idx, geoshapley,
                          dev_mask, confirm_mask, coalition)
        results.append(sweep)

        # LSOA-aggregated version (mean over months), the paper's primary resolution.
        best_rows = []
        n_players_eff = len(all_players)
        n_masked = n_players_eff - masks.sum(axis=1)
        distance = n_masked / n_players_eff
        for kernel, alpha in itertools.product(KERNELS, ALPHAS):
            if kernel == "shapley":
                kept = masks.sum(axis=1)
                w = apply_kernel(None, "shapley", 1.0, n_players=n_players_eff, n_masked=kept)
            else:
                sigma = max(float(np.median(distance)), 1.0 / n_players_eff)
                w = apply_kernel(distance, kernel, sigma)
            Y = all_pert.astype(np.float64) - original[None, :]
            coefs = batched_local_coefficients(masks.astype(float), w, alpha, Y)
            loc_coef = coefs[:, location_idx]
            frame = pd.DataFrame({"lsoa21cd": row_lsoa, "loc_coef": loc_coef, "gs": geoshapley})
            agg = frame.groupby("lsoa21cd").mean()
            dev_codes = dev_lsoas
            confirm_codes = set(lsoas) - dev_lsoas
            dev_r = pearsonr(agg.loc[list(dev_codes), "loc_coef"], agg.loc[list(dev_codes), "gs"])[0]
            confirm_r = pearsonr(agg.loc[list(confirm_codes), "loc_coef"], agg.loc[list(confirm_codes), "gs"])[0]
            best_rows.append({"pool": "hull_lsoa", "coalition": coalition, "kernel": kernel, "alpha": alpha,
                              "dev_pearson": dev_r, "confirm_pearson": confirm_r})
        results.append(pd.DataFrame(best_rows))

    out = pd.concat(results, ignore_index=True)
    out.to_csv(OUT / "hull_kernel_alpha_coalition_sweep.csv", index=False)
    log(f"Hull sweep saved ({len(out)} configs)")
    return out


def summarize(df: pd.DataFrame, pool: str, baseline_kernel="inverse", baseline_alpha=1.0,
              baseline_coalition="sampled") -> None:
    sub = df[df["pool"] == pool]
    baseline = sub[(sub.kernel == baseline_kernel) & (sub.alpha == baseline_alpha)
                  & (sub.coalition == baseline_coalition)]
    best_by_dev = sub.sort_values("dev_pearson", ascending=False).iloc[0]
    print(f"\n=== {pool} ===")
    if len(baseline):
        b = baseline.iloc[0]
        print(f"  current design ({baseline_kernel}, alpha={baseline_alpha}, {baseline_coalition}): "
              f"dev r={b.dev_pearson:.3f}  confirm r={b.confirm_pearson:.3f}")
    print(f"  best-on-dev config: kernel={best_by_dev.kernel}, alpha={best_by_dev.alpha}, "
          f"coalition={best_by_dev.coalition}: dev r={best_by_dev.dev_pearson:.3f}  "
          f"confirm r={best_by_dev.confirm_pearson:.3f}  <- HONEST (held-out) number")


def main() -> None:
    chicago = run_chicago()
    summarize(chicago, "chicago")
    hull = run_hull()
    summarize(hull, "hull_row")
    summarize(hull, "hull_lsoa")


if __name__ == "__main__":
    main()
