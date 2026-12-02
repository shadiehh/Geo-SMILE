"""Stability of the interaction-screening estimator.

Rank agreement over 8-10 predictors in one run is suggestive but does not show
the estimator is stable. This tests three things a reviewer would ask for:

  seeds    5 independent perturbation pools -> does the ranking hold?
  alpha    Ridge penalty 0.1 / 1 / 3 / 10   -> is it a regularisation artefact?
  fidelity held-out surrogate R2 with and WITHOUT the interaction block, so the
           added columns are shown to earn their place rather than just fit noise.

    py -3.13 test_interaction_stability.py --city chicago
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[2]  # repo root (geosmile_vs_geoshapley/'s parent)

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(_REPO_ROOT / "case_studies" / "_shared"))  # reused from the root repository (geosmile_variants)
from geosmile_variants import apply_kernel, batched_local_coefficients, _prep_hat
from run_surrogate_experiment import build_all_pert, mask_pool_sampled

PROJECT = Path(__file__).resolve().parents[1]
# EARLIER GEOSHAPLEY NOTE: this script reads geosmile_v3's own tree-explainer-era
# GeoShapley output, NOT the 2024-kernel values this module's headline comparison uses
# (see results/*/geoshapley_values.csv). Not part of this vendoring pass; left pointing
# at the author's original machine location and will not resolve from a clone alone.
GEOSMILE_V3 = Path(r"D:\GEO SMILE CODE\geosmile_v3")
HULL_CORE = _REPO_ROOT / "case_studies" / "hull" / "core"  # reused from the root repository, FIXED sign convention
OUT = PROJECT / "results" / "cross_case_comparison" / "tables"
KERNEL = "inverse"
SEEDS = (42, 52, 62, 72, 82)
ALPHAS = (0.1, 1.0, 3.0, 10.0)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def setup(city: str):
    if city == "hull":
        sys.path.insert(0, str(HULL_CORE))
        from hull_geoshapley_benchmark import (
            load_panel, choose_feature_players, train_joint_model, predict_margin, SPATIAL_COLUMNS)
        panel = load_panel()
        players = choose_feature_players(panel)
        model, train, _, _, _ = train_joint_model(panel, players)
        cols = players + SPATIAL_COLUMNS
        ref = panel[cols].reset_index(drop=True)
        orig = predict_margin(model, ref)
        base = panel.loc[train, cols].median()
        gs = pd.read_csv(PROJECT / "outputs" / "hull" / "geoshapley" / "geoshapley_values.csv",
                         dtype={"unit_id": str})
        ids = panel["lsoa21cd"].astype(str) + "__" + panel["month"].dt.strftime("%Y-%m")
        gs = gs.set_index("unit_id").loc[ids]
        pred = lambda X: predict_margin(model, X)   # noqa: E731
        n_masks, spatial = 3000, SPATIAL_COLUMNS
    else:
        sys.path.insert(0, str(GEOSMILE_V3))
        from city_data import load_city
        from models import fit_black_box
        d = load_city(city)
        model = fit_black_box("xgboost", d.X, d.y, seed=42)
        players, spatial = d.players, d.spatial_columns
        cols = players + spatial
        ref = d.X[cols].reset_index(drop=True)
        orig = np.asarray(model.predict(ref), float)
        base = d.X[cols].median()
        gs = pd.read_csv(GEOSMILE_V3 / "outputs" / city / "geoshapley" / "geoshapley_values.csv",
                         dtype={"unit_id": str}).set_index("unit_id").loc[d.unit_id.astype(str)]
        pred = lambda X: np.asarray(model.predict(X), float)   # noqa: E731
        n_masks = 4000
    return players, spatial, cols, ref, orig, base, gs, pred, n_masks


def fit_gammas(masks, Y, loc, alpha, with_inter=True):
    M = masks.astype(float)
    X = np.hstack([M, M[:, [loc]] * np.delete(M, loc, axis=1)]) if with_inter else M
    n_p = M.shape[1]
    d = (n_p - M.sum(axis=1)) / n_p
    w = apply_kernel(d, KERNEL, max(float(np.median(d)), 1.0 / n_p))
    coefs = batched_local_coefficients(X, w, alpha, Y)
    return (coefs[:, n_p:] if with_inter else None), X, w


def fidelity(X, w, Y, alpha, seed=7):
    n = len(X)
    rng = np.random.default_rng(seed)
    o = rng.permutation(n)
    tr, te = o[:int(0.8 * n)], o[int(0.8 * n):]
    Xc, x_off, A = _prep_hat(X[tr], w[tr], alpha)
    y_off = (w[tr] @ Y[tr]) / w[tr].sum()
    B = np.linalg.solve(A, Xc.T @ (w[tr][:, None] * (Y[tr] - y_off[None, :])))
    icept = y_off - x_off @ B
    pred = X[te] @ B + icept[None, :]
    wte = np.clip(w[te], 1e-8, None)
    res = Y[te] - pred
    ss_res = np.sum(wte[:, None] * res ** 2)
    mw = np.average(Y[te], axis=0, weights=wte)
    ss_tot = np.sum(wte[:, None] * (Y[te] - mw[None, :]) ** 2)
    return 1.0 - ss_res / ss_tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="chicago", choices=["chicago", "seattle", "hull"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    players, spatial, cols, ref, orig, base, gs, pred, n_masks = setup(args.city)
    all_players = players + ["location"]
    groups = {**{p: [p] for p in players}, "location": spatial}
    loc = all_players.index("location")
    feats = players
    truth = np.array([np.abs(gs[f"geo_intera__{f}"].to_numpy(float)).mean() for f in feats])

    # ---- seeds -------------------------------------------------------------
    rank_rhos, rankings = [], []
    for sd in SEEDS:
        masks = mask_pool_sampled(n_masks, len(all_players), seed=sd)
        log(f"{args.city}: seed {sd}, {len(masks)} masks")
        ap_ = build_all_pert(pred, ref, all_players, groups, base, masks, cols)
        Y = ap_.astype(np.float64) - orig[None, :]
        g, _, _ = fit_gammas(masks, Y, loc, 1.0)
        est = np.abs(g).mean(axis=0)
        rankings.append(est)
        rank_rhos.append(spearmanr(truth, est).correlation)

    # cross-seed agreement of the estimator with ITSELF
    pair_rhos = [spearmanr(rankings[i], rankings[j]).correlation
                 for i in range(len(SEEDS)) for j in range(i + 1, len(SEEDS))]

    # ---- alpha + fidelity (one pool, seed 42) ------------------------------
    masks = mask_pool_sampled(n_masks, len(all_players), seed=42)
    ap_ = build_all_pert(pred, ref, all_players, groups, base, masks, cols)
    Y = ap_.astype(np.float64) - orig[None, :]
    alpha_rows = []
    for a in ALPHAS:
        g, Xw, w = fit_gammas(masks, Y, loc, a)
        _, Xn, wn = fit_gammas(masks, Y, loc, a, with_inter=False)
        alpha_rows.append({
            "alpha": a,
            "rank_rho": spearmanr(truth, np.abs(g).mean(axis=0)).correlation,
            "fidelity_with": fidelity(Xw, w, Y, a),
            "fidelity_without": fidelity(Xn, wn, Y, a),
        })

    summary = {
        "city": args.city,
        "rank_rho_mean": float(np.mean(rank_rhos)),
        "rank_rho_min": float(np.min(rank_rhos)),
        "rank_rho_max": float(np.max(rank_rhos)),
        "cross_seed_rho_mean": float(np.mean(pair_rhos)),
        "cross_seed_rho_min": float(np.min(pair_rhos)),
    }
    pd.DataFrame([summary]).to_csv(OUT / f"{args.city}_interaction_stability.csv", index=False)
    pd.DataFrame(alpha_rows).to_csv(OUT / f"{args.city}_interaction_alpha.csv", index=False)

    print(f"\n=== {args.city.upper()} ===")
    print(f"rank rho vs GeoShapley over {len(SEEDS)} seeds: "
          f"mean {summary['rank_rho_mean']:.3f} "
          f"(min {summary['rank_rho_min']:.3f}, max {summary['rank_rho_max']:.3f})")
    print(f"cross-seed self-agreement: mean {summary['cross_seed_rho_mean']:.3f} "
          f"(min {summary['cross_seed_rho_min']:.3f})")
    print(pd.DataFrame(alpha_rows).to_string(index=False, float_format=lambda v: f"{v: .4f}"))


if __name__ == "__main__":
    main()
