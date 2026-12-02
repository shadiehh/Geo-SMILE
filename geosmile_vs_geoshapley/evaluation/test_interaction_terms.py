"""Estimate location-feature synergy DIRECTLY inside Geo-SMILE's surrogate,
instead of as a difference between two separately fitted branches.

The difference-of-branches estimate (test_synergy_analogue.py) recovers
GeoShapley's phi_(GEO,i) only moderately (mean |r| ~ 0.53) and understates its
magnitude, because it subtracts two noisy surrogates whose errors add while the
synergy signal is smaller than either.

Alternative: keep one surrogate, and give the interaction its own column. With
masks m in {0,1}^(p+1) (1 = player kept, last player = location), fit

    y_i,m = beta_0 + sum_j beta_j m_j + sum_j gamma_j (m_loc * m_j) + eps

per explained unit. gamma_j is then the extra contribution that appears only
when feature j AND location are both present -- which is what phi_(GEO,i)
measures. This needs no new model.predict() calls: the same perturbation pool is
reused, only the design matrix is widened.

    py -3.13 test_interaction_terms.py --city chicago
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[2]  # repo root (geosmile_vs_geoshapley/'s parent)

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(_REPO_ROOT / "case_studies" / "_shared"))  # reused from the root repository (geosmile_variants)
from geosmile_variants import apply_kernel, batched_local_coefficients
from run_surrogate_experiment import build_all_pert, mask_pool_sampled

# EARLIER GEOSHAPLEY NOTE: this script reads geosmile_v3's own tree-explainer-era
# GeoShapley output, NOT the 2024-kernel values this module's headline comparison uses
# (see results/*/geoshapley_values.csv). Not part of this vendoring pass; left pointing
# at the author's original machine location and will not resolve from a clone alone.
GEOSMILE_V3 = Path(r"D:\GEO SMILE CODE\geosmile_v3")
OUT = Path(__file__).resolve().parents[1] / "results" / "cross_case_comparison" / "tables"
KERNEL, ALPHA = "inverse", 1.0


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="chicago", choices=["chicago", "seattle"])
    ap.add_argument("--n-masks", type=int, default=4000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(GEOSMILE_V3))
    from city_data import load_city
    from models import fit_black_box

    log(f"{args.city}: refitting frozen model")
    data = load_city(args.city)
    model = fit_black_box("xgboost", data.X, data.y, seed=42)
    cols = data.players + data.spatial_columns
    reference = data.X[cols].reset_index(drop=True)
    original = np.asarray(model.predict(reference), float)
    baseline = data.X[cols].median()

    all_players = data.players + ["location"]
    groups = {**{p: [p] for p in data.players}, "location": data.spatial_columns}
    loc = all_players.index("location")

    masks = mask_pool_sampled(args.n_masks, len(all_players), seed=42)
    log(f"{len(masks)} masks; building perturbation pool")
    all_pert = build_all_pert(lambda X: np.asarray(model.predict(X), float),
                              reference, all_players, groups, baseline, masks, cols)
    Y = all_pert.astype(np.float64) - original[None, :]

    # widen the design: main effects, then location-by-feature interactions
    M = masks.astype(float)
    inter = M[:, [loc]] * np.delete(M, loc, axis=1)          # (n_masks, p)
    X_wide = np.hstack([M, inter])
    feat_order = [p for p in all_players if p != "location"]

    n_players = M.shape[1]
    distance = (n_players - M.sum(axis=1)) / n_players
    sigma = max(float(np.median(distance)), 1.0 / n_players)
    w = apply_kernel(distance, KERNEL, sigma)

    log("fitting widened surrogate (batched closed form)")
    coefs = batched_local_coefficients(X_wide, w, ALPHA, Y)     # (n_rows, 2p+1)
    gammas = coefs[:, M.shape[1]:]                              # interaction block

    gs = pd.read_csv(GEOSMILE_V3 / "outputs" / args.city / "geoshapley" /
                     "geoshapley_values.csv", dtype={"unit_id": str})
    gs = gs.set_index("unit_id").loc[data.unit_id.astype(str)]

    rows = []
    for j, f in enumerate(feat_order):
        syn = gs[f"geo_intera__{f}"].to_numpy(float)
        g = gammas[:, j]
        ok = np.isfinite(g) & np.isfinite(syn)
        rows.append({"city": args.city, "feature": f,
                     "gamma_vs_synergy_r": pearsonr(g[ok], syn[ok])[0],
                     "gamma_vs_synergy_rho": spearmanr(g[ok], syn[ok])[0],
                     "mean_abs_gamma": float(np.abs(g[ok]).mean()),
                     "mean_abs_synergy": float(np.abs(syn[ok]).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{args.city}_interaction_terms.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda v: f"{v: .3f}"))
    print(f"\nmean |r| (gamma vs phi_(GEO,i)): {out['gamma_vs_synergy_r'].abs().mean():.3f}")
    print(f"mean |rho|: {out['gamma_vs_synergy_rho'].abs().mean():.3f}")


if __name__ == "__main__":
    main()
