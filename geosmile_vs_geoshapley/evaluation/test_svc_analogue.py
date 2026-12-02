"""Can Geo-SMILE produce GeoShapley's signature output -- the spatially
varying coefficient (SVC) map?

GeoShapley's get_svc() converts the location-feature synergy into a local
coefficient by dividing it by the mean-centred feature value,

    svc_i(j) = phi_(GEO,i=j) / (x_j - mean(x_j)),

optionally GWR-smoothed. Mapping that gives "how does feature j's effect vary
across space", which is what makes GeoShapley directly comparable to a GWR
coefficient surface rather than only to SHAP.

Geo-SMILE's interaction coefficients gamma_j (Equation: y = b0 + sum b_j m_j +
sum gamma_j m_loc m_j, fitted per unit) are also per-unit interaction values,
so the SAME transform applies:

    svc_geosmile_i(j) = gamma_i(j) / (x_j - mean(x_j)).

This script computes both and compares them. Division by a near-zero centred
value is unstable by construction -- GeoShapley's own docstring warns of
"extreme values" -- so agreement is reported on the stable subset as well as
on all units, and Spearman is reported alongside Pearson.

    py -3.13 test_svc_analogue.py --city chicago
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
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(GEOSMILE_V3))
    from city_data import load_city
    from models import fit_black_box

    data = load_city(args.city)
    model = fit_black_box("xgboost", data.X, data.y, seed=42)
    cols = data.players + data.spatial_columns
    reference = data.X[cols].reset_index(drop=True)
    original = np.asarray(model.predict(reference), float)
    baseline = data.X[cols].median()

    all_players = data.players + ["location"]
    groups = {**{p: [p] for p in data.players}, "location": data.spatial_columns}
    loc = all_players.index("location")

    masks = mask_pool_sampled(4000, len(all_players), seed=42)
    log(f"{args.city}: {len(masks)} masks; building pool")
    all_pert = build_all_pert(lambda X: np.asarray(model.predict(X), float),
                              reference, all_players, groups, baseline, masks, cols)
    Y = all_pert.astype(np.float64) - original[None, :]

    M = masks.astype(float)
    inter = M[:, [loc]] * np.delete(M, loc, axis=1)
    X_wide = np.hstack([M, inter])
    feats = [p for p in all_players if p != "location"]
    n_players = M.shape[1]
    distance = (n_players - M.sum(axis=1)) / n_players
    sigma = max(float(np.median(distance)), 1.0 / n_players)
    w = apply_kernel(distance, KERNEL, sigma)
    gammas = batched_local_coefficients(X_wide, w, ALPHA, Y)[:, M.shape[1]:]

    gs = pd.read_csv(GEOSMILE_V3 / "outputs" / args.city / "geoshapley" /
                     "geoshapley_values.csv", dtype={"unit_id": str})
    gs = gs.set_index("unit_id").loc[data.unit_id.astype(str)]

    rows = []
    for j, f in enumerate(feats):
        x = data.X[f].to_numpy(float)
        centred = x - x.mean()
        svc_gs = gs[f"geo_intera__{f}"].to_numpy(float) / centred
        svc_sm = gammas[:, j] / centred
        # stable subset: drop units whose centred feature value is in the
        # smallest decile of |x - xbar|, where the ratio explodes for both
        thresh = np.quantile(np.abs(centred), 0.10)
        keep = (np.abs(centred) > thresh) & np.isfinite(svc_gs) & np.isfinite(svc_sm)
        allok = np.isfinite(svc_gs) & np.isfinite(svc_sm)
        rows.append({
            "city": args.city, "feature": f,
            "svc_pearson_stable": pearsonr(svc_sm[keep], svc_gs[keep])[0],
            "svc_spearman_stable": spearmanr(svc_sm[keep], svc_gs[keep])[0],
            "svc_spearman_all": spearmanr(svc_sm[allok], svc_gs[allok])[0],
            "n_stable": int(keep.sum()), "n_all": int(allok.sum()),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{args.city}_svc_analogue.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda v: f"{v: .3f}"))
    print(f"\nmean Pearson (stable 90%): {out['svc_pearson_stable'].mean():.3f}")
    print(f"mean Spearman (stable 90%): {out['svc_spearman_stable'].mean():.3f}")
    print(f"mean Spearman (all units):  {out['svc_spearman_all'].mean():.3f}")


if __name__ == "__main__":
    main()
