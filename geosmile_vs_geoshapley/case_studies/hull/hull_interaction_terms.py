"""Hull's location-feature interaction terms, so the synergy analysis covers
all three cities rather than two.

Hull has no coordinate-excluded branch, so the difference-of-branches estimator
is genuinely undefined for it. The interaction-term estimator is not: it needs
only the feature attribution branch's own perturbation pool, which Hull has.
Everything is computed in margin (log-count) space, as Hull's Poisson link
requires for comparability with GeoShapley.

Writes outputs/tables/hull_interaction_terms.csv and the per-unit gamma matrix
used by the beeswarm figure.

    py -3.13 hull_interaction_terms.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]  # geosmile_vs_geoshapley/
_REPO_ROOT = PROJECT.parent

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(_REPO_ROOT / "case_studies" / "_shared"))  # reused from the root repository (geosmile_variants)
sys.path.insert(0, str(PROJECT / "evaluation"))  # run_surrogate_experiment.py is colocated there
from geosmile_variants import apply_kernel, batched_local_coefficients
from run_surrogate_experiment import build_all_pert, mask_pool_sampled

HULL_CORE = _REPO_ROOT / "case_studies" / "hull" / "core"  # reused from the root repository, FIXED sign convention
HULL_OUT = PROJECT / "outputs" / "hull"
OUT = PROJECT / "results" / "cross_case_comparison" / "tables"
KERNEL, ALPHA = "inverse", 1.0

sys.path.insert(0, str(HULL_CORE))


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    from hull_geoshapley_benchmark import (
        load_panel, choose_feature_players, train_joint_model, predict_margin, SPATIAL_COLUMNS,
    )

    panel = load_panel()
    players = choose_feature_players(panel)
    model, train, _, _, _ = train_joint_model(panel, players)
    cols = players + SPATIAL_COLUMNS
    reference = panel[cols].reset_index(drop=True)
    original = predict_margin(model, reference)
    baseline = panel.loc[train, cols].median()

    all_players = players + ["location"]
    groups = {**{p: [p] for p in players}, "location": SPATIAL_COLUMNS}
    loc = all_players.index("location")

    masks = mask_pool_sampled(3000, len(all_players), seed=42)
    log(f"Hull: {len(masks)} masks over {len(all_players)} players; building pool")
    all_pert = build_all_pert(lambda X: predict_margin(model, X),
                              reference, all_players, groups, baseline, masks, cols)
    Y = all_pert.astype(np.float64) - original[None, :]

    M = masks.astype(float)
    X_wide = np.hstack([M, M[:, [loc]] * np.delete(M, loc, axis=1)])
    n_p = M.shape[1]
    d = (n_p - M.sum(axis=1)) / n_p
    w = apply_kernel(d, KERNEL, max(float(np.median(d)), 1.0 / n_p))
    log("fitting widened surrogate")
    gammas = batched_local_coefficients(X_wide, w, ALPHA, Y)[:, n_p:]   # (rows, p)

    gs = pd.read_csv(HULL_OUT / "geoshapley" / "geoshapley_values.csv", dtype={"unit_id": str})
    row_ids = panel["lsoa21cd"].astype(str) + "__" + panel["month"].dt.strftime("%Y-%m")
    gs = gs.set_index("unit_id").loc[row_ids]
    feats = [p for p in all_players if p != "location"]

    rows = []
    for j, f in enumerate(feats):
        syn = gs[f"geo_intera__{f}"].to_numpy(float)
        g = gammas[:, j]
        ok = np.isfinite(g) & np.isfinite(syn)
        rows.append({"city": "hull", "feature": f,
                     "gamma_vs_synergy_r": pearsonr(g[ok], syn[ok])[0],
                     "gamma_vs_synergy_rho": spearmanr(g[ok], syn[ok])[0],
                     "mean_abs_gamma": float(np.abs(g[ok]).mean()),
                     "mean_abs_synergy": float(np.abs(syn[ok]).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "hull_interaction_terms.csv", index=False)

    # per-unit matrices for the beeswarm
    np.save(OUT / "hull_gamma.npy", gammas)
    np.save(OUT / "hull_synergy.npy",
            np.column_stack([gs[f"geo_intera__{f}"].to_numpy(float) for f in feats]))
    np.save(OUT / "hull_featvals.npy", panel[feats].to_numpy(float))
    pd.Series(feats).to_csv(OUT / "hull_interaction_features.csv", index=False, header=False)

    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda v: f"{v: .3f}"))
    rho = spearmanr(out["mean_abs_synergy"], out["mean_abs_gamma"]).correlation
    print(f"\nmean |r| (gamma vs phi_(GEO,i)): {out['gamma_vs_synergy_r'].abs().mean():.3f}")
    print(f"rank Spearman of mean |interaction|: {rho:.3f}")
    top_gs = set(out.nlargest(2, "mean_abs_synergy")["feature"])
    top_gm = set(out.nlargest(2, "mean_abs_gamma")["feature"])
    print(f"top-2 by GeoShapley: {sorted(top_gs)}")
    print(f"top-2 by gamma:      {sorted(top_gm)}  -> overlap {len(top_gs & top_gm)}/2")


if __name__ == "__main__":
    main()
