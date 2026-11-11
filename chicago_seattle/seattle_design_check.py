"""Seattle per-player Geo branch (G = 100): which surrogate design, kernel and bandwidth.

Same 4,000 coalitions (seed 42), same donor streams and the package trainer (KernelSelectingTrainer:
RBF/Laplace/inverse fitted on the 60% training split, chosen by validation R2 on the 20% validation
split, refitted on training + validation, scored once on the 20% test split; bandwidth sigma =
max(median training distance, 1/G); Ridge alpha = 1). Compared:

  binary      Ridge on binary masks (the earlier design)
  weighted    Ridge on the membership-weighted design of per_player_design.py (adopted)
  direct      the exact single-group shift (mean W1 over all 99 donors), no surrogate; its test R2 is
              that of predicting each coalition response as the weighted mean of the direct shifts

plus the noise ceiling: correlation of the response with a replicate under an independent donor stream.
Writes outputs/seattle_per_player/design_check/. Not causal.
    py -3.13 seattle_design_check.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from geosmile.distance.coalition import coalition_distance
from geosmile.enums import Branch
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation
from geosmile.surrogate.trainer import KernelSelectingTrainer
from per_player_design import weighted_design
from seattle_per_player_fast import DEST as PP, Engine
from seattle_support_sweep import DEST as SWEEP, Base

DEST = PP / "design_check"
N, SEED, G = 4000, 42, 100


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    b = Base()
    e = Engine(b, G)
    cfg = e.gx.config
    names = [str(p) for p in e.names]
    masks = SpatialCoalitionPerturbation(e.units, e.ctx.spatial_columns, e.ctx.baseline, e.bounds).generate(
        N, np.random.default_rng(SEED))

    def responses(offset: int) -> np.ndarray:
        drng = np.random.default_rng(SEED + offset)
        return np.array([e.respond(np.flatnonzero(m), drng)[1] for m in masks])

    y, y_rep = responses(7_000_003), responses(9_000_011)
    d = coalition_distance(masks, Branch.GEO)
    single = pd.Series(e.singles(), index=names)
    pts = pd.read_csv(SWEEP / "point_sensitivity.csv")
    gsh = pd.Series(pts["geoshapley_phi_geo"].abs().groupby(e.r2p).mean().to_numpy(), index=names)
    sale = pd.Series(pts["sensitivity"].groupby(e.r2p).mean().to_numpy(), index=names)
    xw, c = weighted_design(masks, e.n)

    rows, kernels = [], []
    for label, x, scale in (("binary", masks, 1.0), ("weighted", xw, c)):
        t = KernelSelectingTrainer.fit(x=x, y=y, distances=d, player_names=names, seed=SEED, kernels=cfg.kernels,
                                       surrogate_type=cfg.surrogate_type, ridge_alpha=cfg.ridge_alpha,
                                       train_fraction=cfg.train_fraction, validation_fraction=cfg.validation_fraction)
        f = t.fit
        coef = pd.Series(np.asarray(f.coefficients, float) * scale, index=names)
        kernels += [{"design": label, "kernel": k, "validation_R2": v, "chosen": k == f.best_kernel, "sigma": f.sigma}
                    for k, v in f.validation_r2_by_kernel.items()]
        rows.append({"design": label, "test_R2": f.fidelity["R2"], "test_weighted_R2": f.fidelity["Weighted_R2"],
                     "rho_direct_shift": spearmanr(coef, single)[0],
                     "top20_shared_direct": len(set(coef.nlargest(20).index) & set(single.nlargest(20).index)),
                     "rho_geoshapley_abs": spearmanr(coef, gsh)[0], "rho_single_sale": spearmanr(coef, sale)[0]})
        test = t.split.test
    pred = (xw[test] / c) @ single.to_numpy()
    rows.append({"design": "direct", "test_R2": 1 - np.sum((y[test] - pred) ** 2) / np.sum((y[test] - y[test].mean()) ** 2),
                 "test_weighted_R2": np.nan, "rho_direct_shift": 1.0, "top20_shared_direct": 20,
                 "rho_geoshapley_abs": spearmanr(single, gsh)[0], "rho_single_sale": spearmanr(single, sale)[0]})
    tab = pd.DataFrame(rows)
    tab.to_csv(DEST / "design_comparison.csv", index=False)
    pd.DataFrame(kernels).to_csv(DEST / "kernel_selection.csv", index=False)
    single.rename("direct_single_group_shift").to_csv(DEST / "direct_single_group_shift.csv")
    meta = {"noise_ceiling_r": float(pearsonr(y, y_rep)[0]), "scale_c_mean_coalition_size": c,
            "distance": "fraction of groups masked", "distance_range": [float(d.min()), float(d.max())],
            "sigma_rule": "max(median training distance, 1/G)", "alpha": cfg.ridge_alpha,
            "kernels": [str(k.value) for k in cfg.kernels], "split": [cfg.train_fraction, cfg.validation_fraction]}
    (DEST / "design_check.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(pd.DataFrame(kernels).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(meta)


if __name__ == "__main__":
    main()
