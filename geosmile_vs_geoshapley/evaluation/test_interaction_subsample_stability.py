"""Coalition-sampling stability of the interaction coefficients, done honestly.

test_interaction_stability.py varies the RNG seed of mask_pool_sampled across
five pools. For Hull (11 players) that produces genuinely different pools --
mean pairwise Jaccard overlap 0.63 -- but for Seattle (9 players) and Chicago
(10 players) 4000 draws recover essentially the whole powerset, so the five
pools overlap at 0.998 and 0.961 and "cross-seed self-agreement" measures
almost nothing. The seed check is uninformative there precisely because there
is no coalition-sampling noise left to detect.

To get a stability number that means the same thing in all three cities, build
the pool once and then refit the estimator on independent random SUBSAMPLES of
it. The subsample fraction is what creates the variation, so the resulting
spread is attributable to coalition sampling rather than to how much of the
powerset a given draw happened to cover.

    py -3.13 test_interaction_subsample_stability.py --city seattle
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
from geosmile_variants import apply_kernel, batched_local_coefficients
from run_surrogate_experiment import build_all_pert, mask_pool_sampled
from test_interaction_stability import KERNEL, OUT, setup

FRACTIONS = (0.5, 0.75)
N_DRAWS = 5


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def fit_interaction(masks: np.ndarray, Y: np.ndarray, loc: int,
                    alpha: float) -> np.ndarray:
    """Mean |delta_j| per feature from the widened surrogate."""
    M = masks.astype(float)
    X = np.hstack([M, M[:, [loc]] * np.delete(M, loc, axis=1)])
    n_p = M.shape[1]
    d = (n_p - M.sum(axis=1)) / n_p
    w = apply_kernel(d, KERNEL, max(float(np.median(d)), 1.0 / n_p))
    return np.abs(batched_local_coefficients(X, w, alpha, Y)[:, n_p:]).mean(axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="seattle", choices=["chicago", "seattle", "hull"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    players, spatial, cols, ref, orig, base, gs, pred, n_masks = setup(args.city)
    all_players = players + ["location"]
    groups = {**{p: [p] for p in players}, "location": spatial}
    loc = all_players.index("location")
    truth = np.array([np.abs(gs[f"geo_intera__{f}"].to_numpy(float)).mean()
                      for f in players])

    masks = mask_pool_sampled(n_masks, len(all_players), seed=42)
    log(f"{args.city}: full pool {len(masks)} masks over {len(all_players)} players "
        f"(powerset {2 ** len(all_players)}); building perturbations once")
    Y = build_all_pert(pred, ref, all_players, groups, base, masks,
                       cols).astype(np.float64) - orig[None, :]

    full = fit_interaction(masks, Y, loc, 1.0)
    rows = []
    for frac in FRACTIONS:
        k = int(round(frac * len(masks)))
        ests, rhos = [], []
        for d in range(N_DRAWS):
            idx = np.random.default_rng(1000 + d).choice(len(masks), k, replace=False)
            est = fit_interaction(masks[idx], Y[idx], loc, 1.0)
            ests.append(est)
            rhos.append(spearmanr(truth, est).correlation)
        pair = [spearmanr(ests[i], ests[j]).correlation
                for i in range(N_DRAWS) for j in range(i + 1, N_DRAWS)]
        vs_full = [spearmanr(full, e).correlation for e in ests]
        rows.append({
            "city": args.city, "fraction": frac, "masks_used": k,
            "rank_rho_vs_geoshapley_mean": float(np.mean(rhos)),
            "rank_rho_vs_geoshapley_min": float(np.min(rhos)),
            "self_agreement_mean": float(np.mean(pair)),
            "self_agreement_min": float(np.min(pair)),
            "vs_full_pool_mean": float(np.mean(vs_full)),
        })
        log(f"  frac {frac:.2f} ({k} masks): vs GeoShapley "
            f"{np.mean(rhos):.3f} (min {np.min(rhos):.3f}), "
            f"self {np.mean(pair):.3f}, vs full pool {np.mean(vs_full):.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{args.city}_interaction_subsample.csv", index=False)
    print(f"\n=== {args.city.upper()} (full pool rho vs GeoShapley: "
          f"{spearmanr(truth, full).correlation:.3f}) ===")
    print(out.to_string(index=False, float_format=lambda v: f"{v: .4f}"))


if __name__ == "__main__":
    main()
