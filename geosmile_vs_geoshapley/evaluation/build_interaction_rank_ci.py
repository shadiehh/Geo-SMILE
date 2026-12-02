"""Bootstrap interval for the interaction rank agreement.

Table 5 reports how the ranking responds to coalition COVERAGE. This covers the
other sampling dimension: the units. Mean |delta_j| and mean |phi_(GEO,i)| are
both means over units, so the per-unit coefficient matrices can be resampled
directly with no refit, and the rank Spearman recomputed on each draw.

The ranking is over 8-10 predictors, so the statistic is coarse by
construction: Spearman on 8 items moves in steps of about 0.024. The interval
is reported for that reason, not in spite of it.

    py -3.13 build_interaction_rank_ci.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results" / "cross_case_comparison" / "tables"
REPS, SEED = 2000, 20261112


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def interval(gamma: np.ndarray, syn: np.ndarray):
    """gamma, syn: (units, predictors) per-unit interaction coefficients."""
    n = len(gamma)
    point = spearmanr(np.abs(syn).mean(0), np.abs(gamma).mean(0)).correlation
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(REPS):
        i = rng.integers(0, n, n)
        draws.append(spearmanr(np.abs(syn[i]).mean(0),
                               np.abs(gamma[i]).mean(0)).correlation)
    a = np.asarray(draws, float)
    a = a[np.isfinite(a)]
    return point, float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def main() -> None:
    rows = []

    log("hull: using the saved per-unit matrices")
    g = np.load(OUT / "hull_gamma.npy")
    s = np.load(OUT / "hull_synergy.npy")
    p, lo, hi = interval(g, s)
    rows.append({"city": "hull", "n_predictors": g.shape[1], "rank_rho": p,
                 "lo": lo, "hi": hi})
    log(f"  hull  {p:.3f}  [{lo:.3f}, {hi:.3f}]")

    import build_interaction_beeswarm as bw
    for city in ("seattle", "chicago"):
        log(f"{city}: recomputing the interaction coefficients")
        _, gam, syn, _ = bw.compute(city)
        p, lo, hi = interval(gam, syn)
        rows.append({"city": city, "n_predictors": gam.shape[1], "rank_rho": p,
                     "lo": lo, "hi": hi})
        log(f"  {city}  {p:.3f}  [{lo:.3f}, {hi:.3f}]")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "interaction_rank_ci.csv", index=False)
    print("\n" + out.to_string(index=False, float_format=lambda v: f"{v: .3f}"))


if __name__ == "__main__":
    main()
