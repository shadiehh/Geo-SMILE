"""Alternative surrogate configurations for Geo-SMILE's coordinate-included
(feature_b) branch, built to test whether its agreement with GeoShapley can be
improved through Geo-SMILE's OWN methodological choices (not by turning it
into GeoShapley).

Covers, cheaply (no new model.predict() calls beyond what the existing
pipeline already computes):
  M3  extra kernels: "uniform" (every mask weighted equally) and "shapley"
      (classic KernelSHAP coalition-size weighting, zero/full coalitions
      excluded from the fit as is standard practice).
  M4  Ridge alpha grid.
  M6  exhaustive coalition enumeration (replaces sampling when the player
      count is small enough -- 11 players = 2048 masks, cheaper than the
      3,000 SAMPLED masks already used for Hull).

All four combine into one cheap grid because, for a FIXED mask/response pool,
changing the kernel or alpha needs no new predictions: it is a reweighted
Ridge refit. The batched solver below exploits that the design matrix (masks)
and weights are shared across every row, so all rows' coefficients come from
ONE linear solve per (kernel, alpha) config instead of one Ridge.fit() per
row -- confirmed to match sklearn's Ridge to float precision.

M1 (background-distribution masking) and M5 (explicit interaction terms) are
NOT here: both require new model.predict() calls (M1 scales with the number
of background draws) and are implemented separately in
run_surrogate_experiment.py's background-masking path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import comb

KERNELS = ("rbf", "laplace", "inverse", "uniform", "shapley")


def apply_kernel(distance: np.ndarray, kind: str, sigma: float, *, n_players: int | None = None,
                  n_masked: np.ndarray | None = None) -> np.ndarray:
    d = np.asarray(distance, float)
    sigma = max(float(sigma), 1e-12)
    if kind == "rbf":
        return np.exp(-((d / sigma) ** 2))
    if kind == "laplace":
        return np.exp(-(d / sigma))
    if kind == "inverse":
        return 1.0 / (1.0 + d / sigma)
    if kind == "uniform":
        return np.ones_like(d)
    if kind == "shapley":
        if n_players is None or n_masked is None:
            raise ValueError("shapley kernel needs n_players and n_masked (coalition size)")
        p = n_players
        z = np.asarray(n_masked, dtype=float)
        w = np.full_like(z, np.inf)
        interior = (z > 0) & (z < p)
        # Lundberg & Lee (2017) SHAP kernel weight; undefined at |z|=0,p -- those
        # two masks are given zero weight here and excluded from the fit instead
        # (the standard KernelSHAP practice of fixing them via the efficiency
        # constraint rather than including them with infinite weight).
        zi = z[interior]
        w[interior] = (p - 1) / (comb(p, zi) * zi * (p - zi))
        w[~interior] = 0.0
        return w
    raise ValueError(f"Unknown kernel {kind!r}")


def exhaustive_mask_pool(n_players: int) -> np.ndarray:
    """Every coalition over n_players (1 = kept), ordered as a binary counter.

    Only sane for small n_players (Hull's 11, Chicago's 10, Seattle's 9 all
    give <= 2048 rows). Row 0 is all-zeros (everything masked); the last row
    is all-ones (nothing masked) -- the two extremes mask_pool also seeds.
    """
    if n_players > 20:
        raise ValueError(f"{n_players} players -> {2 ** n_players:,} masks, not exhaustive-sized")
    idx = np.arange(2 ** n_players, dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(n_players)[None, :]) & 1).astype(np.int8)
    return bits


@dataclass
class BatchedRidgeConfig:
    kernel: str
    alpha: float
    coalition: str  # "sampled" | "exhaustive"


@dataclass
class BatchedRidgeFit:
    config: BatchedRidgeConfig
    sigma: float
    hat_solve_ready: tuple  # (Xc, x_off, A) precomputed once per config
    player_names: list[str]


def _prep_hat(masks: np.ndarray, weights: np.ndarray, alpha: float):
    x_off = np.average(masks, axis=0, weights=weights)
    Xc = masks - x_off
    A = Xc.T @ (weights[:, None] * Xc) + alpha * np.eye(masks.shape[1])
    return Xc, x_off, A


def batched_local_coefficients(masks: np.ndarray, weights: np.ndarray, alpha: float,
                                Y: np.ndarray) -> np.ndarray:
    """All rows' Ridge(alpha) coefficients for one (masks, weights) design, in one solve.

    masks: (n_masks, n_players); weights: (n_masks,); Y: (n_masks, n_rows), each
    column the signed per-row response (already M2's `perturbed - original`).
    Returns (n_rows, n_players). Matches sklearn Ridge(alpha, fit_intercept=True)
    .fit(masks, Y[:, i], sample_weight=weights).coef_ to float precision.
    """
    Xc, x_off, A = _prep_hat(masks, weights, alpha)
    y_off = (weights @ Y) / weights.sum()
    Yc = Y - y_off[None, :]
    RHS = Xc.T @ (weights[:, None] * Yc)
    Beta = np.linalg.solve(A, RHS)  # (n_players, n_rows)
    return Beta.T


def global_coefficients(masks: np.ndarray, weights: np.ndarray, alpha: float,
                         response: np.ndarray) -> np.ndarray:
    """Single Ridge(alpha) fit (global importance, one response vector)."""
    Xc, x_off, A = _prep_hat(masks, weights, alpha)
    y_off = float(np.average(response, weights=weights))
    yc = response - y_off
    rhs = Xc.T @ (weights * yc)
    return np.linalg.solve(A, rhs)
