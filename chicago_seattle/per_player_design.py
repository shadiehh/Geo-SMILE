"""Surrogate design for the per-player Geo response (Seattle).

With a row-wise black box (XGBoost predicts each row from that row's inputs) the per-player response
of a coalition S_j is an observation-weighted mean of separable group terms:

    Delta_j = (1/K) sum_k sum_{g in S_j} (n_g / sum_{h in S_j} n_h) delta_gk.

A binary mask s_j does not represent the weights n_g / sum_h n_h, so a Ridge fit on s_j is
misspecified for this response. The correctly specified linear design is the membership-weighted mask

    z_jg = c * s_jg * n_g / sum_{h in S_j} n_h,

where c is the pool's mean coalition size, a constant that puts z on the binary-mask scale so that
the deployed Ridge penalty (alpha = 1) keeps its meaning. Locality distances, kernels, bandwidth,
split and kernel selection are the package's (KernelSelectingTrainer, distances from the binary masks).
Coefficients are reported multiplied back by c, i.e. in response units (log10 price): each group's
expected own relocation shift relative to the average group (the intercept absorbs the common level).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from geosmile.distance.coalition import coalition_distance
from geosmile.enums import Branch
from geosmile.surrogate.trainer import KernelSelectingTrainer


def weighted_design(masks: np.ndarray, rows_per_player: np.ndarray) -> tuple[np.ndarray, float]:
    m = np.asarray(masks, float)
    n = np.asarray(rows_per_player, float)
    z = m * n / (m @ n)[:, None]
    c = float(m.sum(axis=1).mean())
    return z * c, c


@dataclass
class PerPlayerFit:
    coefficients: np.ndarray
    player_names: list[str]
    fidelity: dict
    surrogate: object
    scale: float
    seed: int

    @property
    def importance(self) -> pd.DataFrame:
        """Signed coefficient as the score (Geo convention), best first, ties by name."""
        df = pd.DataFrame({"player": self.player_names, "coefficient": self.coefficients,
                           "abs_coefficient": np.abs(self.coefficients), "score": self.coefficients})
        return df.sort_values(["score", "player"], ascending=[False, True], kind="mergesort").reset_index(drop=True)


def fit_per_player(gx, ctx, masks: np.ndarray, responses: np.ndarray, player_names, seed: int) -> PerPlayerFit:
    """Fit the per-player response on the membership-weighted design with the package's trainer."""
    cfg = gx.config
    x, c = weighted_design(masks, ctx.units.rows_per_player)
    trained = KernelSelectingTrainer.fit(
        x=x, y=np.asarray(responses, float), distances=coalition_distance(masks, Branch.GEO),
        player_names=list(player_names), seed=seed, kernels=cfg.kernels, surrogate_type=cfg.surrogate_type,
        ridge_alpha=cfg.ridge_alpha, train_fraction=cfg.train_fraction, validation_fraction=cfg.validation_fraction)
    fit = trained.fit
    return PerPlayerFit(coefficients=np.asarray(fit.coefficients, float) * c, player_names=[str(p) for p in player_names],
                        fidelity=dict(fit.fidelity), surrogate=fit, scale=c, seed=seed)
