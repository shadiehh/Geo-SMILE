"""Kernel-selecting surrogate training.

Geo-SMILE's surrogate fit differs from XWhy's ``SurrogateTrainer`` in how the
weights are chosen, not in the model: both fit a registered surrogate (here
``SurrogateType.LIME_RIDGE``) on coalition masks. Geo-SMILE additionally

1. splits the perturbation pool 60/20/20 (train / validation / test) with a
   seeded permutation,
2. sets the kernel bandwidth from the training distances
   (:func:`~geosmile.surrogate.kernels.kernel_bandwidth`),
3. selects the kernel with the best validation R^2,
4. refits on train + validation, and
5. reports fidelity on the untouched test split.

That procedure is the published method and is reproduced here exactly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from geosmile._defaults import (
    MIN_WEIGHT,
    RIDGE_ALPHA,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
)
from geosmile._typing import Array
from geosmile.exceptions import GeoSMILEValueError
from geosmile.logger import logger
from geosmile.metrics.regression import (
    RegressionMetricResult,
    RegressionMetrics,
    fidelity_metrics,
)
from geosmile.surrogate.base import BaseSurrogate
from geosmile.surrogate.factory import SurrogateFactory
from geosmile.surrogate.kernels import KERNEL_TYPES, apply_kernel, kernel_bandwidth
from geosmile.surrogate.types import KernelType, SurrogateType

# Held-out responses whose range is below this are treated as constant.
_CONSTANT_RESPONSE = 1e-12


@dataclass(frozen=True)
class MaskSplit:
    """Index partition of a perturbation pool into train / validation / test."""

    train: Array
    validation: Array
    test: Array

    @classmethod
    def from_seed(
        cls,
        n: int,
        seed: int,
        train_fraction: float = TRAIN_FRACTION,
        validation_fraction: float = VALIDATION_FRACTION,
    ) -> MaskSplit:
        """Seeded split; the remainder after train and validation is the test split.

        Args:
            n: Pool size.
            seed: Seed of the permutation.
            train_fraction: Share of the pool used for training.
            validation_fraction: Share used for kernel selection.

        Returns:
            MaskSplit: The three index arrays.

        """
        order = np.random.default_rng(seed).permutation(n)
        a = int(train_fraction * n)
        b = int((train_fraction + validation_fraction) * n)
        return cls(order[:a], order[a:b], order[b:])

    @property
    def train_validation(self) -> Array:
        """Train and validation indices together (the final fit's sample)."""
        return np.concatenate([self.train, self.validation])


@dataclass
class SurrogateFit:
    """A fitted kernel-weighted surrogate plus the pool it was fitted on."""

    coefficients: Array
    player_names: list[str]
    best_kernel: str
    sigma: float
    validation_r2_by_kernel: dict[str, float]
    fidelity: dict[str, float]
    masks: Array
    responses: Array
    distances: Array

    @property
    def importance(self) -> pd.DataFrame:
        """Players with signed and absolute coefficients, by descending magnitude.

        Ties in magnitude are broken by player name, so the order is stable.
        """
        coef = self.coefficients
        return (
            pd.DataFrame(
                {
                    "player": self.player_names,
                    "coefficient": coef,
                    "abs_coefficient": np.abs(coef),
                }
            )
            .sort_values(
                ["abs_coefficient", "player"], ascending=[False, True], kind="mergesort"
            )
            .reset_index(drop=True)
        )


@dataclass(frozen=True)
class TrainedSurrogate:
    """What :meth:`KernelSelectingTrainer.fit` returns."""

    fit: SurrogateFit
    metrics: RegressionMetricResult
    split: MaskSplit
    test_predictions: Array
    test_weights: Array


class KernelSelectingTrainer:
    """Fit a kernel-weighted surrogate, choosing the kernel on a validation split."""

    @staticmethod
    def fit(
        *,
        x: Array,
        y: Array,
        distances: Array,
        player_names: Sequence[str],
        seed: int,
        kernels: Sequence[str | KernelType] = KERNEL_TYPES,
        surrogate_type: SurrogateType | str = SurrogateType.LIME_RIDGE,
        ridge_alpha: float = RIDGE_ALPHA,
        train_fraction: float = TRAIN_FRACTION,
        validation_fraction: float = VALIDATION_FRACTION,
    ) -> TrainedSurrogate:
        """Run the Geo-SMILE surrogate procedure on one perturbation pool.

        Args:
            x: ``(n, n_players)`` coalition masks.
            y: ``(n,)`` responses.
            distances: ``(n,)`` locality distances, already in the branch's
                convention (see :mod:`geosmile.distance.coalition`).
            player_names: Names aligned with the columns of ``x``.
            seed: Seed of the train/validation/test split.
            kernels: Candidate kernels, tried in this order.
            surrogate_type: Registered linear surrogate to fit.
            ridge_alpha: Ridge penalty passed to the surrogate builder.
            train_fraction: Share of the pool used for training.
            validation_fraction: Share used for kernel selection.

        Returns:
            TrainedSurrogate: The fit, XWhy fidelity metrics on the test split,
            the split and the test predictions/weights.

        Raises:
            GeoSMILEValueError: On shape mismatches, non-finite responses, an
                empty kernel list, or a surrogate that is not a kernel-weighted
                linear model (XWhy fits ``GLM_*`` types unweighted, so they are
                rejected rather than silently given kernel weights).

        """
        x = np.asarray(x)
        y = np.asarray(y, dtype=float)
        distances = np.asarray(distances, dtype=float)
        if not (len(x) == len(y) == len(distances)):
            raise GeoSMILEValueError("x, y and distances must have the same length.")
        if x.shape[1] != len(player_names):
            raise GeoSMILEValueError("player_names must match the columns of x.")
        if not np.isfinite(y).all():
            raise GeoSMILEValueError(
                f"{int((~np.isfinite(y)).sum())} responses are not finite; "
                "check the model's predictions for NaN or inf."
            )
        kernel_list = [KernelType.from_str(k) for k in kernels]
        if not kernel_list:
            raise GeoSMILEValueError("At least one kernel is required.")
        method = SurrogateType.from_str(surrogate_type)
        if not method.is_locally_weighted_linear:
            raise GeoSMILEValueError(
                "Geo-SMILE attributions are kernel-weighted linear coefficients; "
                f"'{method.value}' is not a locally weighted linear surrogate."
            )

        split = MaskSplit.from_seed(len(x), seed, train_fraction, validation_fraction)
        tr, va, te = split.train, split.validation, split.test
        sigma = kernel_bandwidth(distances[tr], x.shape[1])

        def build() -> BaseSurrogate:
            return SurrogateFactory.create(
                method=method, seed=seed, ridge_alpha=ridge_alpha
            )

        scores: dict[str, float] = {}
        for kernel in kernel_list:
            model = build()
            model.fit(x[tr], y[tr], apply_kernel(distances[tr], kernel, sigma))
            scores[kernel.value] = (
                float(r2_score(y[va], model.predict(x[va])))
                if len(va) > 1
                else float("nan")
            )
        finite = {k: v for k, v in scores.items() if np.isfinite(v)}
        best = max(finite, key=lambda k: finite[k]) if finite else kernel_list[0].value

        trva = split.train_validation
        final = build()
        final.fit(x[trva], y[trva], apply_kernel(distances[trva], best, sigma))
        coefficients = np.asarray(final.coefficients())

        w_te = np.clip(apply_kernel(distances[te], best, sigma), MIN_WEIGHT, None)
        pred_te = np.asarray(final.predict(x[te]))
        fidelity = fidelity_metrics(y[te], pred_te, w_te) if len(te) > 1 else {}
        metrics = RegressionMetrics.calculate(
            y_true=y[te], y_pred=pred_te, weights=w_te, num_features=x.shape[1]
        )
        if len(te) > 1 and np.ptp(y[te]) <= _CONSTANT_RESPONSE:
            # A constant held-out response has no variance to explain: R2 is
            # undefined, and sklearn's 1.0 for a perfect constant fit would read
            # as perfect fidelity.
            logger.warning(
                "Held-out responses are constant; fidelity R2 is undefined (NaN)."
            )
            fidelity = {**fidelity, "R2": float("nan"), "Weighted_R2": float("nan")}
            metrics = replace(
                metrics, weighted_r2=float("nan"), weighted_adj_r2=float("nan")
            )

        fit = SurrogateFit(
            coefficients=coefficients,
            player_names=list(player_names),
            best_kernel=best,
            sigma=sigma,
            validation_r2_by_kernel=scores,
            fidelity=fidelity,
            masks=x,
            responses=y,
            distances=distances,
        )
        return TrainedSurrogate(fit, metrics, split, pred_te, w_te)
