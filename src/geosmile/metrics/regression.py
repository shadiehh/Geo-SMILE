"""Surrogate fidelity metrics.

:class:`RegressionMetricResult` and :class:`RegressionMetrics` mirror
``xwhy.metrics.regression`` field for field, so a Geo-SMILE result carries the
same fidelity object as any XWhy result. :func:`fidelity_metrics` is Geo-SMILE's
original fidelity dictionary (R2, weighted R2, MAE, WMAE, RMSE, WRMSE), kept
because every published Geo-SMILE table reports those six numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from geosmile._typing import Array


@dataclass(frozen=True)
class RegressionMetricResult:
    """Data container for regression evaluation metrics (XWhy-compatible)."""

    weighted_mse: float
    weighted_mae: float
    weighted_r2: float
    weighted_adj_r2: float
    mean_loss: float
    mean_l1_loss: float
    mean_l2_loss: float
    weighted_l1_norm: float
    weighted_l2_norm: float

    def __str__(self) -> str:
        """Representation of metrics for easy printing."""
        lines = [
            "-" * 80,
            "Fidelity Metrics:",
            f"  Mean Squared Error (MSE)            {self.weighted_mse:.4f}",
            f"  Mean Absolute Error (MAE)           {self.weighted_mae:.4f}",
            f"  Mean Loss (Lm)                      {self.mean_loss:.4f}",
            f"  Mean L1 Loss                        {self.mean_l1_loss:.4f}",
            f"  Mean L2 Loss                        {self.mean_l2_loss:.4f}",
            f"  Weighted L1 Loss                    {self.weighted_l1_norm:.4f}",
            f"  Weighted L2 Loss                    {self.weighted_l2_norm:.4f}",
            f"  Weighted R-squared (R2w)            {self.weighted_r2:.4f}",
            f"  Weighted Adjusted R-squared (R2w)   {self.weighted_adj_r2:.4f}",
            "-" * 80,
        ]
        return "\n".join(lines)


class RegressionMetrics:
    """Compute the XWhy fidelity suite."""

    @classmethod
    def calculate(
        cls,
        *,
        y_true: Array,
        y_pred: Array,
        weights: Array,
        num_features: int,
    ) -> RegressionMetricResult:
        """Compute a comprehensive suite of regression metrics.

        Args:
            y_true: True target values.
            y_pred: Predicted target values.
            weights: Sample weights.
            num_features: Number of features (for the adjusted R2).

        Returns:
            RegressionMetricResult: All metrics; NaN where undefined (fewer than
            two samples).

        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        weights = np.asarray(weights, dtype=float)
        n = len(y_true)
        if n < 2:
            nan = float("nan")
            return RegressionMetricResult(nan, nan, nan, nan, nan, nan, nan, nan, nan)

        mse = mean_squared_error(y_true, y_pred, sample_weight=weights)
        mae = mean_absolute_error(y_true, y_pred, sample_weight=weights)
        r2 = r2_score(y_true, y_pred, sample_weight=weights)
        diff = y_true - y_pred

        adj_r2 = float("nan")
        if n > num_features + 1:
            adj_r2 = float(1 - (1 - r2) * (n - 1) / (n - num_features - 1))

        return RegressionMetricResult(
            weighted_mse=float(mse),
            weighted_mae=float(mae),
            weighted_r2=float(r2),
            weighted_adj_r2=adj_r2,
            mean_loss=float(np.abs(np.mean(y_true) - np.mean(y_pred))),
            mean_l1_loss=float(np.mean(np.abs(diff))),
            mean_l2_loss=float(np.mean(diff**2)),
            weighted_l1_norm=float(np.sum(weights * np.abs(diff)) / n),
            weighted_l2_norm=float(np.sum(weights * (diff**2)) / n),
        )


def weighted_r2_score(y_true: Array, y_pred: Array, weights: Array) -> float:
    """Weighted coefficient of determination.

    Args:
        y_true: True values.
        y_pred: Predicted values.
        weights: Sample weights.

    Returns:
        float: ``1 - SS_res / SS_tot`` with both sums weighted, or NaN when the
        weights sum to zero or the weighted variance of ``y_true`` is ~0.

    """
    y_true, y_pred, weights = (
        np.asarray(y_true, float),
        np.asarray(y_pred, float),
        np.asarray(weights, float),
    )
    if weights.sum() <= 0:
        return float("nan")
    mean_w = np.average(y_true, weights=weights)
    ss_res = float(np.sum(weights * (y_true - y_pred) ** 2))
    ss_tot = float(np.sum(weights * (y_true - mean_w) ** 2))
    return float("nan") if ss_tot <= 1e-12 else 1.0 - ss_res / ss_tot


def fidelity_metrics(y_true: Array, y_pred: Array, weights: Array) -> dict[str, float]:
    """Geo-SMILE's six fidelity numbers on a held-out perturbation split.

    Args:
        y_true: Held-out expected-prediction responses.
        y_pred: Surrogate predictions for them.
        weights: Kernel weights of the held-out perturbations.

    Returns:
        dict[str, float]: ``R2``, ``Weighted_R2``, ``MAE``, ``WMAE``, ``RMSE``
        and ``WRMSE``.

    """
    y_true, y_pred, weights = (
        np.asarray(y_true, float),
        np.asarray(y_pred, float),
        np.asarray(weights, float),
    )
    resid = y_true - y_pred
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "Weighted_R2": weighted_r2_score(y_true, y_pred, weights),
        "MAE": float(np.mean(np.abs(resid))),
        "WMAE": float(np.average(np.abs(resid), weights=weights)),
        "RMSE": float(np.sqrt(np.mean(resid**2))),
        "WRMSE": float(np.sqrt(np.average(resid**2, weights=weights))),
    }
