"""Fidelity plot (same signature as ``xwhy.plots.metrics.plot_fidelity``)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from geosmile._typing import Array
from geosmile.exceptions import GeoSMILEValueError
from geosmile.metrics.regression import RegressionMetricResult


def plot_fidelity(
    metrics: RegressionMetricResult,
    y_target: Array,
    y_pred: Array,
    weights: Array,
    save_path: str | Path | None = None,
    show: bool = True,
) -> str | None:
    """Scatter the surrogate's predictions against the true responses.

    Marker size follows the kernel weight, so the perturbations the surrogate
    was asked to fit best are the most visible.

    Args:
        metrics: Fidelity metrics, quoted in the title.
        y_target: True responses of the held-out perturbations.
        y_pred: Surrogate predictions for them.
        weights: Their kernel weights.
        save_path: Optional path to save the figure.
        show: If True, display the figure.

    Returns:
        str | None: The absolute saved path, or ``None`` if not saved.

    Raises:
        GeoSMILEValueError: If the three arrays differ in length.

    """
    y_target = np.asarray(y_target, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if not len(y_target) == len(y_pred) == len(weights):
        raise GeoSMILEValueError(
            "y_target, y_pred and weights must have the same length."
        )
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    size = 8 + 40 * weights / max(float(weights.max(initial=0.0)), 1e-12)
    ax.scatter(y_target, y_pred, s=size, alpha=0.6, color="#2a78d6", linewidths=0)
    lo = float(min(y_target.min(initial=0.0), y_pred.min(initial=0.0)))
    hi = float(max(y_target.max(initial=1.0), y_pred.max(initial=1.0)))
    ax.plot([lo, hi], [lo, hi], color="#6b6a63", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Response (W1)")
    ax.set_ylabel("Surrogate prediction")
    ax.set_title(
        f"Held-out fidelity: weighted R2 = {metrics.weighted_r2:.3f}", loc="left"
    )
    fig.tight_layout()
    saved = None
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        saved = str(Path(save_path).resolve())
    if show:
        plt.show()
    plt.close(fig)
    return saved
