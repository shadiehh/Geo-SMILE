"""Surrogate fidelity metrics (mirrors ``xwhy.metrics.regression``).

A leaf layer: the surrogate trainer depends on it. The ATT properties and the
design diagnostics, which depend on explainers and surrogates, live in
:mod:`geosmile.evaluation`.
"""

from geosmile.metrics.regression import (
    RegressionMetricResult,
    RegressionMetrics,
    fidelity_metrics,
    weighted_r2_score,
)

__all__ = [
    "RegressionMetricResult",
    "RegressionMetrics",
    "fidelity_metrics",
    "weighted_r2_score",
]
