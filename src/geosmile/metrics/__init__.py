"""Metrics: surrogate fidelity, ATT properties and design diagnostics.

Exports are loaded on first access (PEP 562), so leaf modules of other
subpackages can import from here without a circular import.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from geosmile.metrics import att
    from geosmile.metrics.att import (
        accuracy,
        compare_results,
        consistency,
        faithfulness,
        faithfulness_correlation,
    )
    from geosmile.metrics.diagnostics import (
        consistency_metrics,
        convergence_table,
        distance_ablation_table,
        long_rows,
        sparsity_entropy_metrics,
    )
    from geosmile.metrics.regression import (
        RegressionMetricResult,
        RegressionMetrics,
        fidelity_metrics,
        weighted_r2_score,
    )
    from geosmile.metrics.surrogate_benchmark import (
        fit_score,
        score,
        surrogate_comparison,
    )

_EXPORTS: dict[str, str] = {
    "att": "geosmile.metrics.att",
    "accuracy": "geosmile.metrics.att",
    "compare_results": "geosmile.metrics.att",
    "consistency": "geosmile.metrics.att",
    "faithfulness": "geosmile.metrics.att",
    "faithfulness_correlation": "geosmile.metrics.att",
    "consistency_metrics": "geosmile.metrics.diagnostics",
    "convergence_table": "geosmile.metrics.diagnostics",
    "distance_ablation_table": "geosmile.metrics.diagnostics",
    "long_rows": "geosmile.metrics.diagnostics",
    "sparsity_entropy_metrics": "geosmile.metrics.diagnostics",
    "RegressionMetricResult": "geosmile.metrics.regression",
    "RegressionMetrics": "geosmile.metrics.regression",
    "fidelity_metrics": "geosmile.metrics.regression",
    "weighted_r2_score": "geosmile.metrics.regression",
    "fit_score": "geosmile.metrics.surrogate_benchmark",
    "score": "geosmile.metrics.surrogate_benchmark",
    "surrogate_comparison": "geosmile.metrics.surrogate_benchmark",
}

__all__ = [
    "RegressionMetricResult",
    "RegressionMetrics",
    "accuracy",
    "att",
    "compare_results",
    "consistency",
    "consistency_metrics",
    "convergence_table",
    "distance_ablation_table",
    "faithfulness",
    "faithfulness_correlation",
    "fidelity_metrics",
    "fit_score",
    "long_rows",
    "score",
    "sparsity_entropy_metrics",
    "surrogate_comparison",
    "weighted_r2_score",
]


def __getattr__(name: str) -> Any:  # noqa: ANN401
    """Import an exported name on first access."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if module.endswith("." + name):
        value = importlib.import_module(module)
    else:
        value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the exported names."""
    return sorted(__all__)
