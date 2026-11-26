"""Evaluation: ATT properties, design diagnostics and the surrogate benchmark.

The top layer of the package: it depends on explainers, surrogates and metrics,
and nothing below depends on it.
"""

from geosmile.evaluation import att
from geosmile.evaluation.att import (
    accuracy,
    compare_results,
    consistency,
    faithfulness_correlation,
)
from geosmile.evaluation.diagnostics import (
    consistency_metrics,
    convergence_table,
    distance_ablation_table,
    long_rows,
    sparsity_entropy_metrics,
)
from geosmile.evaluation.stability import boundary_cluster, boundary_stability
from geosmile.evaluation.surrogate_benchmark import (
    fit_score,
    score,
    surrogate_comparison,
)

__all__ = [
    "accuracy",
    "att",
    "boundary_cluster",
    "boundary_stability",
    "compare_results",
    "consistency",
    "consistency_metrics",
    "convergence_table",
    "distance_ablation_table",
    "faithfulness_correlation",
    "fit_score",
    "long_rows",
    "score",
    "sparsity_entropy_metrics",
    "surrogate_comparison",
]
