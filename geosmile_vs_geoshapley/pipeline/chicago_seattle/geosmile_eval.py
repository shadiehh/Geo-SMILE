"""geosmile_eval.py -- the evaluation suite, now provided by the `geosmile` package.

The functions live in `geosmile.evaluation.diagnostics`, `geosmile.evaluation.surrogate_benchmark`,
`geosmile.distance.locality` and `geosmile.spatial.units`. This module keeps the names the
case-study scripts import. The distance variants accept the legacy `GeoSMILE` object as
before, as well as a `GeoContext`.
"""

from __future__ import annotations

import numpy as np

from geosmile.compat import as_context
from geosmile.distance import locality as _locality
from geosmile.evaluation.diagnostics import (
    consistency_metrics,
    convergence_table,
    distance_ablation_table,
    long_rows,
    sparsity_entropy_metrics,
)
from geosmile.evaluation.surrogate_benchmark import (
    ELASTIC_NET_WEAK,
    _unit_scale,
    fit_score,
    score,
    surrogate_comparison,
)
from geosmile.spatial.units import kmeans_spatial_groups

__all__ = [
    "sparsity_entropy_metrics",
    "consistency_metrics",
    "convergence_table",
    "score",
    "fit_score",
    "surrogate_comparison",
    "distance_ablation_table",
    "feature_distance_variants",
    "geo_distance_variants",
    "kmeans_spatial_groups",
    "long_rows",
    "ELASTIC_NET_WEAK",
    "_unit_scale",
]


def feature_distance_variants(explainer, masks: np.ndarray) -> dict[str, np.ndarray]:
    """See `geosmile.distance.locality.feature_distance_variants`."""
    return _locality.feature_distance_variants(as_context(explainer), masks)


def geo_distance_variants(explainer, masks: np.ndarray) -> dict[str, np.ndarray]:
    """See `geosmile.distance.locality.geo_distance_variants`."""
    return _locality.geo_distance_variants(as_context(explainer), masks)
