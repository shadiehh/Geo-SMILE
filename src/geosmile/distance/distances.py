"""Statistical distances between prediction distributions."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance

from geosmile._typing import Array
from geosmile.distance.base import BaseDistance


class WassersteinDistance(BaseDistance):
    """Exact 1-D Wasserstein-1 distance between two samples.

    Geo-SMILE's response is the W1 distance between the prediction distribution
    on the original data and on a perturbed copy. This uses
    :func:`scipy.stats.wasserstein_distance`, the implementation every published
    Geo-SMILE result was computed with. XWhy's ``WassersteinDistance`` is a
    pure-Python ECDF loop that omits the last CDF step, so it is neither exact
    nor fast enough for tens of thousands of rows x thousands of perturbations;
    see ``mismatch.md``.
    """

    def compute(
        self,
        source: Array,
        target: Array,
        **kwargs: Any,  # noqa: ANN401
    ) -> float:
        """Compute W1 between two 1-D samples (their lengths may differ).

        Args:
            source: First sample.
            target: Second sample.
            **kwargs: Ignored; accepted for interface compatibility.

        Returns:
            float: The Wasserstein-1 distance, or ``0.0`` if either sample is
            empty (nothing was perturbed).

        """
        source = np.asarray(source, dtype=float).ravel()
        target = np.asarray(target, dtype=float).ravel()
        if source.size == 0 or target.size == 0:
            return 0.0
        return float(wasserstein_distance(source, target))
