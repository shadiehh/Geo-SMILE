"""Statistical distances between prediction distributions."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance

from geosmile._typing import Array
from geosmile.distance.base import BaseDistance
from geosmile.exceptions import GeoSMILEValueError


class WassersteinDistance(BaseDistance):
    """Exact 1-D Wasserstein-1 distance between two samples.

    Geo-SMILE's response is the W1 distance between the prediction distribution
    on the original data and on a perturbed copy, computed with
    :func:`scipy.stats.wasserstein_distance` (the implementation every published
    Geo-SMILE result used).

    Differences from XWhy's ``WassersteinDistance`` (a ``BaseNumericDistance``):
    XWhy's ECDF loop runs over ``n - 2`` of the ``n - 1`` intervals, so it drops
    the last interval's contribution and is not exact; it returns ``inf`` for
    1-D inputs of unequal length, whereas W1 between samples of different sizes
    is well defined and Geo-SMILE needs it (the geo response compares subsets);
    and it supports 2-D/3-D inputs via ``mode``. Prediction vectors are 1-D, so
    only ``mode="latent"`` on 1-D input is accepted here. See ``mismatch.md``.
    """

    def compute(
        self,
        source: Array,
        target: Array,
        mode: str = "latent",
        **kwargs: Any,  # noqa: ANN401
    ) -> float:
        """Compute W1 between two 1-D samples (their lengths may differ).

        Args:
            source: First sample.
            target: Second sample.
            mode: XWhy's dimensionality mode; only ``"latent"`` is supported.
            **kwargs: Ignored; accepted for interface compatibility.

        Returns:
            float: The Wasserstein-1 distance, or ``0.0`` if either sample is
            empty (nothing was perturbed).

        Raises:
            GeoSMILEValueError: For ``mode != "latent"`` or non-1-D inputs.

        """
        if mode != "latent":
            raise GeoSMILEValueError(
                f"mode={mode!r} is not supported; prediction vectors are 1-D."
            )
        source = np.asarray(source, dtype=float)
        target = np.asarray(target, dtype=float)
        if source.ndim != 1 or target.ndim != 1:
            raise GeoSMILEValueError("WassersteinDistance expects 1-D samples.")
        if source.size == 0 or target.size == 0:
            return 0.0
        return float(wasserstein_distance(source, target))
