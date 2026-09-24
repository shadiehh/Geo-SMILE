"""Router for response distances (mirrors ``xwhy.distance.calculator``)."""

from __future__ import annotations

from typing import Any

import numpy as np

from geosmile._typing import Array
from geosmile.distance.base import BaseDistance
from geosmile.distance.distances import WassersteinDistance
from geosmile.distance.types import DistanceType
from geosmile.exceptions import GeoSMILETypeError, GeoSMILEValueError

_DISTANCE_MAP: dict[DistanceType, type[BaseDistance]] = {
    DistanceType.WASSERSTEIN: WassersteinDistance,
}


def get_distance(metric: str | DistanceType) -> BaseDistance:
    """Instantiate the distance registered for ``metric``.

    Args:
        metric: Distance name or member.

    Returns:
        BaseDistance: A ready-to-use distance object.

    """
    return _DISTANCE_MAP[DistanceType.from_str(metric)]()


def calculate_distance(
    metric: str | DistanceType,
    source: Array,
    target: Array,
    return_p_value: bool = False,
    **kwargs: Any,  # noqa: ANN401
) -> float:
    """Compute the distance between two numeric samples.

    Args:
        metric: The distance metric to use.
        source: Source sample.
        target: Target sample.
        return_p_value: Kept for XWhy signature parity. Bootstrap p-values are
            not part of the Geo-SMILE method, so ``True`` is rejected.
        **kwargs: Passed to the distance's ``compute``.

    Returns:
        float: The distance value.

    Raises:
        GeoSMILEValueError: If ``return_p_value`` is requested.
        GeoSMILETypeError: If the inputs are not numpy arrays.

    """
    if return_p_value:
        raise GeoSMILEValueError("Geo-SMILE distances do not support p-values.")
    if not isinstance(source, np.ndarray) or not isinstance(target, np.ndarray):
        raise GeoSMILETypeError("Source and target must be numpy arrays.")
    return get_distance(metric).compute(source=source, target=target, **kwargs)
