"""Distance computation components."""

from geosmile.distance.base import BaseDistance
from geosmile.distance.calculator import calculate_distance, get_distance
from geosmile.distance.coalition import (
    coalition_distance,
    kept_fraction_distance,
    masked_fraction_distance,
)
from geosmile.distance.distances import WassersteinDistance
from geosmile.distance.types import DistanceType

__all__ = [
    "BaseDistance",
    "DistanceType",
    "WassersteinDistance",
    "calculate_distance",
    "coalition_distance",
    "get_distance",
    "kept_fraction_distance",
    "masked_fraction_distance",
]
