"""Core abstractions: configuration, context, explainer base, results, types."""

from geosmile.core.config import ExplainerConfig, GeoSMILEConfig
from geosmile.core.context import GeoContext
from geosmile.core.explainer import BaseExplainer
from geosmile.core.result import BaseXWhyResult, GeoSMILEXWhyResult
from geosmile.enums import Branch
from geosmile.exceptions import (
    GeoSMILEError,
    GeoSMILEKeyError,
    GeoSMILETypeError,
    GeoSMILEValueError,
)

__all__ = [
    "BaseExplainer",
    "BaseXWhyResult",
    "Branch",
    "ExplainerConfig",
    "GeoContext",
    "GeoSMILEConfig",
    "GeoSMILEError",
    "GeoSMILEKeyError",
    "GeoSMILETypeError",
    "GeoSMILEValueError",
    "GeoSMILEXWhyResult",
]
