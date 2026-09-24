"""Exception hierarchy, at XWhy's location (``xwhy.core.exceptions``).

Defined in the dependency-free :mod:`geosmile.exceptions` so leaf modules can
raise them without importing the ``core`` package (which would be circular).
"""

from geosmile.exceptions import (
    GeoSMILEError,
    GeoSMILEKeyError,
    GeoSMILETypeError,
    GeoSMILEValueError,
)

__all__ = [
    "GeoSMILEError",
    "GeoSMILEKeyError",
    "GeoSMILETypeError",
    "GeoSMILEValueError",
]
