"""Exception hierarchy.

Mirrors ``xwhy.core.exceptions.XWhyError``: every error raised on purpose by
Geo-SMILE derives from :class:`GeoSMILEError`. The one exception is constructing
:class:`~geosmile.core.config.GeoSMILEConfig` directly with invalid values,
which raises pydantic's ``ValidationError`` (itself a ``ValueError``), as XWhy's
configs do; the explainer's keyword arguments are wrapped in
:class:`GeoSMILEValueError`. The value/key variants also derive
from the matching built-in, so code written against the original Geo-SMILE API,
which raised plain ``ValueError``, keeps catching them.
"""


class GeoSMILEError(Exception):
    """Base exception for the geosmile package."""


class GeoSMILEValueError(GeoSMILEError, ValueError):
    """An argument has the right type but an invalid value."""


class GeoSMILEKeyError(GeoSMILEError, KeyError):
    """A required column, player or data entry is missing."""


class GeoSMILETypeError(GeoSMILEError, TypeError):
    """An argument has an unsupported type."""
