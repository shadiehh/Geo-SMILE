"""Core abstractions: configuration, context, explainer base, results, types.

Exports are loaded on first access (PEP 562), so leaf modules of other
subpackages can import from here without a circular import.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from geosmile.core.config import ExplainerConfig, GeoSMILEConfig
    from geosmile.core.context import GeoContext
    from geosmile.core.explainer import BaseExplainer
    from geosmile.core.result import BaseXWhyResult, GeoSMILEXWhyResult
    from geosmile.core.types import Branch
    from geosmile.exceptions import GeoSMILEError, GeoSMILEKeyError, GeoSMILEValueError

_EXPORTS: dict[str, str] = {
    "ExplainerConfig": "geosmile.core.config",
    "GeoSMILEConfig": "geosmile.core.config",
    "GeoContext": "geosmile.core.context",
    "GeoSMILEError": "geosmile.exceptions",
    "GeoSMILEKeyError": "geosmile.exceptions",
    "GeoSMILEValueError": "geosmile.exceptions",
    "BaseExplainer": "geosmile.core.explainer",
    "BaseXWhyResult": "geosmile.core.result",
    "GeoSMILEXWhyResult": "geosmile.core.result",
    "Branch": "geosmile.core.types",
}

__all__ = [
    "BaseExplainer",
    "BaseXWhyResult",
    "Branch",
    "ExplainerConfig",
    "GeoContext",
    "GeoSMILEConfig",
    "GeoSMILEError",
    "GeoSMILEKeyError",
    "GeoSMILEValueError",
    "GeoSMILEXWhyResult",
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
