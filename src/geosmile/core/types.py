"""Enumerations, at XWhy's location (``xwhy.core.types``).

:class:`Branch` is defined in the dependency-free :mod:`geosmile.enums` so that
leaf modules (distances, perturbations) can use it without importing ``core``.
"""

from geosmile.enums import Branch

__all__ = ["Branch"]
