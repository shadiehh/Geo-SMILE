"""Factory for surrogate models (mirrors ``xwhy.surrogate.factory``)."""

from collections.abc import Callable
from typing import ClassVar

from geosmile.exceptions import GeoSMILEValueError
from geosmile.surrogate.base import BaseSurrogate
from geosmile.surrogate.types import SurrogateType


class SurrogateFactory:
    """Registry-backed factory for surrogate models."""

    _registry: ClassVar[dict[SurrogateType, Callable[..., BaseSurrogate]]] = {}

    @classmethod
    def register(
        cls,
        *,
        method: SurrogateType,
        builder: Callable[..., BaseSurrogate],
    ) -> None:
        """Register a surrogate builder.

        Args:
            method: The surrogate type the builder creates.
            builder: Callable accepting keyword arguments (``seed``,
                ``ridge_alpha``, ...) and returning an unfitted surrogate.

        Raises:
            GeoSMILEValueError: If a different builder is already registered.

        """
        if method in cls._registry:
            if cls._registry[method] is builder:
                return
            raise GeoSMILEValueError(f"Surrogate method already registered: {method}")
        cls._registry[method] = builder

    @classmethod
    def create(
        cls,
        *,
        method: SurrogateType | str,
        **kwargs: object,
    ) -> BaseSurrogate:
        """Create a surrogate model instance.

        Args:
            method: The type of surrogate model to create.
            **kwargs: Arguments passed to the builder (e.g. ``seed``,
                ``ridge_alpha``).

        Returns:
            BaseSurrogate: The new, unfitted surrogate.

        Raises:
            GeoSMILEValueError: If no builder is registered for ``method``.

        """
        try:
            key = SurrogateType.from_str(method)
        except GeoSMILEValueError as err:
            raise GeoSMILEValueError(f"Unsupported surrogate method: {method}") from err
        if key not in cls._registry:
            raise GeoSMILEValueError(f"Unsupported surrogate method: {method}")
        return cls._registry[key](**kwargs)

    @classmethod
    def clear(cls) -> None:
        """Clear all registered surrogate models."""
        cls._registry.clear()
