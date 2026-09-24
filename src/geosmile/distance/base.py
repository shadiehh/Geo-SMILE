"""Base abstraction for statistical distances (mirrors ``xwhy.distance.base``)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseDistance(ABC):
    """Abstract base class for distance implementations.

    A distance computes a statistical distance between two pieces of data. In
    Geo-SMILE the two inputs are prediction vectors: the model's predictions on
    the original data and on a perturbed copy.
    """

    @abstractmethod
    def compute(
        self,
        source: Any,  # noqa: ANN401
        target: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> float:
        """Compute the distance between two inputs.

        Args:
            source: First input.
            target: Second input.
            **kwargs: Metric-specific parameters.

        Returns:
            float: Computed distance value.

        """
        raise NotImplementedError
