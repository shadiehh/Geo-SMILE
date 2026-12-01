"""Base interface for surrogate models (mirrors ``xwhy.surrogate.base``)."""

from abc import ABC, abstractmethod

from geosmile._typing import Array


class BaseSurrogate(ABC):
    """Abstract base class for all surrogate models."""

    @abstractmethod
    def fit(
        self,
        x: Array,
        y: Array,
        weights: Array | None = None,
    ) -> None:
        """Fit the surrogate model to the provided data.

        Args:
            x: Feature matrix (here: the coalition masks).
            y: Target values (here: the expected-prediction responses).
            weights: Optional sample weights.

        """

    @abstractmethod
    def predict(self, x: Array) -> Array:
        """Predict target values for the given features.

        Args:
            x: Feature matrix.

        Returns:
            Array: Predicted values.

        """

    @abstractmethod
    def coefficients(self) -> Array:
        """Get feature contributions or coefficients.

        Returns:
            Array: Feature importances or linear coefficients.

        """
