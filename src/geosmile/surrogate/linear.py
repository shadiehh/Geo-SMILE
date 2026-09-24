"""Linear surrogate wrapper (mirrors ``xwhy.surrogate.linear``)."""

from typing import Any

import numpy as np

from geosmile._typing import Array
from geosmile.surrogate.base import BaseSurrogate


class LinearRegressionSurrogate(BaseSurrogate):
    """Surrogate wrapper for scikit-learn linear models such as OLS and Ridge."""

    def __init__(self, model: Any) -> None:  # noqa: ANN401
        """Initialize the linear surrogate.

        Args:
            model: A scikit-learn compatible linear model instance.

        """
        self._model = model

    def fit(
        self,
        x: Array,
        y: Array,
        weights: Array | None = None,
    ) -> None:
        """Fit the linear model.

        Args:
            x: Feature matrix.
            y: Target values.
            weights: Optional sample weights for weighted regression.

        """
        kwargs: dict[str, Any] = {}
        if weights is not None:
            kwargs["sample_weight"] = weights
        self._model.fit(x, y, **kwargs)

    def predict(self, x: Array) -> Array:
        """Predict using the linear model.

        Args:
            x: Feature matrix.

        Returns:
            Array: Predictions.

        """
        return np.asarray(self._model.predict(x))

    def coefficients(self) -> Array:
        """Extract coefficients from the linear model.

        Returns:
            Array: The linear coefficients.

        Raises:
            AttributeError: If the underlying model lacks a ``coef_`` attribute.

        """
        if hasattr(self._model, "coef_"):
            return np.asarray(self._model.coef_)
        raise AttributeError("The model does not have a 'coef_' attribute.")
