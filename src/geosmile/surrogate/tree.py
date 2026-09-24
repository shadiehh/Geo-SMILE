"""Tree-based surrogate wrapper (mirrors ``xwhy.surrogate.tree``)."""

from typing import Any

import numpy as np

from geosmile._typing import Array
from geosmile.surrogate.base import BaseSurrogate


class TreeBasedSurrogate(BaseSurrogate):
    """Surrogate wrapper for tree ensembles such as random forests."""

    def __init__(self, model: Any) -> None:  # noqa: ANN401
        """Initialize the tree-based surrogate.

        Args:
            model: A scikit-learn compatible tree model instance.

        """
        self._model = model

    def fit(
        self,
        x: Array,
        y: Array,
        weights: Array | None = None,
    ) -> None:
        """Fit the tree model.

        Args:
            x: Feature matrix.
            y: Target values.
            weights: Optional sample weights.

        """
        kwargs: dict[str, Any] = {}
        if weights is not None:
            kwargs["sample_weight"] = weights
        self._model.fit(x, y, **kwargs)

    def predict(self, x: Array) -> Array:
        """Predict using the tree model.

        Args:
            x: Feature matrix.

        Returns:
            Array: Predicted values.

        """
        return np.asarray(self._model.predict(x))

    def coefficients(self) -> Array:
        """Extract feature importances from the tree model.

        Returns:
            Array: The feature importances, or zeros if they contain NaN.

        Raises:
            AttributeError: If the model lacks ``feature_importances_``.

        """
        if not hasattr(self._model, "feature_importances_"):
            raise AttributeError("The model lacks a 'feature_importances_' attribute.")
        importances = np.asarray(self._model.feature_importances_, dtype=float)
        if np.isnan(importances).any():
            return np.zeros(importances.shape, dtype=float)
        return importances
