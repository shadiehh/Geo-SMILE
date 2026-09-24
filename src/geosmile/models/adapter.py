"""Model adapter for geospatial tabular data.

XWhy's ``TabularModelAdapter`` converts every input to a bare ``Array``.
Geo-SMILE must pass the model a ``pandas.DataFrame``: the black boxes it explains
(scikit-learn pipelines, XGBoost, LightGBM) were fitted on named columns and
check or select by name, and spatial masking addresses columns by name. The
adapter therefore keeps the DataFrame and only normalises the output.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from geosmile._typing import Array
from geosmile.exceptions import GeoSMILETypeError, GeoSMILEValueError


class GeoModelAdapter:
    """Uniform ``predict(frame) -> float array`` over models and callables."""

    def __init__(self, model: Any) -> None:  # noqa: ANN401
        """Wrap a fitted model.

        Args:
            model: An object with ``predict`` (scikit-learn style) or a callable
                taking a DataFrame.

        Raises:
            GeoSMILETypeError: If ``model`` has neither ``predict`` nor ``__call__``.

        """
        if not (callable(getattr(model, "predict", None)) or callable(model)):
            raise GeoSMILETypeError(
                f"The model of type '{type(model).__name__}' is not supported: "
                "it needs a `.predict()` method or must be callable."
            )
        self.model = model

    def predict(self, frame: pd.DataFrame) -> Array:
        """Predict one float per row.

        Args:
            frame: Rows to predict, with the columns the model was fitted on.

        Returns:
            Array: ``(n_rows,)`` float predictions.

        Raises:
            GeoSMILEValueError: If the output is not one value per row.

        """
        predict = getattr(self.model, "predict", None)
        raw = np.asarray(
            predict(frame) if callable(predict) else self.model(frame), dtype=float
        )
        if raw.ndim == 2 and raw.shape[1] == 1:
            raw = raw[:, 0]
        if raw.ndim != 1 or len(raw) != len(frame):
            raise GeoSMILEValueError(
                f"The model must return one prediction per row; got shape {raw.shape} "
                f"for {len(frame)} rows."
            )
        return raw
