"""Shared type aliases."""

from typing import Any

import numpy as np
import numpy.typing as npt

#: Any numpy array (annotations only; strict mypy requires type arguments).
Array = npt.NDArray[Any]
#: A float array.
FloatArray = npt.NDArray[np.float64]

__all__ = ["Array", "FloatArray"]
