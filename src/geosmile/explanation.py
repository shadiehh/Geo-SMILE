"""Attribution container, matching ``xwhy.plots.visualisation.Explanation``.

XWhy's ``Explanation`` mirrors ``shap.Explanation`` and is the interchange format
between results and plots. This class has XWhy's fields, slicing semantics and
reductions, so ``result.to_explanation()`` means the same in both packages and
the class can be replaced by XWhy's on integration. It is a leaf module, so the
core result classes can use it without importing plotting code (matplotlib).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from geosmile._typing import Array


@dataclass
class Explanation:
    """Container for attribution values (same fields as XWhy's).

    Attributes:
        values: Attribution values. ``(n_features,)`` for one explanation.
        base_values: The reference the attributions are measured against.
        data: The data the attributions describe, if any.
        feature_names: Names aligned with the last axis of ``values``.
        display_data: Optional human-readable stand-in for ``data``.
        output_names: Optional names for the model outputs.
        lower_bounds: Optional lower bounds of the values.
        upper_bounds: Optional upper bounds of the values.
        error_std: Optional standard errors.
        clustering: Optional feature clustering.
        hierarchical_values: Optional hierarchical attributions.

    """

    values: Array
    base_values: float | Array = 0.0
    data: Array | Sequence[Any] | None = None
    feature_names: Sequence[str] | Array | None = None
    display_data: Array | None = None
    output_names: Sequence[str] | None = None
    lower_bounds: Array | None = None
    upper_bounds: Array | None = None
    error_std: Any | None = None
    clustering: Array | None = None
    hierarchical_values: Array | None = None

    def __post_init__(self) -> None:
        """Coerce ``values`` to a numpy array so downstream maths is safe."""
        self.values = np.asarray(self.values)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the underlying attribution array."""
        return tuple(int(s) for s in self.values.shape)

    @property
    def ndim(self) -> int:
        """Number of dimensions of the underlying attribution array."""
        return int(self.values.ndim)

    def __len__(self) -> int:
        """Return the size of the leading axis."""
        return int(self.values.shape[0]) if self.values.ndim else 0

    def __getitem__(self, item: Any) -> Explanation:  # noqa: ANN401
        """Slice the explanation, keeping metadata aligned (XWhy semantics).

        Args:
            item: Any numpy-compatible index. As in XWhy, ``feature_names`` is
                sliced only by the second element of a tuple index.

        Returns:
            Explanation: A new explanation covering the selected subset.

        """
        names = self.feature_names
        data = self.data
        if isinstance(item, tuple) and len(item) > 1 and names is not None:
            names = np.asarray(names)[item[1]]
        if data is not None:
            data_arr = np.asarray(data, dtype=object)
            try:
                data = data_arr[item]
            except (IndexError, ValueError):
                data = None
        base = self.base_values
        if isinstance(base, np.ndarray) and base.ndim > 0:
            try:
                base = base[item[0] if isinstance(item, tuple) else item]
            except (IndexError, ValueError):
                base = self.base_values
        return Explanation(
            values=self.values[item],
            base_values=base,
            data=data,
            feature_names=names,
            output_names=self.output_names,
        )

    @property
    def abs(self) -> Explanation:
        """Explanation holding the absolute value of every attribution."""
        return Explanation(
            values=np.abs(self.values),
            base_values=self.base_values,
            data=self.data,
            feature_names=self.feature_names,
            output_names=self.output_names,
        )

    def _reduce(self, func: Callable[..., Any], axis: int | None) -> Explanation:
        reduced = func(self.values, axis=axis)
        keeps_features = axis == 0 and self.values.ndim > 1
        return Explanation(
            values=np.asarray(reduced),
            base_values=self.base_values,
            feature_names=self.feature_names if keeps_features else None,
            output_names=self.output_names,
        )

    def mean(self, axis: int | None = None) -> Explanation:
        """Return the mean of the attributions along ``axis``."""
        return self._reduce(np.mean, axis)

    def sum(self, axis: int | None = None) -> Explanation:
        """Return the sum of the attributions along ``axis``."""
        return self._reduce(np.sum, axis)

    def max(self, axis: int | None = None) -> Explanation:
        """Return the maximum of the attributions along ``axis``."""
        return self._reduce(np.max, axis)

    def min(self, axis: int | None = None) -> Explanation:
        """Return the minimum of the attributions along ``axis``."""
        return self._reduce(np.min, axis)
