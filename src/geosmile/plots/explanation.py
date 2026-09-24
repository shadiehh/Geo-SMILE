"""Attribution container (the fields of ``xwhy.plots.visualisation.Explanation``).

XWhy's ``Explanation`` mirrors ``shap.Explanation`` and is the interchange format
between results and plots. Geo-SMILE carries the same fields and the slicing a
single global explanation needs, so ``result.to_explanation()`` means the same
thing in both packages. XWhy's version adds reductions (``.abs``, ``.mean``) and
multimodal plotting helpers that a player ranking does not need.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from geosmile._typing import Array


@dataclass
class Explanation:
    """Attribution values with their names and reference values.

    Attributes:
        values: Attribution values, ``(n_features,)`` for one explanation.
        base_values: The reference the attributions are measured against.
        data: The data the attributions describe, if any.
        feature_names: Names aligned with the last axis of ``values``.
        display_data: Optional human-readable stand-in for ``data``.
        output_names: Optional names for the model outputs.

    """

    values: Array
    base_values: float | Array = 0.0
    data: Array | Sequence[Any] | None = None
    feature_names: Sequence[str] | Array | None = None
    display_data: Array | None = None
    output_names: Sequence[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Coerce ``values`` to a numpy array."""
        self.values = np.asarray(self.values)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the attribution array."""
        return tuple(int(s) for s in self.values.shape)

    def __len__(self) -> int:
        """Size of the leading axis."""
        return int(self.values.shape[0]) if self.values.ndim else 0

    def __getitem__(self, item: Any) -> Explanation:  # noqa: ANN401
        """Select features, keeping names aligned.

        Args:
            item: Any numpy-compatible index over the feature axis.

        Returns:
            Explanation: The selected subset.

        """
        names = self.feature_names
        sub_names = (
            None if names is None else list(np.asarray(names, dtype=object)[item])
        )
        return Explanation(
            values=self.values[item],
            base_values=self.base_values,
            data=self.data,
            feature_names=sub_names,
            metadata=dict(self.metadata),
        )
