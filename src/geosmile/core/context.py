"""The explained dataset, prepared once and shared by both branches.

An XWhy explainer explains one instance. Geo-SMILE explains a dataset's whole
prediction distribution, so each explanation needs the rows, the model's
predictions on them, the masking baseline and the spatial units. Computing them
once in a :class:`GeoContext` keeps both branches, the evaluation metrics and the
local effects on exactly the same reference.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from geosmile._typing import Array
from geosmile.exceptions import GeoSMILEKeyError, GeoSMILEValueError
from geosmile.models.adapter import GeoModelAdapter
from geosmile.spatial.units import SpatialUnits


@dataclass(frozen=True)
class GeoContext:
    """Everything a branch needs about the explained rows.

    Attributes:
        frame: All explained rows (index reset); may hold extra columns such as
            the spatial unit id.
        feature_columns: Non-spatial model inputs.
        spatial_columns: Coordinate model inputs.
        player_groups: Feature-branch player -> the columns it masks together.
        baseline: Value each column is masked to (default: its median).
        predictions: The model's predictions on :attr:`model_input`.
        units: Geo-branch players.

    """

    frame: pd.DataFrame
    feature_columns: list[str]
    spatial_columns: list[str]
    player_groups: dict[str, list[str]]
    baseline: pd.Series
    predictions: Array
    units: SpatialUnits

    @classmethod
    def build(
        cls,
        frame: pd.DataFrame,
        model: GeoModelAdapter,
        *,
        feature_columns: Sequence[str],
        spatial_columns: Sequence[str],
        spatial_unit_id: str | None = None,
        player_groups: Mapping[str, Sequence[str]] | None = None,
        baseline: pd.Series | None = None,
    ) -> GeoContext:
        """Validate the inputs and compute predictions, baseline and units.

        Args:
            frame: Rows to explain.
            model: Adapter around the fitted black box.
            feature_columns: Non-spatial model inputs.
            spatial_columns: Coordinate model inputs.
            spatial_unit_id: Column grouping rows into geo players, or ``None``
                for one player per row.
            player_groups: Feature-branch players as ``{name: columns}``; by
                default every feature column is its own player. Grouping the
                coordinates into one player (``{"location": ["x", "y"]}``) gives
                the coordinate-included feature branch ("Feature-B").
            baseline: Masking values; defaults to the column medians.

        Returns:
            GeoContext: The prepared context.

        Raises:
            GeoSMILEKeyError: If a model column is missing from ``frame``.
            GeoSMILEValueError: If ``player_groups`` names columns the model
                does not use, or ``frame`` is empty.

        """
        frame = frame.reset_index(drop=True)
        feature_columns = list(feature_columns)
        spatial_columns = list(spatial_columns)
        all_columns = feature_columns + spatial_columns
        if frame.empty:
            raise GeoSMILEValueError("Cannot explain an empty frame.")
        missing = [c for c in all_columns if c not in frame.columns]
        if missing:
            raise GeoSMILEKeyError(f"Model columns missing from the data: {missing}")

        groups = (
            {c: [c] for c in feature_columns}
            if player_groups is None
            else {name: list(cols) for name, cols in player_groups.items()}
        )
        unknown = sorted(
            {c for cols in groups.values() for c in cols} - set(all_columns)
        )
        if unknown:
            raise GeoSMILEValueError(
                f"player_groups reference columns the model does not use: {unknown}"
            )

        model_input = frame[all_columns]
        return cls(
            frame=frame,
            feature_columns=feature_columns,
            spatial_columns=spatial_columns,
            player_groups=groups,
            baseline=baseline if baseline is not None else model_input.median(),
            predictions=model.predict(model_input),
            units=SpatialUnits.from_frame(frame, spatial_unit_id),
        )

    @property
    def all_columns(self) -> list[str]:
        """Model inputs, in the order the model was fitted on."""
        return self.feature_columns + self.spatial_columns

    @property
    def players(self) -> list[str]:
        """Feature-branch player names."""
        return list(self.player_groups)

    @property
    def model_input(self) -> pd.DataFrame:
        """The model-input columns of :attr:`frame`."""
        return self.frame[self.all_columns]

    @property
    def n_rows(self) -> int:
        """Number of explained rows."""
        return len(self.frame)
