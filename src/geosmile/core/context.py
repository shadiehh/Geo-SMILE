"""The explained dataset, prepared once and shared by both branches.

An XWhy explainer explains one instance. Geo-SMILE explains a dataset's whole
prediction distribution, so each explanation needs the rows, the model's
predictions on them, the masking baseline and the spatial units. Computing them
once in a :class:`GeoContext` keeps both branches, the evaluation metrics and the
local effects on exactly the same reference.

A context is only valid for the model and specification that built it: its
``predictions`` are that model's. Every context therefore carries a
:attr:`GeoContext.signature`, and explainers refuse a context whose signature is
not theirs.
"""

from __future__ import annotations

import hashlib
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import pandas as pd

from geosmile._typing import Array
from geosmile.exceptions import GeoSMILEKeyError, GeoSMILEValueError
from geosmile.models.adapter import GeoModelAdapter
from geosmile.spatial.units import SpatialUnits


def validate_spec(
    feature_columns: list[str],
    spatial_columns: list[str],
    groups: Mapping[str, list[str]],
) -> None:
    """Check the column and player specification of an explainer.

    Args:
        feature_columns: Non-spatial model inputs.
        spatial_columns: Coordinate model inputs.
        groups: Feature players and their columns.

    Raises:
        GeoSMILEValueError: On duplicated or overlapping columns, empty players,
            a column owned by two players, or columns the model does not use.

    """
    for label, cols in (
        ("feature_columns", feature_columns),
        ("spatial_columns", spatial_columns),
    ):
        duplicated = sorted({c for c in cols if cols.count(c) > 1})
        if duplicated:
            raise GeoSMILEValueError(f"{label} lists columns twice: {duplicated}")
    overlap = sorted(set(feature_columns) & set(spatial_columns))
    if overlap:
        raise GeoSMILEValueError(
            f"Columns cannot be both features and coordinates: {overlap}"
        )
    if not spatial_columns:
        raise GeoSMILEValueError("At least one spatial column is required.")
    empty = [name for name, cols in groups.items() if not cols]
    if empty:
        raise GeoSMILEValueError(f"player_groups has players without columns: {empty}")
    seen: dict[str, str] = {}
    for name, cols in groups.items():
        for col in cols:
            if col in seen:
                raise GeoSMILEValueError(
                    f"Column {col!r} belongs to two players ({seen[col]!r}, {name!r})."
                )
            seen[col] = name
    unknown = sorted(set(seen) - set(feature_columns) - set(spatial_columns))
    if unknown:
        raise GeoSMILEValueError(
            f"player_groups reference columns the model does not use: {unknown}"
        )


def baseline_key(baseline: pd.Series | None) -> tuple[tuple[str, float], ...] | None:
    """Hashable form of a user-supplied baseline (``None``: the data's medians)."""
    if baseline is None:
        return None
    return tuple((str(k), float(v)) for k, v in baseline.items())


def _fingerprint(model_input: pd.DataFrame, predictions: Array) -> str:
    """Hash of the explained rows (values and order) and the model's predictions."""
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(
        pd.util.hash_pandas_object(model_input, index=False).to_numpy().tobytes()
    )
    digest.update(predictions.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class GeoContext:
    """Everything a branch needs about the explained rows.

    Attributes:
        frame: All explained rows (index reset); may hold extra columns such as
            the spatial unit id. Integer coordinate columns are stored as float,
            so they can take the (fractional) median baseline.
        feature_columns: Non-spatial model inputs.
        spatial_columns: Coordinate model inputs.
        player_groups: Feature-branch player -> the columns it masks together
            (read-only).
        baseline: Value each column is masked to (default: its median).
        predictions: The model's predictions on :attr:`model_input`
            (read-only).
        units: Geo-branch players.
        signature: ``(model id, specification, data fingerprint)``: the model
            and the columns / players / unit id / user baseline that built this
            context, and a
            hash of its model-input rows and predictions. Explainers compare the
            first two parts (the context must be theirs); ``local_effects``
            compares all three (the result must come from these exact rows, in
            this order). A model refitted in place after ``prepare`` is not
            detected, and the model is identified by ``id()``, which Python may
            reuse after garbage collection: prepare again after refitting or
            replacing a model.

    """

    frame: pd.DataFrame
    feature_columns: tuple[str, ...]
    spatial_columns: tuple[str, ...]
    player_groups: Mapping[str, tuple[str, ...]]
    baseline: pd.Series
    predictions: Array
    units: SpatialUnits
    signature: tuple[Hashable, ...]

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
            GeoSMILEKeyError: If a model or baseline column is missing.
            GeoSMILEValueError: On an empty frame, overlapping or duplicated
                columns, or invalid ``player_groups``.

        """
        features = list(feature_columns)
        spatial = list(spatial_columns)
        groups = (
            {c: [c] for c in features}
            if player_groups is None
            else {str(name): list(cols) for name, cols in player_groups.items()}
        )
        validate_spec(features, spatial, groups)
        if frame.empty:
            raise GeoSMILEValueError("Cannot explain an empty frame.")
        all_columns = features + spatial
        missing = [c for c in all_columns if c not in frame.columns]
        if missing:
            raise GeoSMILEKeyError(f"Model columns missing from the data: {missing}")

        frame = frame.reset_index(drop=True)
        integer_coords = [c for c in spatial if pd.api.types.is_integer_dtype(frame[c])]
        if integer_coords:
            frame = frame.astype(dict.fromkeys(integer_coords, float))
        model_input = frame[all_columns]
        user_baseline = baseline
        if baseline is None:
            baseline = model_input.median()
        else:
            absent = [c for c in all_columns if c not in baseline.index]
            if absent:
                raise GeoSMILEKeyError(f"baseline has no value for columns: {absent}")
        predictions = model.predict(model_input)
        predictions.flags.writeable = False
        spec = (
            tuple(features),
            tuple(spatial),
            tuple((name, tuple(cols)) for name, cols in groups.items()),
            spatial_unit_id,
            baseline_key(user_baseline),
        )
        return cls(
            frame=frame,
            feature_columns=tuple(features),
            spatial_columns=tuple(spatial),
            player_groups=MappingProxyType({n: tuple(c) for n, c in groups.items()}),
            baseline=baseline,
            predictions=predictions,
            units=SpatialUnits.from_frame(frame, spatial_unit_id),
            signature=(id(model.model), spec, _fingerprint(model_input, predictions)),
        )

    @property
    def all_columns(self) -> list[str]:
        """Model inputs, in the order the model was fitted on."""
        return [*self.feature_columns, *self.spatial_columns]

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
