"""Perturbation strategies, spatial units and the model adapter."""

import numpy as np
import pandas as pd
import pytest

from geosmile.core.context import GeoContext
from geosmile.exceptions import GeoSMILEError, GeoSMILEKeyError, GeoSMILEValueError
from geosmile.models import GeoModelAdapter
from geosmile.perturbation import (
    FeatureMaskPerturbation,
    SpatialCoalitionPerturbation,
    mask_pool,
    selection_bounds,
)
from geosmile.spatial import SpatialUnits, kmeans_spatial_groups


def test_mask_pool_extremes_and_uniqueness() -> None:
    masks = mask_pool(200, 5, np.random.default_rng(0))
    rows = {tuple(r) for r in masks}
    assert (1,) * 5 in rows
    assert (0,) * 5 in rows
    assert len(rows) == len(masks)  # duplicates removed
    assert len(mask_pool(200, 2, np.random.default_rng(0))) == 4  # only 2^2 coalitions


def test_feature_perturbation_masks_player_groups_together() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0], "x": [5.0, 6.0], "y": [7.0, 8.0]})
    baseline = pd.Series({"a": 0.0, "x": -1.0, "y": -2.0})
    pert = FeatureMaskPerturbation({"a": ["a"], "location": ["x", "y"]}, baseline)
    out = pert.apply_mask(frame, np.array([1, 0]))
    assert out["a"].tolist() == [1.0, 2.0]
    assert out["x"].tolist() == [-1.0, -1.0]
    assert out["y"].tolist() == [-2.0, -2.0]
    assert frame["x"].tolist() == [5.0, 6.0]  # input untouched


@pytest.mark.parametrize(
    ("n_players", "expected"),
    [(100, (5, 10)), (795, (40, 80)), (7, (5, 7)), (12, (5, 10))],
)
def test_selection_bounds_mask_a_constant_share(
    n_players: int, expected: tuple[int, int]
) -> None:
    assert selection_bounds(n_players) == expected


def test_spatial_perturbation_moves_only_selected_units() -> None:
    frame = pd.DataFrame(
        {"u": ["p", "p", "q", "r"], "x": [1.0, 1.1, 5.0, 9.0], "f": [0.0] * 4}
    )
    units = SpatialUnits.from_frame(frame, "u")
    assert units.names == ["p", "q", "r"]
    assert units.row_to_player.tolist() == [
        0,
        0,
        1,
        2,
    ]
    pert = SpatialCoalitionPerturbation(
        units, ["x"], pd.Series({"x": 0.0, "f": 0.0}), (1, 1)
    )
    rows = units.rows_of([0])
    assert rows.tolist() == [True, True, False, False]
    assert pert.move_rows(frame[["x", "f"]], rows)["x"].tolist() == [
        0.0,
        0.0,
        5.0,
        9.0,
    ]
    unit_mask = np.array([1, 0, 0])
    moved = pert.apply_mask(frame[["x", "f"]], unit_mask)
    assert moved["x"].tolist() == [
        0.0,
        0.0,
        5.0,
        9.0,
    ]
    masks = pert.generate(50, np.random.default_rng(1))
    assert masks.shape == (50, 3)
    assert (masks.sum(axis=1) == 1).all()


def test_units_without_id_are_rows_and_unknown_names_raise() -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    units = SpatialUnits.from_frame(frame, None)
    assert units.players == ("0", "1", "2")
    assert units.names == ["0", "1", "2"]
    assert units.indices_of(["2", 1]) == [2, 1]
    with pytest.raises(GeoSMILEKeyError):
        units.indices_of(["missing"])
    with pytest.raises(GeoSMILEKeyError):
        SpatialUnits.from_frame(frame, "zone")


def test_kmeans_groups_are_compact_labels() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": rng.uniform(size=200), "y": rng.uniform(size=200)})
    labels = kmeans_spatial_groups(frame, ["x", "y"], n_groups=12, seed=0)
    assert len(set(labels)) == 12
    assert all(lab.startswith("g") and len(lab) == 3 for lab in labels)
    with pytest.raises(GeoSMILEValueError):
        kmeans_spatial_groups(frame.head(5), ["x", "y"], n_groups=12)


def test_model_adapter_accepts_predict_or_callable() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0]})
    assert GeoModelAdapter(lambda f: f["a"] * 2).predict(frame).tolist() == [2.0, 4.0]

    class Model:
        def predict(self, f: pd.DataFrame) -> np.ndarray:
            return f[["a"]].to_numpy()  # 2-D output is flattened

    assert GeoModelAdapter(Model()).predict(frame).tolist() == [1.0, 2.0]
    with pytest.raises(GeoSMILEError):
        GeoModelAdapter(42)


def test_context_validates_columns_and_groups(data, model) -> None:
    frame, _ = data
    adapter = GeoModelAdapter(model)
    with pytest.raises(GeoSMILEKeyError):
        GeoContext.build(
            frame.drop(columns="a"),
            adapter,
            feature_columns=["a", "b", "c"],
            spatial_columns=["easting", "northing"],
        )
    with pytest.raises(GeoSMILEValueError, match="player_groups"):
        GeoContext.build(
            frame,
            adapter,
            feature_columns=["a", "b", "c"],
            spatial_columns=["easting", "northing"],
            player_groups={"z": ["zz"]},
        )
    with pytest.raises(GeoSMILEValueError, match="empty"):
        GeoContext.build(
            frame.head(0),
            adapter,
            feature_columns=["a", "b", "c"],
            spatial_columns=["easting", "northing"],
        )
