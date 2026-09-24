"""The original single-module Geo-SMILE API keeps working."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import geosmile
from geosmile import GeoSMILE

LEGACY_NAMES = [
    "GEO_SEL_FRAC",
    "KERNELS",
    "N_PERTURB_DEFAULT",
    "RANDOM_SEED_DEFAULT",
    "RIDGE_ALPHA",
    "TRAIN_FRAC",
    "VAL_FRAC",
    "BranchResult",
    "GeoSMILE",
    "KernelName",
    "SurrogateFit",
    "apply_kernel",
    "fidelity_metrics",
    "fit_weighted_ridge_surrogate",
    "mask_pool",
    "split_masks",
    "weighted_r2_score",
]


def test_every_legacy_name_is_exported() -> None:
    missing = [n for n in LEGACY_NAMES if not hasattr(geosmile, n)]
    assert not missing
    assert geosmile.KERNELS == ("rbf", "laplace", "inverse")
    assert (geosmile.N_PERTURB_DEFAULT, geosmile.TRAIN_FRAC, geosmile.VAL_FRAC) == (
        4000,
        0.6,
        0.2,
    )
    assert geosmile.BranchResult is geosmile.GeoSMILEXWhyResult


def test_legacy_constructor_fits_estimator_and_exposes_attributes(data) -> None:
    frame, y = data
    gs = GeoSMILE(
        X=frame,
        y=y,
        feature_columns=["a", "b", "c"],
        spatial_columns=["easting", "northing"],
        spatial_unit_id="zone_id",
        estimator=LinearRegression(),
        seed=9,
    )
    assert gs.players == ["a", "b", "c"]
    assert gs.all_columns[-2:] == [
        "easting",
        "northing",
    ]
    assert len(gs.predictions) == len(frame)
    assert set(gs.baseline.index) == set(gs.all_columns)
    players, row_to_player = gs._geo_players()
    assert len(players) == 25
    assert len(row_to_player) == len(frame)
    res = gs.explain(n_perturb=150)
    assert set(res) == {"feature", "geo"}
    assert res["feature"].seed == 9
    assert res["geo"].surrogate.masks.shape == (150, 25)
    assert gs._intervene_feature(["a"]) > gs._intervene_feature(["c"])


def test_legacy_errors_are_still_value_errors(data, model) -> None:
    frame, y = data
    with pytest.raises(ValueError, match="Pass either"):
        GeoSMILE(X=frame, y=y, feature_columns=["a"], spatial_columns=["easting"])
    with pytest.raises(ValueError, match="player_groups"):
        GeoSMILE(
            X=frame,
            y=y,
            feature_columns=["a"],
            spatial_columns=["easting"],
            model=model,
            player_groups={"z": ["nope"]},
        )


def test_fit_weighted_ridge_surrogate_default_distance_convention() -> None:
    rng = np.random.default_rng(0)
    masks = rng.integers(0, 2, size=(200, 3)).astype(np.int8)
    fit = geosmile.fit_weighted_ridge_surrogate(
        masks, masks @ [1.0, 2.0, 0.0], ["x", "y", "z"], seed=0
    )
    np.testing.assert_allclose(fit.distances, 1 - masks.mean(axis=1))
    assert isinstance(fit.importance, pd.DataFrame)
    assert fit.importance["player"][0] == "y"
