"""The refactor must reproduce the pre-refactor Geo-SMILE exactly.

Each test runs the frozen original implementation and the package on the same
data, model and seed, and requires bit-identical masks, responses,
coefficients, kernel choice, fidelity, rankings and evaluation outputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import original_geosmile as old
import original_geosmile_eval as old_eval
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

import geosmile as new
from geosmile.compat import as_context
from geosmile.distance import locality
from geosmile.evaluation import diagnostics, surrogate_benchmark

N = 250


def _pair(data, model, **extra):
    frame, y = data
    kw = dict(
        X=frame,
        y=y,
        feature_columns=["a", "b", "c"],
        spatial_columns=["easting", "northing"],
        model=model,
        seed=7,
        **extra,
    )
    return old.GeoSMILE(**kw), new.GeoSMILE(**kw)


def _assert_same_result(a, b) -> None:
    np.testing.assert_array_equal(a.surrogate.masks, b.surrogate.masks)
    np.testing.assert_array_equal(a.surrogate.responses, b.surrogate.responses)
    np.testing.assert_array_equal(a.surrogate.distances, b.surrogate.distances)
    np.testing.assert_array_equal(a.surrogate.coefficients, b.surrogate.coefficients)
    assert a.surrogate.best_kernel == b.surrogate.best_kernel
    assert a.surrogate.sigma == b.surrogate.sigma
    assert a.surrogate.validation_r2_by_kernel == b.surrogate.validation_r2_by_kernel
    assert a.fidelity == b.fidelity
    pd.testing.assert_frame_equal(a.importance, b.importance)
    if a.all_pert is not None:
        np.testing.assert_array_equal(a.all_pert, b.all_pert)


@pytest.mark.parametrize("unit_id", ["zone_id", None])
def test_branches_are_identical(data, model, unit_id) -> None:
    o, n = _pair(data, model, spatial_unit_id=unit_id)
    _assert_same_result(o.explain_feature_branch(N), n.explain_feature_branch(N))
    _assert_same_result(o.explain_geo_branch(N), n.explain_geo_branch(N))
    _assert_same_result(
        o.explain_geo_branch(N, min_sel=2, max_sel=4, seed=3),
        n.explain_geo_branch(N, min_sel=2, max_sel=4, seed=3),
    )


def test_feature_b_player_groups_identical(data, model) -> None:
    groups = {"a": ["a"], "b": ["b"], "c": ["c"], "location": ["easting", "northing"]}
    o, n = _pair(data, model, player_groups=groups)
    _assert_same_result(o.explain_feature_branch(N), n.explain_feature_branch(N))


def test_local_effects_identical(data, model) -> None:
    o, n = _pair(data, model, spatial_unit_id="zone_id")
    eo, ro = o.local_effects(o.explain_feature_branch(N))
    en, rn = n.local_effects(n.explain_feature_branch(N))
    pd.testing.assert_frame_equal(eo, en)
    pd.testing.assert_series_equal(ro, rn)


def test_att_evaluations_identical(data, model) -> None:
    o, n = _pair(data, model, spatial_unit_id="zone_id")
    fo, fn = o.explain_feature_branch(N), n.explain_feature_branch(N)
    go, gn = o.explain_geo_branch(N), n.explain_geo_branch(N)
    assert o.faithfulness(fo, k=2, n_random=40) == n.faithfulness(fn, k=2, n_random=40)
    assert o.faithfulness(go, k=5, n_random=25) == n.faithfulness(gn, k=5, n_random=25)
    ref = {"a", "b"}
    assert o.accuracy(fo, ref, k=2) == n.accuracy(fn, ref, k=2)
    co, cn = (
        o.consistency("geo", [1, 2, 3], n_perturb=120),
        n.consistency("geo", [1, 2, 3], n_perturb=120),
    )
    for key, value in co.items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(value, cn[key])
        else:
            assert value == cn[key] or (np.isnan(value) and np.isnan(cn[key])), key


def test_evaluation_suite_identical(data, model) -> None:
    o, n = _pair(data, model, spatial_unit_id="zone_id")
    fo = o.explain_feature_branch(N)
    go = o.explain_geo_branch(N)
    s = fo.surrogate
    pd.testing.assert_frame_equal(
        old_eval.surrogate_comparison(
            s.masks, s.responses, s.distances, s.best_kernel, s.sigma, n_permutations=5
        ),
        surrogate_benchmark.surrogate_comparison(
            s.masks, s.responses, s.distances, s.best_kernel, s.sigma, n_permutations=5
        ),
    )
    tr, va, _ = old.split_masks(len(s.masks), fo.seed)
    pd.testing.assert_frame_equal(
        old_eval.convergence_table(
            s.masks, s.responses, s.distances, s.best_kernel, s.sigma, tr, va, [20, 50]
        ),
        diagnostics.convergence_table(
            s.masks, s.responses, s.distances, s.best_kernel, s.sigma, tr, va, [20, 50]
        ),
    )
    for old_fn, new_fn, res in (
        (old_eval.feature_distance_variants, locality.feature_distance_variants, fo),
        (old_eval.geo_distance_variants, locality.geo_distance_variants, go),
    ):
        vo, vn = (
            old_fn(o, res.surrogate.masks),
            new_fn(as_context(n), res.surrogate.masks),
        )
        assert vo.keys() == vn.keys()
        for key in vo:
            np.testing.assert_array_equal(vo[key], vn[key])
        pd.testing.assert_frame_equal(
            old_eval.distance_ablation_table(
                res.surrogate.masks, res.surrogate.responses, vo, tr, va
            ),
            diagnostics.distance_ablation_table(
                res.surrogate.masks, res.surrogate.responses, vn, tr, va
            ),
        )
    coef = np.random.default_rng(0).normal(size=(4, 9))
    assert old_eval.consistency_metrics(coef) == diagnostics.consistency_metrics(coef)
    assert old_eval.sparsity_entropy_metrics(
        coef[0]
    ) == diagnostics.sparsity_entropy_metrics(coef[0])


def test_stability_against_a_modified_instance_identical(data, model) -> None:
    """ATT stability recomputed on data with an extra spatial unit."""
    frame, y = data
    extra = frame.head(12).assign(zone_id=999, easting=frame["easting"].max() + 5)
    modified = pd.concat([frame, extra], ignore_index=True)
    y_mod = np.concatenate([np.asarray(y), np.asarray(y)[:12]])
    kw = {
        "feature_columns": ["a", "b", "c"],
        "spatial_columns": ["easting", "northing"],
        "model": model,
        "seed": 7,
        "spatial_unit_id": "zone_id",
    }
    o, n = old.GeoSMILE(X=frame, y=y, **kw), new.GeoSMILE(X=frame, y=y, **kw)
    om, nm = (
        old.GeoSMILE(X=modified, y=y_mod, **kw),
        new.GeoSMILE(X=modified, y=y_mod, **kw),
    )
    for branch in ("feature", "geo"):
        base_o = (
            o.explain_feature_branch(N)
            if branch == "feature"
            else o.explain_geo_branch(N)
        )
        base_n = (
            n.explain_feature_branch(N)
            if branch == "feature"
            else n.explain_geo_branch(N)
        )
        assert o.stability(base_o, om, k=3) == n.stability(base_n, nm, k=3)


@pytest.mark.parametrize("unit_id", ["zone_id", None])
def test_consistency_and_per_row_faithfulness_identical(data, model, unit_id) -> None:
    """Feature consistency, faithfulness and interventions, per unit and per row."""
    o, n = _pair(data, model, spatial_unit_id=unit_id)
    co = o.consistency("feature", [3, 4, 5], n_perturb=120)
    cn = n.consistency("feature", [3, 4, 5], n_perturb=120)
    for key, value in co.items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(value, cn[key])
        else:
            assert value == cn[key] or (np.isnan(value) and np.isnan(cn[key])), key
    go, gn = o.explain_geo_branch(N, seed=21), n.explain_geo_branch(N, seed=21)
    _assert_same_result(go, gn)
    assert o.faithfulness(go, k=5, n_random=20, seed=9) == n.faithfulness(
        gn, k=5, n_random=20, seed=9
    )
    players = [str(p) for p in go.importance["player"][:4]]
    assert o._intervene_geo(players) == n._intervene_geo(players)
    geo_players_o, rows_o = o._geo_players()
    geo_players_n, rows_n = n._geo_players()
    assert geo_players_o == geo_players_n
    np.testing.assert_array_equal(rows_o, rows_n)


def test_seed_overrides_and_local_effects_seed_identical(data, model) -> None:
    """Non-default feature seeds, and local effects with a split-seed override."""
    o, n = _pair(data, model, spatial_unit_id="zone_id")
    fo, fn = o.explain_feature_branch(N, seed=11), n.explain_feature_branch(N, seed=11)
    _assert_same_result(fo, fn)
    eo, ro = o.local_effects(fo, seed=13)
    en, rn = n.local_effects(fn, seed=13)
    pd.testing.assert_frame_equal(eo, en)
    pd.testing.assert_series_equal(ro, rn)


def test_many_features_identical() -> None:
    """Nine features: a pool of hundreds of distinct coalitions."""
    rng = np.random.default_rng(5)
    n_rows = 250
    frame = pd.DataFrame(
        rng.normal(size=(n_rows, 9)), columns=[f"f{i}" for i in range(9)]
    )
    frame["x"], frame["y"] = rng.uniform(0, 50, n_rows), rng.uniform(0, 50, n_rows)
    frame["zone"] = (frame["x"] // 10).astype(int) * 10 + (frame["y"] // 10).astype(int)
    target = frame[["f0", "f1", "f2"]].sum(axis=1) + np.sin(frame["x"] / 7)
    features = [f"f{i}" for i in range(9)]
    model = RandomForestRegressor(n_estimators=30, random_state=0, n_jobs=1).fit(
        frame[[*features, "x", "y"]], target
    )
    kw = {
        "X": frame,
        "y": target,
        "feature_columns": features,
        "spatial_columns": ["x", "y"],
        "model": model,
        "seed": 4,
        "spatial_unit_id": "zone",
    }
    o, n = old.GeoSMILE(**kw), new.GeoSMILE(**kw)
    fo, fn = o.explain_feature_branch(600), n.explain_feature_branch(600)
    assert len(fo.surrogate.masks) > 300
    _assert_same_result(fo, fn)
    _assert_same_result(o.explain_geo_branch(300), n.explain_geo_branch(300))


@pytest.mark.slow
def test_chicago_real_data_identical() -> None:
    """Real case-study data: Li (2022) Chicago tracts, one geo player per tract."""
    path = (
        Path(__file__).parents[2]
        / "chicago_seattle"
        / "data"
        / "chicago_tnp_cached.geojson"
    )
    if not path.exists():
        pytest.skip("Chicago data not present.")
    gpd = pytest.importorskip("geopandas")
    # The file is labelled EPSG:4326 but holds Illinois State Plane feet (EPSG:3435).
    gdf = gpd.read_file(path).set_crs("EPSG:3435", allow_override=True)
    players = [
        "pct_18to34",
        "pct_white",
        "pct_bachelorORhigher",
        "pct_no_vehicle",
        "population_den",
        "job_entropy",
        "network_den",
        "TripMiles_mean",
        "pct_share",
    ]
    frame = pd.DataFrame(gdf.drop(columns="geometry"))
    frame["x_coord"], frame["y_coord"] = (
        gdf.geometry.centroid.x,
        gdf.geometry.centroid.y,
    )
    frame["tract_id"] = frame.index.astype(str)
    y = np.log1p(frame["TripCount"])
    model = RandomForestRegressor(n_estimators=40, random_state=0, n_jobs=1).fit(
        frame[[*players, "x_coord", "y_coord"]], y
    )
    kw = {
        "X": frame,
        "y": y,
        "feature_columns": players,
        "spatial_columns": ["x_coord", "y_coord"],
        "spatial_unit_id": "tract_id",
        "model": model,
        "seed": 42,
    }
    o, n = old.GeoSMILE(**kw), new.GeoSMILE(**kw)
    _assert_same_result(o.explain_feature_branch(200), n.explain_feature_branch(200))
    _assert_same_result(o.explain_geo_branch(150), n.explain_geo_branch(150))
