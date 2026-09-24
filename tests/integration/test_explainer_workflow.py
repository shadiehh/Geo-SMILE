"""End to end: model, explainer, neighbourhood, weights, surrogate, explanation."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from geosmile import Branch, GeoSMILEConfig, GeoSMILEExplainer, GeoSMILEXWhyResult
from geosmile.metrics import att
from geosmile.plots import Explanation, plot_importance, plot_unit_map

FEATURES, SPATIAL = ["a", "b", "c"], ["easting", "northing"]


@pytest.fixture(scope="module")
def explainer(model) -> GeoSMILEExplainer:
    return GeoSMILEExplainer(
        model,
        FEATURES,
        SPATIAL,
        spatial_unit_id="zone_id",
        num_perturbations=400,
        seed=3,
    )


@pytest.fixture(scope="module")
def context(explainer, data):
    return explainer.prepare(data[0])


def test_feature_branch_finds_the_drivers(explainer, context) -> None:
    result = explainer.explain(context, branch="feature")
    assert isinstance(result, GeoSMILEXWhyResult)
    assert result.branch is Branch.FEATURE
    assert result.feature_names == FEATURES
    ranking = result.importance["player"].tolist()
    assert ranking[0] == "a"
    assert ranking[-1] == "c"
    assert result.metrics.weighted_r2 == pytest.approx(result.fidelity["Weighted_R2"])
    raw = result.raw_data
    assert raw["x_matrix"].shape[1] == 3
    assert len(raw["y_target"]) == len(raw["split"].test)
    assert result.all_pert is not None
    assert result.all_pert.shape[1] == context.n_rows


def test_geo_branch_players_and_signed_ranking(explainer, context) -> None:
    result = explainer.explain(context, branch=Branch.GEO)
    assert len(result.coefficients) == context.units.n_players == 25
    imp = result.importance
    assert (
        np.diff(imp["score"].to_numpy()) <= 0
    ).all()  # ranked by the SIGNED coefficient
    assert (imp["score"] == imp["coefficient"]).all()
    assert result.all_pert is None
    assert result.metrics.weighted_r2 > 0.5


def test_one_player_per_row_without_unit_id(model, data) -> None:
    frame = data[0].head(60)
    ex = GeoSMILEExplainer(model, FEATURES, SPATIAL, num_perturbations=120)
    result = ex.explain(frame, branch="geo")
    assert result.feature_names == [str(i) for i in range(60)]


def test_same_seed_same_result_different_seed_differs(explainer, context) -> None:
    r1 = explainer.explain(context, "geo", seed=11)
    r2 = explainer.explain(context, "geo", seed=11)
    r3 = explainer.explain(context, "geo", seed=12)
    np.testing.assert_array_equal(r1.coefficients, r2.coefficients)
    assert not np.array_equal(r1.coefficients, r3.coefficients)


def test_feature_b_groups_coordinates_as_one_player(model, data) -> None:
    ex = GeoSMILEExplainer(
        model,
        FEATURES,
        SPATIAL,
        num_perturbations=200,
        player_groups={"a": ["a"], "b": ["b"], "c": ["c"], "location": SPATIAL},
    )
    assert ex.explain(data[0], "feature").feature_names == ["a", "b", "c", "location"]


def test_local_effects_sign_and_shape(explainer, context) -> None:
    result = explainer.explain(context, "feature")
    effects, r2 = explainer.local_effects(context, result)
    assert effects.shape == (context.n_rows, 3)
    assert len(r2) == context.n_rows
    a = context.frame["a"].to_numpy()
    # y rises with a: rows above the baseline get a positive local effect of a.
    assert np.corrcoef(a, effects["a"])[0, 1] > 0.8
    with pytest.raises(ValueError, match="all_pert"):
        explainer.local_effects(context, explainer.explain(context, "geo"))


def test_att_metrics_on_real_explanations(explainer, context) -> None:
    feat = explainer.explain(context, "feature")
    faith = att.faithfulness(explainer, context, feat, k=1, n_random=30)
    assert faith["top_response"] >= faith["bottom_response"]
    acc = att.accuracy(feat, {"a", "b"}, k=2)
    assert acc["precision_at_k"] == 1.0
    assert acc["ATT_ACC"] == 1.0
    cons = att.consistency(
        explainer, context, "feature", seeds=[1, 2, 3], num_perturbations=150
    )
    assert cons["runs"].shape == (3, 4)
    assert cons["rank_spearman_mean"] > 0.4
    geo = explainer.explain(context, "geo")
    stab = att.compare_results(geo, geo, k=5)
    assert stab["stability_jaccard"] == 1.0
    assert stab["stability_spearman"] == pytest.approx(1.0)


def test_xwhy_style_outputs_and_plots(explainer, context, tmp_path) -> None:
    result = explainer.explain(context, "geo")
    exp = result.to_explanation()
    assert isinstance(exp, Explanation)
    assert exp.shape == (25,)
    assert exp[:3].feature_names == result.feature_names[:3]
    assert result.plot(save_path=tmp_path / "fid.png", show=False) == str(
        tmp_path / "fid.png"
    )
    plot_importance(result, top_k=5, save_path=tmp_path / "imp.png")
    coefficient = dict(zip(result.feature_names, result.coefficients, strict=True))
    values = [coefficient[str(z)] for z in context.frame["zone_id"]]
    coords = context.frame[SPATIAL].to_numpy()
    plot_unit_map(
        np.array(values),
        coords=coords,
        title="Geo sensitivity",
        save_path=tmp_path / "map.png",
    )
    plot_unit_map(
        np.abs(values), coords=coords, signed=False, save_path=tmp_path / "abs.png"
    )
    assert all(
        (tmp_path / f).stat().st_size > 0
        for f in ("fid.png", "imp.png", "map.png", "abs.png")
    )


def test_config_object_overrides_keywords(model) -> None:
    cfg = GeoSMILEConfig(num_perturbations=77, seed=5)
    ex = GeoSMILEExplainer(model, FEATURES, SPATIAL, cfg, num_perturbations=999)
    assert ex.config is cfg
    assert ex.config.num_perturbations == 77
