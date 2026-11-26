"""End to end: model, explainer, neighbourhood, weights, surrogate, explanation."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from geosmile import Branch, GeoSMILEConfig, GeoSMILEExplainer, GeoSMILEXWhyResult
from geosmile.evaluation import att
from geosmile.exceptions import GeoSMILEValueError
from geosmile.plots import Explanation, plot_importance, plot_unit_map

FEATURES, SPATIAL = ["a", "b", "c"], ["easting", "northing"]


def make_explainer(model, **kwargs) -> GeoSMILEExplainer:
    """Build an explainer on the synthetic columns."""
    return GeoSMILEExplainer(
        model, feature_columns=FEATURES, spatial_columns=SPATIAL, **kwargs
    )


@pytest.fixture(scope="module")
def explainer(model) -> GeoSMILEExplainer:
    """Explainer with one geo player per zone."""
    return make_explainer(
        model, spatial_unit_id="zone_id", num_perturbations=400, seed=3
    )


@pytest.fixture(scope="module")
def context(explainer, data):
    """Return the prepared synthetic dataset."""
    return explainer.prepare(data[0])


def test_feature_branch_finds_the_drivers(explainer, context) -> None:
    """The per-row local effects recover the synthetic drivers.

    The global coefficient responds to the mean-prediction shift caused by masking
    a predictor to its median, so it is small for symmetric predictors; the
    per-row effects carry the drivers.
    """
    result = explainer.explain(context, branch="feature")
    assert isinstance(result, GeoSMILEXWhyResult)
    assert result.branch is Branch.FEATURE
    assert result.feature_names == FEATURES
    assert result.feature_list == FEATURES
    assert sorted(result.importance["player"]) == sorted(FEATURES)
    effects, _ = explainer.local_effects(context, result)
    spread = effects.std().sort_values(ascending=False)
    assert spread.index[0] == "a"
    assert spread.index[-1] == "c"
    assert result.metrics.weighted_r2 == pytest.approx(result.fidelity["Weighted_R2"])
    assert result.all_pert is not None
    assert result.all_pert.shape[1] == context.n_rows


def test_raw_data_keys_are_row_aligned(explainer, context) -> None:
    """Every XWhy raw_data key describes the same held-out perturbations."""
    raw = explainer.explain(context, branch="geo").raw_data
    n_test = len(raw["split"].test)
    for key in ("x_matrix", "y_target", "y_pred", "weights", "distances"):
        assert len(raw[key]) == n_test, key


def test_geo_branch_players_and_signed_ranking(explainer, context) -> None:
    """Geo players are the zones, ranked by the signed coefficient."""
    result = explainer.explain(context, branch=Branch.GEO)
    assert len(result.coefficients) == context.units.n_players == 25
    imp = result.importance
    assert (np.diff(imp["score"].to_numpy()) <= 0).all()
    assert (imp["score"] == imp["coefficient"]).all()
    assert result.all_pert is None
    assert result.metrics.weighted_r2 > 0.5


def test_one_player_per_row_without_unit_id(model, data) -> None:
    """Without a unit id every row is a player named by its position."""
    frame = data[0].head(60)
    result = make_explainer(model, num_perturbations=120).explain(frame, branch="geo")
    assert result.feature_names == [str(i) for i in range(60)]


def test_same_seed_same_result_different_seed_differs(explainer, context) -> None:
    """Seeds make runs reproducible and distinct."""
    r1 = explainer.explain(context, "geo", seed=11)
    r2 = explainer.explain(context, "geo", seed=11)
    r3 = explainer.explain(context, "geo", seed=12)
    np.testing.assert_array_equal(r1.coefficients, r2.coefficients)
    assert not np.array_equal(r1.coefficients, r3.coefficients)


def test_player_groups_combine_predictors(model, data) -> None:
    """Predictors can be grouped into one Feature player."""
    groups = {"ab": ["a", "b"], "c": ["c"]}
    ex = make_explainer(model, num_perturbations=200, player_groups=groups)
    assert ex.explain(data[0], "feature").feature_names == ["ab", "c"]


def test_local_effects_sign_and_shape(explainer, context) -> None:
    """Local effects are per row, positive where a row's value raises y."""
    result = explainer.explain(context, "feature")
    effects, r2 = explainer.local_effects(context, result)
    assert effects.shape == (context.n_rows, 3)
    assert len(r2) == context.n_rows
    a = context.frame["a"].to_numpy()
    assert np.corrcoef(a, effects["a"])[0, 1] > 0.8
    with pytest.raises(ValueError, match="all_pert"):
        explainer.local_effects(context, explainer.explain(context, "geo"))


def test_att_metrics_on_real_explanations(explainer, context) -> None:
    """ATT metrics behave sensibly on a real explanation."""
    feat = explainer.explain(context, "feature")
    acc = att.accuracy(feat, {"a", "b"}, k=2)
    assert acc["precision_at_k"] == 1.0
    assert acc["ATT_ACC"] == 1.0
    cons = att.consistency(
        explainer, context, "feature", seeds=[1, 2, 3], num_perturbations=150
    )
    assert cons["runs"].shape == (3, 4)
    assert cons["rank_spearman_mean"] > 0.4
    geo_cons = att.consistency(
        explainer,
        context,
        "geo",
        seeds=[1, 2],
        num_perturbations=150,
        min_sel=2,
        max_sel=4,
    )
    assert geo_cons["runs"].shape == (2, 26)


def test_xwhy_style_outputs_and_plots(explainer, context, tmp_path) -> None:
    """to_explanation, fidelity plot, importance and map plots all work."""
    result = explainer.explain(context, "geo")
    exp = result.to_explanation()
    assert isinstance(exp, Explanation)
    assert exp.shape == (25,)
    assert result.to_shap().shape == (25,)
    assert result.plot(save_path=tmp_path / "fid.png", show=False) == str(
        (tmp_path / "fid.png").resolve()
    )
    assert plot_importance(result, top_k=5, save_path=tmp_path / "imp.png", show=False)
    coefficient = dict(zip(result.feature_names, result.coefficients, strict=True))
    values = np.array([coefficient[str(z)] for z in context.frame["zone_id"]])
    coords = context.frame[SPATIAL].to_numpy()
    plot_unit_map(values, coords=coords, save_path=tmp_path / "map.png", show=False)
    plot_unit_map(
        np.abs(values),
        coords=coords,
        signed=False,
        save_path=tmp_path / "abs.png",
        show=False,
    )
    for name in ("fid.png", "imp.png", "map.png", "abs.png"):
        assert (tmp_path / name).stat().st_size > 0


def test_explain_tolerates_xwhy_keywords(explainer, context) -> None:
    """XWhy-style keyword arguments are accepted and ignored."""
    result = explainer.explain(
        context,
        "feature",
        feature_names=["x"],
        num_perturbations=64,
        fidelity_plot=False,
    )
    assert result.n_perturb_requested == 64


def test_config_and_keywords_are_exclusive(model) -> None:
    """A config and method keyword arguments cannot be mixed."""
    cfg = GeoSMILEConfig(num_perturbations=77, seed=5)
    assert make_explainer(model, config=cfg).config is cfg
    with pytest.raises(GeoSMILEValueError, match="not both"):
        make_explainer(model, config=cfg, num_perturbations=999)
