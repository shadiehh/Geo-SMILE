"""Negative paths: invalid inputs fail early, with Geo-SMILE errors."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from geosmile import GeoSMILEExplainer
from geosmile.core.config import GeoSMILEConfig
from geosmile.distance import DistanceType, WassersteinDistance, calculate_distance
from geosmile.enums import Branch
from geosmile.evaluation import att
from geosmile.exceptions import (
    GeoSMILEError,
    GeoSMILEKeyError,
    GeoSMILETypeError,
    GeoSMILEValueError,
)
from geosmile.models import GeoModelAdapter
from geosmile.perturbation import mask_pool, selection_bounds
from geosmile.spatial import SpatialUnits
from geosmile.surrogate import KernelType, SurrogateFactory, SurrogateType

FEATURES, SPATIAL = ["a", "b", "c"], ["easting", "northing"]


def make_explainer(model, **kwargs) -> GeoSMILEExplainer:
    """Build an explainer on the synthetic columns."""
    return GeoSMILEExplainer(
        model, feature_columns=FEATURES, spatial_columns=SPATIAL, **kwargs
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda: Branch.from_str("nope"),
        lambda: SurrogateType.from_str("nope"),
        lambda: DistanceType.from_str("nope"),
        lambda: KernelType.from_str("nope"),
        lambda: SurrogateFactory.create(method="nope"),
        lambda: calculate_distance("wasserstein", [0.0], [1.0]),
        lambda: GeoModelAdapter(42),
        lambda: mask_pool(1, 3, np.random.default_rng(0)),
        lambda: selection_bounds(10, min_sel=0),
        lambda: selection_bounds(10, min_sel=6, max_sel=4),
        lambda: selection_bounds(3),
        lambda: WassersteinDistance().compute(np.zeros(3), np.zeros(3), mode="spatial"),
        lambda: WassersteinDistance().compute(np.zeros((2, 2)), np.zeros((2, 2))),
    ],
)
def test_deliberate_errors_are_geosmile_errors(call) -> None:
    """Every deliberate error derives from GeoSMILEError."""
    with pytest.raises(GeoSMILEError):
        call()


def test_error_classes_keep_builtin_bases() -> None:
    """Callers catching ValueError / KeyError / TypeError still catch them."""
    assert issubclass(GeoSMILEValueError, ValueError)
    assert issubclass(GeoSMILEKeyError, KeyError)
    assert issubclass(GeoSMILETypeError, TypeError)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"feature_columns": ["a", "easting"]}, "both features and coordinates"),
        ({"feature_columns": ["a", "a"]}, "twice"),
        ({"player_groups": {"p": ["a"], "q": ["a"]}}, "two players"),
        ({"player_groups": {"p": []}}, "without columns"),
        ({"player_groups": {"p": ["zz"]}}, "does not use"),
        ({"spatial_columns": []}, "spatial column"),
    ],
)
def test_specification_is_validated(model, data, kwargs, match) -> None:
    """Column and player specifications are checked before any work."""
    spec = {"feature_columns": FEATURES, "spatial_columns": SPATIAL, **kwargs}
    explainer = GeoSMILEExplainer(model, **spec)
    with pytest.raises(GeoSMILEValueError, match=match):
        explainer.prepare(data[0])


def test_baseline_nan_units_and_empty_frame(model, data) -> None:
    """Baselines must cover the model columns; unit ids must be complete."""
    frame = data[0]
    with pytest.raises(GeoSMILEKeyError, match="baseline"):
        make_explainer(model, baseline=pd.Series({"a": 0.0})).prepare(frame)
    holes = frame.assign(zone_id=frame["zone_id"].astype(float))
    holes.loc[0, "zone_id"] = np.nan
    with pytest.raises(GeoSMILEValueError, match="missing values"):
        make_explainer(model, spatial_unit_id="zone_id").prepare(holes)
    with pytest.raises(GeoSMILEValueError, match="empty"):
        make_explainer(model).prepare(frame.head(0))
    with pytest.raises(GeoSMILETypeError, match="DataFrame"):
        make_explainer(model).prepare(frame.to_numpy())


def test_context_is_bound_to_its_model(data) -> None:
    """A context from another model is refused (its predictions differ)."""
    frame, y = data
    cols = FEATURES + SPATIAL
    model_a = LinearRegression().fit(frame[cols], y)
    model_b = LinearRegression().fit(frame[cols], -y)
    explainer_a = make_explainer(model_a, num_perturbations=50)
    explainer_b = make_explainer(model_b, num_perturbations=50)
    context_a = explainer_a.prepare(frame)
    with pytest.raises(GeoSMILEValueError, match="different model"):
        explainer_b.explain(context_a, "feature")
    other_spec = GeoSMILEExplainer(
        model_a, feature_columns=["a", "b"], spatial_columns=SPATIAL
    )
    with pytest.raises(GeoSMILEValueError, match="specification"):
        other_spec.prepare(context_a)


def test_result_is_bound_to_its_context(model, data) -> None:
    """local_effects refuses a result computed on other rows."""
    explainer = make_explainer(model, num_perturbations=64)
    full = explainer.prepare(data[0])
    half = explainer.prepare(data[0].head(100))
    result = explainer.explain(full, "feature")
    with pytest.raises(GeoSMILEValueError, match="different context"):
        explainer.local_effects(half, result)


def test_perturbation_counts_and_k_are_validated(model, data) -> None:
    """num_perturbations and k are checked, not silently replaced."""
    explainer = make_explainer(model, num_perturbations=64, spatial_unit_id="zone_id")
    context = explainer.prepare(data[0])
    with pytest.raises(GeoSMILEValueError, match="at least 2"):
        explainer.explain(context, "feature", num_perturbations=0)
    with pytest.raises(pytest.importorskip("pydantic").ValidationError):
        GeoSMILEConfig(num_perturbations=1)
    feat = explainer.explain(context, "feature")
    for bad_k in (0, 4):
        with pytest.raises(GeoSMILEValueError, match="k must be"):
            att.faithfulness(explainer, context, feat, k=bad_k, n_random=5)
    with pytest.raises(GeoSMILEValueError, match="k must be"):
        att.accuracy(feat, {"a"}, k=0)


def test_unknown_players_raise_and_ids_normalise(model, data) -> None:
    """Unknown names raise; integer ids match string player names."""
    explainer = make_explainer(model, num_perturbations=64)
    context = explainer.prepare(data[0].head(80))
    with pytest.raises(GeoSMILEKeyError):
        explainer.intervene(context, "geo", ["no-such-unit"])
    with pytest.raises(GeoSMILEKeyError):
        explainer.intervene(context, "feature", ["no-such-feature"])
    assert explainer.intervene(context, "geo", [0, 1, 2]) == explainer.intervene(
        context, "geo", ["0", "1", "2"]
    )
    units = SpatialUnits.from_frame(data[0], None)
    assert units.indices_of([3, "4"]) == [3, 4]


def test_integer_coordinates_are_supported(data) -> None:
    """Integer coordinate columns can take a fractional median baseline."""
    frame, y = data
    ints = frame.assign(
        easting=frame["easting"].round().astype(int),
        northing=frame["northing"].round().astype(int),
    )
    model = LinearRegression().fit(ints[FEATURES + SPATIAL], y)
    explainer = make_explainer(model, num_perturbations=40, spatial_unit_id="zone_id")
    result = explainer.explain(ints, "geo")
    assert np.isfinite(result.coefficients).all()


def test_model_output_shape_is_checked(data) -> None:
    """A model must return one value per row."""
    frame = data[0][FEATURES]
    column = GeoModelAdapter(lambda f: f[["a"]].to_numpy()).predict(frame)
    assert column.shape == (len(frame),)
    with pytest.raises(GeoSMILEValueError, match="one prediction per row"):
        GeoModelAdapter(lambda f: f[["a", "b"]].to_numpy()).predict(frame)


def test_unweighted_glm_surrogates_are_rejected() -> None:
    """GLM_* types are unweighted in XWhy, so Geo-SMILE refuses them."""
    with pytest.raises(pytest.importorskip("pydantic").ValidationError):
        GeoSMILEConfig(surrogate_type="glm_ridge")
    assert (
        GeoSMILEConfig(surrogate_type="baylime").surrogate_type is SurrogateType.BAYLIME
    )


def test_result_rejects_same_model_on_reordered_rows(model, data) -> None:
    """A context with the same model and spec but shuffled rows is refused."""
    explainer = make_explainer(model, num_perturbations=64)
    context = explainer.prepare(data[0])
    result = explainer.explain(context, "feature")
    shuffled = explainer.prepare(data[0].sample(frac=1.0, random_state=0))
    assert explainer.explain(shuffled, "feature").coefficients.shape == (3,)
    with pytest.raises(GeoSMILEValueError, match="different context"):
        explainer.local_effects(shuffled, result)


def test_unknown_explain_options_are_visible(model, data, caplog) -> None:
    """Typos in explain() options are logged at WARNING; XWhy's are silent."""
    import logging

    explainer = make_explainer(model, num_perturbations=40)
    context = explainer.prepare(data[0])
    with caplog.at_level(logging.WARNING, logger="geosmile"):
        explainer.explain(context, "feature", feature_names=["x"])
        assert "unknown options" not in caplog.text
        explainer.explain(context, "feature", sead=3)
    assert "unknown options ['sead']" in caplog.text


def test_invalid_explainer_settings_are_geosmile_errors(model) -> None:
    """Invalid keyword settings surface as GeoSMILEValueError, not pydantic."""
    for bad in (
        {"surrogate_type": "xgb"},
        {"distance_type": "kl"},
        {"train_fraction": 0.9, "validation_fraction": 0.2},
    ):
        with pytest.raises(GeoSMILEValueError, match="Invalid explainer settings"):
            make_explainer(model, **bad)


def test_context_is_bound_to_its_baseline(model, data) -> None:
    """An explainer with its own baseline refuses another explainer's context."""
    context = make_explainer(model).prepare(data[0])
    custom = make_explainer(model, baseline=data[0][FEATURES + SPATIAL].mean())
    with pytest.raises(GeoSMILEValueError, match="specification"):
        custom.prepare(context)
