"""Kernels, the surrogate factory and the kernel-selecting trainer."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from geosmile.exceptions import GeoSMILEValueError
from geosmile.surrogate import (
    KernelSelectingTrainer,
    KernelType,
    LinearRegressionSurrogate,
    MaskSplit,
    SurrogateFactory,
    SurrogateType,
    TreeBasedSurrogate,
    apply_kernel,
    kernel_bandwidth,
)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("rbf", np.exp(-4.0)), ("laplace", np.exp(-2.0)), ("inverse", 1.0 / 3.0)],
)
def test_kernels_formulas(kind: str, expected: float) -> None:
    assert apply_kernel(np.array([1.0]), kind, 0.5)[0] == pytest.approx(expected)


def test_kernel_weights_decrease_with_distance() -> None:
    d = np.linspace(0, 1, 11)
    for kind in KernelType:
        w = apply_kernel(d, kind, 0.3)
        assert w[0] == pytest.approx(1.0)
        assert np.all(np.diff(w) < 0)


def test_kernel_errors_and_bandwidth_floor() -> None:
    with pytest.raises(ValueError, match="Unknown kernel"):
        apply_kernel(np.array([0.1]), "gaussian", 1.0)
    assert np.isfinite(apply_kernel(np.array([0.5]), "rbf", 0.0)).all()  # sigma floored
    assert kernel_bandwidth(np.zeros(10), n_players=4) == 0.25
    assert kernel_bandwidth(np.array([0.4, 0.5, 0.6]), n_players=100) == 0.5


def test_factory_builds_xwhy_equivalent_surrogates() -> None:
    ridge = SurrogateFactory.create(
        method=SurrogateType.LIME_RIDGE, ridge_alpha=2.0, seed=3
    )
    assert isinstance(ridge, LinearRegressionSurrogate)
    assert isinstance(ridge._model, Ridge)
    assert ridge._model.alpha == 2.0
    assert isinstance(
        SurrogateFactory.create(method="randomforest"), TreeBasedSurrogate
    )
    with pytest.raises(ValueError, match="Unsupported surrogate method"):
        SurrogateFactory.create(method="nonsense")
    with pytest.raises(ValueError, match="already registered"):
        SurrogateFactory.register(
            method=SurrogateType.LIME_RIDGE, builder=lambda **_: ridge
        )


def test_split_is_seeded_partition() -> None:
    s = MaskSplit.from_seed(100, seed=5)
    assert (len(s.train), len(s.validation), len(s.test)) == (60, 20, 20)
    assert sorted(np.concatenate([s.train, s.validation, s.test]).tolist()) == list(
        range(100)
    )
    np.testing.assert_array_equal(s.train, MaskSplit.from_seed(100, seed=5).train)


def test_trainer_recovers_a_linear_response() -> None:
    rng = np.random.default_rng(0)
    masks = rng.integers(0, 2, size=(600, 4))
    true = np.array([2.0, -1.0, 0.0, 0.5])
    responses = masks @ true + rng.normal(0, 0.01, 600)
    trained = KernelSelectingTrainer.fit(
        x=masks,
        y=responses,
        distances=1 - masks.mean(axis=1),
        player_names=list("abcd"),
        seed=1,
        ridge_alpha=1e-6,
    )
    np.testing.assert_allclose(trained.fit.coefficients, true, atol=0.02)
    assert trained.fit.best_kernel in {k.value for k in KernelType}
    assert trained.metrics.weighted_r2 > 0.99
    assert trained.fit.fidelity["Weighted_R2"] == pytest.approx(
        trained.metrics.weighted_r2
    )
    assert list(trained.fit.importance["player"][:2]) == ["a", "b"]


def test_trainer_validation() -> None:
    masks = np.ones((10, 2))
    with pytest.raises(GeoSMILEValueError, match="same length"):
        KernelSelectingTrainer.fit(
            x=masks,
            y=np.ones(9),
            distances=np.ones(10),
            player_names=["a", "b"],
            seed=0,
        )
    with pytest.raises(GeoSMILEValueError, match="player_names"):
        KernelSelectingTrainer.fit(
            x=masks, y=np.ones(10), distances=np.ones(10), player_names=["a"], seed=0
        )
    with pytest.raises(GeoSMILEValueError, match="not a locally weighted linear"):
        KernelSelectingTrainer.fit(
            x=masks,
            y=np.ones(10),
            distances=np.ones(10),
            player_names=["a", "b"],
            seed=0,
            surrogate_type=SurrogateType.RANDOMFOREST,
        )
