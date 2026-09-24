"""Response and locality distances."""

import numpy as np
import pytest
from scipy.stats import wasserstein_distance

from geosmile.core.types import Branch
from geosmile.distance import (
    DistanceType,
    WassersteinDistance,
    calculate_distance,
    coalition_distance,
    kept_fraction_distance,
    masked_fraction_distance,
)
from geosmile.exceptions import GeoSMILEValueError


def test_wasserstein_matches_scipy_exactly() -> None:
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=500), rng.normal(0.4, 1.3, size=350)
    assert WassersteinDistance().compute(a, b) == wasserstein_distance(a, b)


def test_wasserstein_properties() -> None:
    a = np.array([0.0, 1.0, 2.0])
    dist = WassersteinDistance()
    assert dist.compute(a, a) == 0.0
    assert dist.compute(a, a + 5.0) == pytest.approx(5.0)
    assert dist.compute(a, a[::-1]) == 0.0  # order-free: it compares distributions
    assert dist.compute(np.array([]), a) == 0.0  # nothing perturbed -> no shift


def test_calculate_distance_routes_and_validates() -> None:
    a, b = np.array([0.0, 1.0]), np.array([1.0, 2.0])
    assert calculate_distance("wasserstein", a, b) == pytest.approx(1.0)
    assert calculate_distance(DistanceType.WASSERSTEIN, a, b) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="not a valid DistanceType"):
        calculate_distance("ks", a, b)
    with pytest.raises(GeoSMILEValueError):
        calculate_distance("wasserstein", a, b, return_p_value=True)
    with pytest.raises(TypeError):
        calculate_distance("wasserstein", [0.0], [1.0])  # type: ignore[arg-type]


def test_coalition_distance_conventions_are_opposite() -> None:
    masks = np.array([[1, 1, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0]])
    np.testing.assert_allclose(kept_fraction_distance(masks), [0.0, 0.75, 1.0])
    np.testing.assert_allclose(masked_fraction_distance(masks), [1.0, 0.25, 0.0])
    np.testing.assert_allclose(
        coalition_distance(masks, Branch.FEATURE), [0.0, 0.75, 1.0]
    )
    np.testing.assert_allclose(coalition_distance(masks, "geo"), [1.0, 0.25, 0.0])
