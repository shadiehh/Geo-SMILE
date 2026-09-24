"""Shared fixtures: a small synthetic spatial dataset and a fitted model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from geosmile.bootstrap import register_all
from geosmile.surrogate.factory import SurrogateFactory

FEATURES = ["a", "b", "c"]
SPATIAL = ["easting", "northing"]


@pytest.fixture(autouse=True)
def reset_registry() -> None:
    """Reset the surrogate registry before each test, as XWhy's suite does."""
    SurrogateFactory.clear()
    register_all()


def make_frame(
    n_rows: int = 300, n_zones: int = 25, seed: int = 0
) -> tuple[pd.DataFrame, pd.Series]:
    """Build rows in zones where ``a``, ``b`` and easting drive the target.

    ``c`` is pure noise.
    """
    rng = np.random.default_rng(seed)
    zone = rng.integers(0, n_zones, size=n_rows)
    frame = pd.DataFrame(
        {
            "zone_id": zone,
            "easting": rng.uniform(0, 100, n_zones)[zone] + rng.normal(0, 0.5, n_rows),
            "northing": rng.uniform(0, 100, n_zones)[zone] + rng.normal(0, 0.5, n_rows),
            "a": rng.normal(size=n_rows),
            "b": rng.normal(size=n_rows),
            "c": rng.normal(size=n_rows),
        }
    )
    y = (
        3.0 * frame["a"]
        - 1.5 * frame["b"]
        + 0.05 * (frame["easting"] - 50) ** 2 / 25
        + rng.normal(scale=0.5, size=n_rows)
    )
    return frame, y


@pytest.fixture(scope="session")
def data() -> tuple[pd.DataFrame, pd.Series]:
    """Return the synthetic frame and target."""
    return make_frame()


@pytest.fixture(scope="session")
def model(data: tuple[pd.DataFrame, pd.Series]) -> RandomForestRegressor:
    """Return a deterministic forest fitted on all model columns."""
    frame, y = data
    return RandomForestRegressor(n_estimators=60, random_state=1, n_jobs=1).fit(
        frame[FEATURES + SPATIAL], y
    )
