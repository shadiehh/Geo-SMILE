"""Known-answer tests: closed forms vs brute force, diagnostics vs direct fits."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score

from geosmile import GeoSMILEExplainer
from geosmile.distance.locality import feature_distance_variants, geo_distance_variants
from geosmile.evaluation import (
    consistency_metrics,
    convergence_table,
    distance_ablation_table,
    sparsity_entropy_metrics,
    surrogate_comparison,
)
from geosmile.perturbation import mask_pool
from geosmile.surrogate import apply_kernel

FEATURES, SPATIAL = ["a", "b", "c"], ["easting", "northing"]


@pytest.fixture(scope="module")
def small(data):
    """Small frame, linear model, explainer and context."""
    frame, y = data
    frame = frame.head(40).reset_index(drop=True)
    model = LinearRegression().fit(frame[FEATURES + SPATIAL], y[:40])
    explainer = GeoSMILEExplainer(
        model,
        feature_columns=FEATURES,
        spatial_columns=SPATIAL,
        spatial_unit_id="zone_id",
    )
    return explainer.prepare(frame)


def test_feature_locality_matches_brute_force(small) -> None:
    """Closed-form feature distances equal distances on perturbed matrices.

    The distances are defined over the players' columns (here the three
    features, one column each); the coordinates are not players.
    """
    cols = list(small.feature_columns)
    x = small.frame[cols].to_numpy(dtype=float)
    base = small.baseline[cols].to_numpy(dtype=float)
    mean, sd = x.mean(axis=0), x.std(axis=0) + 1e-12
    z = (x - mean) / sd
    masks = mask_pool(20, 3, np.random.default_rng(0))
    got = feature_distance_variants(small, masks)
    for m, mask in enumerate(masks):
        xp = x.copy()
        masked = np.flatnonzero(mask == 0)
        xp[:, masked] = base[masked]
        zp = (xp - mean) / sd
        euclid = np.sqrt(np.mean(np.sum((z - zp) ** 2, axis=1)))
        cosine = 1 - np.sum(z * zp) / (np.linalg.norm(z) * np.linalg.norm(zp) + 1e-12)
        w1 = (
            sum(
                wasserstein_distance(x[:, j], np.full(len(x), base[j])) / sd[j]
                for j in masked
            )
            / 3
        )
        assert got["euclidean"][m] == pytest.approx(euclid, rel=1e-9, abs=1e-12)
        assert got["cosine"][m] == pytest.approx(cosine, rel=1e-9, abs=1e-12)
        assert got["wasserstein"][m] == pytest.approx(w1, rel=1e-9, abs=1e-12)


def test_geo_locality_matches_brute_force(small) -> None:
    """Closed-form geo distances equal distances on moved coordinates."""
    coords = small.frame[SPATIAL].to_numpy(dtype=float)
    base = small.baseline[SPATIAL].to_numpy(dtype=float)
    mean, sd = coords.mean(axis=0), coords.std(axis=0) + 1e-12
    z = (coords - mean) / sd
    rng = np.random.default_rng(1)
    masks = (rng.uniform(size=(15, small.units.n_players)) < 0.3).astype(int)
    got = geo_distance_variants(small, masks)
    for m, mask in enumerate(masks):
        rows = small.units.rows_of(np.flatnonzero(mask))
        moved = coords.copy()
        moved[rows] = base
        zp = (moved - mean) / sd
        disp = np.linalg.norm(coords[rows] - base, axis=1).mean() if rows.any() else 0.0
        cosine = 1 - np.sum(z * zp) / (np.linalg.norm(z) * np.linalg.norm(zp) + 1e-12)
        assert got["coord_displacement"][m] == pytest.approx(disp, rel=1e-9, abs=1e-12)
        assert got["cosine"][m] == pytest.approx(cosine, rel=1e-9, abs=1e-12)


@pytest.fixture(scope="module")
def pool():
    """Return a linear perturbation pool with known structure."""
    rng = np.random.default_rng(2)
    masks = rng.integers(0, 2, size=(300, 6))
    responses = (1 - masks) @ np.array([1.0, 0.5, 0.2, 0.0, 0.0, 0.1]) + np.abs(
        rng.normal(0, 0.01, 300)
    )
    distances = 1 - masks.mean(axis=1)
    order = np.random.default_rng(3).permutation(300)
    return masks, responses, distances, order[:180], order[180:240]


def test_convergence_at_full_size_equals_a_direct_fit(pool) -> None:
    """The last convergence row is the plain weighted Ridge on all training rows."""
    masks, responses, distances, tr, va = pool
    table = convergence_table(
        masks, responses, distances, "rbf", 0.5, tr, va, [30, 180]
    )
    assert table["#Perturb"].tolist() == [30, 180]
    w = np.clip(apply_kernel(distances[tr], "rbf", 0.5), 1e-8, None)
    direct = Ridge(alpha=1.0).fit(masks[tr], responses[tr], sample_weight=w)
    expected = r2_score(responses[va], direct.predict(masks[va]))
    assert table["R2"].iloc[-1] == pytest.approx(expected)
    alt = convergence_table(
        masks, responses, distances, "rbf", 0.5, tr, va, [180], ridge_alpha=50.0
    )
    assert alt["R2"].iloc[0] < table["R2"].iloc[-1]


def test_distance_ablation_scores_every_pair(pool) -> None:
    """Each (distance, kernel) pair is scored, best first."""
    masks, responses, distances, tr, va = pool
    table = distance_ablation_table(
        masks,
        responses,
        {"coalition": distances, "noise": np.random.default_rng(9).uniform(size=300)},
        tr,
        va,
    )
    assert len(table) == 6
    assert (np.diff(table["val_R2"].to_numpy()) <= 0).all()


def test_surrogate_benchmark_roles_and_null(pool) -> None:
    """Linear candidates beat the permuted-response null by far."""
    masks, responses, distances, _, _ = pool
    table = surrogate_comparison(
        masks, responses, distances, "rbf", 0.5, n_permutations=5
    )
    assert set(table["role"]) == {"candidate", "control", "baseline"}
    ridge = table.loc[table["surrogate"] == "Weighted Ridge", "r2"].item()
    null = table.loc[table["surrogate"] == "Null (permuted mean)", "r2"].item()
    assert ridge > 0.95
    assert null < 0.2


def test_signed_options_for_geo_scores() -> None:
    """signed=True ignores negative "diluter" coefficients and sign flips count."""
    coef = np.array([0.5, -2.0, 0.1, 0.1])
    assert sparsity_entropy_metrics(coef)["nonzero"] == 4
    assert sparsity_entropy_metrics(coef, signed=True)["nonzero"] == 3
    runs = np.array([[1.0, -1.0, 0.2, 0.1], [-1.0, 1.0, 0.2, 0.1]])
    assert consistency_metrics(runs)["Rank Spearman Mean"] == pytest.approx(1.0)
    assert consistency_metrics(runs, signed=True)["Rank Spearman Mean"] < 0.5


def test_units_map_rows_by_position() -> None:
    """Players keep row order without a unit id and sort with one."""
    frame = pd.DataFrame({"u": ["b", "a", "b"], "x": [0.0, 1.0, 2.0]})
    from geosmile.spatial import SpatialUnits

    assert SpatialUnits.from_frame(frame, "u").row_to_player.tolist() == [1, 0, 1]
    assert SpatialUnits.from_frame(frame, None).players == ("0", "1", "2")
