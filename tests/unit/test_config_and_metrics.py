"""Configuration validation, fidelity metrics and ATT metrics."""

import numpy as np
import pydantic
import pytest
from sklearn.metrics import r2_score

from geosmile.core.config import ExplainerConfig, GeoSMILEConfig
from geosmile.evaluation import faithfulness_correlation, sparsity_entropy_metrics
from geosmile.exceptions import GeoSMILEValueError
from geosmile.metrics import RegressionMetrics, fidelity_metrics, weighted_r2_score
from geosmile.surrogate import SurrogateType


def test_explainer_config_keeps_xwhy_defaults() -> None:
    cfg = ExplainerConfig()
    assert (cfg.seed, cfg.ridge_alpha, cfg.num_perturbations) == (42, 1.0, 50)
    assert cfg.surrogate_type == SurrogateType.LIME
    assert cfg.use_best_surrogate


def test_geosmile_config_defaults_and_validation() -> None:
    cfg = GeoSMILEConfig()
    assert cfg.num_perturbations == 4000
    assert cfg.surrogate_type == SurrogateType.LIME_RIDGE
    assert cfg.geo_selection_fraction == (0.05, 0.10)
    with pytest.raises(pydantic.ValidationError):
        cfg.seed = 1  # type: ignore[misc]  # frozen
    with pytest.raises(pydantic.ValidationError):
        GeoSMILEConfig(train_fraction=0.7, validation_fraction=0.3)
    with pytest.raises(pydantic.ValidationError):
        GeoSMILEConfig(geo_selection_fraction=(0.2, 0.1))
    with pytest.raises(pydantic.ValidationError):
        GeoSMILEConfig(surrogate_type="randomforest")
    with pytest.raises(pydantic.ValidationError):
        GeoSMILEConfig(use_best_surrogate=True)
    with pytest.raises(pydantic.ValidationError):
        GeoSMILEConfig(unknown_field=1)  # type: ignore[call-arg]


def test_weighted_r2_matches_sklearn_and_edge_cases() -> None:
    rng = np.random.default_rng(0)
    y, p, w = rng.normal(size=50), rng.normal(size=50), rng.uniform(size=50)
    assert weighted_r2_score(y, p, w) == pytest.approx(r2_score(y, p, sample_weight=w))
    assert np.isnan(weighted_r2_score(y, p, np.zeros(50)))
    assert np.isnan(weighted_r2_score(np.ones(5), np.ones(5), np.ones(5)))
    fid = fidelity_metrics(y, p, w)
    assert set(fid) == {"R2", "Weighted_R2", "MAE", "WMAE", "RMSE", "WRMSE"}
    xw = RegressionMetrics.calculate(y_true=y, y_pred=p, weights=w, num_features=3)
    assert xw.weighted_r2 == pytest.approx(fid["Weighted_R2"])
    assert np.isnan(
        RegressionMetrics.calculate(
            y_true=y[:1], y_pred=p[:1], weights=w[:1], num_features=3
        ).weighted_r2
    )


def test_faithfulness_correlation_kg_smile() -> None:
    r2 = [0.90, 0.88, 0.85, 0.70, 0.60]
    good = faithfulness_correlation(
        r2, [0.9, 0.85, 0.8, 0.6, 0.5], alternative="greater"
    )
    assert good["pearson_r"] > 0.95
    assert good["pearson_p"] < 0.01
    assert good["n_models"] == 5
    bad = faithfulness_correlation(r2, [0.5, 0.6, 0.8, 0.85, 0.9])
    assert bad["pearson_r"] < -0.8
    nan_dropped = faithfulness_correlation(
        [*r2, np.nan], [0.9, 0.85, 0.8, 0.6, 0.5, 0.1]
    )
    assert nan_dropped["n_models"] == 5
    with pytest.raises(GeoSMILEValueError, match="three"):
        faithfulness_correlation([0.9, 0.8], [0.7, 0.6])
    with pytest.raises(GeoSMILEValueError, match="one entry per model"):
        faithfulness_correlation([0.9, 0.8, 0.7], [0.7, 0.6])


def test_sparsity_of_concentrated_vs_flat_scores() -> None:
    peaked, flat = (
        sparsity_entropy_metrics([10, 0, 0, 0]),
        sparsity_entropy_metrics([1, 1, 1, 1]),
    )
    assert peaked["hoyer"] == pytest.approx(1.0, abs=1e-6)
    assert flat["hoyer"] == pytest.approx(0.0, abs=1e-6)
    assert peaked["entropy"] < flat["entropy"]
