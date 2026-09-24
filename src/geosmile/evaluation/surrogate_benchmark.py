"""Surrogate-family benchmark on one fixed perturbation pool (Stage 2).

Ported unchanged from the case studies' ``geosmile_eval.py``. Every surrogate
sees the same split and the same kernel weights, so only the family varies.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    LinearRegression,
    PoissonRegressor,
    Ridge,
    TweedieRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import has_fit_parameter

from geosmile._defaults import MIN_WEIGHT, RIDGE_ALPHA, SEED
from geosmile._typing import Array
from geosmile.logger import logger
from geosmile.metrics.regression import weighted_r2_score
from geosmile.surrogate.kernels import apply_kernel
from geosmile.surrogate.trainer import MaskSplit

# Weak elastic-net penalty, applied to a unit-SD response.
ELASTIC_NET_WEAK = 0.01


def _unit_scale(estimator: Any) -> TransformedTargetRegressor:  # noqa: ANN401
    """Fit on ``y / SD(y)`` and rescale predictions back.

    Scale only, never centre: the GLMs need a non-negative response. For a
    log-link GLM this equals fitting the raw response, but keeps lbfgs
    well-conditioned, since its fixed gradient tolerance is scale-dependent.
    """
    return TransformedTargetRegressor(
        regressor=estimator,
        transformer=StandardScaler(with_mean=False),
        check_inverse=False,
    )


def _accepts_weights(reg: Any) -> bool:  # noqa: ANN401
    """Whether ``reg.fit`` takes ``sample_weight`` (looking through wrappers)."""
    inner = getattr(reg, "regressor", reg)
    return bool(has_fit_parameter(inner, "sample_weight"))


def score(
    y_true: Array, y_pred: Array, test_weight: Array | None = None
) -> dict[str, float]:
    """R2 / MAE / RMSE, plus weighted versions when test weights are given.

    Args:
        y_true: True responses.
        y_pred: Predicted responses.
        test_weight: Optional kernel weights.

    Returns:
        dict[str, float]: The metrics.

    """
    out = {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }
    if test_weight is not None:
        resid = np.asarray(y_true, float) - np.asarray(y_pred, float)
        out["weighted_r2"] = weighted_r2_score(y_true, y_pred, test_weight)
        out["wmae"] = float(np.average(np.abs(resid), weights=test_weight))
        out["wrmse"] = float(np.sqrt(np.average(resid**2, weights=test_weight)))
    return out


def fit_score(
    reg: Any,  # noqa: ANN401
    X_tr: Array,  # noqa: N803
    y_tr: Array,
    X_te: Array,  # noqa: N803
    y_te: Array,
    sample_weight: Array | None = None,
    test_weight: Array | None = None,
) -> dict[str, float]:
    """Fit and score, unweighted for estimators without ``sample_weight``.

    Args:
        reg: Estimator.
        X_tr: Training masks.
        y_tr: Training responses.
        X_te: Test masks.
        y_te: Test responses.
        sample_weight: Optional training weights.
        test_weight: Optional test weights.

    Returns:
        dict[str, float]: :func:`score` on the test split.

    """
    if sample_weight is not None and _accepts_weights(reg):
        reg.fit(X_tr, y_tr, sample_weight=sample_weight)
    else:
        if sample_weight is not None:
            logger.info(
                "%s takes no sample_weight; fitted unweighted.", type(reg).__name__
            )
        reg.fit(X_tr, y_tr)
    return score(y_te, reg.predict(X_te), test_weight)


def surrogate_comparison(
    masks: Array,
    responses: Array,
    distances: Array,
    best_kernel: str,
    sigma: float,
    *,
    seed: int = SEED,
    n_permutations: int = 20,
    ridge_alpha: float = RIDGE_ALPHA,
) -> pd.DataFrame:
    """Fidelity of alternative surrogates on one fixed perturbation pool.

    Rows are tagged ``candidate`` (a serious surrogate), ``control`` (a
    deliberately degenerate variant) or ``baseline`` (chance level from permuted
    responses). Penalised GLMs are avoided and the elastic net is fitted on a
    unit-SD response, so the comparison does not depend on the W1 scale.

    Args:
        masks: The pool's masks.
        responses: The pool's responses.
        distances: The pool's locality distances.
        best_kernel: Kernel used for all weights.
        sigma: Bandwidth used for all weights.
        seed: Seed of the split and of the permutations.
        n_permutations: Permutations for the chance baseline.
        ridge_alpha: Ridge penalty of the Ridge rows and the chance baseline.

    Returns:
        pd.DataFrame: ``role``, ``surrogate`` and the :func:`score` metrics.

    """
    split = MaskSplit.from_seed(len(masks), seed)
    trva, te = split.train_validation, split.test
    X_trva, y_trva = masks[trva], responses[trva]  # noqa: N806
    X_te, y_te = masks[te], responses[te]  # noqa: N806
    w_trva = np.clip(
        apply_kernel(distances[trva], best_kernel, sigma), MIN_WEIGHT, None
    )
    w_te = np.clip(apply_kernel(distances[te], best_kernel, sigma), MIN_WEIGHT, None)

    rows: list[dict[str, Any]] = []

    def add(role: str, label: str, metrics: dict[str, float]) -> None:
        rows.append({"role": role, "surrogate": label, **metrics})

    def weighted(reg: Any) -> dict[str, float]:  # noqa: ANN401
        return fit_score(reg, X_trva, y_trva, X_te, y_te, w_trva, w_te)

    def unweighted(reg: Any) -> dict[str, float]:  # noqa: ANN401
        return fit_score(reg, X_trva, y_trva, X_te, y_te, None, w_te)

    weighted_ols = weighted(LinearRegression())
    add("candidate", "Weighted OLS", weighted_ols)
    add("candidate", "Weighted Ridge", weighted(Ridge(alpha=ridge_alpha)))
    add("candidate", "Bayesian ridge", weighted(BayesianRidge()))
    add("candidate", "Linear regression", unweighted(LinearRegression()))
    add("candidate", "Ridge (unweighted)", unweighted(Ridge(alpha=ridge_alpha)))
    add(
        "candidate",
        "Elastic net (weak)",
        weighted(
            _unit_scale(
                ElasticNet(alpha=ELASTIC_NET_WEAK, l1_ratio=0.5, max_iter=20000)
            )
        ),
    )
    add(
        "candidate",
        "Random forest",
        weighted(
            RandomForestRegressor(
                n_estimators=300, max_depth=8, random_state=seed, n_jobs=-1
            )
        ),
    )
    add(
        "candidate",
        "Hist. grad. boosting",
        weighted(HistGradientBoostingRegressor(max_depth=4, random_state=seed)),
    )
    add(
        "candidate",
        "Kernel ridge (RBF)",
        weighted(KernelRidge(kernel="rbf", alpha=1.0)),
    )
    add(
        "candidate",
        "Tweedie GLM",
        weighted(_unit_scale(TweedieRegressor(power=1.5, alpha=0.0, max_iter=20000))),
    )
    add(
        "candidate",
        "Poisson GLM",
        weighted(_unit_scale(PoissonRegressor(alpha=0.0, max_iter=20000))),
    )

    add("control", "Unweighted OLS", unweighted(LinearRegression()))
    # Ridge with no penalty is weighted OLS; reported for completeness, not refitted.
    add("control", "Ridge alpha = 0", dict(weighted_ols))
    add(
        "control",
        "Shallow tree",
        unweighted(DecisionTreeRegressor(max_depth=3, random_state=seed)),
    )

    rng = np.random.default_rng(seed)
    null_scores = []
    for _ in range(n_permutations):
        resp_perm = responses[rng.permutation(len(responses))]
        ridge = Ridge(alpha=ridge_alpha)
        ridge.fit(masks[trva], resp_perm[trva], sample_weight=w_trva)
        null_scores.append(score(resp_perm[te], ridge.predict(masks[te]), w_te))
    keys = ("r2", "mae", "rmse", "weighted_r2", "wmae", "wrmse")
    add(
        "baseline",
        "Null (permuted mean)",
        {k: float(np.mean([s[k] for s in null_scores])) for k in keys},
    )
    add(
        "baseline",
        "Null (permuted SD)",
        {k: float(np.std([s[k] for s in null_scores])) for k in keys},
    )
    return pd.DataFrame(rows)
