"""Default registrations (mirrors ``xwhy.bootstrap.register_all``).

XWhy registers every builder in one place at import time; Geo-SMILE does the
same for its surrogates. The builders are the same as XWhy's, so ``LIME_RIDGE``
here and in XWhy build the same ``Ridge(alpha=ridge_alpha, random_state=seed)``.
"""

from __future__ import annotations

from typing import Any

from sklearn.linear_model import BayesianRidge, LinearRegression, Ridge

from geosmile.surrogate.factory import SurrogateFactory
from geosmile.surrogate.linear import LinearRegressionSurrogate
from geosmile.surrogate.tree import TreeBasedSurrogate
from geosmile.surrogate.types import SurrogateType


def _build_glm_ols(**kwargs: Any) -> LinearRegressionSurrogate:  # noqa: ANN401
    return LinearRegressionSurrogate(model=LinearRegression())


def _build_ridge(**kwargs: Any) -> LinearRegressionSurrogate:  # noqa: ANN401
    alpha = float(kwargs.get("ridge_alpha", 1.0))
    seed = kwargs.get("seed", 42)
    return LinearRegressionSurrogate(model=Ridge(alpha=alpha, random_state=seed))


def _build_bayesian_ridge(**kwargs: Any) -> LinearRegressionSurrogate:  # noqa: ANN401
    return LinearRegressionSurrogate(model=BayesianRidge())


def _build_random_forest(**kwargs: Any) -> TreeBasedSurrogate:  # noqa: ANN401
    from sklearn.ensemble import RandomForestRegressor

    return TreeBasedSurrogate(
        model=RandomForestRegressor(random_state=kwargs.get("seed", 42))
    )


def _build_gradient_boosting(**kwargs: Any) -> TreeBasedSurrogate:  # noqa: ANN401
    from sklearn.ensemble import GradientBoostingRegressor

    return TreeBasedSurrogate(
        model=GradientBoostingRegressor(random_state=kwargs.get("seed", 42))
    )


def register_all() -> None:
    """Register every default surrogate builder (idempotent)."""
    SurrogateFactory.register(method=SurrogateType.GLM_OLS, builder=_build_glm_ols)
    SurrogateFactory.register(method=SurrogateType.LIME, builder=_build_glm_ols)
    SurrogateFactory.register(method=SurrogateType.GLM_RIDGE, builder=_build_ridge)
    SurrogateFactory.register(method=SurrogateType.LIME_RIDGE, builder=_build_ridge)
    SurrogateFactory.register(
        method=SurrogateType.BAYLIME, builder=_build_bayesian_ridge
    )
    SurrogateFactory.register(
        method=SurrogateType.RANDOMFOREST, builder=_build_random_forest
    )
    SurrogateFactory.register(
        method=SurrogateType.GRADIENT_BOOSTING, builder=_build_gradient_boosting
    )
