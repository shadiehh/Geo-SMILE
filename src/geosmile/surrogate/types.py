"""Surrogate model types (mirrors ``xwhy.surrogate.types``)."""

from __future__ import annotations

from enum import StrEnum


class SurrogateType(StrEnum):
    """Supported surrogate model types; the values are identical to XWhy's.

    Geo-SMILE's surrogate is ``LIME_RIDGE``: kernel-weighted Ridge regression.
    XWhy's ``XGBOOST`` member is not carried, to avoid a hard XGBoost dependency.
    """

    GLM_OLS = "glm_ols"  # Global/Unweighted Ordinary Least Squares (OLS)
    GLM_RIDGE = "glm_ridge"  # Global/Unweighted Ridge Regression (L2)
    LIME = "lime_ols"  # Local Weighted OLS
    LIME_RIDGE = "lime_ridge"  # Local Weighted Ridge Regression (L2)
    BAYLIME = "baylime"  # Bayesian Weighted Ridge (L2)

    RANDOMFOREST = "randomforest"
    GRADIENT_BOOSTING = "gradientboosting"

    @property
    def is_linear_model(self) -> bool:
        """Check if the surrogate type is a linear model.

        Returns:
            bool: True if it is a linear model, False otherwise.

        """
        return self in {
            SurrogateType.GLM_OLS,
            SurrogateType.GLM_RIDGE,
            SurrogateType.LIME,
            SurrogateType.LIME_RIDGE,
            SurrogateType.BAYLIME,
        }

    @property
    def is_tree_model(self) -> bool:
        """Check if the surrogate type is a tree-based model.

        Returns:
            bool: True if it is a tree-based model, False otherwise.

        """
        return self in {SurrogateType.RANDOMFOREST, SurrogateType.GRADIENT_BOOSTING}

    @classmethod
    def from_str(cls, value: str | SurrogateType) -> SurrogateType:
        """Safely convert a string or enum instance to :class:`SurrogateType`.

        Args:
            value: The string or member to convert.

        Returns:
            SurrogateType: The corresponding member.

        Raises:
            ValueError: If the provided value is not a valid SurrogateType.

        """
        try:
            return cls(value)
        except ValueError as err:
            valid_options = [item.value for item in cls]
            raise ValueError(
                f"'{value}' is not a valid SurrogateType. "
                f"Please choose from: {valid_options}"
            ) from err
