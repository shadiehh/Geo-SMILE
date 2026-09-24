"""Surrogate model types (mirrors ``xwhy.surrogate.types``)."""

from __future__ import annotations

from enum import StrEnum

from geosmile.exceptions import GeoSMILEValueError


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
    def is_locally_weighted_linear(self) -> bool:
        """Check if the type is a linear surrogate XWhy fits with kernel weights.

        XWhy fits ``GLM_*`` with unit weights (global surrogates). Geo-SMILE's
        attributions need kernel-weighted linear coefficients, so only these
        types are valid for it.

        Returns:
            bool: True for ``LIME``, ``LIME_RIDGE`` and ``BAYLIME``.

        """
        return self in {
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
            GeoSMILEValueError: If the provided value is not a valid SurrogateType.

        """
        try:
            return cls(value)
        except ValueError as err:
            valid_options = [item.value for item in cls]
            raise GeoSMILEValueError(
                f"'{value}' is not a valid SurrogateType. "
                f"Please choose from: {valid_options}"
            ) from err


class KernelType(StrEnum):
    """Locality kernels Geo-SMILE selects between."""

    RBF = "rbf"
    LAPLACE = "laplace"
    INVERSE = "inverse"

    @classmethod
    def from_str(cls, value: str | KernelType) -> KernelType:
        """Safely convert a string or enum instance to :class:`KernelType`.

        Args:
            value: Kernel name or member.

        Returns:
            KernelType: The matching member.

        Raises:
            GeoSMILEValueError: If ``value`` names no kernel.

        """
        try:
            return cls(value)
        except ValueError as err:
            raise GeoSMILEValueError(f"Unknown kernel {value!r}") from err
