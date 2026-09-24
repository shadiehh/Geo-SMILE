"""Explainer configuration (mirrors ``xwhy.core.config``).

:class:`ExplainerConfig` copies XWhy's base config field for field, so the shared
knobs (``seed``, ``ridge_alpha``, ``num_perturbations``, ``surrogate_type``, ...)
have the same names and meaning in both packages. :class:`GeoSMILEConfig`
extends it the way XWhy's ``TabularConfig`` does, with the geospatial settings.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from geosmile.distance.types import DistanceType
from geosmile.surrogate.kernels import KERNEL_TYPES, KernelType
from geosmile.surrogate.types import SurrogateType


class ExplainerConfig(BaseModel):
    """Explainer config, identical in fields and defaults to XWhy's."""

    seed: int = 42
    epsilon: float = Field(default=0.01, ge=0.0)
    kernel_width: float = Field(default=0.5, gt=0.0)
    ridge_alpha: float = Field(default=1.0, ge=0.0)

    num_perturbations: int = Field(default=50, gt=0)
    min_valid_ratio: float = Field(default=0.5, gt=0.0, le=1.0)
    surrogate_type: SurrogateType | str = SurrogateType.LIME
    use_best_surrogate: bool = True


class GeoSMILEConfig(ExplainerConfig):
    """Configuration for :class:`~geosmile.explainers.GeoSMILEExplainer`.

    Inherited fields keep XWhy's meaning. ``kernel_width``, ``epsilon`` and
    ``min_valid_ratio`` are accepted but unused: Geo-SMILE sets the kernel
    bandwidth from the data and every perturbation yields a finite W1 response
    (see ``mismatch.md``).

    Attributes:
        num_perturbations: Perturbations per branch (Geo-SMILE default 4,000).
        surrogate_type: Linear surrogate; Geo-SMILE uses weighted Ridge.
        use_best_surrogate: Search surrogate families (off: the coefficients
            must come from a linear surrogate to be attributions).
        kernels: Candidate locality kernels, selected by validation R^2.
        distance_type: Response distance between prediction distributions.
        train_fraction: Share of the pool used to fit candidate surrogates.
        validation_fraction: Share used to choose the kernel; the rest is the
            held-out fidelity split.
        geo_selection_fraction: Share of geo players masked per coalition,
            ``(low, high)``.
        geo_selection_floor: Minimum ``(low, high)`` player counts masked per
            coalition, whatever the fractions give.

    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    num_perturbations: int = Field(default=4000, gt=0)
    surrogate_type: SurrogateType | str = SurrogateType.LIME_RIDGE
    use_best_surrogate: bool = False

    kernels: tuple[KernelType, ...] = KERNEL_TYPES
    distance_type: DistanceType | str = DistanceType.WASSERSTEIN
    train_fraction: float = Field(default=0.6, gt=0.0, lt=1.0)
    validation_fraction: float = Field(default=0.2, gt=0.0, lt=1.0)
    geo_selection_fraction: tuple[float, float] = (0.05, 0.10)
    geo_selection_floor: tuple[int, int] = (5, 10)

    @model_validator(mode="after")
    def _check_consistency(self) -> GeoSMILEConfig:
        if self.train_fraction + self.validation_fraction >= 1.0:
            raise ValueError("train_fraction + validation_fraction must be below 1.")
        lo, hi = self.geo_selection_fraction
        if not 0.0 < lo <= hi <= 1.0:
            raise ValueError(
                "geo_selection_fraction must satisfy 0 < low <= high <= 1."
            )
        lo_n, hi_n = self.geo_selection_floor
        if not 1 <= lo_n <= hi_n:
            raise ValueError("geo_selection_floor must satisfy 1 <= low <= high.")
        if not self.kernels:
            raise ValueError("kernels must name at least one kernel.")
        if self.use_best_surrogate:
            raise ValueError(
                "use_best_surrogate is not supported: Geo-SMILE attributions are "
                "the coefficients of a linear surrogate."
            )
        if not SurrogateType.from_str(self.surrogate_type).is_linear_model:
            raise ValueError("surrogate_type must be a linear surrogate.")
        DistanceType.from_str(self.distance_type)
        return self
