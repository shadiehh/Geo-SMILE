"""Explainer configuration (mirrors ``xwhy.core.config``).

:class:`ExplainerConfig` copies XWhy's base config field for field, so the shared
knobs (``seed``, ``ridge_alpha``, ``num_perturbations``, ``surrogate_type``, ...)
have the same names and meaning in both packages. :class:`GeoSMILEConfig`
extends it the way XWhy's ``TabularConfig`` does, with the geospatial settings.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from geosmile._defaults import (
    GEO_SELECTION_FLOOR,
    GEO_SELECTION_FRACTION,
    JITTER_SCALE,
    NUM_PERTURBATIONS,
    SECONDARY_SAMPLES,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
)
from geosmile.distance.types import DistanceType
from geosmile.logger import logger
from geosmile.surrogate.types import KernelType, SurrogateType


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

    Inherited fields keep XWhy's meaning. ``kernel_width``, ``epsilon``,
    ``min_valid_ratio`` and ``distance_type`` exist for field parity but are
    unused: Geo-SMILE sets the kernel bandwidth from the data, rejects
    non-finite responses instead of filtering them, and its response is an
    expected prediction, so no response distance is used.
    Setting them logs a warning (see ``mismatch.md``). ``surrogate_type`` must
    be a kernel-weighted linear surrogate (``LIME``, ``LIME_RIDGE`` or
    ``BAYLIME``); strings are coerced to the enums.

    Attributes:
        num_perturbations: Perturbations per branch (Geo-SMILE default 4,000).
        surrogate_type: Linear surrogate; Geo-SMILE uses weighted Ridge.
        use_best_surrogate: Search surrogate families (off: the coefficients
            must come from a linear surrogate to be attributions).
        kernels: Candidate locality kernels. Geo-SMILE uses a single
            Gaussian/RBF kernel (the default), so with the default ``kernels``
            no selection among alternatives takes place.
        distance_type: Unused (see above); kept for XWhy field parity.
        train_fraction: Share of the pool used to fit candidate surrogates.
        validation_fraction: Share used to choose the kernel; the rest is the
            held-out fidelity split.
        geo_selection_fraction: Share of geo players masked per coalition,
            ``(low, high)``.
        geo_selection_floor: Minimum ``(low, high)`` player counts masked per
            coalition, whatever the fractions give.
        secondary_samples: Independent Gaussian-jitter draws averaged per
            coalition (``M`` in the paper; default 10).
        jitter_scale: Jitter standard deviation as a fraction of each
            jittered column's own standard deviation (default 0.1).

    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    num_perturbations: int = Field(default=NUM_PERTURBATIONS, ge=2)
    surrogate_type: SurrogateType | str = SurrogateType.LIME_RIDGE
    use_best_surrogate: bool = False

    kernels: tuple[KernelType, ...] = (KernelType.RBF,)
    distance_type: DistanceType | str = DistanceType.WASSERSTEIN
    train_fraction: float = Field(default=TRAIN_FRACTION, gt=0.0, lt=1.0)
    validation_fraction: float = Field(default=VALIDATION_FRACTION, gt=0.0, lt=1.0)
    geo_selection_fraction: tuple[float, float] = GEO_SELECTION_FRACTION
    geo_selection_floor: tuple[int, int] = GEO_SELECTION_FLOOR
    secondary_samples: int = Field(default=SECONDARY_SAMPLES, ge=1)
    jitter_scale: float = Field(default=JITTER_SCALE, ge=0.0)

    @field_validator("surrogate_type", mode="before")
    @classmethod
    def _coerce_surrogate(cls, value: Any) -> SurrogateType:  # noqa: ANN401
        return SurrogateType.from_str(value)

    @field_validator("distance_type", mode="before")
    @classmethod
    def _coerce_distance(cls, value: Any) -> DistanceType:  # noqa: ANN401
        return DistanceType.from_str(value)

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
        if not SurrogateType.from_str(self.surrogate_type).is_locally_weighted_linear:
            raise ValueError(
                "surrogate_type must be a kernel-weighted linear surrogate "
                "(lime_ols, lime_ridge or baylime)."
            )
        base = ExplainerConfig.model_fields
        unused = [
            name
            for name in ("kernel_width", "epsilon", "min_valid_ratio")
            if getattr(self, name) != base[name].default
        ]
        own = type(self).model_fields
        if self.distance_type != own["distance_type"].default:
            unused.append("distance_type")
        if unused:
            logger.warning("GeoSMILEConfig ignores the XWhy fields %s.", unused)
        return self
