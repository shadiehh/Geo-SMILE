"""Locality kernels used to weight perturbations.

XWhy weights samples with one fixed-width kernel,
``sqrt(exp(-d**2 / kernel_width**2))`` (``SurrogateTrainer.compute_weights``).
Geo-SMILE instead chooses among three kernels by validation R^2 and sets the
bandwidth from the data (the median training distance), so the weights adapt to
how many players a branch has. Both are kept here, under one enum, so a future
XWhy integration can register Geo-SMILE's kernels next to XWhy's.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np

from geosmile._typing import Array
from geosmile.exceptions import GeoSMILEValueError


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


KERNEL_TYPES: tuple[KernelType, ...] = tuple(KernelType)

# Smallest bandwidth, so an all-zero distance sample cannot divide by zero.
_MIN_SIGMA = 1e-12


def apply_kernel(distance: Array, kind: str | KernelType, sigma: float) -> Array:
    """Turn locality distances into sample weights.

    Args:
        distance: Distances, one per perturbation.
        kind: ``"rbf"`` (``exp(-(d/s)^2)``), ``"laplace"`` (``exp(-d/s)``) or
            ``"inverse"`` (``1 / (1 + d/s)``).
        sigma: Bandwidth ``s``; floored at ``1e-12``.

    Returns:
        Array: Weights in ``(0, 1]``.

    Raises:
        GeoSMILEValueError: If ``kind`` names no kernel.

    """
    d = np.asarray(distance, float)
    sigma = max(float(sigma), _MIN_SIGMA)
    kernel = KernelType.from_str(kind)
    if kernel is KernelType.RBF:
        return np.exp(-((d / sigma) ** 2))
    if kernel is KernelType.LAPLACE:
        return np.exp(-(d / sigma))
    return 1.0 / (1.0 + d / sigma)


def kernel_bandwidth(train_distances: Array, n_players: int) -> float:
    """Data-driven bandwidth: the median training distance, floored at ``1/n_players``.

    The floor is the distance of a single-player change, so the kernel never gets
    narrower than the smallest possible perturbation.

    Args:
        train_distances: Locality distances of the training perturbations.
        n_players: Number of players (columns of the mask matrix).

    Returns:
        float: The bandwidth ``sigma``.

    """
    return max(float(np.median(train_distances)), 1.0 / n_players)
