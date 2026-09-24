"""Surrogate module."""

from geosmile.surrogate.base import BaseSurrogate
from geosmile.surrogate.factory import SurrogateFactory
from geosmile.surrogate.kernels import (
    KERNEL_TYPES,
    KernelType,
    apply_kernel,
    kernel_bandwidth,
)
from geosmile.surrogate.linear import LinearRegressionSurrogate
from geosmile.surrogate.trainer import (
    KernelSelectingTrainer,
    MaskSplit,
    SurrogateFit,
    TrainedSurrogate,
)
from geosmile.surrogate.tree import TreeBasedSurrogate
from geosmile.surrogate.types import SurrogateType

__all__ = [
    "KERNEL_TYPES",
    "BaseSurrogate",
    "KernelSelectingTrainer",
    "KernelType",
    "LinearRegressionSurrogate",
    "MaskSplit",
    "SurrogateFactory",
    "SurrogateFit",
    "SurrogateType",
    "TrainedSurrogate",
    "TreeBasedSurrogate",
    "apply_kernel",
    "kernel_bandwidth",
]
