"""Geo-SMILE: spatially aware SMILE explanations, aligned with XWhy.

XWhy-style explainer API::

    from geosmile import GeoSMILEExplainer

    explainer = GeoSMILEExplainer(
        model,
        feature_columns=["income", "density"],
        spatial_columns=["easting", "northing"],
        spatial_unit_id="tract_id",
    )
    feature = explainer.explain(frame, branch="feature")
    geo = explainer.explain(frame, branch="geo")

A compact, single-module API (``GeoSMILE``, ``split_masks``, ...) is also
available, re-exported unchanged from :mod:`geosmile.compat`.
"""

from importlib import metadata as _metadata

from geosmile.bootstrap import register_all
from geosmile.compat import (
    GEO_SEL_FRAC,
    KERNELS,
    N_PERTURB_DEFAULT,
    RANDOM_SEED_DEFAULT,
    RIDGE_ALPHA,
    TRAIN_FRAC,
    VAL_FRAC,
    BranchResult,
    GeoSMILE,
    KernelName,
    fit_weighted_ridge_surrogate,
    split_masks,
)
from geosmile.core import (
    BaseExplainer,
    BaseXWhyResult,
    Branch,
    ExplainerConfig,
    GeoContext,
    GeoSMILEConfig,
    GeoSMILEError,
    GeoSMILETypeError,
    GeoSMILEValueError,
    GeoSMILEXWhyResult,
)
from geosmile.explainers import GeoSMILEExplainer
from geosmile.metrics.regression import fidelity_metrics, weighted_r2_score
from geosmile.perturbation.feature import mask_pool
from geosmile.spatial import SpatialUnits, kmeans_spatial_groups
from geosmile.surrogate import KernelType, SurrogateFit, SurrogateType, apply_kernel

register_all()

try:
    __version__ = _metadata.version("geosmile")
except _metadata.PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "GEO_SEL_FRAC",
    "KERNELS",
    "N_PERTURB_DEFAULT",
    "RANDOM_SEED_DEFAULT",
    "RIDGE_ALPHA",
    "TRAIN_FRAC",
    "VAL_FRAC",
    "BaseExplainer",
    "BaseXWhyResult",
    "Branch",
    "BranchResult",
    "ExplainerConfig",
    "GeoContext",
    "GeoSMILE",
    "GeoSMILEConfig",
    "GeoSMILEError",
    "GeoSMILEExplainer",
    "GeoSMILETypeError",
    "GeoSMILEValueError",
    "GeoSMILEXWhyResult",
    "KernelName",
    "KernelType",
    "SpatialUnits",
    "SurrogateFit",
    "SurrogateType",
    "__version__",
    "apply_kernel",
    "fidelity_metrics",
    "fit_weighted_ridge_surrogate",
    "kmeans_spatial_groups",
    "mask_pool",
    "split_masks",
    "weighted_r2_score",
]
