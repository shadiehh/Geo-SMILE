"""Locality distances between a perturbation (coalition) and the original input.

In SMILE the surrogate weights each perturbation by how close it is to the
unperturbed input. Geo-SMILE measures that closeness on the coalition mask itself.
The two branches store masks with opposite conventions, and getting the direction
wrong silently inverts the kernel weighting (heavily perturbed samples would count
as the closest ones), so the convention is always named, never inferred.
"""

from __future__ import annotations

import numpy as np

from geosmile._typing import Array
from geosmile.core.types import Branch


def kept_fraction_distance(masks: Array) -> Array:
    """Distance for masks where ``1`` = player KEPT (the feature branch).

    Args:
        masks: ``(n_perturbations, n_players)`` binary matrix.

    Returns:
        Array: Fraction of players masked out, per perturbation.

    """
    return np.asarray(1.0 - np.asarray(masks).mean(axis=1), dtype=float)


def masked_fraction_distance(masks: Array) -> Array:
    """Distance for masks where ``1`` = unit MASKED (the geo branch).

    Args:
        masks: ``(n_perturbations, n_players)`` binary matrix.

    Returns:
        Array: Fraction of spatial units masked, per perturbation.

    """
    return np.asarray(np.asarray(masks).mean(axis=1), dtype=float)


def coalition_distance(masks: Array, branch: Branch | str) -> Array:
    """Locality distance for a branch's mask pool, using that branch's convention.

    Args:
        masks: ``(n_perturbations, n_players)`` binary matrix.
        branch: Which branch produced the masks.

    Returns:
        Array: One distance per perturbation, in ``[0, 1]``.

    """
    if Branch.from_str(branch) is Branch.FEATURE:
        return kept_fraction_distance(masks)
    return masked_fraction_distance(masks)
