"""Locality distances between a perturbation and the original input.

:func:`input_marginal_wasserstein` is the locality distance of Geo-SMILE
(Equation 5 of Paper 1): the summed univariate Wasserstein-1 distance, over each
permitted column, between the standardised jittered reference distribution and
the standardised jittered perturbed sample, both built from ``M`` secondary
Gaussian draws per coalition (see :mod:`geosmile.explainers.geospatial`). The
remaining functions below are alternative distance definitions for the
distance-definition ablation (distances between the original and the perturbed
*data*, computed in closed form from per-column/per-unit summaries, no
perturbed-sample array required); they are design diagnostics, not the metric
used for the locality weights. Cardinality-based distances are deliberately
absent from both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import wasserstein_distance

from geosmile._typing import Array

if TYPE_CHECKING:
    from geosmile.core.context import GeoContext


def input_marginal_wasserstein(
    reference_z: Array, perturbed: Array, column_mean: Array, column_std: Array
) -> float:
    """Deployed locality distance for one coalition: summed marginal W1.

    Both arrays hold ``M`` secondary Gaussian-jittered draws over the same
    columns (feature columns for the Feature branch, coordinate columns for
    the Geo branch). Called once per coalition (``perturbed`` is that
    coalition's own jittered sample); ``reference_z`` is shared across every
    coalition and should be standardised once up front with the same
    ``column_mean``/``column_std`` passed here.

    Args:
        reference_z: ``(M, n_rows, n_cols)`` standardised, jittered,
            unperturbed draws (``(x - column_mean) / column_std``, already
            applied by the caller).
        perturbed: ``(M, n_rows, n_cols)`` jittered, perturbed draws for this
            coalition, on the original (not yet standardised) scale.
        column_mean: ``(n_cols,)`` means used to standardise ``perturbed``
            (the same ones used to build ``reference_z``).
        column_std: ``(n_cols,)`` standard deviations used to standardise
            ``perturbed`` (original-data scale, not the jittered sample's
            own).

    Returns:
        float: Summed per-column Wasserstein-1 distance.

    """
    std = np.where(column_std > 0, column_std, 1.0)
    pert_z = (perturbed - column_mean) / std
    n_cols = perturbed.shape[-1]
    return float(
        sum(
            wasserstein_distance(reference_z[..., c].ravel(), pert_z[..., c].ravel())
            for c in range(n_cols)
        )
    )


def feature_distance_variants(context: GeoContext, masks: Array) -> dict[str, Array]:
    """Data-space distances for a feature-branch pool (masks: ``1`` = kept).

    Columns are standardised by their SD (not MAD: binary columns such as
    ``waterfront`` have zero MAD).

    Args:
        context: The explained dataset.
        masks: ``(n, n_players)`` feature masks.

    Returns:
        dict[str, Array]: ``euclidean`` (RMS standardised displacement),
        ``cosine`` (1 - cosine similarity of original vs perturbed data) and
        ``wasserstein`` (mean standardised W1 of the masked columns).

    """
    cols = context.all_columns
    x = context.frame[cols].to_numpy(dtype=float)
    base = context.baseline[cols].to_numpy(dtype=float)
    mean, sd = x.mean(axis=0), x.std(axis=0) + 1e-12
    z, zb = (x - mean) / sd, (base - mean) / sd
    n = len(x)
    index = {c: i for i, c in enumerate(cols)}

    def per_player(values_by_column: Array) -> Array:
        return np.array(
            [
                sum(values_by_column[index[c]] for c in context.player_groups[p])
                for p in context.players
            ]
        )

    sq_disp = per_player((((x - base) / sd) ** 2).mean(axis=0))
    w1 = per_player((np.abs(x - base) / sd).mean(axis=0))
    s_xx = per_player((z**2).sum(axis=0))
    s_xb = per_player(zb * z.sum(axis=0))
    s_bb = per_player(n * zb**2)

    kept = np.asarray(masks, dtype=float)
    masked = 1.0 - kept
    euclidean = np.sqrt(masked @ sq_disp)
    dot = kept @ s_xx + masked @ s_xb
    norm_p = np.sqrt(np.clip(kept @ s_xx + masked @ s_bb, 0.0, None))
    cosine = 1.0 - dot / (np.sqrt(s_xx.sum()) * norm_p + 1e-12)
    return {
        "euclidean": euclidean,
        "cosine": cosine,
        "wasserstein": (masked @ w1) / len(context.players),
    }


def geo_distance_variants(context: GeoContext, masks: Array) -> dict[str, Array]:
    """Coordinate-space distances for a geo-branch pool (masks: ``1`` = masked).

    Args:
        context: The explained dataset.
        masks: ``(n, n_units)`` geo masks.

    Returns:
        dict[str, Array]: ``coord_displacement`` (mean distance, in
        coordinate units, that the masked rows are moved) and ``cosine``
        (1 - cosine similarity of original vs perturbed standardised
        coordinates).

    """
    units = context.units
    coords = context.frame[list(context.spatial_columns)].to_numpy(dtype=float)
    base = context.baseline[list(context.spatial_columns)].to_numpy(dtype=float)
    mean, sd = coords.mean(axis=0), coords.std(axis=0) + 1e-12
    z, zb = (coords - mean) / sd, (base - mean) / sd

    def by_player(row_values: Array) -> Array:
        return np.bincount(
            units.row_to_player, weights=row_values, minlength=units.n_players
        )

    rows_per_player = units.rows_per_player.astype(float)
    disp = by_player(np.linalg.norm(coords - base, axis=1))
    s_xx = by_player((z**2).sum(axis=1))
    s_xb = by_player(z @ zb)
    s_bb = rows_per_player * float(zb @ zb)

    m = np.asarray(masks, dtype=float)
    coord_displacement = (m @ disp) / np.maximum(m @ rows_per_player, 1.0)
    dot = s_xx.sum() - m @ (s_xx - s_xb)
    norm_p = np.sqrt(np.clip(s_xx.sum() - m @ (s_xx - s_bb), 0.0, None))
    cosine = 1.0 - dot / (np.sqrt(s_xx.sum()) * norm_p + 1e-12)
    return {"coord_displacement": coord_displacement, "cosine": cosine}
