"""Alternative locality distances, for the distance-definition ablation.

Geo-SMILE weights perturbations by the coalition distance
(:mod:`geosmile.distance.coalition`). These are the alternatives it was compared
against: distances between the original and the perturbed *data*. They are
computed in closed form from per-column (or per-unit) summaries, so no perturbed
data matrix is ever built. Cardinality-based distances are deliberately absent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from geosmile._typing import Array

if TYPE_CHECKING:
    from geosmile.core.context import GeoContext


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
