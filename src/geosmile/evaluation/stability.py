"""ATT stability by boundary hold-out, for any dataset with coordinates.

For each cardinal direction a compact cluster of rows at the edge of the study area is held
out, the black box is retrained without it, and the attributions of the retained data are
compared with those obtained after the cluster is added back as one extra geo player. Model,
seed and perturbation budget are the same in both runs and the masking baseline is held
fixed, so only the reference set changes.

The cluster is sized to one geo player: ``round(n_rows / n_groups)`` rows, or one spatial
unit when rows are grouped by an id column. Rankings are compared with the top-``k`` Jaccard
index and the Spearman correlation of the branch scores (``|coefficient|`` for the Feature
branch, the signed coefficient for the Geo branch).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from geosmile._typing import Array
from geosmile.spatial import kmeans_spatial_groups

# direction -> (index into the spatial columns, +1 for the maximum / -1 for the minimum)
DIRECTIONS: dict[str, tuple[int, int]] = {
    "north": (1, +1),
    "south": (1, -1),
    "east": (0, +1),
    "west": (0, -1),
}


def boundary_cluster(
    coords: Array, direction: str, size: int, anchor: int | None = None
) -> Array:
    """Row indices of the anchor (default: the edge-most row) and its nearest neighbours.

    Args:
        coords: ``(n, 2)`` coordinates.
        direction: ``north``, ``south``, ``east`` or ``west``.
        size: Number of rows to hold out.
        anchor: Row index of the anchor; the edge-most row when ``None``.

    Returns:
        Array: Held-out row indices, anchor first.

    """
    axis, sign = DIRECTIONS[direction]
    coords = np.asarray(coords, dtype=float)
    if anchor is None:
        anchor = int(np.argmax(sign * coords[:, axis]))
    distance = np.linalg.norm(coords - coords[anchor], axis=1)
    return np.argsort(distance, kind="stable")[:size]


def boundary_stability(
    frame: pd.DataFrame,
    target: str,
    feature_columns: Sequence[str],
    spatial_columns: Sequence[str],
    fit: Callable[[pd.DataFrame, pd.Series], Any],
    *,
    unit_id: str | None = None,
    n_groups: int = 100,
    directions: Sequence[str] = ("north", "south", "east", "west"),
    n_perturb: int = 4000,
    seed: int = 42,
    feature_k: int | None = None,
    geo_k: int | None = None,
) -> pd.DataFrame:
    """Boundary hold-out stability, one row per direction.

    Args:
        frame: All rows: features, coordinates, target and optional unit id.
        target: Target column.
        feature_columns: Non-spatial model inputs.
        spatial_columns: The two coordinate columns (x, then y).
        fit: ``fit(X, y)`` returns a fitted model on ``feature_columns + spatial_columns``.
        unit_id: Column of spatial units (one geo player each); rows are grouped by
            k-means on the coordinates when ``None``.
        n_groups: Number of k-means groups when ``unit_id`` is ``None`` (capped at the
            number of rows).
        directions: Directions to run.
        n_perturb: Perturbations per branch and run.
        seed: Seed of the perturbation draws, grouping and surrogate split.
        feature_k: Top-k of the Feature comparison (default ``min(3, n_features - 1)``).
        geo_k: Top-k of the Geo comparison (default ``min(20, n_players // 5)``, at least 3).

    Returns:
        pd.DataFrame: Per direction the Feature and Geo top-k Jaccard and Spearman, the
        rank of the added player and the number of held-out rows.

    """
    from geosmile.compat import GeoSMILE

    columns = [*feature_columns, *spatial_columns]
    X = frame[columns + ([unit_id] if unit_id else [])].reset_index(drop=True)
    y = frame[target].reset_index(drop=True)
    coords = X[list(spatial_columns)].to_numpy(dtype=float)

    if unit_id:
        n_players = X[unit_id].nunique()
        size = max(1, round(len(X) / n_players))
    else:
        n_players = min(n_groups, len(X))
        size = max(1, round(len(X) / n_players))
    feature_k = feature_k or max(1, min(3, len(feature_columns) - 1))
    geo_k = geo_k or max(3, min(20, n_players // 5))

    rows = []
    for direction in directions:
        held = boundary_cluster(coords, direction, size)
        if unit_id:  # hold out whole units: the anchor's unit and its nearest units
            axis, sign = DIRECTIONS[direction]
            centroid = pd.DataFrame(coords).groupby(X[unit_id].to_numpy()).mean()
            anchor_unit = centroid.iloc[
                int(np.argmax(sign * centroid.to_numpy()[:, axis]))
            ].name
            held = np.flatnonzero((X[unit_id] == anchor_unit).to_numpy())
        keep = np.setdiff1d(np.arange(len(X)), held)
        X_keep = X.iloc[keep].reset_index(drop=True)
        y_keep = y.iloc[keep].reset_index(drop=True)
        X_held = X.iloc[held].reset_index(drop=True)
        y_held = y.iloc[held].reset_index(drop=True)

        model = fit(X_keep[columns], y_keep)
        added = f"added_{direction}"
        if unit_id:
            base_frame = X_keep.rename(columns={unit_id: "geo_group"})
            held_frame = X_held.rename(columns={unit_id: "geo_group"}).assign(
                geo_group=added
            )
        else:
            groups = kmeans_spatial_groups(
                X_keep, list(spatial_columns), min(n_groups, len(X_keep)), seed
            )
            base_frame = X_keep.assign(geo_group=groups)
            held_frame = X_held.assign(geo_group=added)
        mod_frame = pd.concat([base_frame, held_frame], ignore_index=True)

        common: dict[str, Any] = {
            "feature_columns": list(feature_columns),
            "spatial_columns": list(spatial_columns),
            "model": model,
            "spatial_unit_id": "geo_group",
            "seed": seed,
        }
        base = GeoSMILE(X=base_frame, y=y_keep, **common)
        modified = GeoSMILE(
            X=mod_frame,
            y=pd.concat([y_keep, y_held], ignore_index=True),
            baseline=base.baseline,
            **common,
        )
        f_base = base.explain_feature_branch(
            n_perturb, seed=seed, keep_perturbations=False
        )
        f_mod = modified.explain_feature_branch(
            n_perturb, seed=seed, keep_perturbations=False
        )
        feat = base.compare_results(f_base, f_mod, modified, k=feature_k)
        g_base = base.explain_geo_branch(n_perturb, seed=seed)
        g_mod = modified.explain_geo_branch(n_perturb, seed=seed)
        geo = base.compare_results(g_base, g_mod, modified, k=geo_k)

        ranking = g_mod.importance.reset_index(drop=True)
        added_rank = int(ranking.index[ranking["player"] == added][0]) + 1
        rows.append(
            {
                "direction": direction,
                "n_heldout_rows": len(held),
                "n_geo_players": len(ranking),
                f"feature_jaccard_top{feature_k}": feat["stability_jaccard"],
                "feature_spearman": feat["stability_spearman"],
                f"geo_jaccard_top{geo_k}": geo["stability_jaccard"],
                "geo_spearman": geo["stability_spearman"],
                "geo_added_rank": added_rank,
            }
        )
    return pd.DataFrame(rows)
