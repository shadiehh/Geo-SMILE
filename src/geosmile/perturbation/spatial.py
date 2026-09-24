"""Geo-branch perturbation: move whole spatial units to a baseline location."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd

from geosmile._typing import Array
from geosmile.perturbation.base import BasePerturbation
from geosmile.spatial.units import SpatialUnits


def selection_bounds(
    n_players: int,
    min_sel: int | None = None,
    max_sel: int | None = None,
    fraction: tuple[float, float] = (0.05, 0.10),
    floor: tuple[int, int] = (5, 10),
) -> tuple[int, int]:
    """How many geo players a coalition masks, as ``(low, high)``.

    By default a coalition masks 5-10% of the players (at least 5 and 10), so
    it neutralises the same *share* of the study area whatever the spatial unit
    is: 5-10 of 100 KMeans groups, or 40-80 of 795 census tracts.

    Args:
        n_players: Number of geo players.
        min_sel: Explicit lower bound, overriding the fraction.
        max_sel: Explicit upper bound, overriding the fraction.
        fraction: Default ``(low, high)`` share of players.
        floor: Minimum ``(low, high)`` counts.

    Returns:
        tuple[int, int]: Bounds clipped to ``1 <= low <= high <= n_players``.

    """
    if min_sel is None:
        min_sel = max(floor[0], round(fraction[0] * n_players))
    if max_sel is None:
        max_sel = max(floor[1], round(fraction[1] * n_players))
    max_sel = min(max_sel, n_players)
    min_sel = min(min_sel, max_sel)
    return min_sel, max_sel


class SpatialCoalitionPerturbation(BasePerturbation[pd.DataFrame, Array, pd.DataFrame]):
    """Mask random sets of spatial units by moving their rows to the baseline.

    Coalition masks use ``1`` = unit MASKED (the opposite of the feature branch).
    """

    def __init__(
        self,
        units: SpatialUnits,
        spatial_columns: Sequence[str],
        baseline: pd.Series,
        bounds: tuple[int, int],
    ) -> None:
        """Set up the perturbation.

        Args:
            units: The geo players.
            spatial_columns: Coordinate columns to move.
            baseline: Masking value per column.
            bounds: ``(low, high)`` number of units masked per coalition.

        """
        self.units = units
        self.spatial_columns = list(spatial_columns)
        self.baseline_xy = baseline[self.spatial_columns].to_numpy()
        self.bounds = bounds

    def iter_coalitions(
        self, n_perturb: int, rng: np.random.Generator
    ) -> Iterator[Array]:
        """Yield the selected player indices of each coalition, lazily.

        The generator consumes ``rng`` in the published order (size, then the
        draw), so the same seed reproduces the same coalitions.

        Args:
            n_perturb: Number of coalitions.
            rng: Random generator.

        Yields:
            Array: Indices of the units masked by one coalition.

        """
        low, high = self.bounds
        for _ in range(n_perturb):
            n_sel = int(rng.integers(low, high + 1))
            yield rng.choice(self.units.n_players, size=n_sel, replace=False)

    def generate(
        self,
        n_perturb: int,
        rng: np.random.Generator,
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> Array:
        """Draw ``n_perturb`` coalitions as a mask matrix (``1`` = masked).

        Args:
            n_perturb: Number of coalitions.
            rng: Random generator.
            *args: Unused.
            **kwargs: Unused.

        Returns:
            Array: ``(n_perturb, n_players)`` int8 masks.

        """
        masks = np.zeros((n_perturb, self.units.n_players), dtype=np.int8)
        for j, selected in enumerate(self.iter_coalitions(n_perturb, rng)):
            masks[j, selected] = 1
        return masks

    def apply_mask(
        self,
        item: pd.DataFrame,
        mask: Array,
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> pd.DataFrame:
        """Return a copy of ``item`` with the masked units' coordinates moved.

        Args:
            item: Model-input rows, aligned with the units' rows.
            mask: Boolean row mask (``True`` = row belongs to a masked unit).
            *args: Unused.
            **kwargs: Unused.

        Returns:
            pd.DataFrame: The perturbed copy.

        """
        perturbed = item.copy()
        perturbed.loc[mask, self.spatial_columns] = self.baseline_xy
        return perturbed
