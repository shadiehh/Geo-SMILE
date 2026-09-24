"""Geo-branch perturbation: move whole spatial units to a baseline location."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd

from geosmile._defaults import GEO_SELECTION_FLOOR, GEO_SELECTION_FRACTION
from geosmile._typing import Array
from geosmile.exceptions import GeoSMILEValueError
from geosmile.logger import logger
from geosmile.perturbation.base import BasePerturbation
from geosmile.spatial.units import SpatialUnits


def selection_bounds(
    n_players: int,
    min_sel: int | None = None,
    max_sel: int | None = None,
    fraction: tuple[float, float] = GEO_SELECTION_FRACTION,
    floor: tuple[int, int] = GEO_SELECTION_FLOOR,
) -> tuple[int, int]:
    """How many geo players a coalition masks, as ``(low, high)``.

    By default a coalition masks 5-10% of the players, but at least 5 and 10:
    5-10 of 100 KMeans groups, 40-80 of 795 census tracts. Below 200 players the
    floors dominate, so a coalition masks a larger share (5-10 of 12 units is
    42-83%); a warning says so.

    Args:
        n_players: Number of geo players.
        min_sel: Explicit lower bound, overriding the fraction.
        max_sel: Explicit upper bound, overriding the fraction.
        fraction: Default ``(low, high)`` share of players.
        floor: Minimum ``(low, high)`` counts.

    Returns:
        tuple[int, int]: ``(low, high)`` with ``1 <= low <= high <= n_players``
        and ``low < n_players``.

    Raises:
        GeoSMILEValueError: On invalid explicit bounds, or when every coalition
            would mask every player (the design then carries no information).

    """
    if n_players < 2:
        raise GeoSMILEValueError("The geo branch needs at least two spatial units.")
    for name, value in (("min_sel", min_sel), ("max_sel", max_sel)):
        if value is not None and not 1 <= value <= n_players:
            raise GeoSMILEValueError(f"{name} must be between 1 and {n_players}.")
    if min_sel is not None and max_sel is not None and min_sel > max_sel:
        raise GeoSMILEValueError("min_sel cannot exceed max_sel.")
    low = (
        min_sel
        if min_sel is not None
        else max(floor[0], round(fraction[0] * n_players))
    )
    high = (
        max_sel
        if max_sel is not None
        else max(floor[1], round(fraction[1] * n_players))
    )
    high = min(high, n_players)
    low = min(low, high)
    if low >= n_players:
        raise GeoSMILEValueError(
            f"With {n_players} spatial units every coalition would mask all of them; "
            "pass smaller min_sel/max_sel or use finer units."
        )
    if min_sel is None and max_sel is None and high > 2 * fraction[1] * n_players:
        logger.warning(
            "Geo branch: %d units, so the floors of %s mask %d-%d units per coalition "
            "(%.0f-%.0f%%), not %.0f-%.0f%%.",
            n_players,
            floor,
            low,
            high,
            100 * low / n_players,
            100 * high / n_players,
            100 * fraction[0],
            100 * fraction[1],
        )
    return low, high


class SpatialCoalitionPerturbation(BasePerturbation[pd.DataFrame, Array, pd.DataFrame]):
    """Mask random sets of spatial units by moving their rows to the baseline.

    Coalition masks are unit-level and use ``1`` = unit MASKED, the opposite of
    the feature branch (and of XWhy's perturbations); see ``mismatch.md``.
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
        """Draw ``n_perturb`` coalitions as a unit-level mask matrix.

        Args:
            n_perturb: Number of coalitions.
            rng: Random generator.
            *args: Unused.
            **kwargs: Unused.

        Returns:
            Array: ``(n_perturb, n_players)`` int8 masks, ``1`` = masked.

        """
        masks = np.zeros((n_perturb, self.units.n_players), dtype=np.int8)
        for j, selected in enumerate(self.iter_coalitions(n_perturb, rng)):
            masks[j, selected] = 1
        return masks

    def masked_rows(self, mask: Array) -> Array:
        """Rows moved by one coalition.

        Args:
            mask: One unit-level coalition, ``1`` = masked.

        Returns:
            Array: Boolean row mask.

        """
        return self.units.rows_of(np.flatnonzero(mask))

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
            mask: One unit-level coalition from :meth:`generate` (``1`` =
                masked).
            *args: Unused.
            **kwargs: Unused.

        Returns:
            pd.DataFrame: The perturbed copy.

        """
        return self.move_rows(item, self.masked_rows(mask))

    def move_rows(self, item: pd.DataFrame, rows: Array) -> pd.DataFrame:
        """Return a copy of ``item`` with the given rows moved to the baseline.

        Args:
            item: Model-input rows.
            rows: Boolean row mask.

        Returns:
            pd.DataFrame: The perturbed copy.

        """
        perturbed = item.copy()
        perturbed.loc[rows, self.spatial_columns] = self.baseline_xy
        return perturbed
