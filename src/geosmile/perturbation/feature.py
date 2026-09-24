"""Feature-branch perturbation: mask non-spatial players to a baseline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from geosmile._typing import Array
from geosmile.exceptions import GeoSMILEKeyError, GeoSMILEValueError
from geosmile.logger import logger
from geosmile.perturbation.base import BasePerturbation


def mask_pool(n_masks: int, n_players: int, rng: np.random.Generator) -> Array:
    """Draw a pool of random coalitions (``1`` = player kept, ``0`` = masked).

    Row 0 is all-ones (nothing masked) and row 1 all-zeros (everything masked),
    so both extremes are always sampled. Duplicate rows are removed, so the pool
    can be slightly smaller than ``n_masks`` when ``n_players`` is tiny.

    Args:
        n_masks: Number of coalitions to draw.
        n_players: Number of players.
        rng: Random generator; consumed in a fixed order for reproducibility.

    Returns:
        Array: ``(<= n_masks, n_players)`` int8 matrix, rows sorted.

    Raises:
        GeoSMILEValueError: If ``n_masks < 2`` or ``n_players < 1``.

    """
    if n_masks < 2 or n_players < 1:
        raise GeoSMILEValueError("mask_pool needs n_masks >= 2 and n_players >= 1.")
    masks = rng.integers(0, 2, size=(n_masks, n_players), dtype=np.int8)
    masks[0] = 1
    masks[1] = 0
    pool = np.unique(masks, axis=0)
    if len(pool) < n_masks // 2:
        logger.warning(
            "Feature branch: only %d distinct coalitions exist for %d players, so "
            "%d requested perturbations collapse to %d.",
            2**n_players,
            n_players,
            n_masks,
            len(pool),
        )
    return pool


class FeatureMaskPerturbation(BasePerturbation[pd.DataFrame, Array, pd.DataFrame]):
    """Replace masked players' columns with their baseline values.

    One player can own several columns (``player_groups``), which are masked
    together; the spatial columns are left at each row's true value.
    """

    def __init__(
        self, player_groups: Mapping[str, Sequence[str]], baseline: pd.Series
    ) -> None:
        """Set up the perturbation.

        Args:
            player_groups: Player name -> columns it masks.
            baseline: Masking value per column.

        """
        self.player_groups = {name: list(cols) for name, cols in player_groups.items()}
        self.players = list(self.player_groups)
        self.baseline = baseline

    def generate(
        self,
        n_masks: int,
        rng: np.random.Generator,
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> Array:
        """Draw the coalition pool (see :func:`mask_pool`).

        Args:
            n_masks: Number of coalitions requested.
            rng: Random generator.
            *args: Unused.
            **kwargs: Unused.

        Returns:
            Array: ``(<= n_masks, n_players)`` masks, ``1`` = kept.

        """
        return mask_pool(n_masks, len(self.players), rng)

    def apply_mask(
        self,
        item: pd.DataFrame,
        mask: Array,
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> pd.DataFrame:
        """Return a copy of ``item`` with every masked player set to baseline.

        Args:
            item: Model-input rows.
            mask: One coalition, ``1`` = kept.
            *args: Unused.
            **kwargs: Unused.

        Returns:
            pd.DataFrame: The perturbed copy.

        """
        return self.mask_players(
            item, [self.players[j] for j in np.flatnonzero(mask == 0)]
        )

    def mask_players(self, item: pd.DataFrame, players: Sequence[str]) -> pd.DataFrame:
        """Return a copy of ``item`` with the named players set to baseline.

        Args:
            item: Model-input rows.
            players: Names of the players to mask.

        Returns:
            pd.DataFrame: The perturbed copy.

        Raises:
            GeoSMILEKeyError: If a player name is unknown.

        """
        unknown = [p for p in players if p not in self.player_groups]
        if unknown:
            raise GeoSMILEKeyError(f"Unknown feature players: {unknown}")
        perturbed = item.copy()
        for player in players:
            for col in self.player_groups[player]:
                perturbed[col] = self.baseline[col]
        return perturbed
