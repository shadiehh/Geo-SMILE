"""Geo-branch players: which rows belong to which spatial unit."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from geosmile._typing import Array
from geosmile.exceptions import GeoSMILEKeyError, GeoSMILEValueError


@dataclass(frozen=True)
class SpatialUnits:
    """The geo branch's players and each row's player.

    Attributes:
        players: Player names, always strings. With a unit-id column these are
            the unit ids (``astype(str)``), sorted; without one, the row
            positions ``"0" .. "n-1"`` in row order.
        row_to_player: For each row, the index of its player in ``players``
            (read-only).
        per_row: Whether every row is its own player (no unit-id column).

    """

    players: tuple[str, ...]
    row_to_player: Array
    per_row: bool = False

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, unit_id: str | None) -> SpatialUnits:
        """Derive players from a unit-id column, or one player per row.

        A unit id should name an areal partition (census tracts, LSOAs, KMeans
        groups). Ids are compared as strings; float ids therefore get names such
        as ``"101.0"``.

        Args:
            frame: The explained rows.
            unit_id: Column holding each row's unit, or ``None``.

        Returns:
            SpatialUnits: Players and the row-to-player map.

        Raises:
            GeoSMILEKeyError: If ``unit_id`` is not a column of ``frame``.
            GeoSMILEValueError: If the unit-id column has missing values.

        """
        if unit_id is None:
            n = len(frame)
            index = np.arange(n)
            index.flags.writeable = False
            return cls(tuple(str(i) for i in range(n)), index, per_row=True)
        if unit_id not in frame.columns:
            raise GeoSMILEKeyError(f"spatial_unit_id {unit_id!r} is not a column.")
        if frame[unit_id].isna().any():
            raise GeoSMILEValueError(
                f"spatial_unit_id {unit_id!r} has missing values; "
                "every row needs a unit."
            )
        unit = frame[unit_id].astype(str).to_numpy()
        players = sorted(set(unit.tolist()))
        position = {p: i for i, p in enumerate(players)}
        row_to_player = np.array([position[u] for u in unit])
        row_to_player.flags.writeable = False
        return cls(tuple(players), row_to_player)

    @property
    def names(self) -> list[str]:
        """Player names (the surrogate's feature names)."""
        return list(self.players)

    @property
    def n_players(self) -> int:
        """Number of geo players."""
        return len(self.players)

    @property
    def rows_per_player(self) -> Array:
        """How many rows each player covers."""
        return np.bincount(self.row_to_player, minlength=self.n_players)

    def rows_of(self, selected: Array | Sequence[int]) -> Array:
        """Boolean row mask for a set of selected player indices.

        Args:
            selected: Player indices (positions in :attr:`players`).

        Returns:
            Array: ``True`` for every row belonging to a selected player.

        """
        return np.isin(self.row_to_player, np.asarray(selected))

    def indices_of(self, names: Iterable[str | int]) -> list[int]:
        """Positions of named players.

        Args:
            names: Player names; non-strings are compared as ``str(name)``.

        Returns:
            list[int]: Their indices in :attr:`players`, in the given order.

        Raises:
            GeoSMILEKeyError: If a name is not a geo player.

        """
        position = {name: i for i, name in enumerate(self.players)}
        keys = [str(name) for name in names]
        unknown = [k for k in keys if k not in position]
        if unknown:
            raise GeoSMILEKeyError(f"Unknown geo players: {unknown[:10]}")
        return [position[k] for k in keys]


def kmeans_spatial_groups(
    frame: pd.DataFrame,
    spatial_columns: Sequence[str],
    n_groups: int = 100,
    seed: int = 42,
) -> Array:
    """Cluster rows into compact spatial groups; one group = one geo player.

    Use this when the rows are points (e.g. house sales) rather than an areal
    partition. Coordinates are standardised and clustered with
    ``KMeans(n_init=10)``. Labels are zero-padded strings (``"g007"``) so they
    sort and compare as player names.

    Args:
        frame: Rows with the coordinate columns.
        spatial_columns: Coordinate columns (projected, e.g. UTM metres).
        n_groups: Number of groups.
        seed: KMeans random state.

    Returns:
        Array: One group label per row.

    Raises:
        GeoSMILEValueError: If ``n_groups`` is not between 1 and the number of
            rows.

    """
    from sklearn.cluster import KMeans

    if not 1 <= n_groups <= len(frame):
        raise GeoSMILEValueError("n_groups must be between 1 and the number of rows.")
    coords = StandardScaler().fit_transform(
        frame[list(spatial_columns)].to_numpy(dtype=float)
    )
    labels = KMeans(n_clusters=n_groups, n_init=10, random_state=seed).fit_predict(
        coords
    )
    width = len(str(n_groups - 1))
    return np.array([f"g{label:0{width}d}" for label in labels])
