"""Enumerations shared across the package."""

from __future__ import annotations

from enum import StrEnum

from geosmile.exceptions import GeoSMILEValueError


class Branch(StrEnum):
    """The two explanation branches of Geo-SMILE.

    ``FEATURE`` explains non-spatial predictors; ``GEO`` explains spatial units.
    """

    FEATURE = "feature"
    GEO = "geo"

    @classmethod
    def from_str(cls, value: str | Branch) -> Branch:
        """Safely convert a string or enum instance to :class:`Branch`.

        Args:
            value: ``"feature"``, ``"geo"`` or a :class:`Branch`.

        Returns:
            Branch: The matching member.

        Raises:
            GeoSMILEValueError: If ``value`` names no branch.

        """
        try:
            return cls(value)
        except ValueError as err:
            valid_options = [item.value for item in cls]
            raise GeoSMILEValueError(
                f"'{value}' is not a valid Branch. Please choose from: {valid_options}"
            ) from err
