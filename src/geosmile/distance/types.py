"""Distance metric types (mirrors ``xwhy.distance.types``)."""

from __future__ import annotations

from enum import StrEnum


class DistanceType(StrEnum):
    """Supported response distances.

    Only Wasserstein-1 is used by Geo-SMILE. The member keeps XWhy's value
    (``"wasserstein"``) so a configuration written for one package reads in the
    other.
    """

    WASSERSTEIN = "wasserstein"

    @classmethod
    def from_str(cls, value: str | DistanceType) -> DistanceType:
        """Safely convert a string or enum instance to :class:`DistanceType`.

        Args:
            value: Metric name or member.

        Returns:
            DistanceType: The matching member.

        Raises:
            ValueError: If ``value`` names no supported metric.

        """
        try:
            return cls(value)
        except ValueError as err:
            valid_options = [item.value for item in cls]
            raise ValueError(
                f"'{value}' is not a valid DistanceType. "
                f"Please choose from: {valid_options}"
            ) from err
