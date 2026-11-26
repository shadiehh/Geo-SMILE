"""Distance metric types (mirrors ``xwhy.distance.types``)."""

from __future__ import annotations

from enum import StrEnum

from geosmile.exceptions import GeoSMILEValueError


class DistanceType(StrEnum):
    """Supported distances between two samples.

    Only Wasserstein-1 is used by Geo-SMILE. The member keeps XWhy's value
    (``"wasserstein"``) so a configuration written for one package reads in the
    other.
    """

    WASSERSTEIN = "wasserstein"

    @property
    def is_text_metric(self) -> bool:
        """Check if the metric is designed for text data (as in XWhy)."""
        return False

    @property
    def is_numeric_metric(self) -> bool:
        """Check if the metric is designed for numeric data (as in XWhy)."""
        return True

    @classmethod
    def from_str(cls, value: str | DistanceType) -> DistanceType:
        """Safely convert a string or enum instance to :class:`DistanceType`.

        Args:
            value: Metric name or member.

        Returns:
            DistanceType: The matching member.

        Raises:
            GeoSMILEValueError: If ``value`` names no supported metric.

        """
        try:
            return cls(value)
        except ValueError as err:
            valid_options = [item.value for item in cls]
            raise GeoSMILEValueError(
                f"'{value}' is not a valid DistanceType. "
                f"Please choose from: {valid_options}"
            ) from err
