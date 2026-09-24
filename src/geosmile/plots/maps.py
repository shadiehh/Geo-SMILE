"""Maps of per-unit attributions.

XWhy plots attributions per feature (bar, beeswarm, waterfall) and has no
geography. Geo-SMILE's attributions are also spatial fields, so this module adds
maps: polygons (e.g. census tracts) or points (e.g. house sales) coloured by a
value, with the Hull-style colour conventions used in every published figure:

* signed values on a blue-white-pink diverging scale centred on 0;
* magnitudes on a white-pink-dark-red sequential scale;
* both capped at the 98th percentile of |value| so a few extremes do not wash
  out the map;
* an optional keyless basemap (Esri World Gray Canvas via ``contextily``).

``geopandas`` and ``contextily`` are optional (the ``maps`` extra); point maps
need only matplotlib. Values are matched to geometries and points by position.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from geosmile._typing import Array
from geosmile.exceptions import GeoSMILEValueError
from geosmile.logger import logger

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

BLUE, PINK, DARK_RED, CONTEXT_GRAY = "#1f5fbf", "#ff0066", "#8a0033", "#d9d9d9"
DIVERGING = mcolors.LinearSegmentedColormap.from_list(
    "geosmile_diverging", [BLUE, "#ffffff", PINK]
)
SEQUENTIAL = mcolors.LinearSegmentedColormap.from_list(
    "geosmile_sequential", ["#ffffff", PINK, DARK_RED]
)
LIMIT_PERCENTILE = 98.0


def color_limit(values: Array, pct: float = LIMIT_PERCENTILE) -> float:
    """Percentile of ``|values|`` used as the colour-scale cap.

    Args:
        values: Values to be mapped (NaN ignored).
        pct: Percentile of the absolute values.

    Returns:
        float: A positive cap (1.0 if nothing is finite).

    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return max(float(np.percentile(np.abs(v), pct)), 1e-9) if len(v) else 1.0


def signed_norm(values: Array, pct: float = LIMIT_PERCENTILE) -> mcolors.TwoSlopeNorm:
    """Symmetric diverging normalisation centred on zero.

    Args:
        values: Values to be mapped.
        pct: Percentile of ``|values|`` used as the cap.

    Returns:
        mcolors.TwoSlopeNorm: ``[-cap, 0, cap]``.

    """
    limit = color_limit(values, pct)
    return mcolors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)


def unsigned_norm(values: Array, pct: float = LIMIT_PERCENTILE) -> mcolors.Normalize:
    """Sequential normalisation from zero to the cap.

    Args:
        values: Values to be mapped.
        pct: Percentile of ``|values|`` used as the cap.

    Returns:
        mcolors.Normalize: ``[0, cap]``.

    """
    return mcolors.Normalize(vmin=0.0, vmax=color_limit(values, pct))


def draw_values(
    ax: Axes,
    values: Array,
    *,
    geometry: Any = None,  # noqa: ANN401
    coords: Array | None = None,
    cmap: mcolors.Colormap,
    norm: mcolors.Normalize,
    point_size: float | None = None,
    edge_width: float = 0.12,
) -> None:
    """Colour units by ``values``; NaN units are drawn gray as context.

    Args:
        ax: Target axes.
        values: One value per unit, matched to ``geometry``/``coords`` by
            position (the geometry's index is ignored).
        geometry: A GeoSeries or GeoDataFrame of polygons.
        coords: ``(n, 2)`` point coordinates, used when ``geometry`` is None.
        cmap: Colour map.
        norm: Normalisation.
        point_size: Marker size for points (default scales with ``n``).
        edge_width: Polygon edge width.

    Raises:
        GeoSMILEValueError: If neither ``geometry`` nor ``coords`` is given, or
            their length differs from ``values``.

    """
    values = np.asarray(values, dtype=float)
    missing = np.isnan(values)
    if geometry is not None:
        if len(geometry) != len(values):
            raise GeoSMILEValueError("geometry and values must have the same length.")
        import geopandas as gpd

        series = getattr(geometry, "geometry", geometry)
        shapes = gpd.GeoDataFrame(
            {"value": values},
            geometry=gpd.GeoSeries(np.asarray(series.values), crs=series.crs),
        )
        if missing.any():
            shapes[missing].plot(
                ax=ax, color=CONTEXT_GRAY, edgecolor="white", linewidth=edge_width
            )
        shapes[~missing].plot(
            ax=ax,
            column="value",
            cmap=cmap,
            norm=norm,
            edgecolor="white",
            linewidth=edge_width,
        )
    elif coords is not None:
        coords = np.asarray(coords, dtype=float)
        if coords.shape != (len(values), 2):
            raise GeoSMILEValueError(
                "coords must be an (n, 2) array aligned with values."
            )
        size = (
            point_size
            if point_size is not None
            else (2.0 if len(values) > 5000 else 10.0)
        )
        if missing.any():
            ax.scatter(
                coords[missing, 0],
                coords[missing, 1],
                color=CONTEXT_GRAY,
                s=size,
                linewidths=0,
                rasterized=True,
            )
        valid = np.flatnonzero(~missing)
        # Most intense colours drawn last, so the pale majority does not bury them:
        # distance from the neutral centre on a diverging scale, the value itself
        # on a sequential one.
        position = np.asarray(norm(values[valid]), dtype=float)
        centred = isinstance(norm, mcolors.TwoSlopeNorm)
        priority = np.abs(position - 0.5) if centred else position
        order = valid[np.argsort(priority, kind="stable")]
        ax.scatter(
            coords[order, 0],
            coords[order, 1],
            c=values[order],
            cmap=cmap,
            norm=norm,
            s=size,
            linewidths=0,
            rasterized=True,
        )
    else:
        raise GeoSMILEValueError(
            "Pass either `geometry` (polygons) or `coords` (points)."
        )
    ax.set_aspect("equal")


def _crs_is_geographic(crs: str) -> bool | None:
    try:
        from pyproj import CRS

        return bool(CRS.from_user_input(crs).is_geographic)
    except Exception:  # pyproj missing or CRS unparsable: undecidable
        return None


def _extent_fits_degrees(ax: Axes) -> bool:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return max(abs(x0), abs(x1)) <= 180.0 and max(abs(y0), abs(y1)) <= 90.0


def add_basemap(ax: Axes, crs: str | None) -> bool:
    """Add a keyless gray basemap under the data, if ``contextily`` is available.

    The CRS label is checked against the data extent first, in both directions:
    a geographic CRS whose extent cannot be degrees (a projected file labelled
    EPSG:4326 - the Chicago data has this fault) and a projected CRS whose extent
    looks like degrees. Either way the tiles would land elsewhere, so the basemap
    is skipped with an explanation. For geographic data the aspect is corrected
    for latitude.

    Args:
        ax: Axes already holding the data, in ``crs`` coordinates.
        crs: Coordinate reference system of the data (e.g. ``"EPSG:32616"``);
            ``None`` skips the basemap.

    Returns:
        bool: Whether a basemap was drawn. Tiles need network access; the map
        stays readable without them.

    """
    if crs is None:
        return False
    geographic = _crs_is_geographic(crs)
    fits_degrees = _extent_fits_degrees(ax)
    if geographic and not fits_degrees:
        logger.warning(
            "Basemap skipped: the CRS %s is geographic (degrees) but the data extent "
            "is far outside +/-180/90, so the coordinates are projected and the CRS "
            "label is wrong. Set the correct CRS on the data first.",
            crs,
        )
        return False
    if geographic is False and fits_degrees:
        logger.warning(
            "Basemap skipped: the CRS %s is projected but the data extent fits within "
            "+/-180/90, so the coordinates look like degrees and the CRS label is "
            "wrong. Set the correct CRS on the data first.",
            crs,
        )
        return False
    if geographic:
        mid_lat = float(np.mean(ax.get_ylim()))
        ax.set_aspect(1.0 / max(float(np.cos(np.radians(mid_lat))), 1e-6))
    try:
        import contextily as ctx

        ctx.add_basemap(
            ax,
            crs=crs,
            source=ctx.providers.Esri.WorldGrayCanvas,
            attribution_size=5,
            zorder=0,
            alpha=0.55,
        )
    except Exception as exc:  # tiles are optional decoration
        logger.warning("Basemap skipped (%s).", type(exc).__name__)
        return False
    return True


def plot_unit_map(
    values: Array,
    *,
    geometry: Any = None,  # noqa: ANN401
    coords: Array | None = None,
    signed: bool = True,
    title: str = "",
    cbar_label: str = "",
    crs: str | None = None,
    norm: mcolors.Normalize | None = None,
    footer: str | None = None,
    ax: Axes | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> str | None:
    """Map one value per spatial unit.

    Follows XWhy's plotting convention: ``show`` defaults to ``True`` and the
    saved path is returned. Pass ``ax`` to draw into an existing figure (it is
    then left open for the caller).

    Args:
        values: One value per unit, matched by position; NaN units are drawn as
            gray context.
        geometry: Polygons (a GeoSeries or GeoDataFrame; requires ``geopandas``).
        coords: ``(n, 2)`` point coordinates, used when ``geometry`` is None.
        signed: Diverging scale centred on 0 (``True``) or a sequential
            magnitude scale (``False``).
        title: Map title.
        cbar_label: Colour-bar label.
        crs: CRS of the coordinates; enables the basemap.
        norm: Custom normalisation (default: 98th-percentile cap).
        footer: Optional note printed under the map.
        ax: Axes to draw on (default: a new figure).
        save_path: Optional path to save the figure (PDF if it ends in .pdf).
        show: If True, display the figure.

    Returns:
        str | None: The absolute saved path, or ``None`` if not saved.

    """
    values = np.asarray(values, dtype=float)
    cmap = DIVERGING if signed else SEQUENTIAL
    norm = norm or (signed_norm(values) if signed else unsigned_norm(values))
    owns_figure = ax is None
    with plt.style.context("default"):
        if ax is None:
            fig, ax = plt.subplots(figsize=(7.2, 9.0))
        else:
            fig = _figure_of(ax)
        draw_values(ax, values, geometry=geometry, coords=coords, cmap=cmap, norm=norm)
        add_basemap(ax, crs)
        ax.set_axis_off()
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        mappable.set_array([])
        bar = fig.colorbar(mappable, ax=ax, shrink=0.68, pad=0.015)
        bar.set_label(cbar_label, fontsize=9)
        if footer:
            fig.text(0.5, 0.02, footer, ha="center", va="bottom", fontsize=7, wrap=True)
        saved = None
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
            saved = str(Path(save_path).resolve())
        if show:
            plt.show()
        if owns_figure:
            plt.close(fig)
    return saved


def _figure_of(ax: Axes) -> Figure:
    fig = ax.get_figure()
    if fig is None:  # pragma: no cover - an Axes always belongs to a figure
        raise GeoSMILEValueError("The axes are not attached to a figure.")
    return fig  # type: ignore[return-value]
