"""Map plotting: value alignment, draw order and CRS checks."""

import logging

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from geosmile.plots import (
    DIVERGING,
    SEQUENTIAL,
    add_basemap,
    draw_values,
    signed_norm,
    unsigned_norm,
)

gpd = pytest.importorskip("geopandas")
shapely_geometry = pytest.importorskip("shapely.geometry")


def squares(index: list) -> "gpd.GeoSeries":
    """Three unit squares side by side, with the given index."""
    boxes = [shapely_geometry.box(i, 0, i + 1, 1) for i in range(3)]
    return gpd.GeoSeries(boxes, index=index, crs="EPSG:32616")


@pytest.mark.parametrize("index", [[2, 1, 0], ["t10", "t11", "t12"]])
def test_polygon_values_follow_position_not_index(index) -> None:
    """Values land on the polygons in order, whatever the geometry's index."""
    fig, ax = plt.subplots()
    values = np.array([10.0, 20.0, 30.0])
    norm = unsigned_norm(values, pct=100)
    draw_values(ax, values, geometry=squares(index), cmap=SEQUENTIAL, norm=norm)
    collection = ax.collections[-1]
    faces = collection.get_facecolors()
    expected = SEQUENTIAL(norm(values))
    np.testing.assert_allclose(faces, expected, atol=1e-6)
    plt.close(fig)


def test_points_draw_most_intense_last() -> None:
    """Sequential maps draw the largest values last; diverging, the farthest."""
    coords = np.column_stack([np.arange(4.0), np.zeros(4)])
    values = np.array([0.0, 5.0, 1.0, 3.0])
    for norm, cmap, last in (
        (unsigned_norm(values, pct=100), SEQUENTIAL, 5.0),
        (signed_norm(np.array([-4.0, 0.0, 1.0, 3.0]), pct=100), DIVERGING, -4.0),
    ):
        vals = values if cmap is SEQUENTIAL else np.array([-4.0, 0.0, 1.0, 3.0])
        fig, ax = plt.subplots()
        draw_values(ax, vals, coords=coords, cmap=cmap, norm=norm)
        drawn = np.asarray(ax.collections[-1].get_array())
        assert drawn[-1] == last
        plt.close(fig)


@pytest.mark.parametrize(
    ("crs", "extent"),
    [("EPSG:4326", (1.1e6, 1.2e6)), ("EPSG:32616", (-87.9, -87.5))],
)
def test_mislabelled_crs_skips_the_basemap(crs, extent, caplog) -> None:
    """A CRS whose units cannot match the extent is reported, not drawn."""
    fig, ax = plt.subplots()
    ax.set_xlim(*extent)
    ax.set_ylim(
        extent[0] / 2 if extent[0] > 180 else 41.6,
        extent[1] / 2 if extent[1] > 180 else 42.0,
    )
    with caplog.at_level(logging.WARNING, logger="geosmile"):
        assert add_basemap(ax, crs) is False
    assert "CRS label is wrong" in caplog.text
    plt.close(fig)
