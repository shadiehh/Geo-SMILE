"""figure_style.py -- validated colour tokens and shared drawing helpers for every figure.

Built on the repository's viz_style.py (fonts, rcParams, blue/pink anchors, percentile
norms). Every token below was checked with the dataviz palette validator against the
white chart surface; where a viz_style ramp failed, it was snapped to the nearest
passing step rather than replaced:

  role                 tokens                                   validator result
  -------------------  ---------------------------------------  -----------------------------
  emphasis             BLUE accent + #8B969D de-emphasis gray   CVD dE 13.6, 3.02:1 contrast
  two series           BLUE, PINK                               CVD dE 23.3
  map categories (<=3) BLUE, PINK, #E8A000 amber                all-pairs CVD dE 13.1
                       (viz_style TEAL failed: chroma 0.089, dE 7.2 vs pink)
  sequential blue      #82BCF0 -> #0B3D63                       light end 2.02:1
  sequential pink      #FF97B7 -> #8A0033 (unsigned magnitude)  light end 2.03:1
  diverging            blue arm / #D9DEE2 neutral / pink arm    each arm light end >= 2:1
                       (viz_style used pure white at the midpoint, which vanishes on
                       the white surface; a light neutral gray recedes but stays visible)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
# viz_style.py lives in the repo root, but so does an older geosmile.py. Keep this
# package ahead of the root on the path, or importing figure_style silently shadows
# geosmile with the pre-v3 copy for every module imported afterwards.
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT.parent))
import viz_style as vs  # noqa: E402

OUT = ROOT / "outputs"

INK, INK_MUTED, PANEL, BORDER = vs.INK, vs.INK_MUTED, vs.PANEL, vs.BORDER
ACCENT = vs.BLUE
SECOND = vs.PINK
THIRD = "#E8A000"
MUTED_MARK = "#8B969D"
CONTEXT = vs.BORDER
MAP_CATEGORIES = [ACCENT, SECOND, THIRD]

SEQ_BLUE = mcolors.LinearSegmentedColormap.from_list(
    "geosmile_seq_blue", ["#82BCF0", "#50A2EB", "#1E88E5", "#155F9F", "#0B3D63"])
SEQ_PINK = mcolors.LinearSegmentedColormap.from_list(
    "geosmile_seq_pink", ["#FF97B7", "#FF0051", "#C4003E", "#8A0033"])
DIVERGING = mcolors.LinearSegmentedColormap.from_list(
    "geosmile_diverging", ["#0B3D63", "#1E88E5", "#90BCE3", "#D9DEE2", "#E3A4BC", "#FF0051", "#8A0033"])

UNIT_CRS = {"chicago": "EPSG:32616", "seattle": "EPSG:32610"}
UNIT_NOUN = {"chicago": "tracts", "seattle": "sales"}

# --------------------------------------------------------------------------
# Hull map style
# --------------------------------------------------------------------------
# Maps reproduce hull/geosmile_hull_twobranch.py:plot_choropleth exactly -- colormaps,
# 98th-percentile symmetric limits, white 0.12 edges, ink outline, centred bold title,
# right-hand colourbar, grey footnote, 300 dpi -- so all three case studies share one map
# language. Three deliberate differences: the basemap is kept (Hull's maps sit on plain
# white), Hull's dark city outline is dropped (user preference), and the Hull colormaps
# replace the snapped ramps above for maps only, because
# consistency with the published Hull figures outweighs the validator's preference for a
# grey midpoint. Near-zero units therefore render white, as in Hull.
HULL_DIVERGING = mcolors.LinearSegmentedColormap.from_list("hull_diverging", [vs.BLUE, "#FFFFFF", vs.PINK])
HULL_SEQUENTIAL = mcolors.LinearSegmentedColormap.from_list("hull_sequential", ["#FFFFFF", vs.PINK, "#8A0033"])
HULL_LIMIT_PCT = 98
MAP_DPI = 300
MAP_FIGSIZE = (8.5, 9.0)  # Hull's; Hull is wide, so the two tall cities get their own shapes below
CITY_MAP_FIGSIZE = {"chicago": (7.2, 9.0), "seattle": (6.4, 9.0)}
FOOTER_WIDTH = 105  # characters per footnote line, so a long note can't widen a tall map
# One level above contextily's automatic choice, so tiles stay sharp at 300 dpi.
BASEMAP_ZOOM = {"chicago": 12, "seattle": 11}

PLAYER_LABELS = {
    "pct_18to34": "% aged 18-34",
    "pct_white": "% White",
    "pct_bachelorORhigher": "% bachelor's degree or higher",
    "pct_no_vehicle": "% households without a vehicle",
    "log_population_den": "Log population density",
    "job_entropy": "Job entropy",
    "network_den": "Road network density",
    "TripMiles_mean": "Mean trip distance (miles)",
    "pct_share": "% shared trips",
    "bathrooms": "Bathrooms",
    "sqft_living": "Living area (sq ft)",
    "sqft_lot": "Lot size (sq ft)",
    "grade": "Building grade",
    "condition": "Condition",
    "waterfront": "Waterfront",
    "view": "View quality",
    "age": "Building age",
    "location": "Location (coordinates)",
}
CITY_SOURCE = {
    "chicago": "Source: Li (2022) Chicago ride-hailing census tracts",
    "seattle": "Source: Li (2024) King County house sales",
}


# Contributions are in log-target units; Li's partial dependence plots show % change instead.
# Seattle's log_price is log10 (values 4.9-6.7 = $78k-$4.7M); Chicago's target is log1p(TripCount).
TARGET_PERCENT = {
    "seattle": ("% change in price", lambda v: 100.0 * (np.power(10.0, v) - 1.0)),
    "chicago": ("% change in trips", lambda v: 100.0 * np.expm1(v)),
}


def hull_limit(values, pct: float = HULL_LIMIT_PCT) -> float:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return max(float(np.percentile(np.abs(v), pct)), 1e-9) if len(v) else 1.0


def signed_norm(values, pct: float = HULL_LIMIT_PCT) -> mcolors.TwoSlopeNorm:
    limit = hull_limit(values, pct)
    return mcolors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)


def unsigned_norm(values) -> mcolors.Normalize:
    return mcolors.Normalize(vmin=0.0, vmax=hull_limit(values))


# Geo-SMILE geographic sensitivity: the signed Ridge coefficient on ONE sequential scale.
# The geo response is a Wasserstein distance (>= 0), so the sign is not a direction of
# prediction change; a lower value means a lower relative contribution to the coalition
# W1 response. Smallest coefficient -> lightest, largest -> darkest; zero is not privileged.
GEO_SENS_LABEL = "Geo-SMILE geographic sensitivity coefficient"
# Starts at a pale pink, not white, so the lowest units stay visible on the basemap.
GEO_SENS_CMAP = mcolors.LinearSegmentedColormap.from_list("geo_sensitivity", ["#FBE0EA", vs.PINK, "#8A0033"])
GEO_SENS_NOTE = ("Lighter = lower, darker = higher relative contribution to the coalition W1 "
                 "response; the sign is not a direction of prediction change.")


def geo_norm(values, pct: float = HULL_LIMIT_PCT) -> mcolors.Normalize:
    """Sequential norm from the smallest coefficient to the `pct` percentile (top capped)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    lo = float(v.min()) if len(v) else 0.0
    hi = float(np.percentile(v, pct)) if len(v) else 1.0
    return mcolors.Normalize(vmin=lo, vmax=max(hi, lo + 1e-12))


def hull_style():
    """Matplotlib defaults, as Hull's map script runs (it never applies viz_style)."""
    return plt.style.context("default")


def hull_colorbar(fig, ax, cmap, norm, label: str, shrink: float = 0.68) -> None:
    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    mappable.set_array([])
    bar = fig.colorbar(mappable, ax=ax, shrink=shrink, pad=0.015)
    bar.set_label(label, fontsize=9, color=INK_MUTED)


def add_footer(fig, ax, text: str, fontsize: float = 7.0, width: int = FOOTER_WIDTH) -> None:
    """Hull's grey footnote, wrapped and set just under the map rather than at the page foot."""
    import textwrap

    ax.apply_aspect()
    fig.text(0.5, ax.get_position().y0 - 0.012, textwrap.fill(text, width), ha="center", va="top",
             fontsize=fontsize, color=INK_MUTED)


def map_footer(city: str, n_units: int, extra: str = "") -> str:
    parts = [f"{n_units:,} {UNIT_NOUN[city]}, all explained. {CITY_SOURCE[city]}; black box XGBoost.",
             extra or "SMILE Ridge coefficients from Wasserstein prediction shifts. Not causal effects."]
    return " ".join(parts)


def hull_map(city: str, units: pd.DataFrame, values, *, title: str, cbar_label: str, path: Path,
             signed: bool = True, norm=None, footer: str | None = None, pdf: bool = False) -> None:
    """One Hull-style choropleth (points for Seattle), on the basemap."""
    with hull_style():
        fig, ax = plt.subplots(figsize=CITY_MAP_FIGSIZE.get(city, MAP_FIGSIZE))
        cmap = HULL_DIVERGING if signed else HULL_SEQUENTIAL
        norm = norm or (signed_norm(values) if signed else unsigned_norm(values))
        draw_units(ax, city, units, values, cmap, norm, edge_width=0.12)
        add_basemap(ax, city)
        ax.set_axis_off()
        ax.set_title(title, fontsize=12, fontweight="bold", color=INK, pad=8)
        hull_colorbar(fig, ax, cmap, norm, cbar_label)
        add_footer(fig, ax, footer or map_footer(city, len(units)))
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=MAP_DPI, bbox_inches="tight", facecolor="white")
        if pdf:
            fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved: {path}")

diverging_norm = vs.diverging_norm
sequential_norm = vs.sequential_norm
apply_style = vs.apply_style


def save(fig, path: Path, pdf: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vs.savefig(fig, path, dpi=MAP_DPI)
    if pdf:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def text_on(rgba) -> str:
    """Ink or white, whichever clears contrast on a filled cell."""
    r, g, b = rgba[:3]
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5 else "#FFFFFF"


def emphasis_barh(ax, labels, values, highlight: str, xlim, note: set[str]) -> None:
    """Horizontal bars with one highlighted item; values labelled only where they matter."""
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.62, edgecolor=PANEL, linewidth=1.0,
            color=[ACCENT if lab == highlight else MUTED_MARK for lab in labels])
    ax.set_yticks(y, labels)
    ax.set_xlim(*xlim)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK_MUTED, linewidth=0.8)
    span = xlim[1] - xlim[0]
    for yi, lab, val in zip(y, labels, values):
        if lab in note and np.isfinite(val):
            ax.text(val + span * 0.012, yi, f"{val:.3f}", va="center", ha="left", fontsize=9,
                    color=INK if lab == highlight else INK_MUTED,
                    fontweight="bold" if lab == highlight else "normal")


# --------------------------------------------------------------------------
# Maps
# --------------------------------------------------------------------------

_GEOMETRY_CACHE: dict[str, object] = {}


def unit_geometry(city: str):
    """Chicago tract polygons keyed by unit_id; None for point-based Seattle."""
    if city != "chicago":
        return None
    if city not in _GEOMETRY_CACHE:
        import geopandas as gpd
        from city_data import load_city

        frame = load_city(city).frame
        _GEOMETRY_CACHE[city] = gpd.GeoDataFrame(
            {"unit_id": frame["tract_id"].astype(str)}, geometry=frame.geometry, crs=UNIT_CRS[city])
    return _GEOMETRY_CACHE[city]


def draw_units(ax, city: str, units: pd.DataFrame, values, cmap, norm, *, point_size: float | None = None,
               edge_width: float = 0.15) -> None:
    """Colour every unit by `values` (aligned with `units`): polygons or points."""
    values = np.asarray(values, dtype=float)
    geometry = unit_geometry(city)
    if geometry is not None:
        shapes = geometry.set_index("unit_id").loc[units["unit_id"].astype(str)].reset_index()
        shapes = shapes.assign(value=values)
        base = shapes[np.isnan(values)]
        if len(base):
            base.plot(ax=ax, color=CONTEXT, edgecolor="white", linewidth=edge_width)
        shapes[~np.isnan(values)].plot(ax=ax, column="value", cmap=cmap, norm=norm,
                                      edgecolor="white", linewidth=edge_width)
    else:
        x_col, y_col = [c for c in units.columns if c.startswith("UTM_")][:2]
        x, y = units[x_col].to_numpy(), units[y_col].to_numpy()
        size = point_size if point_size is not None else (2.0 if len(units) > 5000 else 10.0)
        missing = np.isnan(values)
        if missing.any():  # context units (not scored, or excluded) sit underneath in gray
            ax.scatter(x[missing], y[missing], color=CONTEXT, s=size, linewidths=0, rasterized=True)
        valid = np.flatnonzero(~missing)
        # Extremes drawn last so they are not buried under the near-neutral majority.
        order = valid[np.argsort(np.abs(np.asarray(norm(values[valid])) - 0.5))]
        ax.scatter(x[order], y[order], c=values[order], cmap=cmap, norm=norm, s=size,
                   linewidths=0, rasterized=True)
    ax.set_aspect("equal")


def draw_categories(ax, city: str, units: pd.DataFrame, labels: pd.Series, top: list[str]) -> None:
    """Categorical map: up to three named categories plus a gray 'Other'."""
    geometry = unit_geometry(city)
    colour = {name: MAP_CATEGORIES[i] for i, name in enumerate(top)}
    for name in [*top, "Other"]:
        mask = (labels == name).to_numpy() if name != "Other" else ~labels.isin(top).to_numpy()
        if not mask.any():
            continue
        fill = colour.get(name, CONTEXT)
        if geometry is not None:
            shapes = geometry.set_index("unit_id").loc[units.loc[mask, "unit_id"].astype(str)].reset_index()
            shapes.plot(ax=ax, color=fill, edgecolor=PANEL, linewidth=0.15)
        else:
            x_col, y_col = [c for c in units.columns if c.startswith("UTM_")][:2]
            ax.scatter(units.loc[mask, x_col], units.loc[mask, y_col], color=fill,
                       s=2.0 if len(units) > 5000 else 10.0, linewidths=0, rasterized=True)
        ax.scatter([], [], color=fill, s=60, label=name)
    ax.set_aspect("equal")


def add_basemap(ax, city: str) -> None:
    # CARTO Positron tiles (used by the original city scripts) now come back stamped
    # "API KEY REQUIRED"; Esri's light gray canvas is keyless, unlabelled and neutral.
    # Drawn at reduced alpha so the diverging scale's gray midpoint stays distinct from it.
    import contextily as ctx

    for attempt in (1, 2):  # tile reads fail transiently when memory is tight
        try:
            ctx.add_basemap(ax, crs=UNIT_CRS[city], source=ctx.providers.Esri.WorldGrayCanvas,
                            attribution_size=5, zorder=0, alpha=0.55, zoom=BASEMAP_ZOOM.get(city, "auto"))
            return
        except Exception as exc:  # tiles need network access; maps stay readable without them
            if attempt == 2:
                print(f"  basemap skipped ({type(exc).__name__})")


def tight(fig, reserve: float = 0.5) -> None:
    """tight_layout that reserves room for a suptitle instead of letting it collide
    with the first row of panel titles. The reserve is a fixed height in inches, so it
    works for a 4-inch one-row figure and a 15-inch grid alike."""
    top = 1.0
    if fig._suptitle is not None:
        top = 1.0 - reserve / fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, 0, 1, top))


def colorbar(fig, ax, cmap, norm, label: str, orientation: str = "horizontal") -> None:
    """Horizontal under maps (no axes to collide with); vertical beside charts, whose
    x tick labels and axis title would otherwise sit underneath a horizontal bar."""
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    if orientation == "vertical":
        bar = fig.colorbar(mappable, ax=ax, orientation="vertical", fraction=0.03, pad=0.02)
    else:
        bar = fig.colorbar(mappable, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, shrink=0.8)
    bar.set_label(label, color=INK, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=INK_MUTED, length=0)


def finish_map(ax, title: str) -> None:
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=11)
