"""
Shared visual style for the Geo-SMILE static maps and charts.

Colours match the interactive HTML location-feature maps built by
interpreter LLM/map_pipeline*/0N_build_final_html.py:
    --lower (bold blue)  #1E88E5
    --raise (pink)       #FF0051
    diverging legend gradient: blue -> white -> pink

The bold blue is reused everywhere a single accent colour is needed
(bars, lines, markers); the blue/white/pink diverging scale is reused
for every signed (positive/negative effect) map or chart.
"""
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Core palette (lifted directly from the HTML build script's :root colours)
# ---------------------------------------------------------------------------
BLUE = "#1E88E5"        # bold blue -- "lower"/negative anchor, primary accent
PINK = "#FF0051"        # "raise"/positive anchor
TEAL = "#147D74"        # secondary accent (HTML --accent)
INK = "#12171C"
INK_MUTED = "#57646D"
BG = "#F1F4F6"
PANEL = "#FFFFFF"
BORDER = "#D3DBE0"

CATEGORY_COLORS = [BLUE, PINK, TEAL, INK_MUTED]

DIVERGING_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "geosmile_diverging", [BLUE, "#FFFFFF", PINK]
)

# Sequential ramp built off the same bold blue, for magnitude-only (unsigned) values
SEQUENTIAL_BLUE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "geosmile_blue_seq", ["#EAF3FC", BLUE, "#0B3D63"]
)

# Sequential ramp into the "positive" pink anchor, for magnitude-only (unsigned,
# always >= 0) values such as absolute sensitivity/importance -- there is no
# sign to diverge around, so these use white -> bold pink rather than the
# blue/white/pink diverging scale.
SEQUENTIAL_PINK_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "geosmile_pink_seq", ["#FFFFFF", PINK, "#8A0033"]
)


def apply_style():
    """Apply a shared rcParams theme matching the HTML report's light panel look."""
    plt.rcParams.update({
        "figure.facecolor": PANEL,
        "axes.facecolor": PANEL,
        "savefig.facecolor": PANEL,
        "axes.edgecolor": BORDER,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "axes.grid": True,
        "grid.color": BORDER,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.7,
        "axes.axisbelow": True,
        "font.size": 11,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
    })


def diverging_norm(values, center=0.0, pct=90):
    """Symmetric TwoSlopeNorm so 0 always maps to white, matching the HTML legend.

    Scaled to a percentile of |values| rather than the true max: local-effect
    distributions are long-tailed (most points near zero, a few large
    outliers), so anchoring to the true max washes out the bulk of points to
    near-white. Values beyond the percentile clip to full saturation instead.
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    vmax = max(float(np.percentile(np.abs(v), pct)), 1e-9)
    return mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=center, vmax=vmax)


def sequential_norm(values, pct=90):
    """Linear 0..vmax norm for magnitude-only (unsigned) values, percentile-capped
    the same way as diverging_norm so long-tailed distributions don't wash out."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    vmax = max(float(np.percentile(v, pct)), 1e-9)
    return mcolors.Normalize(vmin=0.0, vmax=vmax)


def savefig(fig, path, dpi=200):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved: {path}")
