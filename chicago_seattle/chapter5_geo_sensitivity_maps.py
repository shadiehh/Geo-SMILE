"""chapter5_geo_sensitivity_maps.py -- the final Chapter 5 GeoSensitivity maps.

Two maps per city, both drawn from the SAME raw signed Ridge coefficient beta of the
geo branch (mask 1 = masked, response = Wasserstein-1). No absolute value is taken
anywhere: the ranking, the colour scale and the annotations all use signed beta.

  *_geo_sensitivity_signed   diverging scale centred at beta = 0, signed colourbar
  *_geo_sensitivity_red      single-hue red sequential scale, min beta lightest, max darkest

Seattle: 100 KMeans groups; each sale is drawn in its group's beta.
Chicago: 795 census tracts; one beta per tract, no clustering.

Both colour scales span the full observed range (no percentile cap), so every unit's
colour is a monotone function of its signed beta and the extremes are not clipped.

Written to outputs/<city>/chapter5_figs/.
Run: py -3.13 chapter5_geo_sensitivity_maps.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figure_style as fs  # noqa: E402

EXPECTED_PLAYERS = {"seattle": 100, "chicago": 795}
TITLE_CITY = {"seattle": "Seattle", "chicago": "Chicago"}
UNIT_NOTE = {
    "seattle": "One signed coefficient per KMeans spatial group (100 groups), drawn on its member sales.",
    "chicago": "One signed coefficient per census tract (795 tracts, no clustering).",
}
SIGN_NOTE = ("Colours show the raw signed geo-branch Ridge coefficient (beta) of the W1 response; "
             "higher beta = higher relative contribution to the coalition W1 response. "
             "The sign does NOT indicate whether predictions increase or decrease.")
TOP_XY = {"seattle": (0.02, 0.30), "chicago": (0.02, 0.10)}  # keeps the rank-1 arrow clear of its box
LABEL = r"Signed GeoSensitivity coefficient $\beta$"


def load(city: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-unit table with each unit's signed beta, plus the signed-beta ranking."""
    src = fs.OUT / city
    imp = pd.read_csv(src / "geo" / "global_importance.csv", dtype={"player": str})
    imp = imp[["player", "coefficient"]]  # signed beta only; abs_coefficient is never read
    imp = imp.sort_values("coefficient", ascending=False, kind="mergesort").reset_index(drop=True)
    imp["rank"] = np.arange(1, len(imp) + 1)

    spatial = ["UTM_X", "UTM_Y"] if city == "seattle" else []
    u = pd.read_csv(src / "units_explanations.csv", dtype={"unit_id": str, "geo_group": str},
                    usecols=["unit_id", "geo_group", "geo_sensitivity", *spatial])

    # --- checks -------------------------------------------------------------------
    assert len(imp) == EXPECTED_PLAYERS[city], f"{city}: {len(imp)} geo players"
    assert imp["player"].is_unique
    beta = imp.set_index("player")["coefficient"]
    assert set(u["geo_group"]) == set(beta.index), f"{city}: unit groups != geo players"
    mapped = u["geo_group"].map(beta).to_numpy()
    assert np.allclose(mapped, u["geo_sensitivity"].to_numpy(), rtol=0, atol=1e-12), \
        f"{city}: geo_sensitivity is not the raw signed beta of the unit's player"
    assert (beta < 0).any(), f"{city}: no negative beta -- values look like |beta|"
    if city == "chicago":
        assert (u["geo_group"] == u["unit_id"]).all(), "chicago: a tract is not its own player"
    u = u.assign(beta=mapped)
    return u, imp


def anchor(city: str, u: pd.DataFrame, player: str) -> tuple[float, float]:
    if city == "seattle":
        members = u[u["geo_group"] == player]
        return float(members["UTM_X"].mean()), float(members["UTM_Y"].mean())
    c = fs.unit_geometry(city).set_index("unit_id").loc[player].geometry.centroid
    return float(c.x), float(c.y)


def draw(city: str, u: pd.DataFrame, imp: pd.DataFrame, style: str, annotate: bool = True) -> None:
    """One map; annotate=False writes the *_plain variant without the rank callouts."""
    values = u["beta"].to_numpy()
    lo, hi = float(imp["coefficient"].min()), float(imp["coefficient"].max())
    if style == "signed":
        cmap = fs.HULL_DIVERGING
        norm = mcolors.TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi)
        scale_note = "Diverging scale centred at beta = 0 (blue below zero, pink above)."
    else:
        cmap = fs.GEO_SENS_CMAP
        norm = mcolors.Normalize(vmin=lo, vmax=hi)
        scale_note = ("Single-hue red sequential scale of the same signed beta: light red = lower beta, "
                      "dark red = higher beta. No absolute values are taken.")
    n = len(imp)
    top, bottom = imp.iloc[0], imp.iloc[-1]
    unit = "group" if city == "seattle" else "tract"

    with fs.hull_style():
        fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE[city])
        fs.draw_units(ax, city, u, values, cmap, norm, edge_width=0.12)
        fs.add_basemap(ax, city)
        ax.set_axis_off()
        ax.set_title(f"{TITLE_CITY[city]} — signed GeoSensitivity", fontsize=12,
                     fontweight="bold", color=fs.INK, pad=8)
        fs.hull_colorbar(fig, ax, cmap, norm, LABEL)

        box = dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=fs.BORDER, alpha=0.92)
        arrow = dict(arrowstyle="-|>", color=fs.INK, linewidth=1.1,
                     connectionstyle="arc3,rad=0.15", shrinkB=6)
        name = (lambda p: f"{unit} {p}") if city == "seattle" else (lambda p: f"tract {p}")
        if annotate:
            ax.annotate(f"Rank 1 of {n}: {name(top['player'])}\nbeta = {top['coefficient']:+.4f} (highest)",
                        xy=anchor(city, u, top["player"]), xycoords="data",
                        xytext=TOP_XY[city], textcoords="axes fraction",
                        fontsize=8.5, color=fs.INK, bbox=box, arrowprops=arrow)
            ax.annotate(f"Rank {n} of {n}: {name(bottom['player'])}\nbeta = {bottom['coefficient']:+.4f} (lowest)",
                        xy=anchor(city, u, bottom["player"]), xycoords="data",
                        xytext=(0.55, 0.92), textcoords="axes fraction",
                        fontsize=8.5, color=fs.INK, bbox=box, arrowprops=arrow)

        fs.add_footer(fig, ax, fs.map_footer(
            city, len(u), f"{UNIT_NOTE[city]} {SIGN_NOTE} {scale_note} "
            f"beta runs {lo:+.4f} to {hi:+.4f}; the colour scale spans that full range. Not causal effects."))
        dest = fs.OUT / city / "chapter5_figs"
        dest.mkdir(parents=True, exist_ok=True)
        stem = dest / f"{city}_geo_sensitivity_{style}{'' if annotate else '_plain'}"
        fig.savefig(stem.with_suffix(".png"), dpi=fs.MAP_DPI, bbox_inches="tight", facecolor="white")
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved: {stem}.png / .pdf")


def main() -> None:
    for city in ("seattle", "chicago"):
        u, imp = load(city)
        print(f"{city}: {len(imp)} signed-beta players, {len(u):,} units; "
              f"beta {imp['coefficient'].min():+.4f} .. {imp['coefficient'].max():+.4f}; "
              f"{int((imp['coefficient'] < 0).sum())} negative; "
              f"rank 1 = {imp.iloc[0]['player']}, rank {len(imp)} = {imp.iloc[-1]['player']}")
        for style in ("signed", "red"):
            draw(city, u, imp, style)
            draw(city, u, imp, style, annotate=False)


if __name__ == "__main__":
    main()
