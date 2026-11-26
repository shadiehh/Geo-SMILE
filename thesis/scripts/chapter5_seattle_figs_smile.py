"""Chapter 5 Seattle figures: fig5 (GeoSensitivity map), fig6 (signed global attributions
and mean local-attribution magnitudes), fig7 (location effect against GeoSensitivity) and
fig16 (location effect against GeoShapley).

Inputs are the coordinate-included Feature branch, the 100-group Geo branch and the
GeoShapley values.

    py -3.13 chapter5_seattle_figs_smile.py
"""
from __future__ import annotations

import _tpaths  # noqa: F401
import sys
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figure_style as fs  # noqa: E402

FEATCI = _tpaths.DATA / "paper1_out"
CS = _tpaths.DATA / "city_outputs"
G2024 = _tpaths.DATA / "geoshapley"
V3 = _tpaths.DATA / "units"
DEST = _tpaths.FIG / "chapter5_seattle_figs_smile"
CITY = "seattle"


def load():
    loc = pd.read_csv(FEATCI / "seattle_s42_featci_coef_local.csv").drop(columns=["Unnamed: 0"], errors="ignore")
    units = pd.read_csv(V3 / "seattle" / "units.csv", dtype={"unit_id": str})
    gs = pd.read_csv(G2024 / "seattle" / "geoshapley_values.csv", dtype={"unit_id": str})
    assert len(loc) == len(units) == len(gs)
    players = [c for c in loc.columns if c != "location"]
    u = units[["unit_id", "geo_group", "UTM_X", "UTM_Y"]].copy()
    u["location"] = loc["location"].to_numpy(float)
    for p in players:
        u[p] = loc[p].to_numpy(float)
    u["phi_geo"] = gs["geo_intrinsic"].to_numpy(float)
    # GeoSensitivity: the 100-group Geo-branch coefficient of each sale's group.
    coef = pd.read_csv(FEATCI / "seattle_s42_geo_coef.csv").set_index("unit")["coef"]
    u["geosensitivity"] = u["geo_group"].astype(str).map(coef).to_numpy(float)
    return u, players


def fig5_geomap(u: pd.DataFrame) -> None:
    with fs.hull_style():
        fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE[CITY])
        values = u["geosensitivity"].to_numpy()
        norm = fs.signed_norm(values, pct=100)
        fs.draw_units(ax, CITY, u, values, fs.HULL_DIVERGING, norm, edge_width=0.12)
        fs.add_basemap(ax, CITY)
        ax.set_axis_off()
        ax.set_title("Seattle — GeoSensitivity (signed, 100 groups)", fontsize=12,
                     fontweight="bold", color=fs.INK, pad=8)
        fs.hull_colorbar(fig, ax, fs.HULL_DIVERGING, norm, "Signed GeoSensitivity coefficient", shrink=0.75)
        fs.save(fig, DEST / "fig5.png", pdf=True)
        plt.close(fig)
    print("Saved fig5")


def fig6_signed_global(u: pd.DataFrame, players: list[str]) -> None:
    all_players = players + ["location"]
    net = u[all_players].mean()
    mag = u[all_players].abs().mean()
    order = mag.sort_values(ascending=True).index

    with fs.hull_style():
        fig, ax = plt.subplots(figsize=(170 / 25.4, 0.42 * len(order) + 1.7))
        y = np.arange(len(order))
        colours = [fs.SECOND if net[p] > 0 else fs.ACCENT for p in order]
        span = float(net.max() - net.min())
        vals = net[order].to_numpy()
        drawn = np.where(np.abs(vals) < 0.008 * span, np.sign(vals) * 0.008 * span, vals)
        ax.barh(y, drawn, height=0.62, color=colours, edgecolor=fs.PANEL, linewidth=1.0, zorder=2)
        ax.scatter(mag[order].to_numpy(), y, color=fs.INK, s=22, zorder=3, label="mean |local effect|")
        ax.axvline(0, color=fs.INK_MUTED, linewidth=0.9)
        ax.set_yticks(y, [fs.PLAYER_LABELS.get(p, p) for p in order])
        ax.set_xlabel("Net mean local attribution / mean |local effect| ($\\log_{10}$ price)")
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        xlo, xhi = ax.get_xlim()
        ax.set_xlim(xlo - 0.12 * (xhi - xlo), xhi + 0.12 * (xhi - xlo))
        for yi, value in zip(y, vals):
            digits = 4 if abs(value) < 0.001 else 3
            ax.text(value + (0.006 if value >= 0 else -0.006) * (1 if span > 0 else 1), yi,
                    f"{value:+.{digits}f}", va="center",
                    ha="left" if value >= 0 else "right", fontsize=7.5, color=fs.INK)
        ax.set_title("Seattle: signed global player attributions (coordinate-included branch)",
                     loc="left", fontsize=9)
        fs.tight(fig)
        fs.save(fig, DEST / "fig6.png", pdf=True)
        plt.close(fig)
    print("Saved fig6")


def fig7_location_vs_sensitivity(u: pd.DataFrame) -> None:
    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 8.2))
        panels = [
            (axes[0], u["location"].to_numpy(), "Location Feature Effect\n(coordinate-included branch)",
             "Signed local coefficient"),
            (axes[1], u["geosensitivity"].to_numpy(), "GeoSensitivity\n(Geo branch, 100 groups)",
             "Signed GeoSensitivity coefficient"),
        ]
        for ax, values, title, label in panels:
            norm = fs.signed_norm(values, pct=100)
            fs.draw_units(ax, CITY, u, values, fs.HULL_DIVERGING, norm, edge_width=0.12, point_size=2.0)
            fs.add_basemap(ax, CITY)
            ax.set_axis_off()
            ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
            fs.hull_colorbar(fig, ax, fs.HULL_DIVERGING, norm, label, shrink=0.8)
        fig.suptitle("Seattle: Location Feature Effect and GeoSensitivity (now strongly, "
                     "inversely associated; Section~5.2.2)", fontsize=10, color=fs.INK)
        fs.tight(fig)
        fs.save(fig, DEST / "fig7.png", pdf=True)
        plt.close(fig)
    print("Saved fig7")


def fig16_location_vs_geoshapley(u: pd.DataFrame) -> None:
    both = np.concatenate([u["phi_geo"].to_numpy(), u["location"].to_numpy()])
    vmax = max(float(np.percentile(np.abs(both), 90)), 1e-9)
    norm = plt.matplotlib.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 8.2))
        panels = [
            (axes[0], u["phi_geo"].to_numpy(), "GeoShapley $\\phi_{\\mathrm{GEO}}$"),
            (axes[1], u["location"].to_numpy(), "Geo-SMILE Location Feature Effect"),
        ]
        for ax, values, title in panels:
            fs.draw_units(ax, CITY, u, values, fs.HULL_DIVERGING, norm, edge_width=0.12, point_size=2.0)
            fs.add_basemap(ax, CITY)
            ax.set_axis_off()
            ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
            fs.hull_colorbar(fig, ax, fs.HULL_DIVERGING, norm, "$\\log_{10}$ price (shared scale)", shrink=0.8)
        fs.tight(fig)
        fs.save(fig, DEST / "fig16.png", pdf=True)
        plt.close(fig)
    print("Saved fig16")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    u, players = load()
    fig5_geomap(u)
    fig6_signed_global(u, players)
    fig7_location_vs_sensitivity(u)
    fig16_location_vs_geoshapley(u)



if __name__ == "__main__":
    main()
