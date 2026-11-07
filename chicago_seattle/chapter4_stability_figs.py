"""chapter4_stability_figs.py -- figures for the ATT stability test.

Two things the evaluation section asserts but never shows:

  stability_holdout_maps.pdf      WHERE each direction's cluster sits. One panel per city:
                                  every unit in grey, the four held-out clusters coloured
                                  by direction, the anchor unit ringed. Only the reported
                                  anchor policy is drawn -- the quietest cluster along
                                  each edge.
  stability_schematic.pdf         WHAT the test does: hold out a cluster, retrain,
                                  explain, add the cluster back as one new geo player,
                                  and compare the two rankings. The feature players are
                                  untouched throughout, which is why their top-3 overlap
                                  is the test's control rather than a null result.

    py -3.13 chapter4_stability_figs.py

Reads outputs/<city>/stability_heldout_units.csv and stability_boundary_holdout.csv;
nothing is recomputed.
"""

from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figure_style as fs  # noqa: E402

PREFIX = {"seattle": "sea", "chicago": "chi"}
WIDTH_IN = 170 / 25.4
# One colour per direction: the project's blue and pink plus two that stay distinct from
# them in print.
DIRECTION = {"north": "#1E88E5", "south": "#FF0051", "east": "#F2A900", "west": "#00A98F"}


def _draw_city(ax, city: str, policy: str) -> tuple[int, int, int]:
    """One city's held-out clusters on `ax`. Returns (n_units, cluster size, geo players)."""
    src = fs.OUT / city
    units = pd.read_csv(src / "units_explanations.csv", dtype={"unit_id": str})
    held = pd.read_csv(src / "stability_heldout_units.csv", dtype={"unit_id": str})
    runs = pd.read_csv(src / "stability_boundary_holdout.csv")
    x_col = "UTM_X" if "UTM_X" in held.columns else "x_coord"
    y_col = "UTM_Y" if "UTM_Y" in held.columns else "y_coord"

    # Every unit in context grey; draw_units paints NaN values with the context colour.
    fs.draw_units(ax, city, units, np.full(len(units), np.nan), fs.HULL_DIVERGING,
                  fs.signed_norm(np.array([-1.0, 1.0])), edge_width=0.05,
                  point_size=1.2 if len(units) > 5000 else None)
    for direction, part in held[held["anchor_policy"] == policy].groupby("direction"):
        ax.scatter(part[x_col], part[y_col], s=9 if len(part) > 20 else 110,
                   color=DIRECTION[direction], linewidths=0, zorder=4)
        anchor = part[part["is_anchor"]]
        ax.scatter(anchor[x_col], anchor[y_col], s=150, facecolor="none",
                   edgecolor=fs.INK, linewidth=1.4, zorder=5)
    ax.set_axis_off()
    return len(units), int(runs["n_heldout"].iloc[0]), int(runs["geo_n_players"].iloc[0])


def holdout_map(policy: str = "unimportant") -> None:
    """Both cities' hold-out clusters side by side, one panel each.

    Only the reported anchor policy is drawn: the quietest cluster along each edge, which
    is the one the stability table reports.
    """
    dest = fs.OUT / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 5.4))
        sizes = {}
        for ax, city in zip(axes, ("seattle", "chicago")):
            n_units, n_held, n_players = _draw_city(ax, city, policy)
            sizes[city] = (n_units, n_held, n_players)
            noun = fs.UNIT_NOUN[city] if n_held > 1 else fs.UNIT_NOUN[city].rstrip("s")
            ax.set_title(f"{city.title()} — {n_held} {noun} per cluster",
                         fontsize=11, fontweight="bold", color=fs.INK, pad=6)

        handles = [mpatches.Patch(color=colour, label=name.title())
                   for name, colour in DIRECTION.items()]
        handles.append(plt.Line2D([], [], marker="o", markerfacecolor="none",
                                  markeredgecolor=fs.INK, linestyle="none", markersize=9,
                                  label="anchor unit"))
        fig.suptitle("Boundary hold-out: which units each direction removes",
                     fontsize=13, fontweight="bold", color=fs.INK)
        fs.tight(fig, reserve=0.45)
        fig.subplots_adjust(bottom=0.16)
        fig.legend(handles=handles, frameon=False, fontsize=9, ncols=5, loc="upper center",
                   bbox_to_anchor=(0.5, 0.135))
        fig.text(0.5, 0.012, textwrap.fill(
            "Each run removes one cluster, retrains the black box on what is left, explains that "
            "reduced study area, then adds the cluster back as one new geo player and compares "
            "the two rankings. The cluster is anchored on the quietest part of each edge -- the "
            "units the baseline geo ranking scores closest to zero -- so that what is added back "
            f"is a minor perturbation. The geo branch then has {sizes['seattle'][2]} players in "
            f"Seattle and {sizes['chicago'][2]} in Chicago; "
            f"{sizes['seattle'][0]:,} sales and {sizes['chicago'][0]} tracts are drawn as "
            "context.", 130),
            ha="center", va="top", fontsize=7.5, color=fs.INK_MUTED)
        out = dest / "stability_holdout_maps.png"
        fig.savefig(out, dpi=250, bbox_inches="tight", facecolor="white")
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved: {out.with_suffix('.pdf')}")


def schematic() -> None:
    """What the boundary hold-out does, and why the feature ranking is the control."""
    dest = fs.OUT / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    box = dict(boxstyle="round,pad=0.4", linewidth=1.2)
    arrow = dict(arrowstyle="-|>", color=fs.INK, linewidth=1.3)
    # Laid out on a grid with every label wrapped to a fixed width, so the boxes cannot
    # grow into each other the way hand-placed ones did.
    top, bottom = 2.45, 0.80
    xs = [1.5, 4.3, 7.1, 9.9]
    half = 1.45  # half-width allowed per box, so arrows start and end clear of the edges

    with fs.hull_style():
        fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.1))
        ax.set_xlim(0.0, 11.4)
        ax.set_ylim(-0.75, 3.15)
        ax.set_axis_off()

        def node(x, y, text, face, edge, width=19, size=8.0):
            ax.text(x, y, "\n".join(textwrap.wrap(text, width)), ha="center", va="center",
                    fontsize=size, color=fs.INK, zorder=3,
                    bbox={**box, "facecolor": face, "edgecolor": edge})

        node(xs[0], top, "Full study area, $n$ units", "#EFF3F7", fs.BORDER)
        node(xs[1], top, "Hold out one edge cluster (N / S / E / W)", "#EFF3F7", fs.BORDER)
        node(xs[2], top, "Retrain the black box on the retained units", "#EFF3F7", fs.BORDER)
        node(xs[3], top, "Explain the reduced area", "#DCE9F7", fs.ACCENT)
        node(xs[2], bottom, "Add the cluster back as ONE new geo player", "#FFE0EA", fs.SECOND)
        node(xs[1], bottom, "Re-explain and compare the two rankings", "#EFF3F7", fs.BORDER)

        for start, end in (((xs[0] + half, top), (xs[1] - half, top)),
                           ((xs[1] + half, top), (xs[2] - half, top)),
                           ((xs[2] + half, top), (xs[3] - half, top)),
                           ((xs[3], top - 0.32), (xs[2] + half, bottom + 0.12)),
                           ((xs[2] - half, bottom), (xs[1] + half, bottom))):
            ax.annotate("", xy=end, xytext=start, arrowprops=arrow)

        ax.annotate("", xy=(xs[0] + 0.15, bottom), xytext=(xs[1] - half, bottom),
                    arrowprops=arrow)
        ax.text(xs[0] + 0.05, bottom + 0.18, "geo: $J@20$, Spearman,\nrank of the new player",
                ha="center", va="bottom", fontsize=7.5, color=fs.SECOND, fontweight="bold")
        ax.text(xs[0] + 0.05, bottom - 0.20, "feature: $J@3$, Spearman\n(the control)",
                ha="center", va="top", fontsize=7.5, color=fs.ACCENT, fontweight="bold")

        ax.text(0.0, -0.72, "\n".join(textwrap.wrap(
            "The feature players are the same set before and after, and the retrained black box "
            "is shared between the two explanations, so any movement in the feature ranking comes "
            "from the changed study area alone — which is why a top-3 overlap of 1.000 is "
            "the test passing rather than a null result. The geo branch is the side that must "
            "absorb a genuinely new player.", 120)),
            ha="left", va="bottom", fontsize=7.5, color=fs.INK_MUTED)
        ax.set_title("ATT stability: the boundary hold-out protocol", loc="left", fontsize=11,
                     fontweight="bold", color=fs.INK)
        fs.tight(fig)
        out = dest / "stability_schematic.png"
        fig.savefig(out, dpi=fs.MAP_DPI, facecolor="white")
        fig.savefig(out.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)
    print(f"Saved: {out.with_suffix('.pdf')}")


HELD_BLUE = "#1E88E5"


def _draw_city_blue(ax, city: str, policy: str) -> tuple[int, int, int]:
    """One city's held-out clusters in a single blue, each named by a text label."""
    src = fs.OUT / city
    units = pd.read_csv(src / "units_explanations.csv", dtype={"unit_id": str})
    held = pd.read_csv(src / "stability_heldout_units.csv", dtype={"unit_id": str})
    runs = pd.read_csv(src / "stability_boundary_holdout.csv")
    runs = runs[runs["anchor_policy"] == policy].set_index("direction")
    held = held[held["anchor_policy"] == policy]
    x_col = "UTM_X" if "UTM_X" in held.columns else "x_coord"
    y_col = "UTM_Y" if "UTM_Y" in held.columns else "y_coord"

    fs.draw_units(ax, city, units, np.full(len(units), np.nan), fs.HULL_DIVERGING,
                  fs.signed_norm(np.array([-1.0, 1.0])), edge_width=0.05,
                  point_size=1.2 if len(units) > 5000 else None)
    geometry = fs.unit_geometry(city)
    if geometry is not None:  # areal units: fill the held-out polygons themselves
        shapes = geometry[geometry["unit_id"].astype(str).isin(held["unit_id"])]
        shapes.plot(ax=ax, color=HELD_BLUE, edgecolor=fs.INK, linewidth=0.6, zorder=4)
    ax.set_axis_off()
    ax.set_aspect("equal")
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    # The map takes the middle of the panel; labels sit in a column on each side, in axes
    # fraction, clusters west of the map centre labelled on the left and the rest on the right.
    span = x1 - x0
    ax.set_xlim(x0 - 0.8 * span, x1 + 0.8 * span)
    ax.set_ylim(y0 - 0.03 * (y1 - y0), y1 + 0.03 * (y1 - y0))
    xmid = (x0 + x1) / 2
    to_frac = lambda y: (y - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])  # noqa: E731
    centres = {d: (p[x_col].median(), p[y_col].median()) for d, p in held.groupby("direction")}
    for d, part in held.groupby("direction"):
        if geometry is None:
            ax.scatter(part[x_col], part[y_col], s=8, color=HELD_BLUE, linewidths=0, zorder=4)
        else:
            ax.scatter(part[x_col], part[y_col], s=40, color=HELD_BLUE, edgecolor=fs.INK,
                       linewidth=0.6, zorder=5)
    for side in (-1, 1):
        names = sorted((d for d, (cx, _) in centres.items() if (cx < xmid) == (side < 0)),
                       key=lambda d: -centres[d][1])
        ys = []
        for d in names:
            y = min(to_frac(centres[d][1]), 0.95)
            if ys and ys[-1] - y < 0.16:
                y = ys[-1] - 0.16
            ys.append(y)
        for d, y in zip(names, ys):
            run = runs.loc[d]
            ax.annotate(f"{d.title()}\nrank {int(run['geo_added_rank'])} / {int(run['geo_n_players'])}",
                        xy=centres[d], xycoords="data",
                        xytext=(0.33 if side < 0 else 0.67, y), textcoords="axes fraction",
                        fontsize=8, color=fs.INK, ha="right" if side < 0 else "left", va="center",
                        zorder=6,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=HELD_BLUE, linewidth=0.9),
                        arrowprops=dict(arrowstyle="-", color=fs.INK, linewidth=0.7, shrinkA=0, shrinkB=3))
    return len(units), int(runs["n_heldout"].iloc[0]), int(runs["geo_n_players"].iloc[0])


def holdout_map_blue(policy: str = "unimportant") -> None:
    """The hold-out map with every held-out cluster in one blue, named by text labels."""
    dest = fs.OUT / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN * 1.4, 5.0))
        sizes = {}
        for ax, city in zip(axes, ("seattle", "chicago")):
            sizes[city] = _draw_city_blue(ax, city, policy)
            n_held = sizes[city][1]
            noun = fs.UNIT_NOUN[city] if n_held > 1 else fs.UNIT_NOUN[city].rstrip("s")
            titles = getattr(fig, "_titles", [])
            titles.append(f"{city.title()} — {n_held} {noun} held out per run")
            fig._titles = titles
        fig.subplots_adjust(left=0.0, right=1.0, top=0.95, bottom=0.17, wspace=0.0)
        for x, title in zip((0.25, 0.75), fig._titles):  # one baseline for both titles
            fig.text(x, 0.97, title, ha="center", va="top", fontsize=11, fontweight="bold", color=fs.INK)
        fig.text(0.5, 0.13, textwrap.fill(
            "Blue = the units held out in each directional run. Each run removes one cluster, retrains "
            "the black box on the rest, explains that reduced study area, then adds the cluster back as one "
            "new geo player; the label gives its rank in the signed GeoSensitivity ranking (rank 1 = "
            "highest signed coefficient). Clusters were "
            "chosen near each edge where the baseline geo coefficient is closest to zero, a "
            "perturbation-size heuristic rather than the GeoSensitivity ranking. Geo players after "
            f"re-admission: {sizes['seattle'][2]} in Seattle, {sizes['chicago'][2]} in Chicago; "
            f"{sizes['seattle'][0]:,} sales and {sizes['chicago'][0]} tracts drawn in grey.", 130),
            ha="center", va="top", fontsize=7.5, color=fs.INK_MUTED)
        out = dest / "stability_holdout_maps_blue.png"
        fig.savefig(out, dpi=250, bbox_inches="tight", facecolor="white")
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved: {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    schematic()
    holdout_map()
    holdout_map_blue()
