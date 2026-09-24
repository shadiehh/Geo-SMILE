"""chapter4_attribution_pairs.py -- per-unit attribution maps, Geo-SMILE beside its
external benchmark, one pair per player.

Each city is compared against the method of the study its data and model come from:

    seattle   GeoShapley, primary + location synergy (the estimand-matched quantity,
              Section sec:sea-geoshapley), from geoshapley/geoshapley_values.csv
    chicago   Li (2022) TreeSHAP phi_i, from shap/treeshap_values.csv

Each pair shares one symmetric scale capped at the 90th percentile of |value| over both
its panels, so colour is comparable within a pair but not between players; the cap is
printed after the player's name. No basemap by default: at this panel size the tiles
obscure the units, and eighteen tile rasters exhaust memory on this machine.

    py -3.13 chapter4_attribution_pairs.py seattle chicago
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figure_style as fs  # noqa: E402

WIDTH_IN = 170 / 25.4
BENCHMARK = {
    # city: (values file, column prefix, panel label, what the footer calls it)
    "seattle": (Path("geoshapley") / "geoshapley_values.csv", "svc__", "GeoShapley",
                "the GeoShapley primary effect plus its location synergy, the "
                "estimand-matched quantity"),
    "chicago": (Path("shap") / "treeshap_values.csv", "phi__", "TreeSHAP",
                "the Li (2022) TreeSHAP value for the same feature"),
}


def attribution_map_pairs(city: str, dest: Path | None = None, *, n_pairs_per_row: int = 3,
                          basemap: bool = False, name: str | None = None) -> Path:
    src = fs.OUT / city
    dest = dest or (src / "chapter4_figs")
    dest.mkdir(parents=True, exist_ok=True)
    relative, prefix, label, described = BENCHMARK[city]

    units = pd.read_csv(src / "units_explanations.csv", dtype={"unit_id": str})
    players = [c[len("feature_a__"):] for c in units.columns
               if c.startswith("feature_a__") and not c.endswith("local_r2")]
    wanted = ["unit_id"] + [f"{prefix}{p}" for p in players]
    benchmark = pd.read_csv(src / relative, dtype={"unit_id": str},
                            usecols=lambda c: c in wanted)
    benchmark = benchmark.set_index("unit_id").loc[units["unit_id"]]

    effects = units[[f"feature_a__{p}" for p in players]]
    effects.columns = players
    order = list(effects.abs().mean().sort_values(ascending=False).index)
    rows = int(np.ceil(len(order) / n_pairs_per_row))
    dot = 1.2 if len(units) > 5000 else None

    with fs.hull_style():
        fig, axes = plt.subplots(rows, 2 * n_pairs_per_row,
                                 figsize=(WIDTH_IN, 2.0 * rows), squeeze=False,
                                 gridspec_kw=dict(hspace=0.30, wspace=0.04))
        placed = []
        for i, player in enumerate(order):
            smile = effects[player].to_numpy(dtype=float)
            other = benchmark[f"{prefix}{player}"].to_numpy(dtype=float)
            norm = fs.signed_norm(np.concatenate([smile, other]), pct=90)
            left = axes[i // n_pairs_per_row][2 * (i % n_pairs_per_row)]
            right = axes[i // n_pairs_per_row][2 * (i % n_pairs_per_row) + 1]
            for ax, values in ((left, smile), (right, other)):
                fs.draw_units(ax, city, units, values, fs.HULL_DIVERGING, norm,
                              edge_width=0.05, point_size=dot)
                if basemap:
                    fs.add_basemap(ax, city)
                    for stamp in list(ax.texts):  # one attribution per panel is too many
                        stamp.remove()
                ax.set_axis_off()
            wrapped = "\n".join(textwrap.wrap(fs.PLAYER_LABELS.get(player, player), 17))
            # Players span three orders of magnitude here; two decimals turns waterfront's
            # cap into "0.00", which says nothing about what full colour means.
            cap = norm.vmax
            digits = 2 if cap >= 0.1 else 3 if cap >= 0.01 else 4
            placed.append((left, right, f"{wrapped}  ($\\pm${cap:.{digits}f})"))
        for ax in axes.flat[2 * len(order):]:
            ax.set_visible(False)

        fig.suptitle(f"{city.title()} — per-{fs.UNIT_NOUN[city].rstrip('s')} feature "
                     f"attributions, Geo-SMILE against {label}",
                     fontsize=11, fontweight="bold", color=fs.INK)
        fs.tight(fig, reserve=0.75)
        # After the layout pass, and against the box the equal aspect actually leaves
        # behind (get_position() still reports the pre-aspect cell, which is taller).
        for left, right, text in placed:
            left.apply_aspect(), right.apply_aspect()
            lb = left.get_position(original=False)
            rb = right.get_position(original=False)
            for box, method in ((lb, "Geo-SMILE"), (rb, label)):
                fig.text(0.5 * (box.x0 + box.x1), box.y1 + 0.002, method, ha="center",
                         va="bottom", fontsize=7.0, color=fs.INK_MUTED)
            fig.text(0.5 * (lb.x0 + rb.x1), lb.y1 + 0.018, text, ha="center", va="bottom",
                     fontsize=8.0, fontweight="bold", color=fs.INK)

        fig.text(0.5, -0.004, textwrap.fill(fs.map_footer(
            city, len(units),
            f"Left of each pair: the coordinate-excluded branch's per-{fs.UNIT_NOUN[city].rstrip('s')} "
            f"local coefficient. Right: {described}, from the same fitted XGBoost. Each pair "
            "shares one symmetric scale capped at the 90th percentile of |value| over both "
            "panels (the cap is given after the feature name), so colour intensity compares "
            "within a pair but not between features. No basemap: at this panel size the tiles "
            "obscure the units. Not causal effects."), 135),
            ha="center", va="top", fontsize=7.5, color=fs.INK_MUTED)
        out = dest / (name or f"{'sea' if city == 'seattle' else 'chi'}_feature_maps_pairs.png")
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved: {out.with_suffix('.pdf')}")
    return out.with_suffix(".pdf")


if __name__ == "__main__":
    for target in sys.argv[1:] or ["seattle", "chicago"]:
        attribution_map_pairs(target)
