"""chapter4_jaccard.py -- the Jaccard set-overlap results as box plots, for either city.

Three distributions, each an overlap between a top-k set and the same set recovered
under a perturbation of the protocol:

  Feature top-3, hold-out stability    8 runs (4 edge directions x 2 anchor policies)
  Geo top-k, hold-out stability        8 runs, same design
  Geo top-20%, seed consistency       10 pairs (all pairs of 5 independently seeded runs)

The first two come from stability_boundary_holdout.csv; the third is recomputed here
from geo/consistency_runs.csv, whose last column is the seed and is NOT a player.

    py -3.13 chapter4_jaccard.py seattle chicago

Writes <city>_jaccard_boxes.pdf/.png into outputs/<city>/chapter4_figs/, drawn at the
thesis text size so it sits beside the beeswarm unscaled.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chapter4_beeswarm as cb  # noqa: E402
import figure_style as fs  # noqa: E402

PREFIX = {"seattle": "sea", "chicago": "chi"}
BOX_FILL = "#BFD7F2"  # light tint of the project blue, dark edge over it


def seed_pair_jaccard(city: str, fraction: float = 0.2) -> list[float]:
    """Top-20% overlap between every pair of independently seeded geo runs."""
    runs = pd.read_csv(fs.OUT / city / "geo" / "consistency_runs.csv")
    runs = runs.drop(columns=[c for c in ("seed",) if c in runs.columns])
    k = max(1, int(round(fraction * runs.shape[1])))
    tops = [set(runs.iloc[i].nlargest(k).index) for i in range(len(runs))]
    return [len(a & b) / len(a | b) for a, b in itertools.combinations(tops, 2)]


def jaccard_boxes(city: str, dest: Path | None = None, *, text_pt: float = cb.TEXT_PT,
                  width_in: float = 170 / 25.4) -> Path:
    dest = dest or (fs.OUT / city / "chapter4_figs")
    dest.mkdir(parents=True, exist_ok=True)
    stability = pd.read_csv(fs.OUT / city / "stability_boundary_holdout.csv")
    feature_col = next(c for c in stability.columns if c.startswith("feature_jaccard_top"))
    geo_col = next(c for c in stability.columns if c.startswith("geo_jaccard_top"))
    pairs = seed_pair_jaccard(city)

    groups = [
        (f"Geo top-20%\nseed consistency\n({len(pairs)} pairs)", np.asarray(pairs)),
        (f"Geo top-{geo_col.split('top')[1]}\nhold-out stability\n({len(stability)} runs)",
         stability[geo_col].to_numpy()),
        (f"Feature top-{feature_col.split('top')[1]}\nhold-out stability\n({len(stability)} runs)",
         stability[feature_col].to_numpy()),
    ]

    sizes = {"font.size": text_pt, "axes.labelsize": text_pt, "axes.titlesize": text_pt,
             "xtick.labelsize": text_pt, "ytick.labelsize": text_pt * 0.85}
    with fs.hull_style(), plt.rc_context(sizes):
        fig, ax = plt.subplots(figsize=(width_in, 0.95 * len(groups) + 1.6))
        y = np.arange(len(groups))
        ax.boxplot([g[1] for g in groups], positions=y, vert=False, widths=0.45,
                   patch_artist=True, medianprops=dict(color=fs.INK, linewidth=1.6),
                   boxprops=dict(facecolor=BOX_FILL, edgecolor=fs.INK, linewidth=1.1),
                   whiskerprops=dict(color=fs.INK, linewidth=1.1),
                   capprops=dict(color=fs.INK, linewidth=1.1),
                   flierprops=dict(marker="o", markersize=3.5, markerfacecolor=fs.INK,
                                   markeredgecolor="none"))
        for yi, (_, values) in enumerate(groups):
            spread = values.max() - values.min()
            # A set that never moves is a line, not a box; say so rather than leave a bare rule.
            note = (f"{values[0]:.3f} (n={len(values)})" if spread == 0
                    else f"{np.median(values):.3f}")
            ax.text(1.015, yi, note, va="center", ha="left", fontsize=text_pt * 0.72,
                    color=fs.INK_MUTED)
        ax.set_yticks(y, [g[0] for g in groups])
        ax.set_ylim(-0.6, len(groups) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0.5, 1.17)
        ax.set_xticks(np.arange(0.5, 1.01, 0.1))
        ax.set_xlabel("Jaccard overlap with the baseline top-$k$ set")
        ax.set_title(f"{city.title()}: set overlap under the two ATT perturbations",
                     loc="left", fontsize=text_pt)
        fs.tight(fig)
        out = dest / f"{PREFIX[city]}_jaccard_boxes.png"
        fig.savefig(out, dpi=fs.MAP_DPI, facecolor="white")
        fig.savefig(out.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)
    print(f"Saved: {out.with_suffix('.pdf')}")
    return out.with_suffix(".pdf")


if __name__ == "__main__":
    for target in sys.argv[1:] or ["seattle", "chicago"]:
        jaccard_boxes(target)
