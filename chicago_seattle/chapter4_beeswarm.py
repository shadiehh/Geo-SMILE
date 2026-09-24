"""chapter4_beeswarm.py -- the Chapter 4 beeswarm, for either city.

One packed swarm per player: points are binned on x and stacked alternately above and
below the row centre, and coloured by the SIGN of the attribution (pink raises the
prediction above the baseline, blue lowers it) rather than by the feature's own value,
so the figure reads on the same convention as every map in the chapter.

    py -3.13 chapter4_beeswarm.py seattle
    py -3.13 chapter4_beeswarm.py chicago

Writes Local_FI_<city>_location_excluded.pdf/.png into outputs/<city>/chapter4_figs/.
`chapter4_seattle_figs.py` calls the same function, so the two cities cannot drift.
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

# main.tex: report, 12pt, a4paper, geometry top/bottom 25mm, left 35mm, right 25mm
# -> \textwidth = 210 - 35 - 25 = 150 mm. Drawing at that width and that point size
# makes \includegraphics[width=\textwidth] a 1:1 placement: 12 pt in the figure is
# 12 pt on the page, the same as the body text.
TEXT_WIDTH_IN = 150 / 25.4
TEXT_PT = 12.0


def swarm_offsets(values: np.ndarray, n_bins: int = 140, half: float = 0.40,
                  max_step: float = 0.085) -> np.ndarray:
    """Vertical offsets that pack points into a beeswarm: bin on x, stack in y.

    Points sharing an x-bin are laid out alternately above and below the row centre, so
    each column grows symmetrically. The step is scaled per row so the densest column
    just fills the band (capped, or a sparse row would fan out across the whole band).
    """
    lo, hi = float(np.min(values)), float(np.max(values))
    span = hi - lo
    bins = np.zeros(len(values), dtype=int) if span <= 0 else np.clip(
        ((values - lo) / span * n_bins).astype(int), 0, n_bins - 1)
    index = np.zeros(len(values), dtype=float)
    seen: dict[int, int] = {}
    for i in np.argsort(values, kind="mergesort"):  # deterministic within a bin
        k = seen.get(int(bins[i]), 0)
        seen[int(bins[i])] = k + 1
        index[i] = ((k + 1) // 2) * (1.0 if k % 2 else -1.0)
    reach = float(np.abs(index).max())
    step = min(half / reach, max_step) if reach else 0.0
    return index * step


def beeswarm_signed(city: str, dest: Path | None = None, *, branch: str = "feature_a",
                    n_sample: int | None = None, seed: int = 0, name: str | None = None,
                    width_in: float = TEXT_WIDTH_IN, text_pt: float = TEXT_PT,
                    row_in: float = 0.46) -> Path:
    """Draw the sign-coloured beeswarm for one city's coordinate-excluded branch.

    Drawn at `width_in` with the thesis body size, so an \\includegraphics at that same
    width places it unscaled and its labels match the surrounding prose. Every unit is
    plotted unless `n_sample` is given; the dot size shrinks with the count so a dense
    row stays a swarm rather than a blot.

    `row_in` is the height each player gets: lowering it widens the figure's aspect
    without touching the text size, which is the only way to get a wider plot while the
    width is pinned to the text block.
    """
    dest = dest or (fs.OUT / city / "chapter4_figs")
    dest.mkdir(parents=True, exist_ok=True)
    units = pd.read_csv(fs.OUT / city / "units_explanations.csv", dtype={"unit_id": str})
    columns = [c for c in units.columns if c.startswith(f"{branch}__") and not c.endswith("local_r2")]
    effects = units[columns]
    effects.columns = [c.split("__")[1] for c in columns]
    order = list(effects.abs().mean().sort_values(ascending=False).index)
    sample = effects if n_sample is None or len(effects) <= n_sample else \
        effects.sample(n_sample, random_state=seed)

    noun = fs.UNIT_NOUN[city]
    shown = (f"all {len(sample):,} {noun}" if len(sample) == len(effects)
             else f"{len(sample):,} sampled {noun}")
    limit = float(np.abs(sample.to_numpy()).max()) * 1.06
    decimals = 3 if limit < 0.5 else 2
    dot = 6.5 if len(sample) <= 3000 else max(0.9, 6.5 * (3000 / len(sample)) ** 0.7)
    labels = ["\n".join(textwrap.wrap(fs.PLAYER_LABELS.get(p, p), 20)) for p in order]

    sizes = {"font.size": text_pt, "axes.labelsize": text_pt, "axes.titlesize": text_pt,
             "xtick.labelsize": text_pt, "ytick.labelsize": text_pt}
    with fs.hull_style(), plt.rc_context(sizes):
        fig, ax = plt.subplots(figsize=(width_in, row_in * len(order) + 1.7))
        for row, player in enumerate(order):
            values = sample[player].to_numpy(dtype=float)
            y = len(order) - 1 - row + swarm_offsets(values)
            colours = np.where(values > 0, fs.SECOND, np.where(values < 0, fs.ACCENT, fs.MUTED_MARK))
            ax.scatter(values, y, c=colours, s=dot, linewidths=0, alpha=0.9, rasterized=True)
        ax.axvline(0, color=fs.INK_MUTED, linewidth=0.8)
        ax.set_yticks(range(len(order))[::-1], labels)
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-limit, limit)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.{decimals}f}")
        ax.set_xlabel("Local effect (signed value)")
        # Short enough to clear the right edge at body size: nothing is cropped, because
        # the figure is saved at its exact size rather than to a tight bounding box.
        ax.set_title(f"{city.title()}: local player attributions", loc="left", fontsize=text_pt)
        note = textwrap.fill(f"{shown[0].upper()}{shown[1:]}. Pink: the {noun.rstrip('s')}'s own "
                             "value of the player raises its prediction above the baseline; "
                             "blue: lowers it.", 62)
        fig.text(0.01, 0.012, note, fontsize=text_pt * 0.83, color=fs.INK_MUTED)
        fs.tight(fig)
        # tight_layout leaves no room under the x label; lift the axes by the footnote's
        # own height rather than a fixed fraction (which over-pads a short figure).
        height = fig.get_size_inches()[1]
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + (0.10 + 0.17 * note.count("\n")) / height)
        out = dest / f"{name or f'Local_FI_{city}_location_excluded'}.png"
        # Saved at the exact figure size: a tight bounding box would crop or expand the
        # page and silently rescale the text away from the thesis body size.
        fig.savefig(out, dpi=fs.MAP_DPI, facecolor="white")
        fig.savefig(out.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)
    print(f"Saved: {out.with_suffix('.pdf')}  ({shown}, {width_in:.2f} in wide at {text_pt:g} pt)")
    return out.with_suffix(".pdf")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cities", nargs="*", default=["seattle", "chicago"])
    parser.add_argument("--width-mm", type=float, default=150.0,
                        help="drawn width; 150 = the thesis text block. Wider than that "
                             "needs the \\makebox overhang in the README to stay 1:1.")
    parser.add_argument("--pt", type=float, default=TEXT_PT, help="text size (thesis body = 12)")
    parser.add_argument("--row-in", type=float, default=0.46, help="height per player, inches")
    args = parser.parse_args()
    for target in args.cities:
        beeswarm_signed(target, width_in=args.width_mm / 25.4, text_pt=args.pt, row_in=args.row_in)
