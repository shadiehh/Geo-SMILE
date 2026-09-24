"""figures.py -- regenerate every thesis figure from saved result tables.

Nothing here recomputes a result; each figure reads the CSVs written by
geosmile_modelselect.py, geosmile_stability.py and geosmile_pipeline.py, and is skipped
when its inputs do not exist yet. Colour tokens and their validation live in
figure_style.py.

  outputs/figures/            model selection, both cities side by side
  outputs/<city>/figures/     stability + every pipeline map and plot for that city

Usage:  py -3.13 figures.py [--city chicago seattle] [--only benchmark stability pipeline] [--pdf]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figure_style as fs  # noqa: E402
from city_data import CITIES  # noqa: E402

DIRECTION_ORDER = ["north", "south", "east", "west"]


def _available(cities, filename: str) -> list[str]:
    return [c for c in cities if (fs.OUT / c / filename).exists()]


# --------------------------------------------------------------------------
# Model selection (cross-city)
# --------------------------------------------------------------------------

def stage1_figure(cities) -> None:
    cities = _available(cities, "stage1_predictive.csv")
    if not cities:
        return
    fig, axes = plt.subplots(1, len(cities), figsize=(5.6 * len(cities), 4.6), squeeze=False)
    for ax, city in zip(axes[0], cities):
        t = pd.read_csv(fs.OUT / city / "stage1_predictive.csv").dropna(subset=["R2"])
        t = t.sort_values("R2", ascending=False)
        full = t["train_rows"].max()
        labels = [m + ("†" if r < full else "") for m, r in zip(t["model"], t["train_rows"])]
        fs.emphasis_barh(ax, labels, t["R2"].to_numpy(), highlight="XGBoost", xlim=(0, 1.0),
                         note={"XGBoost", labels[0]})
        ax.set_xlabel("Held-out $R^2$")
        ax.set_title(f"{city.title()}  (n = {int(t['test_rows'].iloc[0]):,} test rows)", loc="left")
        if (t["train_rows"] < full).any():
            ax.text(0, -0.2, f"† trained on a {int(t['train_rows'].min()):,}-row subsample (exact GP is O(n³))",
                    transform=ax.transAxes, fontsize=8, color=fs.INK_MUTED)
    fig.suptitle("Stage 1: black-box predictive performance, all features incl. coordinates  "
                 "(XGBoost highlighted)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fs.tight(fig)
    fs.save(fig, fs.OUT / "figures" / "model_selection_stage1.png")


def stage2_figure(cities) -> None:
    cities = _available(cities, "stage2_surrogate_fidelity.csv")
    if not cities:
        return
    fig, axes = plt.subplots(1, len(cities), figsize=(5.8 * len(cities), 6.0), squeeze=False)
    for ax, city in zip(axes[0], cities):
        t = pd.read_csv(fs.OUT / city / "stage2_surrogate_fidelity.csv")
        null = float(t.loc[t["surrogate"] == "Null (permuted mean)", "weighted_r2"].iloc[0])
        shown = pd.concat([
            t[t["role"] == "candidate"].sort_values("weighted_r2", ascending=False),
            t[t["role"] == "control"].sort_values("weighted_r2", ascending=False),
        ])
        labels = [s if r == "candidate" else f"{s} (control)" for s, r in zip(shown["surrogate"], shown["role"])]
        fs.emphasis_barh(ax, labels, shown["weighted_r2"].to_numpy(), highlight="Weighted Ridge",
                         xlim=(min(-0.1, null - 0.05), 1.05), note={"Weighted Ridge", labels[0]})
        n_cand = int((shown["role"] == "candidate").sum())
        ax.axhline(len(labels) - n_cand - 0.5, color=fs.BORDER, linewidth=1.0)
        # A reference threshold, so dashed is the right convention here (gridlines stay solid).
        ax.axvline(null, color=fs.INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.text(null, len(labels) - 0.3, " permuted null", fontsize=8, color=fs.INK_MUTED, va="bottom")
        ax.set_xlabel("Weighted $R^2$ on held-out perturbations")
        ax.set_title(f"{city.title()}  (black box: {t['black_box'].iloc[0]})", loc="left")
    fig.suptitle("Stage 2: surrogate fidelity on a fixed perturbation pool, feature branch  "
                 "(Weighted Ridge = Geo-SMILE surrogate)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fs.tight(fig)
    fs.save(fig, fs.OUT / "figures" / "model_selection_stage2.png")


# --------------------------------------------------------------------------
# ATT Stability (per city)
# --------------------------------------------------------------------------

def stability_figure(city: str) -> None:
    path = fs.OUT / city / "stability_boundary_holdout.csv"
    if not path.exists():
        return
    from geosmile_stability import best_anchor_policy, read_holdout

    raw = read_holdout(path)
    best = best_anchor_policy(path)
    policies = [p for p in ("edge", "unimportant") if p in set(raw["anchor_policy"])]
    policies = [p for p in policies if p != best] + [best]   # best drawn last, and labelled
    t = raw[raw["anchor_policy"] == best].set_index("direction")
    t = t.loc[[d for d in DIRECTION_ORDER if d in t.index]]
    fk = next(c for c in t.columns if c.startswith("feature_jaccard_top"))
    gk = next(c for c in t.columns if c.startswith("geo_jaccard_top"))
    rows = [
        (f"Feature top-{fk.removeprefix('feature_jaccard_top')} Jaccard", fk),
        ("Feature rank Spearman", "feature_spearman"),
        (f"Geo top-{gk.removeprefix('geo_jaccard_top')} Jaccard", gk),
        ("Geo rank Spearman", "geo_spearman"),
    ]
    # Small-multiple dot plots rather than a heatmap: every value sits between ~0.8 and 1,
    # so an honest 0-1 colour scale rendered all sixteen cells the same colour.
    values = [float(raw.loc[i, col]) for _, col in rows for i in raw.index]
    low = min(0.5, np.floor((min(values) - 0.05) * 10) / 10)
    labels = [f"{d.title()}  (added {int(t.loc[d, 'geo_added_rank'])}/{int(t.loc[d, 'geo_n_players'])})"
              for d in t.index]
    y = np.arange(len(t.index))[::-1]

    # One series per anchor policy: the edge-most unit (Hull's literal choice) and the
    # least important boundary unit, which separates "the ranking moved" from "we injected
    # a high-signal unit".
    marks = {"edge": dict(color=fs.INK_MUTED, marker="o", label="edge-most anchor"),
             "unimportant": dict(color=fs.INK_MUTED, marker="D", label="quietest-cluster anchor")}
    marks[best] = {**marks[best], "color": fs.ACCENT}
    fig, axes = plt.subplots(1, len(rows), figsize=(3.6 * len(rows), 2.9), sharey=True)
    for ax, (title, col) in zip(axes, rows):
        ax.axvline(1.0, color=fs.BORDER, linewidth=1.0)
        for policy in policies:
            block = raw[raw["anchor_policy"] == policy].set_index("direction")
            block = block.loc[[d for d in DIRECTION_ORDER if d in block.index]]
            vals = [float(block.loc[d, col]) for d in block.index]
            style = marks[policy]
            ax.scatter(vals, y, s=64, color=style["color"], marker=style["marker"],
                       edgecolor=fs.PANEL, linewidth=2, zorder=3,
                       label=style["label"] if col == rows[0][1] else None)
            if policy == policies[-1]:
                for v, yi in zip(vals, y):
                    ax.annotate(f"{v:.3f}", (v, yi), xytext=(0, 9), textcoords="offset points",
                                ha="center", va="bottom", fontsize=8, color=fs.INK)
        ax.set_xlim(low, 1.02)
        ax.set_ylim(-0.6, len(y) - 0.25)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].set_yticks(y, labels)
    if len(policies) > 1:
        handles, legend_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="lower center", ncols=2, fontsize=8,
                   frameon=False, bbox_to_anchor=(0.5, -0.06))
    held = int(t["n_heldout"].iloc[0])
    axes[-1].text(1.0, -0.22, f"labelled values: {marks[best]['label']}", transform=axes[-1].transAxes,
                  ha="right", fontsize=8, color=fs.INK_MUTED)
    noun = fs.UNIT_NOUN[city].rstrip("s") if held == 1 else fs.UNIT_NOUN[city]
    fig.suptitle(f"{city.title()}: ATT Stability after adding back a held-out boundary cluster "
                 f"({held} {noun} = one geo player; added = its geo rank)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fs.tight(fig)
    fs.save(fig, fs.OUT / city / "figures" / "stability.png")


def jaccard_figure(city: str) -> None:
    """Every set-overlap measure in one place: stability by direction, consistency by branch.

    Jaccard is the one metric reported in both ATT tests, and it is the metric that moves
    most once the geo branch has hundreds of near-tied players, so it is worth reading the
    two sources side by side rather than a page apart.
    """
    from geosmile_stability import best_anchor_policy, read_holdout

    stab_path = fs.OUT / city / "stability_boundary_holdout.csv"
    if not stab_path.exists():
        return
    best = best_anchor_policy(stab_path)
    t = read_holdout(stab_path, best).set_index("direction")
    fk = next(c for c in t.columns if c.startswith("feature_jaccard_top"))
    gk = next(c for c in t.columns if c.startswith("geo_jaccard_top"))
    feature_k = fk.removeprefix("feature_jaccard_top")
    geo_k = gk.removeprefix("geo_jaccard_top")

    rows = []
    for d in DIRECTION_ORDER:
        if d in t.index:
            rows.append((f"Stability, {d}", float(t.loc[d, fk]), float(t.loc[d, gk])))
    branches = {"feature_a": "Feature-A", "feature_b": "Feature-B", "geo": "Geo"}
    cons = {}
    for key, label in branches.items():
        path = fs.OUT / city / key / "metrics.csv"
        if not path.exists():
            continue
        m = pd.read_csv(path)
        hit = m[(m["Category"] == "Consistency (ATT)") & (m["Metric"] == "top_20pct_jaccard_mean")]["Value"]
        if len(hit):
            cons[label] = float(hit.iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})

    ax = axes[0]
    y = np.arange(len(rows))[::-1]
    ax.scatter([r[1] for r in rows], y, s=70, color=fs.ACCENT, edgecolor=fs.PANEL, linewidth=2,
               zorder=3, label=f"Feature top-{feature_k}")
    ax.scatter([r[2] for r in rows], y, s=70, color=fs.SECOND, marker="D", edgecolor=fs.PANEL,
               linewidth=2, zorder=3, label=f"Geo top-{geo_k}")
    for yi, (_, fv, gv) in zip(y, rows):
        ax.annotate(f"{gv:.3f}", (gv, yi), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8, color=fs.INK)
    ax.axvline(1.0, color=fs.BORDER, linewidth=1.0)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0.5, 1.06)
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.set_xlabel("Jaccard overlap with the baseline ranking")
    ax.set_title(f"ATT Stability, one unit added per direction ({best}-anchored)", loc="left", fontsize=10)

    ax = axes[1]
    y2 = np.arange(len(cons))[::-1]
    ax.scatter(list(cons.values()), y2, s=70, color=fs.ACCENT, edgecolor=fs.PANEL, linewidth=2, zorder=3)
    for yi, v in zip(y2, cons.values()):
        ax.annotate(f"{v:.3f}", (v, yi), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8, color=fs.INK)
    ax.axvline(1.0, color=fs.BORDER, linewidth=1.0)
    ax.set_yticks(y2, list(cons))
    ax.set_xlim(0.5, 1.06)
    ax.set_ylim(-0.6, len(cons) - 0.25)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean top-20% Jaccard over all pairs of 5 seeds")
    ax.set_title("ATT Consistency, reseeded perturbation pools", loc="left", fontsize=10)

    fig.suptitle(f"{city.title()}: set overlap under both ATT perturbations", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fs.tight(fig)
    fs.save(fig, fs.OUT / city / "figures" / "jaccard.png")


def heldout_map(city: str) -> None:
    """Where the four directional additions sit, under each anchor rule."""
    path = fs.OUT / city / "stability_heldout_units.csv"
    if not path.exists():
        return
    from city_data import load_city
    from geosmile_stability import best_anchor_policy

    held = pd.read_csv(path, dtype={"unit_id": str})
    if "anchor_policy" not in held:
        held["anchor_policy"] = "edge"
    held["anchor_policy"] = held["anchor_policy"].fillna("edge")
    best = best_anchor_policy(fs.OUT / city / "stability_boundary_holdout.csv")
    policies = [p for p in ("edge", "unimportant") if p in set(held["anchor_policy"])]
    policies = [p for p in policies if p != best] + [best]      # the reported one drawn last
    label = {"edge": "edge-most anchor", "unimportant": "quietest-cluster anchor"}

    data = load_city(city)
    units = pd.DataFrame({"unit_id": data.unit_id.astype(str).to_numpy(),
                          **{c: data.X[c].to_numpy() for c in data.spatial_columns}})
    xcol, ycol = data.spatial_columns

    style = fs.hull_style()
    style.__enter__()
    fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE.get(city, fs.MAP_FIGSIZE))
    fs.draw_units(ax, city, units, np.full(len(units), np.nan), fs.HULL_DIVERGING,
                  mcolors.Normalize(-1, 1), edge_width=0.12)
    for policy in policies:
        block = held[held["anchor_policy"] == policy]
        chosen = units["unit_id"].isin(block["unit_id"]).to_numpy()
        colour = fs.ACCENT if policy == best else fs.INK_MUTED
        fs.draw_units(ax, city, units[chosen].reset_index(drop=True), np.zeros(int(chosen.sum())),
                      mcolors.ListedColormap([colour]), mcolors.Normalize(-1, 1),
                      edge_width=0.12, point_size=7.0 if len(units) > 5000 else None)
        ax.scatter([], [], color=colour, s=60,
                   label=label[policy] + (" (reported)" if policy == best else ""))

    offsets = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    pad = 0.035 * max(x1 - x0, y1 - y0)
    for direction, block in held[held["anchor_policy"] == best].groupby("direction"):
        cx, cy = block[xcol].mean(), block[ycol].mean()
        dx, dy = offsets[direction]
        ax.annotate(direction.title(), (cx, cy), xytext=(cx + dx * pad, cy + dy * pad),
                    ha="center", va="center", fontsize=10, fontweight="bold", color=fs.INK,
                    arrowprops=dict(arrowstyle="-", color=fs.INK_MUTED, linewidth=0.8),
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=fs.PANEL, edgecolor=fs.BORDER, linewidth=0.6))
    ax.set_xlim(x0 - pad * 1.6, x1 + pad * 1.6)
    ax.set_ylim(y0 - pad * 1.6, y1 + pad * 1.6)
    fs.add_basemap(ax, city)
    ax.set_axis_off()
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    per_direction = int(held[held["anchor_policy"] == best].groupby("direction").size().iloc[0])
    noun = fs.UNIT_NOUN[city].rstrip("s") if per_direction == 1 else fs.UNIT_NOUN[city]
    ax.set_title(f"{city.title()} — directional additions for ATT Stability",
                 fontsize=12, fontweight="bold", color=fs.INK, pad=8)
    fs.add_footer(fig, ax, f"{per_direction} {noun} per direction (one geo player), removed, XGBoost retrained "
                           "without them, then added back as one new geo player. Two anchor rules are shown: the "
                           "edge-most unit, and the boundary unit whose cluster the baseline ranks least important.")
    out = fs.OUT / city / "figures" / "stability_heldout_map.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=fs.MAP_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    style.__exit__(None, None, None)
    print(f"Saved: {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", nargs="*", choices=CITIES, default=list(CITIES))
    ap.add_argument("--only", nargs="*", choices=["benchmark", "stability", "pipeline"],
                    default=["benchmark", "stability", "pipeline"])
    ap.add_argument("--pdf", action="store_true", help="also write PDFs of the headline maps")
    args = ap.parse_args()
    fs.apply_style()
    if "benchmark" in args.only:
        stage1_figure(args.city)
        stage2_figure(args.city)
    for city in args.city:
        if "stability" in args.only:
            stability_figure(city)
            jaccard_figure(city)
            heldout_map(city)
        if "pipeline" in args.only and (fs.OUT / city / "units_explanations.csv").exists():
            from figures_pipeline import CityFigures

            CityFigures(city, pdf=args.pdf).all()


if __name__ == "__main__":
    main()
