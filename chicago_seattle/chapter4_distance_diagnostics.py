"""chapter4_distance_diagnostics.py -- which locality distance should weight the surrogate?

The kernel-weighted Ridge needs a notion of "how far is this coalition from the unperturbed
data". The pipeline uses cardinality (the share of players masked). This diagnostic scores
five candidates against validation R2, for the coordinate-excluded feature branch and the
geo branch, in both cities:

  cardinality   share of players masked -- the default used throughout the thesis
  response      the branch's own Wasserstein response (see the caveat below)
  euclidean     RMS standardised displacement the masking causes in the data
                (geo branch: mean displacement of the masked units' coordinates)
  cosine        1 - cosine similarity between original and perturbed standardised data
  combined      mean of the three data-space distances above, each min-max scaled

CAVEAT on `response`: weighting by the response and then regressing that same response is
circular -- it tells the surrogate which points to fit well using the answer. It is scored
here because it is an obvious candidate a reader may ask about, and the honest result is
that it is not usable, not that it is bad at prediction.

Nothing is re-simulated. The mask pools are regenerated from the recorded seed and checked
against the saved pools (`distance` and `n_masked` columns must match exactly), and the
responses are read from those files, so this is a re-weighting of the runs the chapter
already reports.

    py -3.13 chapter4_distance_diagnostics.py

Writes outputs/<city>/<branch>/distance_diagnostics.csv, outputs/distance_diagnostics.csv
(all four combined) and outputs/<city>/chapter4_figs/<p>_distance_diagnostics.pdf/.png.
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figure_style as fs  # noqa: E402
import geosmile_eval as ev  # noqa: E402
from city_data import load_city  # noqa: E402
from geosmile import GEO_SEL_FRAC, GeoSMILE, mask_pool, split_masks  # noqa: E402
from models import fit_black_box  # noqa: E402

SEED = 42
N_PERTURB = 4000
N_GROUPS = {"seattle": 100, "chicago": None}  # None = one player per unit (Chicago tracts)
PREFIX = {"seattle": "sea", "chicago": "chi"}
BRANCHES = {"feature_a": "Coordinate-excluded branch", "geo": "Geo branch"}
ORDER = ["cardinality", "response", "euclidean", "cosine", "combined"]
LABEL = {"cardinality": "Cardinality", "response": "Response (W$_1$)",
         "euclidean": "Euclidean", "cosine": "Cosine", "combined": "Combined"}


def explainer_for(city: str) -> GeoSMILE:
    """The same explainer the pipeline built: same grouping, seed and baseline."""
    data = load_city(city)
    groups = N_GROUPS[city]
    if groups is None:
        frame = data.X.assign(geo_group=data.unit_id.astype(str).to_numpy())
    else:
        frame = data.X.assign(
            geo_group=ev.kmeans_spatial_groups(data.X, data.spatial_columns, groups, SEED))
    model = fit_black_box("xgboost", data.X, data.y, SEED)
    return GeoSMILE(X=frame, y=data.y, feature_columns=data.players,
                    spatial_columns=data.spatial_columns, model=model,
                    spatial_unit_id="geo_group", seed=SEED)


def rebuild_masks(explainer: GeoSMILE, branch: str) -> np.ndarray:
    """Regenerate a branch's mask pool from the seed, without re-running the model."""
    rng = np.random.default_rng(SEED)
    if branch == "feature_a":
        return mask_pool(N_PERTURB, len(explainer.players), rng)
    players, _ = explainer._geo_players()
    n_players = len(players)
    lo, hi = GEO_SEL_FRAC
    min_sel = max(5, round(lo * n_players))
    max_sel = min(max(10, round(hi * n_players)), n_players)
    masks = np.zeros((N_PERTURB, n_players), dtype=np.int8)
    for j in range(N_PERTURB):
        n_sel = int(rng.integers(min_sel, max_sel + 1))
        masks[j, rng.choice(n_players, size=n_sel, replace=False)] = 1
    return masks


def variants_for(explainer: GeoSMILE, branch: str, masks: np.ndarray,
                 responses: np.ndarray) -> dict[str, np.ndarray]:
    is_geo = branch == "geo"
    # Masks mean the opposite thing in the two branches: 1 = kept in the feature pool,
    # 1 = masked in the geo pool. Cardinality is the masked share either way.
    cardinality = masks.mean(axis=1) if is_geo else 1.0 - masks.mean(axis=1)
    space = (ev.geo_distance_variants(explainer, masks) if is_geo
             else ev.feature_distance_variants(explainer, masks))
    euclidean = space["coord_displacement" if is_geo else "euclidean"]
    cosine = space["cosine"]

    def unit(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        span = v.max() - v.min()
        return (v - v.min()) / span if span > 0 else np.zeros_like(v)

    return {"cardinality": cardinality,
            "response": np.asarray(responses, dtype=float),
            "euclidean": np.asarray(euclidean, dtype=float),
            "cosine": np.asarray(cosine, dtype=float),
            "combined": (unit(cardinality) + unit(euclidean) + unit(cosine)) / 3.0}


def score(city: str, branch: str, explainer: GeoSMILE) -> pd.DataFrame:
    pool = pd.read_csv(fs.OUT / city / branch / "perturbation_pool.csv")
    masks = rebuild_masks(explainer, branch)
    if len(masks) != len(pool):
        raise ValueError(f"{city}/{branch}: rebuilt {len(masks)} masks against {len(pool)} saved")
    # The saved pool records the distance and the mask size the run actually used; if the
    # rebuilt masks reproduce both, they are the same masks and the responses line up.
    rebuilt_cardinality = (masks.mean(axis=1) if branch == "geo" else 1.0 - masks.mean(axis=1))
    rebuilt_size = masks.sum(axis=1) if branch == "geo" else (masks.shape[1] - masks.sum(axis=1))
    if not np.allclose(rebuilt_cardinality, pool["distance"].to_numpy(), atol=1e-12):
        raise ValueError(f"{city}/{branch}: rebuilt masks do not match the saved distances")
    if not np.array_equal(rebuilt_size, pool["n_masked"].to_numpy()):
        raise ValueError(f"{city}/{branch}: rebuilt masks do not match the saved mask sizes")

    responses = pool["response"].to_numpy(dtype=float)
    tr, va, _ = split_masks(len(masks), SEED)
    table = ev.distance_ablation_table(masks, responses, variants_for(explainer, branch, masks, responses), tr, va)
    table.insert(0, "branch", branch)
    table.insert(0, "city", city)
    table.to_csv(fs.OUT / city / branch / "distance_diagnostics.csv", index=False)
    return table


def figure(all_scores: pd.DataFrame, city: str) -> None:
    """Best kernel per distance, both branches, as a dot plot on a zoomed axis."""
    dest = fs.OUT / city / "chapter4_figs"
    dest.mkdir(parents=True, exist_ok=True)
    city_scores = all_scores[all_scores["city"] == city]
    sizes = {"font.size": 11.0, "axes.labelsize": 11.0, "axes.titlesize": 11.0,
             "xtick.labelsize": 10.0, "ytick.labelsize": 10.0}
    kernel_colour = dict(zip(("inverse", "laplace", "rbf"), fs.MAP_CATEGORIES))

    with fs.hull_style(), plt.rc_context(sizes):
        fig, axes = plt.subplots(1, 2, figsize=(150 / 25.4, 3.0), sharey=True)
        for ax, (branch, title) in zip(axes, BRANCHES.items()):
            block = city_scores[city_scores["branch"] == branch]
            y = {d: i for i, d in enumerate(reversed(ORDER))}
            ax.hlines(list(y.values()), block["val_R2"].min(), block["val_R2"].max(),
                      color=fs.BORDER, linewidth=1)
            for kernel, part in block.groupby("kernel"):
                ax.scatter(part["val_R2"], part["distance"].map(y), s=52,
                           color=kernel_colour.get(kernel, fs.MUTED_MARK),
                           edgecolor=fs.PANEL, linewidth=1.6, zorder=3, label=kernel)
            ax.set_yticks(list(y.values()), [LABEL[d] for d in y])
            ax.margins(x=0.16, y=0.12)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("Validation $R^2$")
            ax.set_title(title, loc="left", fontsize=9)
        fig.suptitle(f"{city.title()}: locality distance ablation", fontsize=11,
                     fontweight="bold", color=fs.INK, x=0.01, ha="left")
        fs.tight(fig, reserve=0.28)
        # One legend for both panels, under the figure: inside an axis it lands on the
        # x label, and the kernels are the same three in each panel.
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, title="kernel", frameon=False, fontsize=9,
                   title_fontsize=9, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 0.045))
        fig.subplots_adjust(bottom=0.27)
        out = dest / f"{PREFIX[city]}_distance_diagnostics.png"
        fig.savefig(out, dpi=fs.MAP_DPI, facecolor="white", bbox_inches="tight")
        fig.savefig(out.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: {out.with_suffix('.pdf')}")


def main(cities: list[str]) -> None:
    scores = []
    for city in cities:
        explainer = explainer_for(city)
        for branch in BRANCHES:
            table = score(city, branch, explainer)
            best = table.loc[table.groupby("distance")["val_R2"].idxmax()].sort_values(
                "val_R2", ascending=False)
            print(f"\n{city} / {branch}: best kernel per distance")
            print(best[["distance", "kernel", "sigma", "val_R2"]].to_string(
                index=False, float_format=lambda x: f"{x:.4f}"))
            scores.append(table)
    combined = pd.concat(scores, ignore_index=True)
    combined.to_csv(fs.OUT / "distance_diagnostics.csv", index=False)
    for city in cities:
        figure(combined, city)


if __name__ == "__main__":
    main(sys.argv[1:] or ["seattle", "chicago"])
