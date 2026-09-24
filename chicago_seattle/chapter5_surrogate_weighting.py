"""chapter5_surrogate_weighting.py -- surrogate family x locality weighting scheme.

The surrogate menu (geosmile_eval.surrogate_comparison) is normally scored once, under
the weighting the pipeline deploys. This runs the same menu under each alternative
locality weighting instead, so the chapter can say whether the choice of surrogate
family depends on how coalitions are weighted, or whether the ranking of families is
the same whichever distance drives the kernel.

Nothing is re-explained and the black box is never re-run: the masks are rebuilt from
the seed and checked against the saved pool (the same integrity check the distance
diagnostic performs), and each branch's recorded responses are reused.

    py -3.13 chapter5_surrogate_weighting.py --city seattle --branch geo
    py -3.13 chapter5_surrogate_weighting.py --combine

Writes outputs/<city>/<branch>/surrogate_weighting_grid.csv, and --combine gathers them
into outputs/surrogate_weighting_grid.csv.
"""

from __future__ import annotations

import argparse
import gc
import time

import numpy as np
import pandas as pd

import chapter4_distance_diagnostics as dd
import figure_style as fs
import geosmile_eval as ev
from geosmile import split_masks

# The deployed weighting (the SMILE mask distance) is reported from the branch's own
# surrogate_comparison.csv; the menu here is the alternatives it is tested against.
SCHEMES = ("response", "euclidean", "cosine", "combined")
BRANCHES = ("feature_a", "geo")
CITIES = ("seattle", "chicago")


def _pool(city: str, branch: str, masks: np.ndarray) -> np.ndarray:
    """The branch's recorded responses, once the rebuilt masks are shown to match."""
    pool = pd.read_csv(fs.OUT / city / branch / "perturbation_pool.csv")
    if len(masks) != len(pool):
        raise ValueError(f"{city}/{branch}: rebuilt {len(masks)} masks against {len(pool)} saved")
    cardinality = masks.mean(axis=1) if branch == "geo" else 1.0 - masks.mean(axis=1)
    size = masks.sum(axis=1) if branch == "geo" else (masks.shape[1] - masks.sum(axis=1))
    if not np.allclose(cardinality, pool["distance"].to_numpy(), atol=1e-12):
        raise ValueError(f"{city}/{branch}: rebuilt masks do not match the saved distances")
    if not np.array_equal(size, pool["n_masked"].to_numpy()):
        raise ValueError(f"{city}/{branch}: rebuilt masks do not match the saved mask sizes")
    return pool["response"].to_numpy(dtype=float)


def run(city: str, branch: str) -> pd.DataFrame:
    started = time.perf_counter()
    explainer = dd.explainer_for(city)
    masks = dd.rebuild_masks(explainer, branch)
    responses = _pool(city, branch, masks)
    variants = dd.variants_for(explainer, branch, masks, responses)
    del explainer            # the fits below need only masks, responses and weights
    gc.collect()

    tr, _va, _te = split_masks(len(masks), dd.SEED)
    kernels = pd.read_csv(fs.OUT / city / branch / "distance_diagnostics.csv")
    rows = []
    for scheme in SCHEMES:
        distance = np.asarray(variants[scheme], dtype=float)
        sigma = max(float(np.median(distance[tr])), 1e-12)   # as distance_ablation_table
        best = kernels[kernels["distance"] == scheme].sort_values("val_R2", ascending=False)
        kernel = str(best["kernel"].iloc[0])
        table = ev.surrogate_comparison(masks, responses, distance, kernel, sigma,
                                        seed=dd.SEED, n_permutations=3)
        table.insert(0, "kernel", kernel)
        table.insert(0, "scheme", scheme)
        rows.append(table)
        print(f"  {scheme:10s} ({kernel:7s}, sigma {sigma:.4g}): "
              f"best candidate {table[table.role == 'candidate'].nlargest(1, 'r2')['surrogate'].iloc[0]}",
              flush=True)
        gc.collect()

    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "branch", branch)
    out.insert(0, "city", city)
    dest = fs.OUT / city / branch / "surrogate_weighting_grid.csv"
    out.to_csv(dest, index=False)
    print(f"{city}/{branch}: {len(out)} rows -> {dest}  ({time.perf_counter() - started:.0f}s)")
    return out


def combine() -> pd.DataFrame:
    frames = []
    for city in CITIES:
        for branch in BRANCHES:
            path = fs.OUT / city / branch / "surrogate_weighting_grid.csv"
            if path.exists():
                frames.append(pd.read_csv(path))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(fs.OUT / "surrogate_weighting_grid.csv", index=False)
    print(f"combined {len(frames)} branches -> {fs.OUT / 'surrogate_weighting_grid.csv'}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", choices=CITIES)
    ap.add_argument("--branch", choices=BRANCHES)
    ap.add_argument("--combine", action="store_true")
    args = ap.parse_args()
    if args.combine:
        combine()
    else:
        run(args.city, args.branch)
