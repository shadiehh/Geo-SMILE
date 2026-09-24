"""Design diagnostics: concentration, agreement, convergence, distance ablation.

Ported from the case studies' ``geosmile_eval.py``; those functions were
themselves consolidated from the Hull evaluation scripts. They operate on a
branch's perturbation pool, so they need no model calls. The defaults reproduce
the published tables; pass the explainer's ``config.ridge_alpha`` when it
differs from the method default.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from geosmile._defaults import MIN_WEIGHT, RIDGE_ALPHA
from geosmile._typing import Array
from geosmile.metrics.regression import weighted_r2_score
from geosmile.surrogate.kernels import KERNEL_TYPES, apply_kernel
from geosmile.surrogate.types import KernelType


def sparsity_entropy_metrics(
    scores_raw: Sequence[float] | Array,
    signed: bool = False,
) -> dict[str, float]:
    """Hoyer sparsity, Gini concentration and Shannon entropy of the scores.

    Args:
        scores_raw: One coefficient per player.
        signed: ``False`` (the published default) measures ``|scores|``. For the
            geo branch, whose importance is the SIGNED coefficient, ``True``
            measures the positive part instead, so large negative "diluter"
            coefficients do not count as concentration.

    Returns:
        dict[str, float]: ``hoyer``, ``gini``, ``entropy``, ``nonzero`` and ``n``.

    """
    raw = np.asarray(scores_raw, dtype=float)
    s = np.clip(raw, 0.0, None) if signed else np.abs(raw)
    n = len(s)
    s_sum = s.sum() + 1e-12
    p = s / s_sum
    hoyer = (np.sqrt(n) - np.linalg.norm(s, 1) / (np.linalg.norm(s, 2) + 1e-12)) / (
        np.sqrt(n) - 1 + 1e-12
    )
    gini = 2 * np.sum(np.arange(1, n + 1) * np.sort(s)) / (n * s_sum) - (n + 1) / n
    return {
        "hoyer": float(hoyer),
        "gini": float(gini),
        "entropy": float(-np.sum(p * np.log(p + 1e-12))),
        "nonzero": int((s > 1e-10).sum()),
        "n": int(n),
    }


def consistency_metrics(
    coef_runs: Array, top_pct: float = 20.0, signed: bool = False
) -> dict[str, float]:
    """Pairwise agreement of coefficients across runs.

    Args:
        coef_runs: ``(n_runs, n_players)`` coefficients.
        top_pct: Size of the compared top set, in percent.
        signed: ``False`` (the published default) compares ``|coefficients|``;
            ``True`` compares the signed values, as the geo branch ranks them,
            so sign flips across runs count as disagreement.

    Returns:
        dict[str, float]: Mean and SD of pairwise rank Spearman, score Pearson and
        top-``top_pct``% Jaccard.

    """
    coef_runs = np.asarray(coef_runs, dtype=float)
    scores = coef_runs if signed else np.abs(coef_runs)
    rank_vals, score_vals, set_vals = [], [], []
    for i, j in combinations(range(len(scores)), 2):
        a, b = scores[i], scores[j]
        rank_vals.append(spearmanr(a, b)[0])
        score_vals.append(pearsonr(a, b)[0])
        top_a = set(np.flatnonzero(a >= np.percentile(a, 100 - top_pct)))
        top_b = set(np.flatnonzero(b >= np.percentile(b, 100 - top_pct)))
        set_vals.append(
            len(top_a & top_b) / len(top_a | top_b) if (top_a | top_b) else 1.0
        )
    return {
        "Rank Spearman Mean": float(np.nanmean(rank_vals)),
        "Rank Spearman Std": float(np.nanstd(rank_vals)),
        "Score Pearson Mean": float(np.nanmean(score_vals)),
        "Score Pearson Std": float(np.nanstd(score_vals)),
        f"Top-{int(top_pct)}% Jaccard Mean": float(np.nanmean(set_vals)),
        f"Top-{int(top_pct)}% Jaccard Std": float(np.nanstd(set_vals)),
    }


def convergence_table(
    masks: Array,
    responses: Array,
    distances: Array,
    best_kernel: str,
    sigma: float,
    tr: Array,
    va: Array,
    sizes: Sequence[int],
    ridge_alpha: float = RIDGE_ALPHA,
) -> pd.DataFrame:
    """Refit the surrogate on the first ``n`` training perturbations; score on val.

    Sub-samples one existing pool, so no extra model calls are needed. ``sigma``
    is held fixed across sizes, matching the core's single-bandwidth design.

    Args:
        masks: The pool's masks.
        responses: The pool's responses.
        distances: The pool's locality distances.
        best_kernel: Kernel to use.
        sigma: Fixed bandwidth.
        tr: Training indices (their order defines the sub-samples).
        va: Validation indices.
        sizes: Training sizes to evaluate.
        ridge_alpha: Ridge penalty (the explainer's ``config.ridge_alpha``).

    Returns:
        pd.DataFrame: One row per size with R2, weighted R2 and error metrics.

    """
    rows = []
    w_va = np.clip(apply_kernel(distances[va], best_kernel, sigma), MIN_WEIGHT, None)
    for n in sizes:
        n_use = min(int(n), len(tr))
        idx = tr[:n_use]
        ridge = Ridge(alpha=ridge_alpha)
        ridge.fit(
            masks[idx],
            responses[idx],
            sample_weight=np.clip(
                apply_kernel(distances[idx], best_kernel, sigma), MIN_WEIGHT, None
            ),
        )
        pred = ridge.predict(masks[va])
        resid = responses[va] - pred
        rows.append(
            {
                "#Perturb": n_use,
                "Kernel": best_kernel,
                "R2": float(r2_score(responses[va], pred)),
                "Weighted R2": weighted_r2_score(responses[va], pred, w_va),
                "WMAE": float(np.average(np.abs(resid), weights=w_va)),
                "WRMSE": float(np.sqrt(np.average(resid**2, weights=w_va))),
                "MAE": float(mean_absolute_error(responses[va], pred)),
                "RMSE": float(np.sqrt(mean_squared_error(responses[va], pred))),
            }
        )
    return pd.DataFrame(rows)


def distance_ablation_table(
    masks: Array,
    responses: Array,
    distance_variants: Mapping[str, Array],
    tr: Array,
    va: Array,
    kernels: Sequence[str | KernelType] = KERNEL_TYPES,
    sigma_of: Callable[[Array], float] | None = None,
    ridge_alpha: float = RIDGE_ALPHA,
) -> pd.DataFrame:
    """Score every (locality distance x kernel) pair by validation R2.

    Args:
        masks: The pool's masks.
        responses: The pool's responses.
        distance_variants: Name -> one distance per perturbation.
        tr: Training indices.
        va: Validation indices.
        kernels: Kernels to try.
        sigma_of: Bandwidth from a variant's training slice (default: its
            median, floored at 1e-12), since variants have different scales.
        ridge_alpha: Ridge penalty (the explainer's ``config.ridge_alpha``).

    Returns:
        pd.DataFrame: ``distance``, ``kernel``, ``sigma``, ``val_R2``, best first.

    """

    def median_sigma(d: Array) -> float:
        return max(float(np.median(d)), 1e-12)

    sigma_fn = sigma_of or median_sigma
    rows = []
    for name, values in distance_variants.items():
        values = np.asarray(values, dtype=float)
        sigma = sigma_fn(values[tr])
        for kernel in kernels:
            ridge = Ridge(alpha=ridge_alpha)
            ridge.fit(
                masks[tr],
                responses[tr],
                sample_weight=np.clip(
                    apply_kernel(values[tr], kernel, sigma), MIN_WEIGHT, None
                ),
            )
            rows.append(
                {
                    "distance": name,
                    "kernel": str(kernel),
                    "sigma": sigma,
                    "val_R2": float(r2_score(responses[va], ridge.predict(masks[va]))),
                }
            )
    return (
        pd.DataFrame(rows).sort_values("val_R2", ascending=False).reset_index(drop=True)
    )


def long_rows(
    metrics: Mapping[str, Any], branch: str, category: str
) -> list[dict[str, Any]]:
    """Flatten a metrics dict into tidy ``Branch/Category/Metric/Value`` rows.

    Args:
        metrics: Metric name -> value.
        branch: Branch label.
        category: Metric category label.

    Returns:
        list[dict[str, Any]]: One row per metric.

    """
    return [
        {"Branch": branch, "Category": category, "Metric": key, "Value": value}
        for key, value in metrics.items()
    ]
