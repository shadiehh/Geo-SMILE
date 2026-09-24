"""geosmile_eval.py -- dataset-agnostic evaluation suite built on `geosmile.py`.

`geosmile.py` implements the algorithm (perturbation, kernel-weighted surrogate, and
the five ATT properties). This module holds the surrounding evaluation machinery that
the city pipelines need and that the core deliberately does not carry: sparsity and
entropy summaries, convergence sweeps,
multi-seed consistency, surrogate-family comparison, distance-definition ablation, and
the KMeans spatial grouping that defines geo-branch players. (ATT Stability lives in
geosmile_stability.py.)

Every function here was previously reimplemented -- inconsistently -- inside each city
script. Most are ports of the Hull implementations, which are the versions that have
actually been used in published runs:

  * sparsity_entropy_metrics   <- hull/hull_dehghani_eval.py:115
  * consistency_metrics        <- hull/hull_dehghani_eval.py:229
  * convergence_table          <- hull/hull_dehghani_eval.py:252
  * score / fit_score          <- hull/surrogate_comparison_extended.py:64,77
  * surrogate_comparison       <- hull/surrogate_comparison_extended.py:88, extended
  * distance_ablation_table    <- extracted from "chicago GeoSMILE.py" cell 24
  * kmeans_spatial_groups      <- the cities' KMeans(k=100) geo groups, made reusable

NOTE ON TERMINOLOGY. Faithfulness here means `GeoSMILE.faithfulness`: a top-k / bottom-k /
random-k intervention test on the fitted ranking. The city scripts' old "faithfulness"
(Spearman of mask cardinality vs the W1 response) is deliberately not computed: no
cardinality-based checks are reported.
"""

from __future__ import annotations

from itertools import combinations
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    LinearRegression,
    PoissonRegressor,
    Ridge,
    TweedieRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from original_geosmile import (
    KERNELS,
    RIDGE_ALPHA,
    apply_kernel,
    split_masks,
    weighted_r2_score,
)

# Weak elastic-net penalty, applied to a unit-SD response (see surrogate_comparison).
ELASTIC_NET_WEAK = 0.01


def _unit_scale(estimator) -> TransformedTargetRegressor:
    """Fit on y / SD(y) and rescale predictions back.

    Scale only, never centre: the GLMs need a non-negative response. For a log-link GLM
    this is mathematically identical to fitting the raw response, but it keeps the
    optimiser well-conditioned -- lbfgs stops on a fixed gradient tolerance, and the
    gradient shrinks with the response, so tiny W1 responses otherwise converge early.
    """
    return TransformedTargetRegressor(
        regressor=estimator, transformer=StandardScaler(with_mean=False), check_inverse=False
    )

__all__ = [
    "sparsity_entropy_metrics",
    "consistency_metrics",
    "convergence_table",
    "score",
    "fit_score",
    "surrogate_comparison",
    "distance_ablation_table",
    "feature_distance_variants",
    "geo_distance_variants",
    "kmeans_spatial_groups",
    "long_rows",
]


# --------------------------------------------------------------------------
# Concentration of an importance vector
# --------------------------------------------------------------------------

def sparsity_entropy_metrics(scores_raw) -> dict[str, float]:
    """Hoyer sparsity, Gini concentration and Shannon entropy of |scores|."""
    s = np.abs(np.asarray(scores_raw, dtype=float))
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


# --------------------------------------------------------------------------
# Agreement across independently seeded reruns
# --------------------------------------------------------------------------

def consistency_metrics(coef_runs: np.ndarray, top_pct: float = 20.0) -> dict[str, float]:
    """Pairwise agreement across runs. `coef_runs` is (n_runs, n_players).

    Supplements `GeoSMILE.consistency`, whose primary measure is per-player
    across-run variance/SD; this reports the pairwise rank/score/set agreement.
    """
    coef_runs = np.asarray(coef_runs, dtype=float)
    rank_vals, score_vals, set_vals = [], [], []
    for i, j in combinations(range(len(coef_runs)), 2):
        a, b = np.abs(coef_runs[i]), np.abs(coef_runs[j])
        rank_vals.append(spearmanr(a, b)[0])
        score_vals.append(pearsonr(a, b)[0])
        top_a = set(np.flatnonzero(a >= np.percentile(a, 100 - top_pct)))
        top_b = set(np.flatnonzero(b >= np.percentile(b, 100 - top_pct)))
        set_vals.append(len(top_a & top_b) / len(top_a | top_b) if (top_a | top_b) else 1.0)
    return {
        "Rank Spearman Mean": float(np.nanmean(rank_vals)),
        "Rank Spearman Std": float(np.nanstd(rank_vals)),
        "Score Pearson Mean": float(np.nanmean(score_vals)),
        "Score Pearson Std": float(np.nanstd(score_vals)),
        f"Top-{int(top_pct)}% Jaccard Mean": float(np.nanmean(set_vals)),
        f"Top-{int(top_pct)}% Jaccard Std": float(np.nanstd(set_vals)),
    }


# --------------------------------------------------------------------------
# How many perturbations are enough?
# --------------------------------------------------------------------------

def convergence_table(
    masks: np.ndarray,
    responses: np.ndarray,
    distances: np.ndarray,
    best_kernel: str,
    sigma: float,
    tr: np.ndarray,
    va: np.ndarray,
    sizes: Sequence[int],
) -> pd.DataFrame:
    """Refit the surrogate on the first n training perturbations, score on fixed val.

    Sub-samples one existing pool rather than redrawing, so no extra model calls are
    needed. `sigma` is passed explicitly and held fixed across every size, matching
    the core's single-bandwidth discipline.
    """
    rows = []
    w_va = np.clip(apply_kernel(distances[va], best_kernel, sigma), 1e-8, None)
    for n in sizes:
        n_use = min(int(n), len(tr))
        idx = tr[:n_use]
        ridge = Ridge(alpha=RIDGE_ALPHA)
        ridge.fit(
            masks[idx],
            responses[idx],
            sample_weight=np.clip(apply_kernel(distances[idx], best_kernel, sigma), 1e-8, None),
        )
        pred = ridge.predict(masks[va])
        resid = responses[va] - pred
        rows.append({
            "#Perturb": n_use,
            "Kernel": best_kernel,
            "R2": float(r2_score(responses[va], pred)),
            "Weighted R2": weighted_r2_score(responses[va], pred, w_va),
            "WMAE": float(np.average(np.abs(resid), weights=w_va)),
            "WRMSE": float(np.sqrt(np.average(resid ** 2, weights=w_va))),
            "MAE": float(mean_absolute_error(responses[va], pred)),
            "RMSE": float(np.sqrt(mean_squared_error(responses[va], pred))),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Surrogate-family comparison (Stage 2)
# --------------------------------------------------------------------------

def score(y_true, y_pred, test_weight=None) -> dict[str, float]:
    out = {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }
    if test_weight is not None:
        resid = np.asarray(y_true, float) - np.asarray(y_pred, float)
        out["weighted_r2"] = weighted_r2_score(y_true, y_pred, test_weight)
        out["wmae"] = float(np.average(np.abs(resid), weights=test_weight))
        out["wrmse"] = float(np.sqrt(np.average(resid ** 2, weights=test_weight)))
    return out


def fit_score(reg, X_tr, y_tr, X_te, y_te, sample_weight=None, test_weight=None) -> dict[str, float]:
    """Fit, falling back to unweighted for estimators that reject sample_weight."""
    if sample_weight is not None:
        try:
            reg.fit(X_tr, y_tr, sample_weight=sample_weight)
        except TypeError:
            reg.fit(X_tr, y_tr)
    else:
        reg.fit(X_tr, y_tr)
    return score(y_te, reg.predict(X_te), test_weight)


def surrogate_comparison(
    masks: np.ndarray,
    responses: np.ndarray,
    distances: np.ndarray,
    best_kernel: str,
    sigma: float,
    *,
    seed: int = 42,
    n_permutations: int = 20,
) -> pd.DataFrame:
    """Stage 2: fidelity of alternative surrogates on one fixed perturbation pool.

    Every surrogate sees the same train/test split and the same kernel weights, so the
    only thing varying is the surrogate family. Test-set weights always use the standard
    kernel and sigma, keeping the weighted metrics comparable across all rows.

    Rows are tagged `candidate` (a serious surrogate), `control` (a deliberately
    degenerate variant, to show the weighting/regularisation is doing work) or
    `baseline` (chance level from permuted responses). The tag is not "null": pandas
    reads that string back from CSV as NaN.

    SCALE INVARIANCE. W1 responses are small and differ in scale between datasets
    (Seattle's are ~20x smaller than Chicago's), so any penalty whose strength depends on
    the response scale would make the comparison measure the scale rather than the family.
    Ridge is safe (loss and L2 penalty both scale with y^2). The GLMs are fitted
    unpenalized: with a log link their coefficients do not move with y, but their
    deviance does, so sklearn's default alpha=1 swamps the fit on small responses. The
    weak elastic net's alpha is set relative to the training-response SD for the same
    reason. All three are also fitted on a unit-scale response (`_unit_scale`), since a
    fixed optimiser tolerance is itself scale-dependent. Tweedie and Poisson GLMs are
    admissible at all because W1 >= 0.
    """
    tr, va, te = split_masks(len(masks), seed)
    trva = np.concatenate([tr, va])
    X_trva, y_trva = masks[trva], responses[trva]
    X_te, y_te = masks[te], responses[te]

    w_trva = np.clip(apply_kernel(distances[trva], best_kernel, sigma), 1e-8, None)
    w_te = np.clip(apply_kernel(distances[te], best_kernel, sigma), 1e-8, None)

    rows: list[dict] = []

    def add(role: str, label: str, metrics: dict) -> None:
        rows.append({"role": role, "surrogate": label, **metrics})

    weighted_ols = fit_score(LinearRegression(), X_trva, y_trva, X_te, y_te, w_trva, w_te)

    # --- candidates ---
    add("candidate", "Weighted OLS", weighted_ols)
    add("candidate", "Weighted Ridge",
        fit_score(Ridge(alpha=RIDGE_ALPHA), X_trva, y_trva, X_te, y_te, w_trva, w_te))
    add("candidate", "Bayesian ridge",
        fit_score(BayesianRidge(), X_trva, y_trva, X_te, y_te, w_trva, w_te))
    add("candidate", "Linear regression",
        fit_score(LinearRegression(), X_trva, y_trva, X_te, y_te, None, w_te))
    add("candidate", "Ridge (unweighted)",
        fit_score(Ridge(alpha=RIDGE_ALPHA), X_trva, y_trva, X_te, y_te, None, w_te))
    add("candidate", "Elastic net (weak)",
        fit_score(_unit_scale(ElasticNet(alpha=ELASTIC_NET_WEAK, l1_ratio=0.5, max_iter=20000)),
                  X_trva, y_trva, X_te, y_te, w_trva, w_te))
    add("candidate", "Random forest",
        fit_score(RandomForestRegressor(n_estimators=300, max_depth=8, random_state=seed, n_jobs=-1),
                  X_trva, y_trva, X_te, y_te, w_trva, w_te))
    add("candidate", "Hist. grad. boosting",
        fit_score(HistGradientBoostingRegressor(max_depth=4, random_state=seed),
                  X_trva, y_trva, X_te, y_te, w_trva, w_te))
    add("candidate", "Kernel ridge (RBF)",
        fit_score(KernelRidge(kernel="rbf", alpha=1.0), X_trva, y_trva, X_te, y_te, w_trva, w_te))
    add("candidate", "Tweedie GLM",
        fit_score(_unit_scale(TweedieRegressor(power=1.5, alpha=0.0, max_iter=20000)),
                  X_trva, y_trva, X_te, y_te, w_trva, w_te))
    add("candidate", "Poisson GLM",
        fit_score(_unit_scale(PoissonRegressor(alpha=0.0, max_iter=20000)),
                  X_trva, y_trva, X_te, y_te, w_trva, w_te))

    # --- controls: should underperform the weighted candidates ---
    add("control", "Unweighted OLS",
        fit_score(LinearRegression(), X_trva, y_trva, X_te, y_te, None, w_te))
    # Ridge with no penalty is weighted OLS; reported for completeness, not refitted.
    add("control", "Ridge alpha = 0", dict(weighted_ols))
    add("control", "Shallow tree",
        fit_score(DecisionTreeRegressor(max_depth=3, random_state=seed),
                  X_trva, y_trva, X_te, y_te, None, w_te))

    # --- null: chance level from permuted responses ---
    rng = np.random.default_rng(seed)
    null_scores = []
    for _ in range(n_permutations):
        resp_perm = responses[rng.permutation(len(responses))]
        ridge = Ridge(alpha=RIDGE_ALPHA)
        ridge.fit(masks[trva], resp_perm[trva], sample_weight=w_trva)
        null_scores.append(score(resp_perm[te], ridge.predict(masks[te]), w_te))
    keys = ("r2", "mae", "rmse", "weighted_r2", "wmae", "wrmse")
    add("baseline", "Null (permuted mean)",
        {k: float(np.mean([s[k] for s in null_scores])) for k in keys})
    add("baseline", "Null (permuted SD)",
        {k: float(np.std([s[k] for s in null_scores])) for k in keys})

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Distance-definition ablation
# --------------------------------------------------------------------------

def distance_ablation_table(
    masks: np.ndarray,
    responses: np.ndarray,
    distance_variants: Mapping[str, np.ndarray],
    tr: np.ndarray,
    va: np.ndarray,
    kernels: Sequence[str] = KERNELS,
    sigma_of: Callable[[np.ndarray], float] | None = None,
) -> pd.DataFrame:
    """Score every (distance definition x kernel) pair by validation R2.

    Generalised from the inline block in "chicago GeoSMILE.py" cell 24, which hard-coded
    the geo branch's variables. `sigma_of` derives the bandwidth from the training slice
    of each variant (default: its median, floored away from zero), since the variants are
    on different scales and cannot share one sigma.
    """
    if sigma_of is None:
        def sigma_of(d: np.ndarray) -> float:
            return max(float(np.median(d)), 1e-12)

    rows = []
    for name, values in distance_variants.items():
        values = np.asarray(values, dtype=float)
        sigma = sigma_of(values[tr])
        for kernel in kernels:
            ridge = Ridge(alpha=RIDGE_ALPHA)
            ridge.fit(
                masks[tr],
                responses[tr],
                sample_weight=np.clip(apply_kernel(values[tr], kernel, sigma), 1e-8, None),
            )
            rows.append({
                "distance": name,
                "kernel": kernel,
                "sigma": sigma,
                "val_R2": float(r2_score(responses[va], ridge.predict(masks[va]))),
            })
    return pd.DataFrame(rows).sort_values("val_R2", ascending=False).reset_index(drop=True)


def feature_distance_variants(explainer, masks: np.ndarray) -> dict[str, np.ndarray]:
    """Five locality distances for a feature-branch pool (masks: 1 = player kept).

    All are computed in closed form from per-column summaries, so no perturbed data
    matrix is ever materialised. Columns are standardised by their SD so no single
    unit of measurement dominates; SD (not MAD) because binary columns such as
    `waterfront` have a zero MAD.

      euclidean    RMS standardised displacement of the data caused by the masking
      cosine       1 - cosine similarity of original vs perturbed standardised data
      wasserstein  mean standardised W1 between each masked column and its baseline

    Cardinality (fraction masked) and anything built on it are intentionally excluded.
    """
    cols = explainer.all_columns
    X = explainer.X[cols].to_numpy(dtype=float)
    base = explainer.baseline[cols].to_numpy(dtype=float)
    mean, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
    Z, zb = (X - mean) / sd, (base - mean) / sd
    n = len(X)
    index = {c: i for i, c in enumerate(cols)}

    def per_player(values_by_column: np.ndarray) -> np.ndarray:
        return np.array([
            sum(values_by_column[index[c]] for c in explainer.player_groups[p]) for p in explainer.players
        ])

    sq_disp = per_player((((X - base) / sd) ** 2).mean(axis=0))
    w1 = per_player((np.abs(X - base) / sd).mean(axis=0))
    s_xx = per_player((Z ** 2).sum(axis=0))
    s_xb = per_player(zb * Z.sum(axis=0))
    s_bb = per_player(n * zb ** 2)

    kept = np.asarray(masks, dtype=float)
    masked = 1.0 - kept
    euclidean = np.sqrt(masked @ sq_disp)
    dot = kept @ s_xx + masked @ s_xb
    norm_p = np.sqrt(np.clip(kept @ s_xx + masked @ s_bb, 0.0, None))
    cosine = 1.0 - dot / (np.sqrt(s_xx.sum()) * norm_p + 1e-12)
    return {
        "euclidean": euclidean,
        "cosine": cosine,
        "wasserstein": (masked @ w1) / len(explainer.players),
    }


def geo_distance_variants(explainer, masks: np.ndarray) -> dict[str, np.ndarray]:
    """Five locality distances for a geo-branch pool (masks: 1 = unit masked).

      coord_displacement  mean distance of the masked rows' coordinates from the baseline
      cosine              1 - cosine similarity of original vs perturbed standardised coordinates

    Cardinality (fraction masked) and anything built on it are intentionally excluded.

    Generalised from the inline block in "chicago GeoSMILE.py" cell 24.
    """
    players, row_to_player = explainer._geo_players()
    n_players = len(players)
    coords = explainer.X[explainer.spatial_columns].to_numpy(dtype=float)
    base = explainer.baseline[explainer.spatial_columns].to_numpy(dtype=float)
    mean, sd = coords.mean(axis=0), coords.std(axis=0) + 1e-12
    Z, zb = (coords - mean) / sd, (base - mean) / sd

    def by_player(row_values: np.ndarray) -> np.ndarray:
        return np.bincount(row_to_player, weights=row_values, minlength=n_players)

    rows_per_player = np.bincount(row_to_player, minlength=n_players).astype(float)
    disp = by_player(np.linalg.norm(coords - base, axis=1))
    s_xx = by_player((Z ** 2).sum(axis=1))
    s_xb = by_player(Z @ zb)
    s_bb = rows_per_player * float(zb @ zb)

    M = np.asarray(masks, dtype=float)
    coord_displacement = (M @ disp) / np.maximum(M @ rows_per_player, 1.0)
    dot = s_xx.sum() - M @ (s_xx - s_xb)
    norm_p = np.sqrt(np.clip(s_xx.sum() - M @ (s_xx - s_bb), 0.0, None))
    cosine = 1.0 - dot / (np.sqrt(s_xx.sum()) * norm_p + 1e-12)
    return {
        "coord_displacement": coord_displacement,
        "cosine": cosine,
    }


# --------------------------------------------------------------------------
# Geo-branch players
# --------------------------------------------------------------------------

def kmeans_spatial_groups(
    X: pd.DataFrame,
    spatial_columns: Sequence[str],
    n_groups: int = 100,
    seed: int = 42,
) -> np.ndarray:
    """Cluster units into `n_groups` compact spatial groups; one group = one geo player.

    Standardised coordinates, KMeans(n_init=10) -- the grouping both city scripts used.
    Labels are zero-padded strings ("g007") so they sort and compare as player names.
    """
    from sklearn.cluster import KMeans

    coords = StandardScaler().fit_transform(X[list(spatial_columns)].to_numpy(dtype=float))
    labels = KMeans(n_clusters=n_groups, n_init=10, random_state=seed).fit_predict(coords)
    width = len(str(n_groups - 1))
    return np.array([f"g{label:0{width}d}" for label in labels])


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def long_rows(metrics: Mapping[str, object], branch: str, category: str) -> list[dict]:
    """Flatten a metrics dict into tidy Branch/Category/Metric/Value rows."""
    return [
        {"Branch": branch, "Category": category, "Metric": key, "Value": value}
        for key, value in metrics.items()
    ]
