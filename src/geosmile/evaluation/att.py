"""ATT evaluation metrics: accuracy, faithfulness, stability and consistency.

These are the attribution-quality properties used in the Geo-SMILE evaluations.
XWhy has fidelity metrics (:mod:`geosmile.metrics.regression` mirrors them) and a
text stability score; the ATT properties below are Geo-SMILE's own.

Two faithfulness measures are provided, because the case studies use both:

* :func:`faithfulness` - model-based intervention test. Mask the top-k players
  and compare the response with bottom-k and random-k (Chicago, Seattle).
* :func:`faithfulness_correlation` - KG-SMILE (2025, Sec. 5.3). Across a set of
  models, the Pearson correlation between an external measure of model
  competence (e.g. predictive R2) and an attribution-quality score (e.g. ATT
  accuracy or ATT-AUC) (Hull).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from geosmile._typing import Array
from geosmile.enums import Branch
from geosmile.exceptions import GeoSMILEValueError
from geosmile.logger import logger

if TYPE_CHECKING:
    from geosmile.core.context import GeoContext
    from geosmile.core.result import GeoSMILEXWhyResult
    from geosmile.explainers.geospatial import GeoSMILEExplainer


def _check_k(k: int, n_players: int) -> None:
    if not 1 <= k <= n_players:
        raise GeoSMILEValueError(f"k must be between 1 and {n_players}; got {k}.")


def accuracy(
    result: GeoSMILEXWhyResult,
    reference_players: set[str] | set[int] | set[str | int],
    k: int | None = None,
) -> dict[str, float | int]:
    """ATT accuracy against an external reference set of important players.

    Args:
        result: A branch explanation.
        reference_players: Players an expert (or ground truth) marks important.
        k: Size of the predicted top set (default: the reference's size).

    Returns:
        dict[str, float | int]: ``ATT_ACC`` ((TP+TN)/n), ``ATT_F1``, ``ATT_AUROC`` (of
        the continuous score), ``precision_at_k`` (= the top-k overlap share),
        ``recall_at_k``, ``jaccard_at_k`` and the confusion counts. Reference
        ids are compared as strings, like the players.

    Raises:
        GeoSMILEValueError: If ``k`` is not between 1 and the number of players.

    """
    imp = result.importance.copy()
    imp["player"] = imp["player"].astype(str)
    reference_players = {str(p) for p in reference_players}
    k = len(reference_players) if k is None else k
    _check_k(k, len(imp))
    y_ref = imp["player"].isin(reference_players).to_numpy(dtype=int)
    predicted_top = set(imp.head(k)["player"])
    y_pred = imp["player"].isin(predicted_top).to_numpy(dtype=int)

    tp = int(np.sum((y_pred == 1) & (y_ref == 1)))
    tn = int(np.sum((y_pred == 0) & (y_ref == 0)))
    fp = int(np.sum((y_pred == 1) & (y_ref == 0)))
    fn = int(np.sum((y_pred == 0) & (y_ref == 1)))
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else float("nan")
    )
    try:
        auroc = float(roc_auc_score(y_ref, imp["score"]))
    except ValueError:
        auroc = float("nan")
    union = predicted_top | reference_players
    jaccard = (
        len(predicted_top & reference_players) / len(union) if union else float("nan")
    )
    return {
        "ATT_ACC": (tp + tn) / (tp + tn + fp + fn),
        "ATT_F1": f1,
        "ATT_AUROC": auroc,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "jaccard_at_k": jaccard,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def faithfulness(
    explainer: GeoSMILEExplainer,
    context: GeoContext,
    result: GeoSMILEXWhyResult,
    k: int,
    n_random: int = 1000,
    seed: int | None = None,
) -> dict[str, Any]:
    """Top-k vs bottom-k vs random-k intervention test (no reference needed).

    Args:
        explainer: The explainer that produced ``result``.
        context: The context ``result`` was computed on.
        result: The branch explanation whose ranking is tested.
        k: Number of players masked per intervention.
        n_random: Random k-sets drawn for the null distribution.
        seed: Seed of the random draws (default: the explainer's).

    Returns:
        dict[str, Any]: Responses to top/bottom/random masking, their
        differences, the random 95% interval and an empirical p-value.

    Raises:
        GeoSMILEValueError: If ``k`` is not between 1 and the number of players.

    """
    seed = explainer.config.seed if seed is None else seed
    rng = np.random.default_rng(seed)
    ranked = result.importance["player"].tolist()
    _check_k(k, len(ranked))
    if 2 * k > len(ranked):
        logger.warning(
            "Faithfulness: top-%d and bottom-%d overlap among %d players, so "
            "top_minus_bottom is biased towards 0.",
            k,
            k,
            len(ranked),
        )
    top_k, bottom_k = ranked[:k], ranked[-k:]

    def respond(players: Sequence[str]) -> float:
        return explainer.intervene(context, result.branch, players)

    w_top = respond(top_k)
    w_bottom = respond(bottom_k)
    random_responses = np.array(
        [
            respond(list(rng.choice(ranked, size=k, replace=False)))
            for _ in range(n_random)
        ]
    )
    random_mean = float(random_responses.mean())
    ci_lo, ci_hi = np.percentile(random_responses, [2.5, 97.5])
    p_emp = (1 + int(np.sum(random_responses >= w_top))) / (n_random + 1)
    return {
        "top_response": w_top,
        "bottom_response": w_bottom,
        "random_mean": random_mean,
        "random_ci95": (float(ci_lo), float(ci_hi)),
        "top_minus_random": w_top - random_mean,
        "top_minus_bottom": w_top - w_bottom,
        "empirical_p": p_emp,
        "n_random": n_random,
    }


def faithfulness_correlation(
    competence: Sequence[float] | Array,
    quality: Sequence[float] | Array,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> dict[str, float | int]:
    """KG-SMILE ATT faithfulness: attribution quality vs model competence.

    Given one entry per model, e.g. ``competence`` = predictive R2 and
    ``quality`` = ATT accuracy or ATT-AUC, faithfulness is Pearson ``r``. A strong
    positive ``r`` means the attribution metric tracks model competence.

    Args:
        competence: External model-performance measure, one per model.
        quality: Attribution-quality score, one per model.
        alternative: Alternative hypothesis for the p-values; ``"greater"`` tests
            "quality rises with competence".

    Returns:
        dict[str, float]: ``pearson_r`` (the faithfulness), ``pearson_p``,
        ``spearman_rho``, ``spearman_p`` and ``n_models`` (an int). With few
        models the test has little power: at n = 10, |r| must exceed about 0.55
        for a one-sided p < 0.05.

    Raises:
        GeoSMILEValueError: If the inputs differ in length or have fewer than
            three finite pairs.

    """
    x = np.asarray(competence, dtype=float)
    y = np.asarray(quality, dtype=float)
    if x.shape != y.shape:
        raise GeoSMILEValueError(
            "competence and quality must have one entry per model."
        )
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 3:
        raise GeoSMILEValueError("At least three models with finite scores are needed.")
    r, p = pearsonr(x, y, alternative=alternative)
    rho, sp = spearmanr(x, y, alternative=alternative)
    return {
        "pearson_r": float(r),
        "pearson_p": float(p),
        "spearman_rho": float(rho),
        "spearman_p": float(sp),
        "n_models": len(x),
    }


def compare_results(
    baseline_result: GeoSMILEXWhyResult,
    modified_result: GeoSMILEXWhyResult,
    k: int,
    baseline_predictions: Array | None = None,
    modified_predictions: Array | None = None,
) -> dict[str, float]:
    """ATT stability between two explanations of the same branch.

    Args:
        baseline_result: Explanation of the original data.
        modified_result: Explanation after a controlled modification (e.g. one
            spatial unit held out and added back).
        k: Size of the compared top sets.
        baseline_predictions: Optional model predictions on the original data.
        modified_predictions: Optional predictions on the modified data (its
            first rows aligned with the original); used as a control.

    Returns:
        dict[str, float]: ``stability_jaccard`` (top-k), ``stability_spearman``
        (scores of the shared players) and ``prediction_spearman_control``
        (NaN without predictions).

    """
    base_top = set(baseline_result.importance.head(k)["player"])
    mod_top = set(modified_result.importance.head(k)["player"])
    union = base_top | mod_top
    jaccard = len(base_top & mod_top) / len(union) if union else float("nan")

    common = list(
        set(baseline_result.importance["player"])
        & set(modified_result.importance["player"])
    )
    b = baseline_result.importance.set_index("player").loc[common, "score"]
    m = modified_result.importance.set_index("player").loc[common, "score"]
    rho = float(spearmanr(b, m).correlation) if len(common) > 1 else float("nan")

    pred_rho = float("nan")
    if baseline_predictions is not None and modified_predictions is not None:
        n = len(baseline_predictions)
        pred_rho = float(
            spearmanr(baseline_predictions, modified_predictions[:n]).correlation
        )
    return {
        "stability_jaccard": jaccard,
        "stability_spearman": rho,
        "prediction_spearman_control": pred_rho,
    }


def consistency(
    explainer: GeoSMILEExplainer,
    context: GeoContext,
    branch: str | Branch,
    seeds: Sequence[int],
    num_perturbations: int | None = None,
    top_pct: float = 20.0,
    **explain_options: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Reproducibility across independently seeded perturbation runs.

    The primary measure is the across-run variance and SD of each player's
    coefficient. Pairwise rank Spearman, score Pearson and top-``top_pct``%
    Jaccard are computed on the branch's importance score (``|coef|`` for the
    feature branch, the signed coefficient for the geo branch).

    Args:
        explainer: The explainer to rerun.
        context: The dataset.
        branch: Branch to rerun.
        seeds: One run per seed (at least two).
        num_perturbations: Perturbations per run (default from config).
        top_pct: Size of the compared top set, in percent.
        **explain_options: Further branch options for every run (e.g. the geo
            branch's ``min_sel``/``max_sel``), so the reruns use the design of
            the result being assessed.

    Returns:
        dict[str, Any]: Per-player variance/SD table, the raw ``(runs x
        players)`` coefficients and summary statistics.

    Raises:
        GeoSMILEValueError: With fewer than two seeds.

    """
    if len(seeds) < 2:
        raise GeoSMILEValueError("Consistency needs at least two seeds.")
    branch = Branch.from_str(branch)
    options: dict[str, Any] = {
        "num_perturbations": num_perturbations,
        **explain_options,
    }
    runs = [explainer.explain(context, branch, seed=s, **options) for s in seeds]
    players = runs[0].importance.sort_values("player")["player"].tolist()
    coef_matrix = np.array(
        [
            r.importance.set_index("player").loc[players, "coefficient"].to_numpy()
            for r in runs
        ]
    )

    variance = coef_matrix.var(axis=0, ddof=1)
    sd = coef_matrix.std(axis=0, ddof=1)
    per_player = pd.DataFrame(
        {
            "player": players,
            "mean_coefficient": coef_matrix.mean(0),
            "variance": variance,
            "sd": sd,
        }
    )

    rank_vals, score_vals, jac_vals = [], [], []
    score_matrix = coef_matrix if branch is Branch.GEO else np.abs(coef_matrix)
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            a, b = score_matrix[i], score_matrix[j]
            rank_vals.append(spearmanr(a, b).correlation)
            score_vals.append(pearsonr(a, b)[0])
            ta, tb = np.percentile(a, 100 - top_pct), np.percentile(b, 100 - top_pct)
            top_a, top_b = set(np.flatnonzero(a >= ta)), set(np.flatnonzero(b >= tb))
            jac_vals.append(
                len(top_a & top_b) / len(top_a | top_b) if (top_a | top_b) else 1.0
            )

    return {
        "seeds": list(seeds),
        "per_player": per_player,
        "runs": pd.DataFrame(coef_matrix, columns=players).assign(seed=list(seeds)),
        "variance_mean": float(variance.mean()),
        "variance_median": float(np.median(variance)),
        "sd_mean": float(sd.mean()),
        "sd_median": float(np.median(sd)),
        "sd_max": float(sd.max()),
        "rank_spearman_mean": float(np.nanmean(rank_vals)),
        "score_pearson_mean": float(np.nanmean(score_vals)),
        f"top_{int(top_pct)}pct_jaccard_mean": float(np.nanmean(jac_vals)),
    }
