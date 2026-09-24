"""The original Geo-SMILE API, implemented on the refactored components.

Before the refactor Geo-SMILE was a single module, ``geosmile.py``, used as::

    from geosmile import GeoSMILE, split_masks, GEO_SEL_FRAC

    explainer = GeoSMILE(
        X=X,
        y=y,
        feature_columns=...,
        spatial_columns=...,
        estimator=XGBRegressor(...),
        seed=42,
    )
    result = explainer.explain_feature_branch(n_perturb=4000)

Every public name of that module is re-exported from the package root and
behaves as before: the case-study scripts run unchanged, and the regression
tests check that the numbers are identical. New code should use
:class:`~geosmile.explainers.GeoSMILEExplainer`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from geosmile._typing import Array
from geosmile.core.config import GeoSMILEConfig
from geosmile.core.context import GeoContext
from geosmile.core.result import GeoSMILEXWhyResult
from geosmile.core.types import Branch
from geosmile.exceptions import GeoSMILEValueError
from geosmile.explainers.geospatial import GeoSMILEExplainer
from geosmile.metrics import att
from geosmile.metrics.regression import fidelity_metrics, weighted_r2_score
from geosmile.models.adapter import GeoModelAdapter
from geosmile.perturbation.feature import FeatureMaskPerturbation, mask_pool
from geosmile.surrogate.kernels import apply_kernel
from geosmile.surrogate.trainer import (
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
    KernelSelectingTrainer,
    MaskSplit,
    SurrogateFit,
)

KernelName = Literal["rbf", "laplace", "inverse"]
KERNELS: tuple[KernelName, ...] = ("rbf", "laplace", "inverse")

RANDOM_SEED_DEFAULT = 42
N_PERTURB_DEFAULT = 4000
RIDGE_ALPHA = 1.0
TRAIN_FRAC, VAL_FRAC = TRAIN_FRACTION, VALIDATION_FRACTION
GEO_SEL_FRAC = (0.05, 0.10)

#: The original name of a branch explanation.
BranchResult = GeoSMILEXWhyResult

__all__ = [
    "GEO_SEL_FRAC",
    "KERNELS",
    "N_PERTURB_DEFAULT",
    "RANDOM_SEED_DEFAULT",
    "RIDGE_ALPHA",
    "TRAIN_FRAC",
    "VAL_FRAC",
    "BranchResult",
    "GeoSMILE",
    "KernelName",
    "SurrogateFit",
    "apply_kernel",
    "fidelity_metrics",
    "fit_weighted_ridge_surrogate",
    "mask_pool",
    "split_masks",
    "weighted_r2_score",
]


def split_masks(n: int, seed: int) -> tuple[Array, Array, Array]:
    """Seeded 60/20/20 train/validation/test partition of a perturbation pool.

    Args:
        n: Pool size.
        seed: Permutation seed.

    Returns:
        tuple[Array, Array, Array]: Train, validation and test
        indices.

    """
    split = MaskSplit.from_seed(n, seed)
    return split.train, split.validation, split.test


_split_indices = split_masks


def fit_weighted_ridge_surrogate(
    masks: Array,
    responses: Array,
    player_names: list[str],
    *,
    seed: int,
    kernels: Sequence[str] = KERNELS,
    distances: Array | None = None,
) -> SurrogateFit:
    """Kernel-weighted Ridge on a perturbation pool (the original entry point).

    ``distances`` defaults to ``1 - masks.mean(axis=1)``, which is correct only
    for ``1`` = player KEPT masks. Geo-branch masks mark masked units with ``1``
    and must pass ``distances=masks.mean(axis=1)``.

    Args:
        masks: ``(n, n_players)`` masks.
        responses: ``(n,)`` responses.
        player_names: Names of the mask columns.
        seed: Split seed.
        kernels: Candidate kernels.
        distances: Locality distances (see above).

    Returns:
        SurrogateFit: The fitted surrogate.

    """
    if distances is None:
        distances = 1.0 - np.asarray(masks).mean(axis=1)
    return KernelSelectingTrainer.fit(
        x=masks,
        y=responses,
        distances=distances,
        player_names=player_names,
        seed=seed,
        kernels=kernels,
        ridge_alpha=RIDGE_ALPHA,
    ).fit


class GeoSMILE:
    """Explains ONE fitted model along a Feature branch and a Geo branch.

    The original, dataset-bound API. The model is trained on
    ``feature_columns + spatial_columns`` together, never on one branch alone.
    Internally this holds a :class:`GeoSMILEExplainer` and one
    :class:`GeoContext` for ``X``.
    """

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series | Array,
        feature_columns: Sequence[str],
        spatial_columns: Sequence[str],
        *,
        model: Any = None,  # noqa: ANN401
        estimator: Any = None,  # noqa: ANN401
        spatial_unit_id: str | None = None,
        baseline: pd.Series | None = None,
        seed: int = RANDOM_SEED_DEFAULT,
        player_groups: dict[str, Sequence[str]] | None = None,
    ) -> None:
        """Bind the explainer to a dataset, fitting ``estimator`` if given.

        Args:
            X: All rows (features, coordinates and optional unit id).
            y: Target, used only to fit ``estimator``.
            feature_columns: Non-spatial model inputs.
            spatial_columns: Coordinate model inputs.
            model: A fitted model (takes precedence over ``estimator``).
            estimator: An unfitted estimator, fitted here on all model columns.
            spatial_unit_id: Column grouping rows into geo players.
            baseline: Masking values; default the column medians.
            seed: Default seed of every explanation.
            player_groups: Feature players as ``{name: columns}``. Grouping the
                coordinates into one player (``{"location": ["x", "y"]}``) gives
                the coordinate-included feature branch ("Feature-B").

        Raises:
            GeoSMILEValueError: If neither ``model`` nor ``estimator`` is given,
                or ``player_groups`` names columns the model does not use.

        """
        if model is None and estimator is None:
            raise GeoSMILEValueError(
                "Pass either a fitted `model` or an unfitted `estimator` "
                "to fit internally."
            )
        self.X = X.reset_index(drop=True)
        self.y = np.asarray(y).ravel()
        self.feature_columns = list(feature_columns)
        self.spatial_columns = list(spatial_columns)
        self.all_columns = self.feature_columns + self.spatial_columns
        self.spatial_unit_id = spatial_unit_id
        self.seed = seed
        groups = (
            {c: [c] for c in self.feature_columns}
            if player_groups is None
            else {name: list(cols) for name, cols in player_groups.items()}
        )
        unknown = sorted(
            {c for cols in groups.values() for c in cols} - set(self.all_columns)
        )
        if unknown:
            raise GeoSMILEValueError(
                f"player_groups reference columns the model does not use: {unknown}"
            )
        self.player_groups = groups
        self.players = list(groups)

        if model is not None:
            self.model = model
        else:
            self.model = estimator
            self.model.fit(self.X[self.all_columns], self.y)

        self.explainer = GeoSMILEExplainer(
            self.model,
            self.feature_columns,
            self.spatial_columns,
            GeoSMILEConfig(num_perturbations=N_PERTURB_DEFAULT, seed=seed),
            spatial_unit_id=spatial_unit_id,
            player_groups=groups,
            baseline=baseline,
        )
        self.context = self.explainer.prepare(self.X)
        self.baseline = self.context.baseline
        self.predictions = self.context.predictions

    # ---- branches ---------------------------------------------------------

    def explain_feature_branch(
        self,
        n_perturb: int = N_PERTURB_DEFAULT,
        seed: int | None = None,
        *,
        keep_perturbations: bool = True,
    ) -> GeoSMILEXWhyResult:
        """Explain the feature pool (see ``GeoSMILEExplainer.explain_feature_branch``).

        Args:
            n_perturb: Coalitions to draw.
            seed: Seed (default: the instance's).
            keep_perturbations: Keep perturbed predictions for local effects.

        Returns:
            GeoSMILEXWhyResult: The feature-branch result.

        """
        return self.explainer.explain_feature_branch(
            self.context,
            num_perturbations=n_perturb,
            seed=self.seed if seed is None else seed,
            keep_perturbations=keep_perturbations,
        )

    def explain_geo_branch(
        self,
        n_perturb: int = N_PERTURB_DEFAULT,
        min_sel: int | None = None,
        max_sel: int | None = None,
        seed: int | None = None,
    ) -> GeoSMILEXWhyResult:
        """Explain the spatial units (see ``GeoSMILEExplainer.explain_geo_branch``).

        Args:
            n_perturb: Coalitions to draw.
            min_sel: Fewest units masked per coalition.
            max_sel: Most units masked per coalition.
            seed: Seed (default: the instance's).

        Returns:
            GeoSMILEXWhyResult: The geo-branch result.

        """
        return self.explainer.explain_geo_branch(
            self.context,
            num_perturbations=n_perturb,
            seed=self.seed if seed is None else seed,
            min_sel=min_sel,
            max_sel=max_sel,
        )

    def explain(
        self, n_perturb: int = N_PERTURB_DEFAULT, seed: int | None = None
    ) -> dict[str, GeoSMILEXWhyResult]:
        """Explain both branches.

        Args:
            n_perturb: Coalitions per branch.
            seed: Seed (default: the instance's).

        Returns:
            dict[str, GeoSMILEXWhyResult]: ``{"feature": ..., "geo": ...}``.

        """
        return {
            "feature": self.explain_feature_branch(n_perturb, seed),
            "geo": self.explain_geo_branch(n_perturb, seed=seed),
        }

    def local_effects(
        self, result: GeoSMILEXWhyResult, seed: int | None = None
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Per-row signed player effects (see ``GeoSMILEExplainer.local_effects``).

        Args:
            result: Feature-branch result with retained perturbations.
            seed: Split seed (default: the result's).

        Returns:
            tuple[pd.DataFrame, pd.Series]: Effects and per-row held-out R2.

        """
        return self.explainer.local_effects(self.context, result, seed)

    def _geo_players(self) -> tuple[list[Any], Array]:
        """Return ``(player ids, row -> player index)`` for the geo branch."""
        units = self.context.units
        return list(units.players), units.row_to_player

    def _perturb_feature(self, mask_row: Array) -> Array:
        perturbation = FeatureMaskPerturbation(self.player_groups, self.baseline)
        return GeoModelAdapter(self.model).predict(
            perturbation.apply_mask(self.X[self.all_columns], mask_row)
        )

    # ---- evaluation ---------------------------------------------------------

    @staticmethod
    def accuracy(
        result: GeoSMILEXWhyResult, reference_players: set[str], k: int | None = None
    ) -> dict[str, float]:
        """ATT accuracy against a reference set (see :func:`att.accuracy`).

        Args:
            result: A branch result.
            reference_players: Important players per the reference.
            k: Size of the predicted top set.

        Returns:
            dict[str, float]: Accuracy, F1, AUROC and top-k overlap metrics.

        """
        return att.accuracy(result, reference_players, k)

    def faithfulness(
        self,
        result: GeoSMILEXWhyResult,
        k: int,
        n_random: int = 1000,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Top-k / bottom-k / random-k intervention test (see :func:`att.faithfulness`).

        Args:
            result: A branch result.
            k: Players masked per intervention.
            n_random: Random k-sets for the null distribution.
            seed: Seed of the random draws (default: the instance's).

        Returns:
            dict[str, Any]: Intervention responses and the empirical p-value.

        """
        return att.faithfulness(
            self.explainer,
            self.context,
            result,
            k,
            n_random,
            self.seed if seed is None else seed,
        )

    def _intervene_feature(self, players: list[str]) -> float:
        return self.explainer.intervene(self.context, Branch.FEATURE, players)

    def _intervene_geo(self, players: list[str]) -> float:
        return self.explainer.intervene(self.context, Branch.GEO, players)

    def stability(
        self,
        baseline_result: GeoSMILEXWhyResult,
        modified_geosmile: GeoSMILE,
        k: int,
        n_perturb: int | None = None,
    ) -> dict[str, float]:
        """Recompute the branch on a modified dataset and compare the rankings.

        Args:
            baseline_result: Result on this instance's data.
            modified_geosmile: A second instance built on the modified data.
            k: Size of the compared top sets.
            n_perturb: Perturbations (default: the baseline's).

        Returns:
            dict[str, float]: Top-k Jaccard, score Spearman, prediction control.

        """
        n_perturb = n_perturb or baseline_result.n_perturb_requested
        modified_result = (
            modified_geosmile.explain_feature_branch(
                n_perturb, seed=baseline_result.seed
            )
            if baseline_result.branch == Branch.FEATURE
            else modified_geosmile.explain_geo_branch(
                n_perturb, seed=baseline_result.seed
            )
        )
        return self.compare_results(
            baseline_result, modified_result, modified_geosmile, k
        )

    def compare_results(
        self,
        baseline_result: GeoSMILEXWhyResult,
        modified_result: GeoSMILEXWhyResult,
        modified_geosmile: GeoSMILE,
        k: int,
    ) -> dict[str, float]:
        """Stability metrics for an already-computed modified result.

        Args:
            baseline_result: Result on this instance's data.
            modified_result: Result on the modified data.
            modified_geosmile: The instance that produced ``modified_result``.
            k: Size of the compared top sets.

        Returns:
            dict[str, float]: Top-k Jaccard, score Spearman, prediction control.

        """
        return att.compare_results(
            baseline_result,
            modified_result,
            k,
            self.predictions,
            modified_geosmile.predictions,
        )

    def consistency(
        self,
        branch: Literal["feature", "geo"],
        seeds: Sequence[int],
        n_perturb: int = N_PERTURB_DEFAULT,
        top_pct: float = 20.0,
    ) -> dict[str, Any]:
        """Reproducibility across seeded reruns (see :func:`att.consistency`).

        Args:
            branch: ``"feature"`` or ``"geo"``.
            seeds: One run per seed.
            n_perturb: Perturbations per run.
            top_pct: Size of the compared top set, in percent.

        Returns:
            dict[str, Any]: Per-player variance/SD and pairwise agreement.

        """
        return att.consistency(
            self.explainer, self.context, branch, seeds, n_perturb, top_pct
        )


def as_context(obj: GeoContext | GeoSMILE) -> GeoContext:
    """Accept a :class:`GeoContext` or a legacy :class:`GeoSMILE` instance.

    Args:
        obj: Context or legacy explainer.

    Returns:
        GeoContext: The context.

    """
    return obj.context if isinstance(obj, GeoSMILE) else obj
