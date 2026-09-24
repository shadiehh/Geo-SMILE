"""Geo-SMILE explainer.

The geospatial counterpart of XWhy's ``TabularExplainer``: a
:class:`~geosmile.core.explainer.BaseExplainer` built from a model and a
:class:`~geosmile.core.config.GeoSMILEConfig`, whose :meth:`explain` returns a
:class:`~geosmile.core.result.GeoSMILEXWhyResult`.

What it explains differs from XWhy's tabular explainer. XWhy explains one
instance; Geo-SMILE explains the whole prediction distribution of a dataset,
along two branches:

* **Feature branch.** Players are non-spatial predictors. A coalition masks a
  random subset of them to their baseline, holding the coordinates at each row's
  true value. The response is W1 between the original and perturbed prediction
  distributions over all rows.
* **Geo branch.** Players are spatial units. A coalition masks the coordinates
  of 5-10% of the units to the baseline location. The response is W1 over the
  masked units' rows only.

Each pool is fitted with a kernel-weighted linear surrogate
(:class:`~geosmile.surrogate.trainer.KernelSelectingTrainer`) whose coefficients
are the attributions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from geosmile._typing import Array
from geosmile.core.config import GeoSMILEConfig
from geosmile.core.context import GeoContext
from geosmile.core.explainer import BaseExplainer
from geosmile.core.result import GeoSMILEXWhyResult
from geosmile.core.types import Branch
from geosmile.distance.calculator import get_distance
from geosmile.distance.coalition import coalition_distance
from geosmile.distance.types import DistanceType
from geosmile.exceptions import GeoSMILEValueError
from geosmile.logger import logger
from geosmile.models.adapter import GeoModelAdapter
from geosmile.perturbation.feature import FeatureMaskPerturbation
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation, selection_bounds
from geosmile.surrogate.factory import SurrogateFactory
from geosmile.surrogate.kernels import KERNEL_TYPES, KernelType, apply_kernel
from geosmile.surrogate.trainer import KernelSelectingTrainer, MaskSplit
from geosmile.surrogate.types import SurrogateType

# Local-effect weights are clipped away from zero, as the held-out fidelity weights are.
_MIN_LOCAL_WEIGHT = 1e-8


class GeoSMILEExplainer(BaseExplainer):
    """Explain one fitted model along a Feature branch and a Geo branch.

    The model is the unified black box trained on ``feature_columns +
    spatial_columns`` together; Geo-SMILE never fits a model per branch.

    Example:
        >>> explainer = GeoSMILEExplainer(
        ...     model,
        ...     feature_columns=["a", "b"],
        ...     spatial_columns=["x", "y"],
        ...     spatial_unit_id="zone",
        ...     num_perturbations=500,
        ... )
        >>> feature = explainer.explain(frame, branch="feature")
        >>> geo = explainer.explain(frame, branch="geo")
        >>> feature.importance.head()

    """

    config: GeoSMILEConfig

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        feature_columns: Sequence[str],
        spatial_columns: Sequence[str],
        config: GeoSMILEConfig | None = None,
        *,
        spatial_unit_id: str | None = None,
        player_groups: Mapping[str, Sequence[str]] | None = None,
        baseline: pd.Series | None = None,
        num_perturbations: int = 4000,
        seed: int = 42,
        ridge_alpha: float = 1.0,
        kernels: Sequence[str | KernelType] = KERNEL_TYPES,
        surrogate_type: str | SurrogateType = SurrogateType.LIME_RIDGE,
        distance_type: str | DistanceType = DistanceType.WASSERSTEIN,
        train_fraction: float = 0.6,
        validation_fraction: float = 0.2,
        geo_selection_fraction: tuple[float, float] = (0.05, 0.10),
        geo_selection_floor: tuple[int, int] = (5, 10),
    ) -> None:
        """Initialize the explainer.

        As in XWhy, the keyword arguments build a :class:`GeoSMILEConfig` when
        ``config`` is ``None``; when a config is passed they are ignored.

        Args:
            model: Fitted black box with ``predict(DataFrame)``, or a callable.
            feature_columns: Non-spatial model inputs.
            spatial_columns: Coordinate model inputs.
            config: Explainer configuration.
            spatial_unit_id: Column grouping rows into geo players; ``None`` makes
                every row its own player.
            player_groups: Feature players as ``{name: columns}``; default one
                player per feature column.
            baseline: Masking values per column; default the data's medians.
            num_perturbations: Perturbations per branch.
            seed: Seed of the perturbation draws and the surrogate split.
            ridge_alpha: Ridge penalty of the surrogate.
            kernels: Candidate locality kernels.
            surrogate_type: Linear surrogate to fit.
            distance_type: Response distance.
            train_fraction: Share of the pool used to fit candidate surrogates.
            validation_fraction: Share used to choose the kernel.
            geo_selection_fraction: Share of geo players masked per coalition.
            geo_selection_floor: Minimum geo players masked per coalition.

        """
        if config is None:
            config = GeoSMILEConfig(
                num_perturbations=num_perturbations,
                seed=seed,
                ridge_alpha=ridge_alpha,
                kernels=tuple(KernelType.from_str(k) for k in kernels),
                surrogate_type=SurrogateType.from_str(surrogate_type),
                distance_type=DistanceType.from_str(distance_type),
                train_fraction=train_fraction,
                validation_fraction=validation_fraction,
                geo_selection_fraction=geo_selection_fraction,
                geo_selection_floor=geo_selection_floor,
            )
        super().__init__(config)
        self.model = GeoModelAdapter(model)
        self.feature_columns = list(feature_columns)
        self.spatial_columns = list(spatial_columns)
        self.spatial_unit_id = spatial_unit_id
        self.player_groups = player_groups
        self.baseline = baseline
        self._distance = get_distance(config.distance_type)

    # ------------------------------------------------------------------ data

    def prepare(self, instance: pd.DataFrame | GeoContext) -> GeoContext:
        """Prepare (or pass through) the context for a dataset.

        Args:
            instance: Rows to explain, or an already prepared context.

        Returns:
            GeoContext: Rows, predictions, baseline and spatial units.

        """
        if isinstance(instance, GeoContext):
            return instance
        return GeoContext.build(
            instance,
            self.model,
            feature_columns=self.feature_columns,
            spatial_columns=self.spatial_columns,
            spatial_unit_id=self.spatial_unit_id,
            player_groups=self.player_groups,
            baseline=self.baseline,
        )

    # --------------------------------------------------------------- explain

    def explain(
        self,
        instance: pd.DataFrame | GeoContext,
        branch: str | Branch = Branch.FEATURE,
        **kwargs: Any,  # noqa: ANN401
    ) -> GeoSMILEXWhyResult:
        """Explain a dataset along one branch.

        Args:
            instance: Rows to explain (the whole dataset), or a prepared
                :class:`GeoContext` to reuse across branches.
            branch: ``"feature"`` or ``"geo"``.
            **kwargs: Per-call overrides: ``num_perturbations``, ``seed``;
                feature branch ``keep_perturbations``; geo branch ``min_sel``
                and ``max_sel``.

        Returns:
            GeoSMILEXWhyResult: Coefficients, fidelity and the perturbation pool.

        """
        context = self.prepare(instance)
        if Branch.from_str(branch) is Branch.FEATURE:
            return self.explain_feature_branch(context, **kwargs)
        return self.explain_geo_branch(context, **kwargs)

    def explain_feature_branch(
        self,
        context: GeoContext,
        *,
        num_perturbations: int | None = None,
        seed: int | None = None,
        keep_perturbations: bool = True,
    ) -> GeoSMILEXWhyResult:
        """Explain the feature players.

        Args:
            context: Prepared dataset.
            num_perturbations: Coalitions to draw (default from config).
            seed: Seed (default from config).
            keep_perturbations: Keep the ``(n_masks, n_rows)`` perturbed
                predictions for :meth:`local_effects`. ``False`` saves memory
                (265 MB per explanation on 16,581 rows) and changes nothing else.

        Returns:
            GeoSMILEXWhyResult: The feature-branch explanation.

        """
        n_perturb = num_perturbations or self.config.num_perturbations
        seed = self.config.seed if seed is None else seed
        perturbation = FeatureMaskPerturbation(context.player_groups, context.baseline)
        masks = perturbation.generate(n_perturb, np.random.default_rng(seed))
        logger.info(
            "Feature branch: %d coalitions over %d players.",
            len(masks),
            len(perturbation.players),
        )

        model_input = context.model_input
        all_pert = (
            np.empty((len(masks), context.n_rows), dtype=np.float32)
            if keep_perturbations
            else None
        )
        responses = np.empty(len(masks), dtype=float)
        for j, mask in enumerate(masks):
            pert = self.model.predict(perturbation.apply_mask(model_input, mask))
            if all_pert is not None:
                all_pert[j] = pert
            responses[j] = self._distance.compute(context.predictions, pert)

        return self._fit(
            Branch.FEATURE,
            masks,
            responses,
            perturbation.players,
            n_perturb,
            seed,
            all_pert,
        )

    def explain_geo_branch(
        self,
        context: GeoContext,
        *,
        num_perturbations: int | None = None,
        seed: int | None = None,
        min_sel: int | None = None,
        max_sel: int | None = None,
    ) -> GeoSMILEXWhyResult:
        """Explain the spatial units.

        Args:
            context: Prepared dataset.
            num_perturbations: Coalitions to draw (default from config).
            seed: Seed (default from config).
            min_sel: Fewest units masked per coalition (default: the config's
                fraction and floor).
            max_sel: Most units masked per coalition.

        Returns:
            GeoSMILEXWhyResult: The geo-branch explanation.

        """
        n_perturb = num_perturbations or self.config.num_perturbations
        seed = self.config.seed if seed is None else seed
        units = context.units
        bounds = selection_bounds(
            units.n_players,
            min_sel,
            max_sel,
            self.config.geo_selection_fraction,
            self.config.geo_selection_floor,
        )
        perturbation = SpatialCoalitionPerturbation(
            units, context.spatial_columns, context.baseline, bounds
        )
        logger.info(
            "Geo branch: %d coalitions over %d units, %d-%d masked each.",
            n_perturb,
            units.n_players,
            *bounds,
        )

        model_input = context.model_input
        masks = np.zeros((n_perturb, units.n_players), dtype=np.int8)
        responses = np.zeros(n_perturb, dtype=float)
        rng = np.random.default_rng(seed)
        for j, selected in enumerate(perturbation.iter_coalitions(n_perturb, rng)):
            masks[j, selected] = 1
            rows = units.rows_of(selected)
            pred = self.model.predict(perturbation.apply_mask(model_input, rows))
            responses[j] = (
                self._distance.compute(context.predictions[rows], pred[rows])
                if rows.any()
                else 0.0
            )

        return self._fit(
            Branch.GEO, masks, responses, units.names, n_perturb, seed, None
        )

    def _fit(
        self,
        branch: Branch,
        masks: Array,
        responses: Array,
        players: Sequence[str],
        n_perturb: int,
        seed: int,
        all_pert: Array | None,
    ) -> GeoSMILEXWhyResult:
        distances = coalition_distance(masks, branch)
        trained = KernelSelectingTrainer.fit(
            x=masks,
            y=responses,
            distances=distances,
            player_names=players,
            seed=seed,
            kernels=self.config.kernels,
            surrogate_type=self.config.surrogate_type,
            ridge_alpha=self.config.ridge_alpha,
            train_fraction=self.config.train_fraction,
            validation_fraction=self.config.validation_fraction,
        )
        fit = trained.fit
        raw_data: dict[str, Any] = {
            "x_matrix": masks,
            "responses": responses,
            "distances": distances,
            "y_target": responses[trained.split.test],
            "y_pred": trained.test_predictions,
            "weights": trained.test_weights,
            "split": trained.split,
            "best_kernel": fit.best_kernel,
            "sigma": fit.sigma,
            "validation_r2_by_kernel": fit.validation_r2_by_kernel,
            "surrogate_method": SurrogateType.from_str(self.config.surrogate_type),
        }
        return GeoSMILEXWhyResult(
            coefficients=fit.coefficients,
            metrics=trained.metrics,
            raw_data=raw_data,
            branch=branch,
            surrogate=fit,
            n_perturb_requested=n_perturb,
            seed=seed,
            all_pert=all_pert,
        )

    # --------------------------------------------------------- local effects

    def local_effects(
        self,
        context: GeoContext,
        result: GeoSMILEXWhyResult,
        seed: int | None = None,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Fit one kernel-weighted surrogate per row: signed per-row player effects.

        Reuses the branch's mask pool, chosen kernel and bandwidth, so the local
        surrogates sit on exactly the geometry of the global one.

        SIGN. Masks are ``1`` = kept and the response is ``perturbed[i] -
        prediction[i]``, so coefficient ``j`` is the change from keeping player
        ``j`` at its true value instead of the baseline: player ``j``'s local
        contribution. Positive means the row's actual value raises its
        prediction above the baseline.

        Args:
            context: The context the result was computed on.
            result: A feature-branch result that kept its perturbations.
            seed: Split seed (default: the result's).

        Returns:
            tuple[pd.DataFrame, pd.Series]: ``(n_rows, n_players)`` effects and
            per-row held-out R2 (NaN where the held-out response is constant).

        Raises:
            GeoSMILEValueError: If ``result`` has no retained perturbations.

        """
        if result.all_pert is None or result.surrogate is None:
            raise GeoSMILEValueError(
                "local_effects requires a feature-branch result carrying `all_pert`; "
                "the geo branch perturbs a different row subset per mask."
            )
        from sklearn.metrics import r2_score

        fit = result.surrogate
        seed = result.seed if seed is None else seed
        split = MaskSplit.from_seed(
            len(fit.masks),
            seed,
            self.config.train_fraction,
            self.config.validation_fraction,
        )
        trva, te = split.train_validation, split.test
        weights = np.clip(
            apply_kernel(fit.distances[trva], fit.best_kernel, fit.sigma),
            _MIN_LOCAL_WEIGHT,
            None,
        )
        masks_trva, masks_te = fit.masks[trva], fit.masks[te]

        coefficients = np.empty((context.n_rows, fit.masks.shape[1]), dtype=float)
        r2_per_row = np.empty(context.n_rows, dtype=float)
        for i in range(context.n_rows):
            response = result.all_pert[:, i].astype(float) - context.predictions[i]
            surrogate = SurrogateFactory.create(
                method=self.config.surrogate_type,
                seed=seed,
                ridge_alpha=self.config.ridge_alpha,
            )
            surrogate.fit(masks_trva, response[trva], weights)
            coefficients[i] = surrogate.coefficients()
            held_out = response[te]
            r2_per_row[i] = (
                float(r2_score(held_out, surrogate.predict(masks_te)))
                if len(te) > 1 and np.ptp(held_out) > 1e-12
                else float("nan")
            )

        index = context.frame.index
        effects = pd.DataFrame(coefficients, columns=fit.player_names, index=index)
        return effects, pd.Series(r2_per_row, index=index, name="local_r2")

    # ------------------------------------------------------- interventions

    def intervene(
        self, context: GeoContext, branch: str | Branch, players: Sequence[str]
    ) -> float:
        """Response to masking exactly ``players`` (used by ATT faithfulness).

        Args:
            context: Prepared dataset.
            branch: Branch the players belong to.
            players: Player names to mask together.

        Returns:
            float: W1 between original and perturbed predictions (feature: all
            rows; geo: the masked units' rows, ``0.0`` if none).

        """
        model_input = context.model_input
        if Branch.from_str(branch) is Branch.FEATURE:
            perturbation = FeatureMaskPerturbation(
                context.player_groups, context.baseline
            )
            pred = self.model.predict(perturbation.mask_players(model_input, players))
            return self._distance.compute(context.predictions, pred)
        rows = context.units.rows_of(context.units.indices_of(list(players)))
        if not rows.any():
            return 0.0
        spatial = SpatialCoalitionPerturbation(
            context.units, context.spatial_columns, context.baseline, (1, 1)
        )
        pred = self.model.predict(spatial.apply_mask(model_input, rows))
        return self._distance.compute(context.predictions[rows], pred[rows])
