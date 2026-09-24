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
* **Geo branch.** Players are spatial units. A coalition moves the coordinates
  of 5-10% of the units (at least 5-10 units) to the baseline location. The
  response is W1 over the moved units' rows only.

Each pool is fitted with a kernel-weighted linear surrogate
(:class:`~geosmile.surrogate.trainer.KernelSelectingTrainer`) whose coefficients
are the attributions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.metrics import r2_score

from geosmile._defaults import MIN_WEIGHT
from geosmile._typing import Array
from geosmile.core.config import GeoSMILEConfig
from geosmile.core.context import GeoContext, baseline_key
from geosmile.core.explainer import BaseExplainer
from geosmile.core.result import GeoSMILEXWhyResult
from geosmile.distance.calculator import get_distance
from geosmile.distance.coalition import coalition_distance
from geosmile.distance.types import DistanceType
from geosmile.enums import Branch
from geosmile.exceptions import GeoSMILETypeError, GeoSMILEValueError
from geosmile.logger import logger
from geosmile.models.adapter import GeoModelAdapter
from geosmile.perturbation.feature import FeatureMaskPerturbation
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation, selection_bounds
from geosmile.surrogate.factory import SurrogateFactory
from geosmile.surrogate.kernels import apply_kernel
from geosmile.surrogate.trainer import KernelSelectingTrainer, MaskSplit
from geosmile.surrogate.types import KernelType, SurrogateType

_FEATURE_OPTIONS = frozenset({"num_perturbations", "seed", "keep_perturbations"})
_GEO_OPTIONS = frozenset({"num_perturbations", "seed", "min_sel", "max_sel"})
# Keyword arguments XWhy callers pass to ``explain`` that have no meaning here.
_XWHY_TOLERATED = frozenset({"feature_names"})


class GeoSMILEExplainer(BaseExplainer):
    """Explain one fitted model along a Feature branch and a Geo branch.

    The model is the unified black box trained on ``feature_columns +
    spatial_columns`` together; Geo-SMILE never fits a model per branch.

    Unlike XWhy's explainers, :meth:`explain` takes a dataset, not an instance,
    and explains one branch per call, so the class is not a drop-in replacement
    where XWhy code expects an instance explainer (see ``mismatch.md``). The
    typed :meth:`explain_feature_branch` and :meth:`explain_geo_branch` are the
    primary API; :meth:`explain` routes to them.

    Example:
        >>> explainer = GeoSMILEExplainer(
        ...     model,
        ...     feature_columns=["a", "b"],
        ...     spatial_columns=["x", "y"],
        ...     spatial_unit_id="zone",
        ...     num_perturbations=500,
        ... )
        >>> context = explainer.prepare(frame)
        >>> feature = explainer.explain(context, branch="feature")
        >>> geo = explainer.explain(context, branch="geo")

    """

    config: GeoSMILEConfig

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        config: GeoSMILEConfig | None = None,
        *,
        feature_columns: Sequence[str],
        spatial_columns: Sequence[str],
        spatial_unit_id: str | None = None,
        player_groups: Mapping[str, Sequence[str]] | None = None,
        baseline: pd.Series | None = None,
        num_perturbations: int | None = None,
        seed: int | None = None,
        ridge_alpha: float | None = None,
        kernels: Sequence[str | KernelType] | None = None,
        surrogate_type: str | SurrogateType | None = None,
        distance_type: str | DistanceType | None = None,
        train_fraction: float | None = None,
        validation_fraction: float | None = None,
        geo_selection_fraction: tuple[float, float] | None = None,
        geo_selection_floor: tuple[int, int] | None = None,
    ) -> None:
        """Initialize the explainer.

        As in XWhy's ``TabularExplainer``, ``config`` comes second and the
        method keyword arguments build a :class:`GeoSMILEConfig` when it is
        ``None``. Unset keyword arguments take the config's defaults; passing
        both a config and method keyword arguments is an error.

        Args:
            model: Fitted black box with ``predict(DataFrame)``, or a callable.
            config: Explainer configuration.
            feature_columns: Non-spatial model inputs.
            spatial_columns: Coordinate model inputs.
            spatial_unit_id: Column grouping rows into geo players; ``None`` makes
                every row its own player.
            player_groups: Feature players as ``{name: columns}``; default one
                player per feature column.
            baseline: Masking values per column; default the data's medians.
            num_perturbations: Perturbations per branch.
            seed: Seed of the perturbation draws and the surrogate split.
            ridge_alpha: Ridge penalty of the surrogate.
            kernels: Candidate locality kernels.
            surrogate_type: Kernel-weighted linear surrogate to fit.
            distance_type: Response distance.
            train_fraction: Share of the pool used to fit candidate surrogates.
            validation_fraction: Share used to choose the kernel.
            geo_selection_fraction: Share of geo players masked per coalition.
            geo_selection_floor: Minimum geo players masked per coalition.

        Raises:
            GeoSMILEValueError: If both ``config`` and method keyword arguments
                are given, or the keyword arguments are invalid.

        """
        overrides = {
            "num_perturbations": num_perturbations,
            "seed": seed,
            "ridge_alpha": ridge_alpha,
            "kernels": None if kernels is None else tuple(kernels),
            "surrogate_type": surrogate_type,
            "distance_type": distance_type,
            "train_fraction": train_fraction,
            "validation_fraction": validation_fraction,
            "geo_selection_fraction": geo_selection_fraction,
            "geo_selection_floor": geo_selection_floor,
        }
        given: dict[str, Any] = {
            name: value for name, value in overrides.items() if value is not None
        }
        if config is None:
            try:
                config = GeoSMILEConfig(**given)
            except ValidationError as err:
                raise GeoSMILEValueError(f"Invalid explainer settings: {err}") from err
        elif given:
            raise GeoSMILEValueError(
                "Pass either a config or method keyword arguments, not both: "
                f"{sorted(given)}"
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
        """Prepare the context for a dataset, or check a prepared one.

        Args:
            instance: Rows to explain, or a context prepared by this explainer
                (or by one with the same model and specification).

        Returns:
            GeoContext: Rows, predictions, baseline and spatial units.

        Raises:
            GeoSMILETypeError: If ``instance`` is neither a DataFrame nor a
                GeoContext.
            GeoSMILEValueError: If a context was built for another model or
                specification; its predictions would not be this model's.

        """
        if isinstance(instance, GeoContext):
            if instance.signature[:2] != self._signature():
                raise GeoSMILEValueError(
                    "This GeoContext was prepared for a different model or "
                    "specification; call prepare() on the data with this explainer."
                )
            return instance
        if not isinstance(instance, pd.DataFrame):
            raise GeoSMILETypeError(
                "Geo-SMILE explains a dataset: pass a pandas DataFrame (or a "
                f"GeoContext), not {type(instance).__name__}."
            )
        return GeoContext.build(
            instance,
            self.model,
            feature_columns=self.feature_columns,
            spatial_columns=self.spatial_columns,
            spatial_unit_id=self.spatial_unit_id,
            player_groups=self.player_groups,
            baseline=self.baseline,
        )

    def _signature(self) -> tuple[object, ...]:
        """Return the signature :meth:`GeoContext.build` gives this explainer."""
        groups = (
            {c: [c] for c in self.feature_columns}
            if self.player_groups is None
            else {str(k): list(v) for k, v in self.player_groups.items()}
        )
        spec = (
            tuple(self.feature_columns),
            tuple(self.spatial_columns),
            tuple((name, tuple(cols)) for name, cols in groups.items()),
            self.spatial_unit_id,
            baseline_key(self.baseline),
        )
        return (id(self.model.model), spec)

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
            **kwargs: Options of the chosen branch (``num_perturbations``,
                ``seed``; feature: ``keep_perturbations``; geo: ``min_sel``,
                ``max_sel``). ``fidelity_plot=True`` shows the fidelity plot, as
                in XWhy. XWhy's ``feature_names`` is accepted and ignored; any other
                keyword argument is ignored with a WARNING log, so typos are
                visible.

        Returns:
            GeoSMILEXWhyResult: Coefficients, fidelity and the perturbation pool.

        """
        context = self.prepare(instance)
        fidelity_plot = bool(kwargs.pop("fidelity_plot", False))
        chosen = Branch.from_str(branch)
        allowed = _FEATURE_OPTIONS if chosen is Branch.FEATURE else _GEO_OPTIONS
        tolerated = sorted(set(kwargs) & _XWHY_TOLERATED)
        if tolerated:
            logger.debug(
                "GeoSMILEExplainer.explain ignores XWhy options %s.", tolerated
            )
        unknown = sorted(set(kwargs) - allowed - _XWHY_TOLERATED)
        if unknown:
            logger.warning(
                "GeoSMILEExplainer.explain ignores unknown options %s (valid for the "
                "%s branch: %s).",
                unknown,
                chosen.value,
                sorted(allowed),
            )
        options = {k: v for k, v in kwargs.items() if k in allowed}
        result = (
            self.explain_feature_branch(context, **options)
            if chosen is Branch.FEATURE
            else self.explain_geo_branch(context, **options)
        )
        if fidelity_plot:
            result.plot(show=True)
        return result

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

        Raises:
            GeoSMILEValueError: If there are no feature players.

        """
        context = self.prepare(context)
        n_perturb, seed = self._resolve(num_perturbations, seed)
        if not context.players:
            raise GeoSMILEValueError("The feature branch needs at least one player.")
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
            context,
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
        context = self.prepare(context)
        n_perturb, seed = self._resolve(num_perturbations, seed)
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

        masks = perturbation.generate(n_perturb, np.random.default_rng(seed))
        model_input = context.model_input
        responses = np.zeros(n_perturb, dtype=float)
        for j, mask in enumerate(masks):
            rows = perturbation.masked_rows(mask)
            pred = self.model.predict(perturbation.move_rows(model_input, rows))
            responses[j] = (
                self._distance.compute(context.predictions[rows], pred[rows])
                if rows.any()
                else 0.0
            )

        return self._fit(
            context, Branch.GEO, masks, responses, units.names, n_perturb, seed, None
        )

    def _resolve(
        self, num_perturbations: int | None, seed: int | None
    ) -> tuple[int, int]:
        n_perturb = (
            self.config.num_perturbations
            if num_perturbations is None
            else num_perturbations
        )
        if n_perturb < 2:
            raise GeoSMILEValueError("num_perturbations must be at least 2.")
        return n_perturb, self.config.seed if seed is None else seed

    def _fit(
        self,
        context: GeoContext,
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
        test = trained.split.test
        raw_data: dict[str, Any] = {
            # XWhy keys, all row-aligned over the held-out perturbations.
            "x_matrix": masks[test],
            "y_target": responses[test],
            "y_pred": trained.test_predictions,
            "weights": trained.test_weights,
            "distances": distances[test],
            "surrogate_method": SurrogateType.from_str(self.config.surrogate_type),
            # Geo-SMILE addition: the split that defines the held-out rows.
            "split": trained.split,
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
            context_signature=context.signature,
        )

    # --------------------------------------------------------- local effects

    def local_effects(
        self,
        context: GeoContext,
        result: GeoSMILEXWhyResult,
        seed: int | None = None,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Fit one kernel-weighted surrogate per row: signed per-row player effects.

        Reuses the branch's mask pool, chosen kernel, bandwidth and split, so the
        local surrogates sit on exactly the geometry of the global one.

        SIGN. Masks are ``1`` = kept and the response is ``perturbed[i] -
        prediction[i]``, so coefficient ``j`` is the change from keeping player
        ``j`` at its true value instead of the baseline: player ``j``'s local
        contribution. Positive means the row's actual value raises its
        prediction above the baseline.

        Args:
            context: The context the result was computed on.
            result: A feature-branch result that kept its perturbations.
            seed: Split seed (default: the result's own split).

        Returns:
            tuple[pd.DataFrame, pd.Series]: ``(n_rows, n_players)`` effects and
            per-row held-out R2 (NaN where the held-out response is constant).

        Raises:
            GeoSMILEValueError: If ``result`` has no retained perturbations or was
                computed on a different context.

        """
        if result.all_pert is None or result.surrogate is None:
            raise GeoSMILEValueError(
                "local_effects requires a feature-branch result carrying `all_pert`; "
                "the geo branch perturbs a different row subset per mask."
            )
        context = self.prepare(context)
        if (
            result.context_signature is not None
            and result.context_signature != context.signature
        ) or result.all_pert.shape[1] != context.n_rows:
            raise GeoSMILEValueError(
                "This result was computed on a different context than the one given."
            )

        fit = result.surrogate
        split_seed = result.seed if seed is None else seed
        stored = result.raw_data.get("split")
        split = (
            stored
            if isinstance(stored, MaskSplit) and split_seed == result.seed
            else MaskSplit.from_seed(
                len(fit.masks),
                split_seed,
                self.config.train_fraction,
                self.config.validation_fraction,
            )
        )
        trva, te = split.train_validation, split.test
        weights = np.clip(
            apply_kernel(fit.distances[trva], fit.best_kernel, fit.sigma),
            MIN_WEIGHT,
            None,
        )
        masks_trva, masks_te = fit.masks[trva], fit.masks[te]

        coefficients = np.empty((context.n_rows, fit.masks.shape[1]), dtype=float)
        r2_per_row = np.empty(context.n_rows, dtype=float)
        for i in range(context.n_rows):
            response = result.all_pert[:, i].astype(float) - context.predictions[i]
            surrogate = SurrogateFactory.create(
                method=self.config.surrogate_type,
                seed=split_seed,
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
        context = self.prepare(context)
        model_input = context.model_input
        if Branch.from_str(branch) is Branch.FEATURE:
            perturbation = FeatureMaskPerturbation(
                context.player_groups, context.baseline
            )
            pred = self.model.predict(perturbation.mask_players(model_input, players))
            return self._distance.compute(context.predictions, pred)
        rows = context.units.rows_of(context.units.indices_of(players))
        if not rows.any():
            return 0.0
        spatial = SpatialCoalitionPerturbation(
            context.units, context.spatial_columns, context.baseline, (1, 1)
        )
        pred = self.model.predict(spatial.move_rows(model_input, rows))
        return self._distance.compute(context.predictions[rows], pred[rows])
