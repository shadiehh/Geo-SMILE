"""Geo-SMILE explainer.

The geospatial counterpart of XWhy's ``TabularExplainer``: a
:class:`~geosmile.core.explainer.BaseExplainer` built from a model and a
:class:`~geosmile.core.config.GeoSMILEConfig`, whose :meth:`explain` returns a
:class:`~geosmile.core.result.GeoSMILEXWhyResult`.

What it explains differs from XWhy's tabular explainer. XWhy explains one
instance; Geo-SMILE explains the whole prediction distribution of a dataset,
along two branches, each evaluated over ``M`` independent Gaussian-jittered
secondary samples per coalition (``config.secondary_samples``, ``M=10`` by
default; ``config.jitter_scale`` sets the jitter's standard deviation as a
fraction of each jittered column's own SD):

* **Feature branch.** Players are non-spatial predictors. A coalition masks a
  random subset of them to their baseline, holding the coordinates at each
  row's true value. The response is the mean black-box prediction over the
  ``M`` secondary samples and every row.
* **Geo branch.** Players are spatial units. A coalition relocates 5-10% of
  the units (at least 5-10 units) to a freshly, independently drawn donor
  unit's centroid *for each secondary sample*; coordinates of every row (not
  only the relocated ones) are jittered on every secondary sample. The
  response is the mean black-box prediction over the ``M`` secondary samples
  and every row (not only the relocated units' own rows).

Each branch's locality weight comes from the deployed distance
(:func:`~geosmile.distance.locality.input_marginal_wasserstein`): the summed
univariate Wasserstein-1 distance, over each permitted column, between a
coalition's own jittered sample and a shared jittered reference built from
the unperturbed input - not a function of the mask alone. The published
method fixes a single Gaussian/RBF kernel over that distance (the config's
``kernels`` default), rather than selecting a kernel shape per branch.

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
from geosmile.distance.locality import input_marginal_wasserstein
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


def _std_floor(values: Array) -> Array:
    """Column standard deviations, floored so a constant column still jitters."""
    sd = np.asarray(values).std(axis=0)
    return np.where(sd > 0, sd, 1.0)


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
        secondary_samples: int | None = None,
        jitter_scale: float | None = None,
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
            seed: Seed of the perturbation draws, the secondary-sample jitter
                and the surrogate split.
            ridge_alpha: Ridge penalty of the surrogate.
            kernels: Candidate locality kernels.
            surrogate_type: Kernel-weighted linear surrogate to fit.
            distance_type: Unused; kept for XWhy field parity (see
                :class:`GeoSMILEConfig`).
            train_fraction: Share of the pool used to fit candidate surrogates.
            validation_fraction: Share used to choose the kernel.
            geo_selection_fraction: Share of geo players masked per coalition.
            geo_selection_floor: Minimum geo players masked per coalition.
            secondary_samples: Independent Gaussian-jitter draws averaged per
                coalition (``M``).
            jitter_scale: Jitter SD as a fraction of each column's own SD.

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
            "secondary_samples": secondary_samples,
            "jitter_scale": jitter_scale,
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

        Each coalition's response is the mean black-box prediction over
        ``config.secondary_samples`` independent Gaussian-jittered secondary
        samples and every row (Geo-SMILE's expected-prediction
        target); its locality weight comes from the deployed distance
        (:func:`~geosmile.distance.locality.input_marginal_wasserstein`)
        between that same jittered sample and a shared jittered reference.

        Args:
            context: Prepared dataset.
            num_perturbations: Coalitions to draw (default from config).
            seed: Seed (default from config).
            keep_perturbations: Keep the ``(n_masks, n_rows)`` per-row
                expected-prediction responses for :meth:`local_effects`.
                ``False`` saves memory and changes nothing else.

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

        M = self.config.secondary_samples
        scale = self.config.jitter_scale
        feature_cols = context.feature_columns
        spatial_cols = context.spatial_columns
        n_rows = context.n_rows
        model_input = context.model_input
        x_feat = model_input[list(feature_cols)].to_numpy(dtype=float)
        spatial_vals = model_input[list(spatial_cols)].to_numpy(dtype=float)
        col_mean, col_std = x_feat.mean(axis=0), _std_floor(x_feat)
        base = context.baseline[list(feature_cols)].to_numpy(dtype=float)
        player_cols = [
            [feature_cols.index(c) for c in context.player_groups[p]]
            for p in perturbation.players
        ]
        rng = np.random.default_rng(seed)

        reference = x_feat[None, :, :] + rng.normal(
            scale=scale * col_std, size=(M, n_rows, len(feature_cols))
        )
        reference_z = (reference - col_mean) / col_std

        all_pert = (
            np.empty((len(masks), n_rows), dtype=np.float32)
            if keep_perturbations
            else None
        )
        responses = np.empty(len(masks), dtype=float)
        distances = np.empty(len(masks), dtype=float)
        for j, mask in enumerate(masks):
            pt = x_feat.copy()
            for p_idx in np.flatnonzero(mask == 0):
                pt[:, player_cols[p_idx]] = base[player_cols[p_idx]]
            samp = pt[None, :, :] + rng.normal(
                scale=scale * col_std, size=(M, n_rows, len(feature_cols))
            )
            pred = self._predict_mn(samp, spatial_vals, feature_cols, spatial_cols, M)
            per_row = pred.mean(axis=0)
            if all_pert is not None:
                all_pert[j] = per_row
            responses[j] = float(per_row.mean())
            distances[j] = input_marginal_wasserstein(
                reference_z, samp, col_mean, col_std
            )

        return self._fit(
            context,
            Branch.FEATURE,
            masks,
            responses,
            distances,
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

        Each coalition independently draws a fresh donor unit for every
        selected player *on each secondary sample*, relocates that player's
        rows to the donor's centroid, jitters every row's coordinates (not
        only the relocated rows'), and averages the black-box prediction over
        all secondary samples and every row - Geo-SMILE's
        expected-prediction target. The locality weight uses the same
        deployed distance as the Feature branch, over the coordinate columns.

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
        if units.n_players < 3:
            raise GeoSMILEValueError(
                "The geo branch needs at least three spatial units to draw a "
                "donor distinct from every selected player."
            )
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

        M = self.config.secondary_samples
        scale = self.config.jitter_scale
        spatial_cols = context.spatial_columns
        n_rows = context.n_rows
        model_input = context.model_input
        feature_vals = model_input[list(context.feature_columns)].to_numpy(dtype=float)
        coords = model_input[list(spatial_cols)].to_numpy(dtype=float)
        col_std = _std_floor(coords)
        col_mean = coords.mean(axis=0)
        row_to_player = units.row_to_player
        centroids = np.vstack(
            [coords[row_to_player == g].mean(axis=0) for g in range(units.n_players)]
        )
        rng = np.random.default_rng(seed)
        donor_rng = np.random.default_rng(seed + 1)

        reference = coords[None, :, :] + rng.normal(
            scale=scale * col_std, size=(M, n_rows, len(spatial_cols))
        )
        reference_z = (reference - col_mean) / col_std

        responses = np.zeros(n_perturb, dtype=float)
        distances = np.zeros(n_perturb, dtype=float)
        n_players = units.n_players
        for j, mask in enumerate(masks):
            selected = np.flatnonzero(mask)
            if selected.size == 0:
                distances[j] = input_marginal_wasserstein(
                    reference_z, reference, col_mean, col_std
                )
                responses[j] = float(context.predictions.mean())
                continue
            rows_by_player = [np.flatnonzero(row_to_player == g) for g in selected]
            samp = np.empty((M, n_rows, len(spatial_cols)), dtype=float)
            for k in range(M):
                donor_offset = donor_rng.integers(0, n_players - 1, size=selected.size)
                donors = donor_offset + (donor_offset >= selected)
                relocated = coords.copy()
                for donor, rows in zip(donors, rows_by_player, strict=True):
                    relocated[rows] = centroids[donor]
                samp[k] = relocated
            samp += rng.normal(scale=scale * col_std, size=samp.shape)
            pred = self._predict_mn_geo(
                samp, feature_vals, context.feature_columns, spatial_cols, M
            )
            responses[j] = float(pred.mean())
            distances[j] = input_marginal_wasserstein(
                reference_z, samp, col_mean, col_std
            )

        return self._fit(
            context,
            Branch.GEO,
            masks,
            responses,
            distances,
            units.names,
            n_perturb,
            seed,
            None,
        )

    def _predict_mn(
        self,
        samp: Array,
        spatial_vals: Array,
        feature_cols: Sequence[str],
        spatial_cols: Sequence[str],
        M: int,
    ) -> Array:
        """Predict a Feature-branch ``(M, n_rows, n_feature_cols)`` jittered sample.

        Args:
            samp: Jittered feature-column values.
            spatial_vals: Each row's (unjittered) coordinate values.
            feature_cols: Feature-column names, in ``samp``'s column order.
            spatial_cols: Coordinate-column names.
            M: Secondary samples.

        Returns:
            Array: ``(M, n_rows)`` predictions.

        """
        n_rows = samp.shape[1]
        flat_feat = samp.reshape(M * n_rows, -1)
        flat_spatial = np.tile(spatial_vals, (M, 1))
        frame = pd.DataFrame(flat_feat, columns=list(feature_cols))
        for i, col in enumerate(spatial_cols):
            frame[col] = flat_spatial[:, i]
        pred = self.model.predict(frame[[*feature_cols, *spatial_cols]])
        return pred.reshape(M, n_rows)

    def _predict_mn_geo(
        self,
        samp: Array,
        feature_vals: Array,
        feature_cols: Sequence[str],
        spatial_cols: Sequence[str],
        M: int,
    ) -> Array:
        """Predict a Geo-branch ``(M, n_rows, n_spatial_cols)`` jittered sample.

        Args:
            samp: Jittered, relocated coordinate values.
            feature_vals: Each row's (unperturbed) substantive predictor values.
            feature_cols: Feature-column names.
            spatial_cols: Coordinate-column names, in ``samp``'s column order.
            M: Secondary samples.

        Returns:
            Array: ``(M, n_rows)`` predictions.

        """
        n_rows = samp.shape[1]
        flat_spatial = samp.reshape(M * n_rows, -1)
        flat_feat = np.tile(feature_vals, (M, 1))
        frame = pd.DataFrame(flat_feat, columns=list(feature_cols))
        for i, col in enumerate(spatial_cols):
            frame[col] = flat_spatial[:, i]
        pred = self.model.predict(frame[[*feature_cols, *spatial_cols]])
        return pred.reshape(M, n_rows)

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
        distances: Array,
        players: Sequence[str],
        n_perturb: int,
        seed: int,
        all_pert: Array | None,
    ) -> GeoSMILEXWhyResult:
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

        SIGN. ``result.all_pert[j, i]`` is the expected prediction at row
        ``i`` under coalition ``j`` (the mean over the ``M`` secondary
        samples); the local response is that value minus row ``i``'s
        unperturbed prediction, so coefficient ``j`` is the change from
        keeping player ``j`` at its true value instead of the baseline:
        player ``j``'s local contribution. Positive means the row's actual
        value raises its prediction above the baseline. Subtracting a
        per-row constant before fitting changes only the per-row surrogate's
        intercept, not its coefficients.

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
