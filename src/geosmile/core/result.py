"""Result containers (mirror ``xwhy.core.result``).

:class:`BaseXWhyResult` has XWhy's fields and methods (``coefficients``,
``metrics``, ``raw_data``, ``base_values``, ``to_explanation``, ``plot``).
:class:`GeoSMILEXWhyResult` is the Geo-SMILE subclass, in the same position as
XWhy's ``TabularXWhyResult``. It also carries every attribute of Geo-SMILE's
original ``BranchResult`` (``branch``, ``surrogate``, ``importance``,
``fidelity``, ``all_pert``, ...), which is exported as an alias of this class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from geosmile._typing import Array
from geosmile.enums import Branch
from geosmile.exceptions import GeoSMILEKeyError
from geosmile.explanation import Explanation
from geosmile.metrics.regression import RegressionMetricResult
from geosmile.surrogate.trainer import SurrogateFit


@dataclass
class BaseXWhyResult(ABC):
    """Abstract base container for explanation results (XWhy-compatible)."""

    coefficients: Array
    metrics: RegressionMetricResult
    raw_data: dict[str, Any] = field(default_factory=dict)
    base_values: float | Array = 0.0

    @property
    @abstractmethod
    def feature_names(self) -> Sequence[str] | Array | None:
        """Feature names corresponding to the explanation attributions."""

    @property
    @abstractmethod
    def data(self) -> Array | Sequence[Any] | None:
        """The underlying data associated with the explanation."""

    def to_explanation(self) -> Explanation:
        """Convert the result into an :class:`Explanation`.

        Returns:
            Explanation: Attribution values with names and base values.

        """
        return Explanation(
            values=self.coefficients,
            base_values=self.base_values,
            data=self.data,
            feature_names=self.feature_names,
        )

    def to_shap(self) -> Explanation:
        """Return :meth:`to_explanation` (deprecated alias kept as in XWhy).

        Returns:
            Explanation: The same container as :meth:`to_explanation`.

        """
        return self.to_explanation()

    def plot(
        self, save_path: str | Path | None = None, show: bool = True
    ) -> str | None:
        """Plot the surrogate's held-out fidelity (actual vs predicted responses).

        Args:
            save_path: Optional path to save the figure.
            show: If True, display the figure.

        Returns:
            str | None: The saved path, or ``None`` if not saved.

        Raises:
            GeoSMILEKeyError: If ``raw_data`` lacks the fidelity arrays.

        """
        from geosmile.plots.metrics import plot_fidelity

        for key in ("y_target", "y_pred", "weights"):
            if key not in self.raw_data:
                raise GeoSMILEKeyError(
                    f"'{key}' must be present in raw_data to generate the "
                    "fidelity plot."
                )
        return plot_fidelity(
            metrics=self.metrics,
            y_target=self.raw_data["y_target"],
            y_pred=self.raw_data["y_pred"],
            weights=self.raw_data["weights"],
            save_path=save_path,
            show=show,
        )


@dataclass
class GeoSMILEXWhyResult(BaseXWhyResult):
    """One Geo-SMILE branch explanation of a dataset's prediction distribution.

    ``coefficients`` are the surrogate's coefficients, one per player. ``metrics``
    is XWhy's fidelity suite on the held-out perturbation split; ``fidelity`` is
    Geo-SMILE's original six-number version of the same evaluation.
    ``raw_data`` uses XWhy's keys, and every one of them is row-aligned over
    the same samples: the held-out perturbations the fidelity is measured on
    (``x_matrix``, ``y_target``, ``y_pred``, ``weights``, ``distances``), plus
    ``split`` and ``surrogate_method``. The full perturbation pool is on
    :attr:`surrogate` (``masks``, ``responses``, ``distances``).

    Attributes:
        branch: Which branch produced the result.
        surrogate: The fitted surrogate and its perturbation pool.
        n_perturb_requested: Perturbations requested (the feature pool can be
            smaller after de-duplication).
        seed: Seed of the perturbation draw and the split.
        all_pert: Feature branch only: the ``(n_masks, n_rows)`` perturbed
            predictions, kept for per-row :func:`local_effects`.
        context_signature: Signature of the :class:`GeoContext` the result was
            computed on; checked before the result is reused with a context.

    """

    branch: Branch = Branch.FEATURE
    surrogate: SurrogateFit | None = None
    n_perturb_requested: int = 0
    seed: int = 42
    all_pert: Array | None = None
    context_signature: tuple[Hashable, ...] | None = None

    @property
    def feature_names(self) -> list[str]:
        """Player names aligned with :attr:`coefficients`."""
        return [] if self.surrogate is None else list(self.surrogate.player_names)

    @property
    def feature_list(self) -> list[str]:
        """Alias of :attr:`feature_names`, the attribute XWhy's tabular plots read."""
        return self.feature_names

    @property
    def data(self) -> None:
        """A dataset-level explanation has no single explained instance."""
        return None

    @property
    def _fit(self) -> SurrogateFit:
        if self.surrogate is None:
            raise GeoSMILEKeyError("This result carries no fitted surrogate.")
        return self.surrogate

    @property
    def importance(self) -> pd.DataFrame:
        """Players ranked by ``score``, the branch's importance measure.

        Feature branch: ``score = |coefficient|``. The response is W1 over all
        rows and masks are ``1`` = kept, so an important player carries a large
        coefficient of either sign, and magnitude ranks it.

        Geo branch: ``score`` is the SIGNED coefficient. The response is W1 over
        only the masked units' rows, an intensive quantity, so a large unit whose
        rows barely move dilutes the shift and earns a large NEGATIVE
        coefficient. Ranked by magnitude those diluters would come first: in both
        published case studies ``|coef|`` is uncorrelated with each unit's
        isolated shift (Spearman 0.01) while the signed coefficient tracks it
        (0.89 Chicago, 0.95 Seattle). Positive means masking the unit's location
        shifts its predictions more than typical.

        Returns:
            pd.DataFrame: ``player``, ``coefficient``, ``abs_coefficient`` and
            ``score``, best first, ties broken by player name.

        """
        imp = self._fit.importance
        score = (
            imp["coefficient"] if self.branch == Branch.GEO else imp["abs_coefficient"]
        )
        return (
            imp.assign(score=score)
            .sort_values(["score", "player"], ascending=[False, True], kind="mergesort")
            .reset_index(drop=True)
        )

    @property
    def fidelity(self) -> dict[str, float]:
        """Geo-SMILE's six fidelity numbers on the held-out split."""
        return self._fit.fidelity
