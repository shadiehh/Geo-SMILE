"""Player-importance bar chart for one branch explanation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from geosmile.core.result import GeoSMILEXWhyResult

POSITIVE, NEGATIVE = "#ff0066", "#1f5fbf"


def plot_importance(
    result: GeoSMILEXWhyResult,
    top_k: int = 15,
    *,
    title: str | None = None,
    ax: Axes | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> str | None:
    """Horizontal bars of the top players' signed coefficients.

    Players are ordered by the branch's own importance score (``|coef|`` for the
    feature branch, the signed coefficient for the geo branch); bar colour gives
    the sign. Follows XWhy's plotting convention (``show=True``, returns the
    saved path).

    Args:
        result: A branch explanation.
        top_k: Number of players shown.
        title: Title (default names the branch).
        ax: Axes to draw on (default: a new figure, closed afterwards).
        save_path: Optional path to save the figure.
        show: If True, display the figure.

    Returns:
        str | None: The absolute saved path, or ``None`` if not saved.

    """
    top = result.importance.head(top_k)
    coef = top["coefficient"].to_numpy(dtype=float)
    y = np.arange(len(top))[::-1]
    owns_figure = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(top) + 1.2))
    else:
        fig = ax.get_figure()  # type: ignore[assignment]
    ax.barh(y, coef, color=np.where(coef >= 0, POSITIVE, NEGATIVE), height=0.62)
    ax.set_yticks(y, top["player"].astype(str).tolist())
    ax.axvline(0, color="#6b6a63", linewidth=0.8)
    ax.set_xlabel("Surrogate coefficient")
    ax.set_title(
        title or f"{str(result.branch).title()} branch: top {len(top)} players",
        loc="left",
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    saved = None
    if save_path is not None and fig is not None:
        fig.tight_layout()
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        saved = str(Path(save_path).resolve())
    if show:
        plt.show()
    if owns_figure and fig is not None:
        plt.close(fig)
    return saved
