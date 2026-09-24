"""Player-importance bar chart for one branch explanation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from geosmile.core.result import GeoSMILEXWhyResult

POSITIVE, NEGATIVE = "#ff0066", "#1f5fbf"


def plot_importance(
    result: GeoSMILEXWhyResult,
    top_k: int = 15,
    *,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Horizontal bars of the top players' signed coefficients.

    Players are ordered by the branch's own importance score (``|coef|`` for the
    feature branch, the signed coefficient for the geo branch); bar colour gives
    the sign.

    Args:
        result: A branch explanation.
        top_k: Number of players shown.
        title: Title (default names the branch).
        save_path: Optional path to save the figure.
        show: If True, display the figure.

    Returns:
        Figure: The matplotlib figure.

    """
    top = result.importance.head(top_k)
    coef = top["coefficient"].to_numpy(dtype=float)
    y = np.arange(len(top))[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(top) + 1.2))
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
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
