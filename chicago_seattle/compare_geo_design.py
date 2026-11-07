"""compare_geo_design.py -- Chicago geo branch: KMeans k=100 groups vs one player per tract.

Chicago's geo players were changed from 100 KMeans clusters to the 795 census tracts
themselves, on the grounds that tracts are already an areal partition and clustering them
discards resolution the data has. This draws the two geo-sensitivity surfaces side by side
on one shared scale so the change can be judged visually rather than only through metrics.

The superseded k=100 surface is read from units_explanations_kmeans100_superseded.csv,
saved before the rerun. Nothing here recomputes an explanation.

Note that the FEATURE branches are untouched by this choice: they never use geo players,
so their maps are identical under either design. Only the geo branch can show a difference.

Usage:  py -3.13 compare_geo_design.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figure_style as fs  # noqa: E402
from figures_pipeline import COMPARISON_PCT, CityFigures  # noqa: E402

CITY = "chicago"
OLD = fs.OUT / CITY / "units_explanations_kmeans100_superseded.csv"


def main() -> None:
    if not OLD.exists():
        raise SystemExit(f"missing {OLD}; the superseded k=100 run is what this compares against")
    fs.apply_style()
    figures = CityFigures(CITY, pdf=True)
    old = pd.read_csv(OLD, dtype={"unit_id": str}).set_index("unit_id")
    units = figures.units
    old_geo = old.loc[units["unit_id"], "geo_sensitivity"].to_numpy(dtype=float)
    new_geo = units["geo_sensitivity"].to_numpy(dtype=float)

    n_old = old.loc[units["unit_id"], "geo_group"].nunique()
    # One shared sequential geo scale (the signed coefficient is not directional).
    norm = fs.geo_norm(np.concatenate([old_geo, new_geo]), pct=COMPARISON_PCT)
    panels = [
        (old_geo, f"KMeans k={n_old} groups\n(superseded)", fs.GEO_SENS_LABEL, norm, fs.GEO_SENS_CMAP),
        (new_geo, f"One player per tract\n({units['geo_group'].nunique()} players, reported)",
         fs.GEO_SENS_LABEL, norm, fs.GEO_SENS_CMAP),
    ]
    rho = pd.Series(old_geo).corr(pd.Series(new_geo), method="spearman")
    figures._map_panels(
        panels, f"{CITY.title()}: geo sensitivity under two definitions of a spatial player",
        "map_geo_design_compare", n_cols=2, dpi=fs.MAP_DPI,
        footer=fs.map_footer(
            CITY, len(units),
            f"Same XGBoost model and the same 4,000-coalition budget; only the geo player "
            f"changes. Each coalition masks 5-10% of the study area either way (5-10 groups, "
            f"or 40-80 tracts). Shared scale capped at the {COMPARISON_PCT}th percentile of "
            f"|value| over both panels. Rank correlation between the two surfaces: "
            f"{rho:.3f}. Feature-branch maps are unaffected by this choice."),
    )
    print(f"\nSpearman between the two geo surfaces: {rho:.4f}")
    print(f"k={n_old}: range {old_geo.min():+.4f} to {old_geo.max():+.4f}, "
          f"{len(np.unique(old_geo))} distinct values")
    print(f"per-tract: range {new_geo.min():+.4f} to {new_geo.max():+.4f}, "
          f"{len(np.unique(new_geo))} distinct values")


if __name__ == "__main__":
    main()
