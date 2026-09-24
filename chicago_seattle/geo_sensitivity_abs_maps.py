"""geo_sensitivity_abs_maps.py -- geo sensitivity as |coefficient|, for Chicago and Seattle.

The geo branch ranks players by their SIGNED coefficient (see BranchResult.importance), and
the signed maps are drawn by figures_pipeline.maps_signed. This script draws the magnitude
view beside them, for readers who ask "how strongly does masking this place move the model",
regardless of direction:

  maps_abs/geo_coefficient_abs       |geo coefficient| on every unit, Hull sequential scale
  maps_abs/map_geo_top20_abs         the top 20 geo players ranked by |coefficient|
  maps_abs/map_geo_top20_abs_players.csv   that ranking, plus where each player sits by sign

Values come from the final pipeline run (outputs/<city>/units_explanations.csv and
geo/global_importance.csv), i.e. |signed coefficient| of the same fit. Nothing is refitted,
and the superseded |coef| runs (geo_abscoef_superseded/) are not used: Chicago's used KMeans
groups rather than one player per tract.

Usage:  py -3.13 geo_sensitivity_abs_maps.py [chicago|seattle|both] [--pdf]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

import figure_style as fs  # noqa: E402
from figures_pipeline import CityFigures  # noqa: E402

TOP_K = 20
NOT_CAUSAL = "Not causal effects."


def abs_coefficient_map(cf: CityFigures) -> None:
    """|geo coefficient| on every unit, sequential scale capped at Hull's 98th percentile."""
    values = cf.units["geo_sensitivity"].abs().to_numpy()
    fs.hull_map(
        cf.city, cf.units, values,
        title=cf.hull_title("Geo SMILE coefficient (absolute)"),
        cbar_label="|Geo SMILE coefficient|",
        signed=False,
        path=cf.dest / "maps_abs" / "geo_coefficient_abs.png", pdf=cf.pdf,
        footer=fs.map_footer(cf.city, len(cf.units),
                             f"{cf.geo_player_note} Darker: masking the unit's location moves its "
                             f"predictions more, in either direction. Sign is dropped; see "
                             f"geo_coefficient_signed for direction. {NOT_CAUSAL}"),
    )


def top_k_abs_map(cf: CityFigures, k: int = TOP_K) -> None:
    """The k geo players with the largest |coefficient|; the rest as context."""
    imp = cf.csv("geo", "global_importance")
    imp["player"] = imp["player"].astype(str)
    imp["signed_rank"] = imp["coefficient"].rank(ascending=False, method="first").astype(int)
    imp["abs_rank"] = imp["abs_coefficient"].rank(ascending=False, method="first").astype(int)
    top = imp.nsmallest(k, "abs_rank")

    member_of = cf.units["geo_group"].astype(str)
    values = member_of.map(top.set_index("player")["abs_coefficient"]).to_numpy(dtype=float)
    shown = int(np.isfinite(values).sum())
    n_negative = int((top["coefficient"] < 0).sum())
    overlap = int((top["signed_rank"] <= k).sum())

    fs.hull_map(
        cf.city, cf.units, values,
        title=cf.hull_title(f"Top {k} geo players by |coefficient|"),
        cbar_label="|Geo SMILE coefficient|",
        signed=False,
        norm=fs.unsigned_norm(imp["abs_coefficient"].to_numpy()),
        path=cf.dest / "maps_abs" / "map_geo_top20_abs.png", pdf=cf.pdf,
        footer=fs.map_footer(
            cf.city, len(cf.units),
            f"{cf.geo_player_note} The {k} players with the largest |coefficient| are drawn in "
            f"colour ({shown} {cf.noun}, {100 * shown / len(cf.units):.0f}% of the study area); "
            f"the rest are context. {n_negative} of the {k} have a negative signed coefficient, "
            f"and {overlap} of the {k} are also in the signed top {k}. {NOT_CAUSAL}"),
    )
    out = top.assign(n_units=[int((member_of == p).sum()) for p in top["player"]])
    out = out[["abs_rank", "player", "coefficient", "abs_coefficient", "signed_rank", "n_units"]]
    out.to_csv(cf.dest / "maps_abs" / "map_geo_top20_abs_players.csv", index=False)
    print(f"  {cf.city}: {overlap}/{k} overlap with signed top {k}; {n_negative} negative")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("city", nargs="?", default="both", choices=["chicago", "seattle", "both"])
    parser.add_argument("--pdf", action="store_true", help="also save a PDF beside each PNG")
    args = parser.parse_args()
    for city in (["chicago", "seattle"] if args.city == "both" else [args.city]):
        cf = CityFigures(city, pdf=args.pdf)
        abs_coefficient_map(cf)
        top_k_abs_map(cf)


if __name__ == "__main__":
    main()
