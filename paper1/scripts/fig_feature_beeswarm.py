"""Feature-branch local-coefficient beeswarm, using the actual `shap` package
(shap.summary_plot), the same way paper 2's GeoShapley wrapper
(paper2_final/vendor/geoshapley_2024.py: GeoShapley.summary_plot) calls it --
not a hand-rolled jitter plot. Values are the local Feature coefficients from
the realigned (paper1_smile_rebuild) protocol, read from
out/{city}_s42_feature_coef_local.csv, not a GeoShapley/interaction term.

Hull is capped to its top 10 predictors (of 29) via shap's own max_display;
Seattle and Chicago show all of theirs (8 and 9).

    py -3.13 fig_feature_beeswarm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

R = Path(r"D:\GEO SMILE CODE\paper1_smile_rebuild")
OUT = R / "out"
FIG_OUT = Path(r"D:\GEO SMILE CODE\thesis-overleaf-2\figures")

INK, MUTED = "#12171C", "#57646D"
BLUE, PINK = "#1E88E5", "#FF0051"

HULL_LABELS = {
    "crime_lag_1": "Crime (1-mo lag)",
    "crime_lag_2": "Crime (2-mo lag)", "crime_lag_3": "Crime (3-mo lag)",
    "crime_rolling_mean_3": "Crime (3-mo mean)", "crime_rolling_mean_6": "Crime (6-mo mean)",
    "month_sin": "Calendar month (sine)", "month_cos": "Calendar month (cosine)",
    "population_density_per_km2": "Population density", "young_adult_15_34_pct": "% aged 15-34",
    "older_adult_65_plus_pct": "% aged 65+", "social_rented_pct": "% social rented",
    "private_rented_pct": "% private rented", "owner_occupied_pct": "% owner-occupied",
    "unemployed_pct_age16plus": "% unemployed", "economically_inactive_pct": "% econ. inactive",
    "long_term_sick_disabled_pct": "% long-term sick/disabled", "no_qualifications_pct": "% no qualifications",
    "level4_plus_qualification_pct": "% level 4+ qualification", "lsoa_area_km2": "LSOA area",
    "nightlife_count": "Nightlife count", "nightlife_per_km2": "Nightlife/km2",
    "retail_count": "Retail count", "retail_per_km2": "Retail/km2",
    "transit_stop_count": "Transit stops", "transit_stop_per_km2": "Transit stops/km2",
    "road_length_km": "Road length", "road_length_km_per_km2": "Road length/km2",
    "intersection_count": "Intersections", "intersection_per_km2": "Intersections/km2",
    "green_space_pct": "% green space",
}
LABELS = {
    "pct_18to34": "% aged 18-34", "pct_white": "% White",
    "pct_bachelorORhigher": "% bachelor's+", "pct_no_vehicle": "% no vehicle",
    "log_population_den": "Log pop. density", "job_entropy": "Job entropy",
    "network_den": "Road network density", "TripMiles_mean": "Mean trip distance",
    "pct_share": "% shared trips", "bathrooms": "Bathrooms",
    "sqft_living": "Living area", "sqft_lot": "Lot size", "grade": "Building grade",
    "condition": "Condition", "waterfront": "Waterfront", "view": "View quality",
    "age": "Building age",
}


def load_xv(city: str):
    if city == "hull":
        hull_dir = Path(r"D:\GEO SMILE CODE\Geo-SMILE\hull")
        sys.path[:0] = [str(hull_dir / d) for d in ("core", "experiments", "evaluation", "figures", "legacy")] + \
            [r"D:\GEO SMILE CODE\Geo-SMILE-GeoShapley-3City\code"]
        from geo_random_donor_eval import Ctx, fit, setup  # noqa
        panel, cols, spl, hull, names, refs, rules = setup()
        model = fit("xgboost", panel, cols, spl)
        ctx = Ctx(model, panel, cols, hull)
        return ctx.x, cols
    sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle",
                     r"D:\GEO SMILE CODE\seattle_weighted_rerun_preserved",
                     r"D:\GEO SMILE CODE\Geo-SMILE-GeoShapley-3City\code"]
    import geo_operator_adequacy as ga
    import per_player_response as ppr
    data, model, frame = ga.setup(city)
    if city == "chicago":
        import geosmile_eval as ev
        frame = frame.copy()
        frame["geo_group"] = ev.kmeans_spatial_groups(data.X, data.spatial_columns, 160, 42)
    eng = ppr.Engine(ga.explainer(data, model, frame), "random", 50)
    return eng.xv, eng.cols


def panel_data(city: str):
    # Hull's local-coef CSV has no index column (written with index=False); Seattle/Chicago's does.
    index_col = None if city == "hull" else 0
    local = pd.read_csv(OUT / f"{city}_s42_feature_coef_local.csv", index_col=index_col)
    players = list(local.columns)
    xv, cols = load_xv(city)
    pidx = [cols.index(p) for p in players]
    vals = local[players].to_numpy()
    fvals = xv[:, [pidx[players.index(p)] for p in players]]
    return players, vals, fvals


CACHE = Path(__file__).resolve().parent / "_beeswarm_cache"


def extract(city: str) -> None:
    """Run in its own process (per city) -- Hull's and Chicago/Seattle's import
    chains both define a top-level `geosmile` name that shadows the other's,
    so they cannot be imported in the same interpreter."""
    CACHE.mkdir(exist_ok=True)
    players, vals, fvals = panel_data(city)
    np.savez_compressed(CACHE / f"{city}.npz", vals=vals, fvals=fvals,
                         players=np.array(players, dtype=object))
    print(f"cached {city}: {vals.shape}")


def one_panel(city: str, lookup: dict, title: str, max_display: int | None):
    d = np.load(CACHE / f"{city}.npz", allow_pickle=True)
    players, vals, fvals = list(d["players"]), d["vals"], d["fvals"]
    labels = [lookup.get(p, p) for p in players]
    X = pd.DataFrame(fvals, columns=labels)
    n_rows = max_display or len(players)
    with plt.rc_context({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 18,
                          "xtick.labelsize": 16, "ytick.labelsize": 18,
                          "legend.fontsize": 16}):
        plt.figure(figsize=(7.5, 0.62 * n_rows + 1.8))
        shap.summary_plot(vals, X, show=False, max_display=max_display, plot_size=None)
        fig, ax = plt.gcf(), plt.gca()
        ax.set_xlabel("local Feature coefficient (expected-prediction response)")
        ax.set_title(title, fontsize=20, fontweight="bold", pad=12)
        cb = [a for a in fig.axes if a is not ax]
        for cax in cb:
            cax.tick_params(labelsize=16)
            cax.set_ylabel(cax.get_ylabel(), fontsize=18)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG_OUT / f"feature_beeswarm_{city}.{ext}", dpi=300,
                        facecolor="white", bbox_inches="tight")
        plt.close(fig)
    return FIG_OUT / f"feature_beeswarm_{city}.png"


def main() -> None:
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    panels = [("hull", HULL_LABELS, "Hull: Feature (top 10 of 29)", 10),
              ("seattle", LABELS, "Seattle: Feature (all 8)", None),
              ("chicago", LABELS, "Chicago: Feature (all 9)", None)]

    paths = [one_panel(city, lookup, title, max_display) for city, lookup, title, max_display in panels]

    from PIL import Image
    imgs = [Image.open(p) for p in paths]
    h = max(im.height for im in imgs)
    imgs = [im if im.height == h else im.resize((round(im.width * h / im.height), h)) for im in imgs]
    total_w = sum(im.width for im in imgs)
    combo = Image.new("RGB", (total_w, h), "white")
    x = 0
    for im in imgs:
        combo.paste(im, (x, 0))
        x += im.width
    combo.save(FIG_OUT / "feature_beeswarm.png")
    combo.save(FIG_OUT / "feature_beeswarm.pdf")
    print(f"Saved {FIG_OUT / 'feature_beeswarm.png'} and .pdf (side by side, {len(paths)} panels)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        extract(sys.argv[2])
    else:
        main()
