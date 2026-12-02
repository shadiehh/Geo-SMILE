"""Quick GWR benchmark for the IJGIS revision: does Hull's GeoSensitivity
ranking correlate with where a classical geographically-weighted regression
says the local model fit (or the spatially varying coordinate-adjacent
effect) differs most from the global model?

Not a replacement for GeoSensitivity -- a different, standard GIScience
quantity computed independently, to check whether the two methods point at
the same places. Uses the SAME top-10 expert-ranked predictors as the
paper's own Hull joint-model benchmark, aggregated to one row per LSOA
(mean over the panel's 28 months), since GWR needs one spatial location per
observation, and the paper's GeoSensitivity coefficients are also one per
LSOA. The predictive model in the main paper is a monthly Poisson panel
model; this is a deliberately simpler cross-sectional OLS-based GWR, used
only as a reference against which to check GeoSensitivity's whereabouts,
not as a replacement predictive model.

    py -3.13 hull_gwr_benchmark.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from mgwr.gwr import GWR
from mgwr.sel_bw import Sel_BW
from scipy.stats import pearsonr, spearmanr

HULL_REF = Path(__file__).resolve().parent / "reference_data"
OUT = Path(__file__).resolve().parents[2] / "results" / "hull" / "gwr_check"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    panel = pd.read_csv(HULL_REF / "hull_lsoa_month_panel_with_covariates.csv")
    ranking = pd.read_csv(HULL_REF / "feature_expert_ranking_v2.csv").sort_values("expert_rank")
    # Exclude crime-history lags/rolling means and month_sin/cos: once aggregated to one row
    # per LSOA (mean over 28 months), a rolling mean of past crime is near-identical to the
    # aggregated target itself, which drove a degenerate near-R2=1 fit on the first attempt.
    # GWR is a cross-sectional method; comparing it fairly means using Hull's structural,
    # time-invariant-in-spirit socio-economic/built-environment predictors, not autoregressive
    # crime terms that only make sense in the monthly panel the main paper's model uses.
    exclude = {"crime_lag_1", "crime_lag_2", "crime_lag_3", "crime_rolling_mean_3",
              "crime_rolling_mean_6", "month_sin", "month_cos", "lsoa_area_km2"}
    predictors = [f for f in ranking["feature"] if f in panel.columns and f not in exclude][:10]
    print("predictors:", predictors)

    agg = panel.groupby("lsoa21cd").agg(
        **{p: (p, "mean") for p in predictors},
        target=("target_next_month_crime", "mean"),
        easting=("centroid_easting", "mean"),
        northing=("centroid_northing", "mean"),
    ).reset_index()
    print(f"{len(agg)} LSOAs aggregated")

    y = agg["target"].to_numpy().reshape(-1, 1)
    X = agg[predictors].to_numpy()
    X = (X - X.mean(axis=0)) / X.std(axis=0)  # GWR needs standardised predictors for a stable bandwidth search
    coords = list(zip(agg["easting"], agg["northing"]))

    print("selecting bandwidth (golden section search, AICc)...")
    bw = Sel_BW(coords, y, X, n_jobs=1).search()
    print(f"selected bandwidth: {bw:.1f} LSOAs")

    gwr = GWR(coords, y, X, bw, n_jobs=1).fit()
    agg["gwr_local_r2"] = gwr.localR2.ravel()
    agg["gwr_resid"] = np.abs(gwr.resid_response.ravel())
    print(f"GWR global-equivalent R2: {gwr.R2:.3f}  mean local R2: {agg['gwr_local_r2'].mean():.3f}")

    geo = pd.read_csv(Path(__file__).resolve().parents[2] / "results" / "hull" / "geo_random_donor_coefficients_n4000.csv")
    merged = agg.merge(geo, on="lsoa21cd", how="inner")
    assert len(merged) == 168, f"expected 168 LSOAs, got {len(merged)}"

    # GeoSensitivity is signed (Section: "ranked by the signed coefficient"); a natural reading of
    # "where does geography matter most" on the GWR side is low local R2 (global model fits worst)
    # and high local residual magnitude. Report both against signed and |coefficient|.
    for label, gwr_col, ascending_note in [
        ("GWR local R2 (low = global model fits worst locally)", "gwr_local_r2", None),
        ("GWR |residual| (high = local misfit)", "gwr_resid", None),
    ]:
        for geo_col in ["geo_coefficient", "geo_abs_coefficient"]:
            r_p = pearsonr(merged[gwr_col], merged[geo_col])[0]
            r_s = spearmanr(merged[gwr_col], merged[geo_col])[0]
            print(f"{label} vs {geo_col}: Pearson={r_p:.3f}  Spearman={r_s:.3f}")

    merged.to_csv(OUT / "hull_gwr_vs_geosensitivity.csv", index=False)
    print(f"Saved {OUT / 'hull_gwr_vs_geosensitivity.csv'}")


if __name__ == "__main__":
    main()
