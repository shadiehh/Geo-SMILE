"""Can Geo-SMILE be written in GeoShapley's decomposition form?

Proposed correspondence:
    phi_0            <-> f(all-baseline row), one constant for the whole sample
    phi_GEO          <-> coordinate-INCLUDED branch location player          (b_loc)
    phi_i            <-> coordinate-INCLUDED branch feature player i         (b_i)
    phi_(GEO,i)      <-> coordinate-EXCLUDED minus coordinate-INCLUDED       (a_i - b_i)
    phi_i + phi_GEOi <-> coordinate-EXCLUDED branch feature player i         (a_i)

Tests:
  1. Additivity: does sum_j b_j + const track the prediction?
  2. Is b_i a better match for the primary effect phi_i than a_i is?
  3. Does (a_i - b_i) track the synergy term phi_(GEO,i)?
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

OUT = Path(r"D:\GEO SMILE CODE\geosmile_v3\outputs")
CITIES = {
    "seattle": ["bathrooms", "sqft_living", "sqft_lot", "grade", "condition", "waterfront", "view", "age"],
    "chicago": ["pct_18to34", "pct_white", "pct_bachelorORhigher", "pct_no_vehicle",
                "log_population_den", "job_entropy", "network_den", "TripMiles_mean", "pct_share"],
}

for city, players in CITIES.items():
    print("=" * 74, city.upper())
    u = pd.read_csv(OUT / city / "units_explanations.csv", dtype={"unit_id": str})
    want = ["unit_id", "geo_intrinsic"] + [f"{k}__{p}" for k in ("primary", "geo_intera", "svc") for p in players]
    gs = pd.read_csv(OUT / city / "geoshapley" / "geoshapley_values.csv", dtype={"unit_id": str},
                     usecols=lambda c: c in want).set_index("unit_id").loc[u["unit_id"]].reset_index()

    # ---- 1. additivity of the coordinate-included branch
    sum_b = u[[f"feature_b__{p}" for p in players]].sum(axis=1) + u["feature_b__location"]
    pred = u["prediction"]
    slope, intercept = np.polyfit(sum_b, pred, 1)
    resid = pred - (slope * sum_b + intercept)
    print(f"1. additivity  sum(b) vs prediction: r = {pearsonr(sum_b, pred)[0]:.4f}, "
          f"slope = {slope:.3f}, R2 = {1 - resid.var() / pred.var():.4f}")
    off = pred - sum_b
    print(f"   prediction - sum(b): mean {off.mean():+.4f}, SD {off.std():.4f} "
          f"(a constant would have SD 0); prediction SD {pred.std():.4f}")
    sum_a = u[[f"feature_a__{p}" for p in players]].sum(axis=1)
    off_a = pred - sum_a
    print(f"   same for the coordinate-EXCLUDED branch: SD {off_a.std():.4f} "
          f"(expected larger: its baseline keeps each unit's own location)")

    # ---- 2 & 3. term-by-term correspondence
    rows = []
    for p in players:
        a, b = u[f"feature_a__{p}"].to_numpy(), u[f"feature_b__{p}"].to_numpy()
        prim, syn, svc = (gs[f"primary__{p}"].to_numpy(), gs[f"geo_intera__{p}"].to_numpy(),
                          gs[f"svc__{p}"].to_numpy())
        rows.append(dict(player=p,
                         b_vs_primary=pearsonr(b, prim)[0],
                         a_vs_primary=pearsonr(a, prim)[0],
                         a_vs_svc=pearsonr(a, svc)[0],
                         diff_vs_synergy=pearsonr(a - b, syn)[0],
                         diff_vs_synergy_rho=spearmanr(a - b, syn).statistic,
                         sd_diff=(a - b).std(), sd_synergy=syn.std()))
    t = pd.DataFrame(rows)
    print("\n2/3. term correspondence (Pearson):")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("     means:", {k: round(t[k].mean(), 3) for k in
                          ("b_vs_primary", "a_vs_primary", "a_vs_svc", "diff_vs_synergy")})

    # ---- location term
    loc = u["feature_b__location"].to_numpy()
    print(f"\n4. location: b_loc vs phi_GEO  r = {pearsonr(loc, gs['geo_intrinsic'])[0]:.4f}, "
          f"rho = {spearmanr(loc, gs['geo_intrinsic']).statistic:.4f}")
    gsens = u["geo_sensitivity"].to_numpy()
    print(f"   geo-branch sensitivity vs phi_GEO: r = {pearsonr(gsens, gs['geo_intrinsic'])[0]:.4f}, "
          f"rho = {spearmanr(gsens, gs['geo_intrinsic']).statistic:.4f}")
    print(f"   geo-branch sensitivity vs |phi_GEO|: rho = "
          f"{spearmanr(gsens, np.abs(gs['geo_intrinsic'])).statistic:.4f}")
