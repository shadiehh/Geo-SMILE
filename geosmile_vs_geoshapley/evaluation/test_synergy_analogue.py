"""Can Geo-SMILE recover GeoShapley's location-feature synergy terms?

GeoShapley decomposes a prediction as
    y = phi_0 + phi_GEO + sum_i phi_i + sum_i phi_(GEO,i),
where phi_(GEO,i) -- the "geo_intera" columns -- says how much feature i's
contribution depends on WHERE the unit is. Those terms are what identify which
(location, feature) PAIRS matter, and Geo-SMILE has reported no analogue.

Hypothesis. Geo-SMILE's two feature branches differ by exactly one thing:
whether location is a maskable player.
  * coordinate-excluded branch (feature_a): coordinates stay at their observed
    values, so feature i's local coefficient still carries whatever part of its
    effect varies with position  ->  approximates phi_i + phi_(GEO,i).
  * feature attribution branch (feature_b): location is masked jointly as its
    own player, so that shared part is attributed to location instead
    ->  approximates phi_i alone.
Their difference should therefore approximate the synergy term:
    feature_a_i - feature_b_i  ~  phi_(GEO,i).

This script tests that directly, per feature, for Seattle and Chicago (Hull has
no coordinate-excluded branch in this paper's joint-model design, so it is
excluded and that limitation is reported rather than worked around).

    py -3.13 test_synergy_analogue.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# EARLIER GEOSHAPLEY NOTE: this script reads geosmile_v3's own tree-explainer-era
# GeoShapley output, NOT the 2024-kernel values this module's headline comparison uses
# (see results/*/geoshapley_values.csv). Not part of this vendoring pass; left pointing
# at the author's original machine location and will not resolve from a clone alone.
GEOSMILE_V3 = Path(r"D:\GEO SMILE CODE\geosmile_v3")
OUT = Path(__file__).resolve().parents[1] / "results" / "cross_case_comparison" / "tables"


def run(city: str) -> pd.DataFrame:
    units = pd.read_csv(GEOSMILE_V3 / "outputs" / city / "units_explanations.csv",
                        dtype={"unit_id": str})
    gs = pd.read_csv(GEOSMILE_V3 / "outputs" / city / "geoshapley" / "geoshapley_values.csv",
                     dtype={"unit_id": str})
    feats = [c[len("feature_a__"):] for c in units.columns
             if c.startswith("feature_a__") and not c.endswith("local_r2")]
    m = units.merge(gs, on="unit_id", how="inner")

    rows = []
    for f in feats:
        a = m[f"feature_a__{f}"].to_numpy(float)   # ~ phi_i + phi_(GEO,i)
        b = m[f"feature_b__{f}"].to_numpy(float)   # ~ phi_i
        diff = a - b                                # ~ phi_(GEO,i)
        syn = m[f"geo_intera__{f}"].to_numpy(float)
        prim = m[f"primary__{f}"].to_numpy(float)
        ok = np.isfinite(diff) & np.isfinite(syn)
        rows.append({
            "city": city, "feature": f,
            # the hypothesis under test
            "diff_vs_synergy_r": pearsonr(diff[ok], syn[ok])[0],
            "diff_vs_synergy_rho": spearmanr(diff[ok], syn[ok])[0],
            # controls: does the difference look more like synergy than like the
            # primary effect, and does feature_b look like the primary effect?
            "diff_vs_primary_r": pearsonr(diff[ok], prim[ok])[0],
            "featb_vs_primary_r": pearsonr(b[ok], prim[ok])[0],
            "feata_vs_svc_r": pearsonr(a[ok], (prim + syn)[ok])[0],
            # magnitudes, to see whether the scales are even comparable
            "mean_abs_diff": float(np.abs(diff[ok]).mean()),
            "mean_abs_synergy": float(np.abs(syn[ok]).mean()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = pd.concat([run("seattle"), run("chicago")], ignore_index=True)
    out.to_csv(OUT / "synergy_analogue_test.csv", index=False)
    pd.set_option("display.width", 200)
    for city in ("seattle", "chicago"):
        sub = out[out["city"] == city]
        print(f"\n=== {city.upper()} ===")
        print(sub[["feature", "diff_vs_synergy_r", "diff_vs_primary_r",
                   "featb_vs_primary_r", "feata_vs_svc_r",
                   "mean_abs_diff", "mean_abs_synergy"]]
              .to_string(index=False, float_format=lambda v: f"{v: .3f}"))
        print(f"  mean |r| (a-b vs synergy): {sub['diff_vs_synergy_r'].abs().mean():.3f}")
        print(f"  mean  r  (feature_b vs primary): {sub['featb_vs_primary_r'].mean():.3f}")
        print(f"  mean  r  (feature_a vs primary+synergy): {sub['feata_vs_svc_r'].mean():.3f}")
    print(f"\nSaved {OUT / 'synergy_analogue_test.csv'}")


if __name__ == "__main__":
    main()
