"""Collect every number paper 2 needs, consistently, under the CURRENT design: 2024 kernel
GeoShapley, spatial_gain9 Hull all-rows, matched phi_GEO+1/2 synergy, random-donor per-player
GeoSensitivity, and the coordinate-included Feature branch under the SMILE-aligned estimand
(paper1_smile_rebuild protocol: N=4,000, M=10 Gaussian jitter at 0.1 column SD applied uniformly
to every player including the joint "location" player, expected-prediction response,
input-marginal-W1 locality kernel, weighted Ridge). GeoShapley itself, GeoSensitivity (Geo
branch) and the Hull Moran's I are unaffected by that estimand and are read unchanged.

Writes paper2_numbers.json. No model runs -- reads the saved 2024-kernel GeoShapley values and the
Geo-SMILE outputs, computes correlations / feature-pair means / shares / Hull Moran's I.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

PKG = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG.parent
RESULTS = PKG / "results"
HULL_REF = PKG / "case_studies" / "hull" / "reference_data"
# Chicago/Seattle's GeoShapley values and coordinate-included coefficients already live in the
# canonical repository (produced by the exact same computation -- verified byte-identical at
# vendoring time); reused directly rather than duplicated here. Hull is not in case_studies/_shared,
# so its equivalents stay local, under results/hull/.
CANON_DATA = REPO_ROOT / "case_studies" / "_shared" / "case_data"
FEATCI_TAG = {"chicago": "chicago_k160", "seattle": "seattle"}
OUT = RESULTS / "cross_case_comparison"


def corr(a, b):
    m = pd.concat([pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))], axis=1).dropna()
    return {"pearson": float(pearsonr(m.iloc[:, 0], m.iloc[:, 1])[0]),
            "spearman": float(spearmanr(m.iloc[:, 0], m.iloc[:, 1])[0]),
            "sign": float(np.mean(np.sign(m.iloc[:, 0]) == np.sign(m.iloc[:, 1]))), "n": int(len(m))}


def feature_pair_mean(smile_df, svc_df, players):
    rs = [abs(pearsonr(smile_df[p], svc_df[p])[0]) for p in players]
    return {"mean_abs_pearson": float(np.mean(rs)), "min": float(np.min(rs)), "max": float(np.max(rs)),
            "per_feature": {p: float(abs(pearsonr(smile_df[p], svc_df[p])[0])) for p in players}}


def v3_city(city):
    """Coordinate-included Feature branch under the SMILE-aligned estimand (paper1_smile_rebuild
    protocol), joined to the unchanged 2024-kernel GeoShapley values and GeoSensitivity by
    unit_id. units_explanations.csv supplies only unit_id (and geo_group/geo_sensitivity for the
    GeoSensitivity comparison, which does not depend on the Feature branch)."""
    tag = FEATCI_TAG[city]
    loc = pd.read_csv(CANON_DATA / "paper1_out" / f"{tag}_s42_featci_coef_local.csv").drop(columns=["Unnamed: 0"], errors="ignore")
    u = pd.read_csv(RESULTS / city / "units_explanations.csv", dtype={"unit_id": str})
    gs = pd.read_csv(CANON_DATA / "geoshapley" / city / "geoshapley_values.csv", dtype={"unit_id": str})
    if len(loc) != len(u):
        raise SystemExit(f"{city}: row count mismatch between featci ({len(loc)}) and v3 units ({len(u)})")
    players = [c for c in loc.columns if c != "location"]
    loc["unit_id"] = u["unit_id"].to_numpy()
    # geosensitivity: Seattle's stored value is the superseded median-point branch; use the
    # adopted per-player G100 design (join via geo_group) as the maps do. Chicago's stored
    # geo_sensitivity is already the adopted design. Attached before the merge so it travels
    # with unit_id rather than relying on row order surviving the merge.
    if city == "seattle":
        coef = pd.read_csv(RESULTS / "seattle"
                           / "geo_per_player_G100.csv").set_index("player")["coefficient"]
        loc["geosens"] = coef.loc[u["geo_group"].astype(str)].to_numpy(float)
    else:
        loc["geosens"] = u["geo_sensitivity"].to_numpy(float)
    m = loc.merge(gs, on="unit_id", how="inner", validate="one_to_one")
    if len(m) != len(loc):
        raise SystemExit(f"{city}: merge lost rows, {len(m)} vs {len(loc)}")
    phi = m["geo_intrinsic"].to_numpy(float)
    matched = phi + 0.5 * m[[f"geo_intera__{p}" for p in players]].to_numpy(float).sum(1)
    locv = m["location"].to_numpy(float)
    geosens = m["geosens"].to_numpy(float)
    # coordinate-included global share of |coef| mass (mean|local| per player)
    masses = {p: float(np.abs(m[p]).mean()) for p in players}
    masses["location"] = float(np.abs(locv).mean())
    tot = sum(masses.values())
    share = {k: v / tot for k, v in masses.items()}
    rank = 1 + sorted(masses.values(), reverse=True).index(masses["location"])
    smile_df = pd.DataFrame({p: m[p].to_numpy(float) for p in players})
    svc_df = pd.DataFrame({p: m[f"svc__{p}"].to_numpy(float) for p in players})
    return {
        "n_units": int(len(m)), "n_players": len(players),
        "location_plain": corr(locv, phi), "location_matched": corr(locv, matched),
        "geosens_vs_absphi": corr(geosens, np.abs(phi)),
        "geosens_vs_absmatched": corr(geosens, np.abs(matched)),
        "location_share": round(share["location"], 4), "location_rank": rank,
        "feature_pairs": feature_pair_mean(smile_df, svc_df, players),
    }


def hull():
    """Coordinate-included Feature branch under the SMILE-aligned estimand, joined by the
    unit_id the new script already writes (lsoa21cd__YYYY-MM) to the unchanged 2024-kernel
    GeoShapley cache and GeoSensitivity (random-donor per-player, geo_per_player.csv)."""
    loc = pd.read_csv(RESULTS / "hull" / "featci_coef_local.csv", dtype={"lsoa21cd": str})
    gs = pd.read_csv(RESULTS / "hull" / "geoshapley_2024_kernel_test_rows_bg100.csv",
                     dtype={"unit_id": str})
    players = [c for c in loc.columns if c not in ("lsoa21cd", "month", "unit_id", "location")]
    m = loc.merge(gs, on="unit_id", how="inner", validate="one_to_one")
    if len(m) != len(loc):
        raise SystemExit(f"hull: merge lost rows, {len(m)} vs {len(loc)}")

    smile_l = m.groupby("lsoa21cd")[players].mean()
    svc_l = m.groupby("lsoa21cd")[[f"svc__{p}" for p in players]].mean()
    svc_l.columns = players
    codes = sorted(set(smile_l.index) & set(svc_l.index))

    masses = {p: float(np.abs(m[p]).mean()) for p in players}
    masses["location"] = float(np.abs(m["location"]).mean())
    tot = sum(masses.values())
    share = masses["location"] / tot
    rank = 1 + sorted(masses.values(), reverse=True).index(masses["location"])

    phi = m["geo_intrinsic"].to_numpy(float)
    matched = phi + 0.5 * m[[f"geo_intera__{p}" for p in players]].to_numpy(float).sum(1)
    m = m.assign(geo_plus_half_synergy=matched)
    by = m.groupby("lsoa21cd")[["location", "geo_intrinsic", "geo_plus_half_synergy"]].mean()
    geo = pd.read_csv(RESULTS / "hull" / "geo_per_player.csv").set_index("lsoa21cd")["geo_coefficient"]
    coords = pd.read_csv(HULL_REF
                         / "hull_lsoa_month_panel_with_covariates.csv",
                         usecols=["lsoa21cd", "centroid_easting", "centroid_northing"])
    coords = coords.drop_duplicates("lsoa21cd").set_index("lsoa21cd")
    j = by.join(geo.rename("geosens")).join(coords).dropna()

    moran = None
    try:
        from esda.moran import Moran
        from libpysal.weights import KNN
        w = KNN.from_array(j[["centroid_easting", "centroid_northing"]].to_numpy(float), k=8); w.transform = "r"
        z = lambda a: (a - a.mean()) / (a.std() + 1e-12)  # noqa: E731
        mo = Moran(np.abs(z(j["geo_intrinsic"].to_numpy()) - z(j["location"].to_numpy())), w, permutations=999)
        moran = {"I": float(mo.I), "p": float(mo.p_sim)}
    except Exception as e:
        moran = {"error": str(e)}

    return {
        "n_rows": int(len(m)), "n_lsoa": int(by.shape[0]), "n_players": len(players),
        "location_plain_row": corr(m["location"], m["geo_intrinsic"]),
        "location_matched_row": corr(m["location"], m["geo_plus_half_synergy"]),
        "location_plain_lsoa": corr(by["location"], by["geo_intrinsic"]),
        "location_matched_lsoa": corr(by["location"], by["geo_plus_half_synergy"]),
        "geosens_vs_absphi_lsoa": corr(j["geosens"], np.abs(j["geo_intrinsic"])),
        "geosens_vs_absmatched_lsoa": corr(j["geosens"], np.abs(j["geo_plus_half_synergy"])),
        "moran_location_vs_phi": moran,
        "location_share": round(share, 4), "location_rank": rank,
        "feature_pairs": feature_pair_mean(smile_l.loc[codes], svc_l.loc[codes], players),
    }


def main():
    out = {"hull": hull(), "chicago": v3_city("chicago"), "seattle": v3_city("seattle")}
    (OUT / "paper2_numbers.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for city in ("hull", "chicago", "seattle"):
        c = out[city]
        print(f"\n== {city} ==")
        if city == "hull":
            print("  loc matched LSOA:", round(c["location_matched_lsoa"]["pearson"], 3),
                  "| plain LSOA:", round(c["location_plain_lsoa"]["pearson"], 3),
                  "| geosens vs |phi|:", round(c["geosens_vs_absphi_lsoa"]["pearson"], 3),
                  "| moran:", c["moran_location_vs_phi"])
        else:
            print("  loc matched:", round(c["location_matched"]["pearson"], 3),
                  "| plain:", round(c["location_plain"]["pearson"], 3),
                  "| share:", c["location_share"], "rank", c["location_rank"],
                  "| geosens vs |phi|:", round(c["geosens_vs_absphi"]["pearson"], 3))
        print("  feature-pair mean |r|:", round(c["feature_pairs"]["mean_abs_pearson"], 3),
              "range", round(c["feature_pairs"]["min"], 2), "-", round(c["feature_pairs"]["max"], 2))
    print(f"\nwrote {OUT / 'paper2_numbers.json'}")


if __name__ == "__main__":
    main()
