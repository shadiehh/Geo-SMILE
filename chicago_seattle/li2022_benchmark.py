"""li2022_benchmark.py -- independent (non-Shapley) references for the Chicago location effect.

Every external benchmark used so far (TreeSHAP, GeoShapley) is itself a Shapley method, so
agreement with them is convergent evidence, not independent validation. MGWR and the spatial
lag model are estimated on entirely different principles and know nothing about Shapley
conventions, which is what makes them usable as independent references. Li (2022) validated
his SHAP surface against exactly these two, so this follows his own design.

Produces outputs/chicago/li2022/:
  mgwr_surfaces.csv        per-tract MGWR intercept and local coefficients
  mgwr_bandwidths.csv      selected bandwidth per covariate
  slm_surfaces.csv         spatial lag model spatial component
  location_vs_independent.csv   each location surface against MGWR and SLM
  feature_vs_mgwr.csv      per-feature local effect against the MGWR local effect
  mediation_shares.csv     three measures of how location-mediated each feature is

Usage:  py -3.13 li2022_benchmark.py [--skip-mgwr]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from city_data import load_city
from models import fit_black_box

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "chicago"
DEST = OUT / "li2022"
SEED = 42
KNN_K = 8
PERMUTATIONS = 999


def _log(msg: str) -> None:
    print(msg, flush=True)


def _z(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return (v - v.mean()) / v.std()


def compare(a: np.ndarray, b: np.ndarray, coords: np.ndarray, label_a: str, label_b: str) -> dict:
    """The chapter's standard four statistics, plus n, for two per-tract surfaces."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    # Sign agreement is computed on the larger half only: near-zero tracts flip on noise and
    # say nothing about whether two surfaces agree (the chapter makes this point repeatedly).
    big = (np.abs(a) >= np.median(np.abs(a))) & (np.abs(b) >= np.median(np.abs(b)))
    row = {
        "surface_a": label_a,
        "surface_b": label_b,
        "n": int(len(a)),
        "pearson": float(pearsonr(a, b)[0]),
        "spearman": float(spearmanr(a, b).statistic),
        "sign_agreement_all": float(((a > 0) == (b > 0)).mean()),
        "sign_agreement_above_median": float(((a[big] > 0) == (b[big] > 0)).mean()),
        "n_above_median": int(big.sum()),
    }
    try:
        from esda.moran import Moran
        from libpysal.weights import KNN

        w = KNN.from_array(coords, k=KNN_K)
        moran = Moran(np.abs(_z(a) - _z(b)), w, permutations=PERMUTATIONS)
        row["moran_I_standardised_difference"] = float(moran.I)
        row["moran_p"] = float(moran.p_sim)
    except ImportError:
        pass
    return row


def fit_mgwr(y: np.ndarray, X: np.ndarray, coords: np.ndarray, names: list[str]):
    """MGWR with an adaptive bisquare kernel, standardised y and X.

    Standardising is the mgwr package's own recommendation for MGWR: bandwidths are then
    selected on comparable scales across covariates. It leaves every statistic reported
    here unchanged, all of which are scale-invariant or computed on standardised surfaces.
    """
    from mgwr.gwr import MGWR
    from mgwr.sel_bw import Sel_BW

    y_s = _z(y).reshape(-1, 1)
    X_s = np.column_stack([_z(X[:, j]) for j in range(X.shape[1])])
    started = time.perf_counter()
    selector = Sel_BW(coords, y_s, X_s, multi=True, constant=True)
    bandwidths = selector.search(multi_bw_min=[40], multi_bw_max=[len(y)])
    _log(f"  MGWR bandwidths selected in {time.perf_counter() - started:.0f}s")
    model = MGWR(coords, y_s, X_s, selector, constant=True).fit()
    _log(f"  MGWR fitted in {time.perf_counter() - started:.0f}s  "
         f"(R2={model.R2:.3f}, AICc={model.aicc:.1f})")
    return model, bandwidths, ["Intercept", *names], X_s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-mgwr", action="store_true")
    args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)

    data = load_city("chicago")
    units = pd.read_csv(OUT / "units_explanations.csv", dtype={"unit_id": str})
    assert list(units["unit_id"]) == list(data.unit_id.astype(str)), "unit order must match"
    players = data.players
    coords = data.X[data.spatial_columns].to_numpy(dtype=float) / 1000.0   # km, projected UTM 16N
    y = data.y.to_numpy(dtype=float)
    X = data.X[players].to_numpy(dtype=float)

    # ---- the three attribution surfaces already computed -------------------
    geosmile_loc = units["feature_b__location"].to_numpy(dtype=float)
    shap_values = pd.read_csv(OUT / "shap" / "treeshap_values.csv", dtype={"unit_id": str})
    shap_values = shap_values.set_index("unit_id").loc[units["unit_id"]]
    li_loc = shap_values["L_loc"].to_numpy(dtype=float)
    gs = pd.read_csv(OUT / "geoshapley" / "geoshapley_values.csv", dtype={"unit_id": str})
    gs = gs.set_index("unit_id").loc[units["unit_id"]]
    assert np.abs(gs["geo_intrinsic"].to_numpy()).max() > 0, "GEO component is zero: stale artefact"
    intera = [f"geo_intera__{p}" for p in players]
    geo_total = (gs["geo_intrinsic"] + gs[intera].sum(axis=1)).to_numpy(dtype=float)

    rows = []

    # ---- MGWR --------------------------------------------------------------
    if not args.skip_mgwr:
        _log("\n--- MGWR (adaptive bisquare, standardised) ---")
        model, bandwidths, labels, X_s = fit_mgwr(y, X, coords, players)
        params = pd.DataFrame(model.params, columns=labels)
        params.insert(0, "unit_id", units["unit_id"].to_numpy())
        params.to_csv(DEST / "mgwr_surfaces.csv", index=False)
        pd.DataFrame({"covariate": labels, "bandwidth": bandwidths}).to_csv(
            DEST / "mgwr_bandwidths.csv", index=False)
        (DEST / "mgwr_fit.json").write_text(json.dumps(
            {"R2": float(model.R2), "aicc": float(model.aicc), "n": int(len(y)),
             "kernel": "bisquare", "adaptive": True, "standardised": True,
             "software": "mgwr 2.2.1"}, indent=2), encoding="utf-8")

        mgwr_intercept = params["Intercept"].to_numpy(dtype=float)
        for label, surface in (("Geo-SMILE location player", geosmile_loc),
                               ("Li 2022 phi_X + phi_Y", li_loc),
                               ("GeoShapley GEO", gs["geo_intrinsic"].to_numpy(dtype=float)),
                               ("GeoShapley GEO + interactions", geo_total)):
            rows.append(compare(surface, mgwr_intercept, coords, label, "MGWR intercept"))

        # per-feature: MGWR local effect = beta_i(t) * (x_i(t) - median x_i), on the
        # standardised scale the model was fitted on, so it is a deviation-from-typical
        # contribution directly comparable with a Geo-SMILE local effect.
        feature_rows = []
        for j, p in enumerate(players):
            beta = params[p].to_numpy(dtype=float)
            centred = X_s[:, j] - np.median(X_s[:, j])
            mgwr_effect = beta * centred
            smile = units[f"feature_a__{p}"].to_numpy(dtype=float)
            shap_i = shap_values[f"phi__{p}"].to_numpy(dtype=float)
            feature_rows.append({"player": p,
                                 **{k: v for k, v in compare(smile, mgwr_effect, coords,
                                                             "Geo-SMILE local effect",
                                                             "MGWR local effect").items()
                                    if k not in ("surface_a", "surface_b")},
                                 "treeshap_vs_mgwr_pearson": float(pearsonr(shap_i, mgwr_effect)[0]),
                                 "treeshap_vs_mgwr_spearman": float(spearmanr(shap_i, mgwr_effect).statistic),
                                 "mgwr_beta_sd": float(beta.std()),
                                 "mgwr_bandwidth": float(bandwidths[j + 1])})
        pd.DataFrame(feature_rows).to_csv(DEST / "feature_vs_mgwr.csv", index=False)
        _log(f"  wrote {DEST / 'feature_vs_mgwr.csv'}")

    # ---- Spatial lag model -------------------------------------------------
    _log("\n--- Spatial lag model (ML, queen contiguity) ---")
    import geopandas as gpd
    from libpysal.weights import Queen
    from spreg import ML_Lag

    frame = gpd.GeoDataFrame(data.frame.copy(), geometry=data.frame.geometry)
    w = Queen.from_dataframe(frame, use_index=False)
    w.transform = "r"
    slm = ML_Lag(y.reshape(-1, 1), X, w=w, name_y=data.target, name_x=players)
    rho = float(slm.rho[0] if np.ndim(slm.rho) else slm.rho)
    lag_component = rho * (w.sparse @ y)
    pd.DataFrame({"unit_id": units["unit_id"], "spatial_lag_component": lag_component}).to_csv(
        DEST / "slm_surfaces.csv", index=False)
    _log(f"  rho = {rho:.4f},  pseudo R2 = {float(slm.pr2):.4f}")
    for label, surface in (("Geo-SMILE location player", geosmile_loc),
                           ("Li 2022 phi_X + phi_Y", li_loc),
                           ("GeoShapley GEO", gs["geo_intrinsic"].to_numpy(dtype=float)),
                           ("GeoShapley GEO + interactions", geo_total)):
        rows.append(compare(surface, lag_component, coords, label, "SLM spatial component"))

    table = pd.DataFrame(rows)
    table.to_csv(DEST / "location_vs_independent.csv", index=False)
    _log("\n=== location surfaces against the independent references ===")
    _log(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- mediation shares, three ways --------------------------------------
    _log("\n--- mediation share: how location-dependent is each feature's effect? ---")
    import shap as shap_lib

    model_xgb = fit_black_box("xgboost", data.X, data.y, SEED)
    inter = shap_lib.TreeExplainer(model_xgb).shap_interaction_values(data.X)
    cols = list(data.X.columns)
    xi, yi = cols.index(data.spatial_columns[0]), cols.index(data.spatial_columns[1])
    med = []
    for p in players:
        i = cols.index(p)
        with_loc = np.abs(inter[:, i, xi]).mean() + np.abs(inter[:, i, yi]).mean()
        total = np.abs(inter[:, i, :]).mean(axis=0).sum()
        prim, inter_g = gs[f"primary__{p}"].abs().mean(), gs[f"geo_intera__{p}"].abs().mean()
        med.append({"player": p,
                    "treeshap_interaction_share": float(with_loc / total),
                    "geoshapley_share": float(inter_g / (prim + inter_g))})
    med = pd.DataFrame(med)
    if not args.skip_mgwr:
        fv = pd.read_csv(DEST / "feature_vs_mgwr.csv")
        med = med.merge(fv[["player", "mgwr_beta_sd", "abs_spearman" if "abs_spearman" in fv else "spearman"]],
                        on="player", how="left")
    agree = pd.read_csv(OUT / "shap" / "treeshap_vs_feature_a.csv")[["player", "abs_spearman", "signed_spearman"]]
    med = med.merge(agree, on="player")
    med.to_csv(DEST / "mediation_shares.csv", index=False)
    _log(med.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for measure in ("treeshap_interaction_share", "geoshapley_share", "mgwr_beta_sd"):
        if measure not in med:
            continue
        r = spearmanr(med[measure], med["abs_spearman"])
        _log(f"  Spearman({measure}, abs_spearman agreement) = {r.statistic:+.3f}  "
             f"p = {r.pvalue:.4f}  n = {len(med)}")
    _log(f"\nWrote results to {DEST}")


if __name__ == "__main__":
    main()
