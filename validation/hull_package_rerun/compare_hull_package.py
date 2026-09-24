"""How much do Hull's results change when re-run through the geosmile package?

Read-only with respect to hull/: it imports Hull's own functions and data (from
the repository's hull/ role folders) and writes only to this folder. Three versions on Hull's exact data, temporal split,
train-median baseline, test-month reference rows and expert references:

  A  Hull as published   hull/geosmile_hull_twobranch.py, two XGBoost models
                         (features only; coordinates only), Feature N=1024,
                         Geo N=4000, seed 42 (as verify_metrics_all_models.py).
  B  package, Hull design  the SAME two models and the SAME 5-10 LSOA geo
                         selection, explained by geosmile.GeoSMILEExplainer.
                         Isolates the package's surrogate split (fresh RNG) and
                         train+validation refit.
  C  package, full design  one unified XGBoost on features + coordinates, the
                         package's default geo selection (5-10% => 8-17 LSOAs).

Usage (from the repository root, with the package installed: pip install -e .):
        py -3.13 validation/hull_package_rerun/compare_hull_package.py [--feat-n 1024] [--geo-n 4000]
        (results go to n<feat>_<geo>/ next to this script)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

import geosmile  # the package; imported before hull/ joins sys.path (hull/ has an old geosmile.py)
from geosmile import GeoSMILEExplainer

HERE = Path(__file__).resolve().parent
HULL = HERE.parents[1] / "hull"
# Hull's modules live in role folders; legacy/ is left out (it holds an old geosmile.py).
sys.path.extend(str(HULL / d) for d in ("core", "experiments", "evaluation"))

from geosmile_hull_twobranch import (  # noqa: E402
    SPATIAL_COLUMNS,
    choose_feature_players,
    geo_smile_coefficients,
    smile_global_feature,
    temporal_split,
)
from hull_expert_topk import (  # noqa: E402
    load_feature_expert_reference,
    load_geo_expert_reference,
)
from model_factory import fit_model, make_model  # noqa: E402
from verify_metrics_all_models import (  # noqa: E402
    FEAT_N_MASKS,
    FEATURE_TOP_K,
    GEO_N_PERTURB,
    GEO_TOP_K,
    PANEL_PATH,
    SMILE_SEED,
    Y_COL,
    att_metrics,
)

assert Path(geosmile.__file__).parent.name == "geosmile", "wrong geosmile imported"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def feature_frame(players: list[str], coef: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {"feature": players, "coefficient": coef, "abs_coefficient": np.abs(coef)}
    )


def geo_frame(units: list[str], coef: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {"lsoa21cd": units, "geo_coefficient": coef, "geo_abs_coefficient": np.abs(coef)}
    )


def top(frame: pd.DataFrame, id_col: str, score: pd.Series, k: int) -> set[str]:
    ranked = frame.assign(_s=np.asarray(score, dtype=float)).sort_values(
        ["_s", id_col], ascending=[False, True], kind="mergesort"
    )
    return set(ranked.head(k)[id_col].astype(str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-n", type=int, default=FEAT_N_MASKS)
    ap.add_argument("--geo-n", type=int, default=GEO_N_PERTURB)
    args = ap.parse_args()
    feat_n, geo_n = args.feat_n, args.geo_n
    dest = HERE / f"n{feat_n}_{geo_n}"
    dest.mkdir(exist_ok=True)
    log(f"Feature N={feat_n}, Geo N={geo_n}, seed={SMILE_SEED} -> {dest.name}/")
    panel = pd.read_csv(PANEL_PATH)
    panel["month"] = pd.to_datetime(panel["month"])
    players = choose_feature_players(panel)
    train, validation, test = temporal_split(panel)
    all_cols = players + SPATIAL_COLUMNS
    baseline = panel.loc[train, all_cols].median()
    X_test = panel.loc[test].reset_index(drop=True)
    feat_ref = load_feature_expert_reference()
    feat_expert = set(feat_ref.loc[feat_ref["expert_rank"] <= FEATURE_TOP_K, "feature"].astype(str))
    geo_expert = set(load_geo_expert_reference()["lsoa21cd"].astype(str))
    log(f"panel {panel.shape}, test rows {len(X_test)}, {len(players)} features, "
        f"{X_test['lsoa21cd'].nunique()} LSOAs")

    def fitted(columns: list[str]):
        model = make_model("xgboost", SMILE_SEED, n_jobs=2)
        fit_model("xgboost", model, panel.loc[train, columns], panel.loc[train, Y_COL],
                  panel.loc[validation, columns], panel.loc[validation, Y_COL])
        r2 = r2_score(panel.loc[test, Y_COL], model.predict(panel.loc[test, columns]))
        return model, float(r2)

    model_feat, r2_feat = fitted(players)
    model_geo, r2_geo = fitted(SPATIAL_COLUMNS)
    model_all, r2_all = fitted(all_cols)
    log(f"test R2: feature-only {r2_feat:.4f}, coords-only {r2_geo:.4f}, unified {r2_all:.4f}")

    res: dict[str, dict[str, object]] = {}

    # ---- A: Hull as published ------------------------------------------------
    log("A feature (Hull code)...")
    a_feat, a_fdiag, *_ = smile_global_feature(
        model_feat, X_test[players], players, baseline, feat_n, SMILE_SEED
    )
    log("A geo (Hull code)...")
    a_geo, a_gdiag = geo_smile_coefficients(
        model_geo, panel, test, baseline, geo_n, SMILE_SEED
    )
    a_geo["lsoa21cd"] = a_geo["lsoa21cd"].astype(str)
    res["A"] = {"feat": a_feat.set_index("feature")["coefficient"],
                "geo": a_geo.set_index("lsoa21cd")["geo_coefficient"],
                "feat_fid": float(a_fdiag["test_r2"]), "geo_fid": float(a_gdiag["test_r2"]),
                "feat_kernel": a_fdiag["best_kernel"], "geo_kernel": a_gdiag["best_kernel"]}

    # ---- B and C: the package ---------------------------------------------------
    def package_run(tag: str, feat_model, geo_model, geo_sel: tuple[int, int] | None) -> None:
        common = dict(feature_columns=players, spatial_columns=SPATIAL_COLUMNS,
                      baseline=baseline, seed=SMILE_SEED)
        fx = GeoSMILEExplainer(feat_model, num_perturbations=feat_n, **common)
        gx = GeoSMILEExplainer(geo_model, spatial_unit_id="lsoa21cd",
                               num_perturbations=geo_n, **common)
        log(f"{tag} feature (package)...")
        f = fx.explain(X_test, "feature")
        log(f"{tag} geo (package)...")
        kw = {} if geo_sel is None else {"min_sel": geo_sel[0], "max_sel": geo_sel[1]}
        g = gx.explain(X_test, "geo", **kw)
        res[tag] = {"feat": pd.Series(f.coefficients, index=f.feature_names),
                    "geo": pd.Series(g.coefficients, index=g.feature_names),
                    "feat_fid": f.fidelity["R2"], "geo_fid": g.fidelity["R2"],
                    "feat_kernel": f.surrogate.best_kernel, "geo_kernel": g.surrogate.best_kernel}

    # Hull's per-branch models see only their own columns.
    feat_only = lambda frame: model_feat.predict(frame[players])  # noqa: E731
    geo_only = lambda frame: model_geo.predict(frame[SPATIAL_COLUMNS])  # noqa: E731
    package_run("B", feat_only, geo_only, (5, 10))
    package_run("C", model_all, model_all, None)

    # ---- compare ----------------------------------------------------------------
    rows = []
    ref_f, ref_g = res["A"]["feat"], res["A"]["geo"]
    for tag in ("A", "B", "C"):
        f = res[tag]["feat"].loc[players]
        g = res[tag]["geo"].loc[ref_g.index]
        ff, gf = feature_frame(players, f.to_numpy()), geo_frame(list(g.index), g.to_numpy())
        acc_f = att_metrics(ff, feat_expert, id_col="feature", mag_col="coefficient",
                            k=FEATURE_TOP_K, n_total=len(players))
        acc_g_abs = att_metrics(gf, geo_expert, id_col="lsoa21cd", mag_col="geo_coefficient",
                                k=GEO_TOP_K, n_total=len(gf))
        signed_top = top(gf, "lsoa21cd", gf["geo_coefficient"], GEO_TOP_K)
        rows.append({
            "version": tag,
            "feat_spearman_vs_A": spearmanr(f, ref_f.loc[players]).statistic,
            "feat_abs_spearman_vs_A": spearmanr(f.abs(), ref_f.loc[players].abs()).statistic,
            "feat_top10_overlap_vs_A": len(
                top(ff, "feature", ff["abs_coefficient"], FEATURE_TOP_K)
                & top(feature_frame(players, ref_f.loc[players].to_numpy()), "feature",
                      ref_f.loc[players].abs(), FEATURE_TOP_K)),
            "feat_expert_overlap": acc_f["TP"],
            "feat_fidelity_R2": res[tag]["feat_fid"],
            "feat_kernel": res[tag]["feat_kernel"],
            "geo_spearman_vs_A": spearmanr(g, ref_g).statistic,
            "geo_top20_overlap_vs_A_abs": len(
                top(gf, "lsoa21cd", gf["geo_abs_coefficient"], GEO_TOP_K)
                & top(geo_frame(list(ref_g.index), ref_g.to_numpy()), "lsoa21cd",
                      ref_g.abs(), GEO_TOP_K)),
            "geo_expert_overlap_abs": acc_g_abs["TP"],
            "geo_expert_overlap_signed": len(signed_top & geo_expert),
            "geo_fidelity_R2": res[tag]["geo_fid"],
            "geo_kernel": res[tag]["geo_kernel"],
        })
    table = pd.DataFrame(rows)
    coefs = pd.DataFrame({f"feat_{t}": res[t]["feat"].loc[players] for t in res})
    geo_coefs = pd.DataFrame({f"geo_{t}": res[t]["geo"].loc[ref_g.index] for t in res})
    table.to_csv(dest / "comparison_summary.csv", index=False)
    coefs.to_csv(dest / "feature_coefficients_A_B_C.csv")
    geo_coefs.to_csv(dest / "geo_coefficients_A_B_C.csv")
    (dest / "model_r2.json").write_text(json.dumps(
        {"feature_only": r2_feat, "coords_only": r2_geo, "unified": r2_all}, indent=2))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(table.round(3).T.to_string())
    print("\nTop-10 features by |coef|:")
    for t in res:
        print(t, list(res[t]["feat"].abs().sort_values(ascending=False).index[:10]))


if __name__ == "__main__":
    main()
