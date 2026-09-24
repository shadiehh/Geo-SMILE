"""treeshap_benchmark.py -- Li (2022)-style TreeSHAP reference for a city.

Li's 2022 Chicago study treats the two coordinate columns as ordinary numeric features and
takes the geographic effect as the post-hoc sum of their separate attributions,

    y_hat = phi_0 + sum_i phi_i + phi_X + phi_Y,        L_loc = phi_X + phi_Y

which is a different construct from GeoShapley's joint GEO player and from Geo-SMILE's
joint location player. Both are kept so the chapter can say what the estimand mismatch
costs, measured rather than asserted.

Writes outputs/<city>/shap/:
  treeshap_values.csv          per-unit phi_i for every model column, plus L_loc
  treeshap_vs_feature_a.csv    per-player agreement with the coordinate-excluded branch
  treeshap_location.csv        L_loc against the coordinate-included branch location player

Usage:  py -3.13 treeshap_benchmark.py [--city chicago seattle]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from city_data import CITIES, load_city
from models import fit_black_box

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SEED = 42


def _agreement(smile: np.ndarray, other: np.ndarray) -> dict:
    return {
        "signed_pearson": float(pearsonr(smile, other)[0]),
        "signed_spearman": float(spearmanr(smile, other).statistic),
        "abs_pearson": float(pearsonr(np.abs(smile), np.abs(other))[0]),
        "abs_spearman": float(spearmanr(np.abs(smile), np.abs(other)).statistic),
        "sign_agreement": float(((smile > 0) == (other > 0)).mean()),
    }


def run(city: str) -> None:
    import shap

    data = load_city(city)
    dest = OUT / city / "shap"
    dest.mkdir(parents=True, exist_ok=True)
    units = pd.read_csv(OUT / city / "units_explanations.csv", dtype={"unit_id": str})
    if len(units) != len(data.X):
        raise SystemExit(f"{city}: units_explanations.csv has {len(units)} rows for {len(data.X)} units")

    # Same black box, same split, same seed as every other result in the chapter.
    model = fit_black_box("xgboost", data.X, data.y, SEED)
    values = shap.TreeExplainer(model).shap_values(data.X)
    frame = pd.DataFrame(values, columns=[f"phi__{c}" for c in data.X.columns])
    frame.insert(0, "unit_id", data.unit_id.astype(str).to_numpy())
    x_col, y_col = data.spatial_columns
    frame["L_loc"] = frame[f"phi__{x_col}"] + frame[f"phi__{y_col}"]
    frame.to_csv(dest / "treeshap_values.csv", index=False)

    rows = []
    for player in data.players:
        rows.append({"player": player,
                     **_agreement(units[f"feature_a__{player}"].to_numpy(float),
                                  frame[f"phi__{player}"].to_numpy(float)),
                     "treeshap_mean_abs": float(frame[f"phi__{player}"].abs().mean()),
                     "geosmile_mean_abs": float(units[f"feature_a__{player}"].abs().mean())})
    table = pd.DataFrame(rows).sort_values("signed_pearson", ascending=False)
    table.to_csv(dest / "treeshap_vs_feature_a.csv", index=False)

    loc = units["feature_b__location"].to_numpy(float)
    l_loc = frame["L_loc"].to_numpy(float)
    stats = _agreement(loc, l_loc)
    stats["mean_difference"] = float((l_loc - loc).mean())
    stats["sd_difference"] = float((l_loc - loc).std(ddof=1))
    try:
        from esda.moran import Moran
        from libpysal.weights import KNN

        z = lambda v: (v - v.mean()) / v.std()  # noqa: E731
        w = KNN.from_array(data.X[data.spatial_columns].to_numpy(dtype=float), k=8)
        moran = Moran(np.abs(z(l_loc) - z(loc)), w, permutations=999)
        stats["moran_I_standardised_difference"] = float(moran.I)
        stats["moran_p"] = float(moran.p_sim)
    except ImportError:
        pass
    pd.DataFrame([stats]).T.rename(columns={0: "value"}).to_csv(dest / "treeshap_location.csv")

    print(f"\n=== {city}: TreeSHAP (Li 2022 protocol), n = {len(frame)} ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n  mean signed Pearson {table['signed_pearson'].mean():.3f} "
          f"({table['signed_pearson'].min():.3f}-{table['signed_pearson'].max():.3f})")
    print(f"\n  L_loc vs coordinate-included location player:")
    for k, v in stats.items():
        print(f"    {k:<36}{v:.4f}")
    print(f"\nWrote 3 files to {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", nargs="*", choices=CITIES, default=["chicago"])
    args = ap.parse_args()
    for city in args.city:
        run(city)


if __name__ == "__main__":
    main()
