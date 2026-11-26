"""treeshap_benchmark.py -- Li (2022)-style TreeSHAP reference for a city.

Li's 2022 Chicago study treats the two coordinate columns as ordinary numeric features and
takes the geographic effect as the post-hoc sum of their separate attributions,

    y_hat = phi_0 + sum_i phi_i + phi_X + phi_Y,        L_loc = phi_X + phi_Y

which is a different construct from GeoShapley's joint GEO player and from Geo-SMILE's
joint location player.

Writes treeshap_values.csv (per-unit phi_i for every model column, plus L_loc).

Usage:  py -3.13 treeshap_benchmark.py [--city chicago seattle] [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import _tpaths  # noqa: F401  (sys.path: city modules)
from city_data import CITIES, load_city
from models import fit_black_box

SEED = 42


def run(city: str, out: Path) -> None:
    import shap

    data = load_city(city)
    out.mkdir(parents=True, exist_ok=True)

    # Same black box, same split, same seed as every other result in the chapter.
    model = fit_black_box("xgboost", data.X, data.y, SEED)
    values = shap.TreeExplainer(model).shap_values(data.X)
    frame = pd.DataFrame(values, columns=[f"phi__{c}" for c in data.X.columns])
    frame.insert(0, "unit_id", data.unit_id.astype(str).to_numpy())
    x_col, y_col = data.spatial_columns
    frame["L_loc"] = frame[f"phi__{x_col}"] + frame[f"phi__{y_col}"]
    path = out / "treeshap_values.csv"
    frame.to_csv(path, index=False)
    print(f"{city}: TreeSHAP values for {len(frame)} units written to {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", nargs="*", choices=CITIES, default=["chicago"])
    ap.add_argument("--out", type=Path, default=_tpaths.DATA / "treeshap")
    args = ap.parse_args()
    for city in args.city:
        run(city, args.out)


if __name__ == "__main__":
    main()
