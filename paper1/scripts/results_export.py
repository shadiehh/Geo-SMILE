"""Collect the primary runs (seed 42, N = 4,000) into ``results/``.

For each case study:

* ``feature_global.csv``  Feature coefficients (keep orientation) with magnitude and rank
* ``geosensitivity.csv``  one row per Geo player: GeoSensitivity (keep orientation, minus the
                          relocation coefficient), its magnitude and rank. Hull: the
                          random-donor evaluation in ``hull/outputs/geo_random_donor_eval``
                          (50 donor draws, mean Wasserstein-1 response); Seattle, Chicago: the
                          ``paper1/out`` runs (ten secondary samples, expected-prediction response)
* ``geosensitivity_expected_prediction.csv`` (Hull only) the same design as Seattle and Chicago,
                          from ``paper1/out``

and ``results/summary.csv`` with the held-out surrogate fidelity of every shipped run
(all seeds, branches and budgets).

    python paper1/scripts/results_export.py
"""
from __future__ import annotations

import json
import re

import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import pandas as pd

OUT = _paths.OUT
DEST = _paths.ROOT / "results"
CASES = {  # case -> (Feature file prefix, Geo file prefix)
    "hull": ("hull_s42", "hull_s42"),
    "seattle": ("seattle_s42", "seattle_s42"),
    "chicago": ("chicago_s42", "chicago_k160_s42"),
}


def export_case(case: str, feature_prefix: str, geo_prefix: str) -> None:
    dest = DEST / case
    dest.mkdir(parents=True, exist_ok=True)

    g = pd.read_csv(OUT / f"{feature_prefix}_feature_coef_global.csv", index_col=0)["coef"]
    feat = pd.DataFrame({"player": g.index, "coefficient": g.to_numpy()})
    feat["abs_coefficient"] = feat["coefficient"].abs()
    feat = feat.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    feat["rank"] = feat.index + 1
    feat.to_csv(dest / "feature_global.csv", index=False)

    geo = pd.read_csv(OUT / f"{geo_prefix}_geo_coef.csv", dtype={"unit": str})
    geo["geosensitivity"] = -geo.pop("coef")
    geo["abs_geosensitivity"] = geo["geosensitivity"].abs()
    geo = geo.sort_values("abs_geosensitivity", ascending=False).reset_index(drop=True)
    geo["rank"] = geo.index + 1
    geo.to_csv(dest / "geosensitivity.csv", index=False)


def export_hull_geo() -> None:
    """Hull GeoSensitivity from the random-donor evaluation of the Hull case study."""
    src = _paths.HULL / "outputs" / "geo_random_donor_eval" / "n_4000" / "geo_coefficients.csv"
    geo = pd.read_csv(src).rename(columns={"lsoa21cd": "unit", "geo_coefficient": "geosensitivity"})
    geo = geo[["unit", "geosensitivity"]]
    geo["abs_geosensitivity"] = geo["geosensitivity"].abs()
    geo = geo.sort_values("abs_geosensitivity", ascending=False).reset_index(drop=True)
    geo["rank"] = geo.index + 1
    dest = DEST / "hull"
    (dest / "geosensitivity_expected_prediction.csv").write_text(
        (dest / "geosensitivity.csv").read_text(encoding="utf-8"), encoding="utf-8"
    )
    geo.to_csv(dest / "geosensitivity.csv", index=False)


def fidelity_rows() -> pd.DataFrame:
    rows = []
    for path in sorted(OUT.glob("*_results.json")):
        name = path.name
        m = re.match(r"(hull|seattle|chicago)_(?:N(\d+)_)?(?:k(\d+)_)?s(\d+)_(feature|geo)_results\.json", name)
        if not m:
            continue
        case, n, k, seed, branch = m.groups()
        d = json.loads(path.read_text(encoding="utf-8"))
        test = d.get("fidelity", {}).get("test", {})
        rows.append({
            "case": case, "branch": branch, "seed": int(seed),
            "n_perturb": int(n) if n else int(d.get("N", 4000)),
            "geo_groups": int(k) if k else "",
            "n_players": d.get("n_players"),
            "test_weighted_r2": test.get("wR2"), "test_r2": test.get("R2"),
            "test_mae": test.get("MAE"), "test_rmse": test.get("RMSE"),
        })
    return pd.DataFrame(rows).sort_values(["case", "branch", "n_perturb", "seed"])


def main() -> None:
    DEST.mkdir(exist_ok=True)
    for case, (fp, gp) in CASES.items():
        export_case(case, fp, gp)
    export_hull_geo()
    table = fidelity_rows()
    table.to_csv(DEST / "summary.csv", index=False)
    print(f"wrote {DEST} ({len(table)} runs)")


if __name__ == "__main__":
    main()
