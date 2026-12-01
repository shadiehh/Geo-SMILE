"""GeoShapley values for the Seattle and Chicago comparison.

Explains the same fitted XGBoost model as Geo-SMILE, with the same unit order, using the
GeoShapley 0.0.2.2 kernel explainer (vendored in ``case_studies/_shared/vendor``). The model's raw
prediction is the value function, the background is 100 rows sampled from the training slice
(seed 42), and the full coalition powerset over the k players plus the joint location player
is enumerated for every unit.

Columns of ``geoshapley_values.csv``: ``base_value``; for every player ``primary__<p>``,
``geo_intera__<p>`` and ``svc__<p>`` (= primary + interaction, the spatially varying effect);
and ``geo_intrinsic`` (the location effect).

    py -3.13 compute_geoshapley.py --city seattle
    py -3.13 compute_geoshapley.py --city chicago
    py -3.13 compute_geoshapley.py --city chicago --limit 20 --out /tmp/gs   # smoke test

Needs ``case_studies/<city>/data/units.csv`` (unit order) and the city data and
models in ``case_studies/_shared``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import _tpaths
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "_shared" / "vendor" / "geoshapley_2024.py"
UNITS = ROOT  # case_studies/<city>/data/units.csv
SEED = 42
N_BACKGROUND = 100
CHUNK = {"chicago": 200, "seattle": 500}


def load_geoshapley():
    """Import the vendored module so that joblib workers can import it too."""
    vendor_dir = str(VENDOR.parent)
    if vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)
    existing = os.environ.get("PYTHONPATH", "")
    if vendor_dir not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = (vendor_dir + os.pathsep + existing).rstrip(os.pathsep)
    import geoshapley_2024  # noqa: PLC0415

    return geoshapley_2024


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup_city(city: str) -> dict:
    """The fitted model, background sample and unit order for one city."""
    from city_data import load_city
    from models import black_box_splits, fit_black_box

    data = load_city(city)
    cols = list(data.players) + list(data.spatial_columns)  # coordinates last
    model = fit_black_box("xgboost", data.X, data.y, SEED)
    X_fit = black_box_splits(data.X, data.y, SEED)[0]
    units = pd.read_csv(UNITS / city / "data" / "units.csv", dtype={"unit_id": str})
    X_gs = data.X[cols].reset_index(drop=True)
    if len(units) != len(X_gs):
        raise RuntimeError(f"{len(units)} unit ids for {len(X_gs)} rows")

    def predict(arr):
        return model.predict(pd.DataFrame(np.asarray(arr, float), columns=cols))

    return {
        "players": list(data.players), "X_gs": X_gs,
        "unit_ids": units["unit_id"].to_numpy(),
        "background": X_fit[cols].sample(N_BACKGROUND, random_state=SEED).to_numpy(float),
        "predict": predict,
    }


def frame_from(res, unit_ids: np.ndarray, players: list[str]) -> pd.DataFrame:
    primary = np.asarray(res.primary, float)
    geo_intera = np.asarray(res.geo_intera, float)
    frame = pd.DataFrame({"unit_id": unit_ids, "base_value": float(np.ravel(res.base_value)[0])})
    for j, p in enumerate(players):
        frame[f"primary__{p}"] = primary[:, j]
        frame[f"geo_intera__{p}"] = geo_intera[:, j]
        frame[f"svc__{p}"] = primary[:, j] + geo_intera[:, j]
    frame["geo_intrinsic"] = np.asarray(res.geo, float).ravel()
    return frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", required=True, choices=["chicago", "seattle"])
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="explain only the first rows (smoke test)")
    ap.add_argument("--out", type=Path, default=_tpaths.DATA / "geoshapley")
    args = ap.parse_args()

    city = args.city
    dest = args.out / city
    chunk_dir = dest / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    g2024 = load_geoshapley()
    cfg = setup_city(city)
    players, X_gs, unit_ids = cfg["players"], cfg["X_gs"], cfg["unit_ids"]
    if args.limit:
        X_gs, unit_ids = X_gs.iloc[:args.limit], unit_ids[:args.limit]
    k, n = len(players), len(X_gs)
    chunk = args.chunk or CHUNK[city]
    log(f"{city}: {n:,} units, {k} players + 2 coordinates -> {2 ** (k + 1):,} coalitions per unit")

    expl = g2024.GeoShapleyExplainer(cfg["predict"], cfg["background"], g=2)
    parts, t_start = [], time.perf_counter()
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        path = chunk_dir / f"rows_{start:06d}_{stop:06d}.csv"
        if path.exists():
            parts.append(pd.read_csv(path, dtype={"unit_id": str}))
            log(f"  rows {start:,}-{stop:,}: reusing {path.name}")
            continue
        t0 = time.perf_counter()
        res = expl.explain(X_gs.iloc[start:stop], n_jobs=args.n_jobs)
        part = frame_from(res, unit_ids[start:stop], players)
        part.to_csv(path, index=False)
        parts.append(part)
        secs = time.perf_counter() - t0
        log(f"  rows {start:,}-{stop:,} of {n:,}: {secs / 60:.1f} min")

    table = pd.concat(parts, ignore_index=True)
    table["unit_id"] = table["unit_id"].astype(str)
    values_path = dest / "geoshapley_values.csv"
    table.to_csv(values_path, index=False)

    # efficiency axiom: the values add up to the explained model's prediction
    pri = [f"primary__{p}" for p in players]
    itr = [f"geo_intera__{p}" for p in players]
    recon = (table["base_value"] + table[pri].sum(axis=1)
             + table["geo_intrinsic"] + table[itr].sum(axis=1)).to_numpy(float)
    pred = np.asarray(cfg["predict"](X_gs.to_numpy(float)), float).ravel()
    err = np.abs(recon - pred)
    meta = {
        "city": city, "method": "kernel_2024",
        "geoshapley_version": "0.0.2.2",
        "vendored_sha256": hashlib.sha256(VENDOR.read_bytes()).hexdigest(),
        "coalitions_per_unit": 2 ** (k + 1), "n_players": k, "units": n, "seed": SEED,
        "n_background": int(cfg["background"].shape[0]),
        "value_function": "model.predict (identity link)",
        "additivity_max_abs_error": float(err.max()),
        "additivity_mean_abs_error": float(err.mean()),
        "minutes": (time.perf_counter() - t_start) / 60,
    }
    (dest / "geoshapley_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"  additivity: max {err.max():.3e}, mean {err.mean():.3e}")
    log(f"  wrote {values_path} ({len(table):,} rows)")


if __name__ == "__main__":
    main()
