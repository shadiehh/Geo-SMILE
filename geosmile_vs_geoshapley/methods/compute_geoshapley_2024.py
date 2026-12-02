"""Recompute GeoShapley for every city with the estimator of Li (2024).

The provenance finding (FINDINGS.md): `GeoShapleyTreeExplainer` first ships in geoshapley
0.2.0.0 (2026-06-08) and does not exist in the 2024 release (0.0.2.2, 2024-04-14), which
exports only the KernelSHAP-based `GeoShapleyExplainer` over a user-supplied background
sample. The package's README calls the two "a different value function". Every published
city run used the tree explainer, so the Li (2024) citation does not currently hold.

This script produces the replacement values. It runs the VENDORED 0.0.2.2 module verbatim
rather than the installed 0.2.0.0 kernel path, which is the strongest provenance claim
available: the numbers are computed by 2024's code, not by a later version configured to
imitate it. (`verify_2024_equivalence.py` shows the two agree to float32 noise when
`exact=True` is set -- but 0.2.0.0 forces exact only at k <= 8, so Chicago at k=9 and Hull
at k=10 would silently sample coalitions and err by ~2.5e-02. 2024 enumerates the full
powerset unconditionally and has no flag to get wrong.)

Output schema is byte-compatible with the published `geoshapley_values.csv` -- same
columns in the same order, same `unit_id` order -- so these files are drop-in replacements
for every downstream table, map and correlation.

Per-city fidelity to the published setup:

  chicago, seattle  the model is rebuilt through the project's own
                    `fit_black_box("xgboost", X, y, 42)`, and the background is sampled
                    from the same 64% `X_fit` slice it was trained on. Note this also
                    repairs the Chicago early-stopping defect for free: the kernel
                    explainer calls `model.predict`, which honours `best_iteration`
                    (235 trees), whereas the tree explainer walked the full 285-tree dump.

  hull              the model, panel, temporal split and 10 expert-ranked players come
                    from `hull_geoshapley_benchmark` itself, and the value function is
                    the RAW MARGIN (`output_margin=True`) because Hull is
                    `objective="count:poisson"` and its Geo-SMILE responses are computed
                    on the margin -- matching the tree explainer's `model_output="raw"`.

Runs are chunked and resumable; Seattle and Hull take hours, so an interrupted run picks
up from the last completed chunk.

    py -3.13 compute_geoshapley_2024.py --city chicago
    py -3.13 compute_geoshapley_2024.py --city seattle
    py -3.13 compute_geoshapley_2024.py --city hull
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PKG = HERE.parent  # geosmile_vs_geoshapley/
REPO_ROOT = PKG.parent
VENDOR = HERE / "vendor" / "geoshapley_2024.py"
# A fresh-run scratch location, separate from the curated, vendored results/ this repo publishes.
OUT = PKG / "outputs" / "geoshapley2024"
# Reuses the canonical geosmile package and case_studies/_shared/ from the root repository
# (geosmile_v3's city_data.py/models.py were byte-identical to it on the author's machine).
V3_CODE = REPO_ROOT / "case_studies" / "_shared"
V3_DATA = PKG / "results"
# setup_hull() below targets the older, superseded hull_geoshapley_benchmark.py pipeline (not
# spatial_gain9 / run_comparison_arm.py, which is what collect_paper2_numbers.py actually reads
# for Hull). That script was deliberately excluded as a superseded implementation (see
# case_studies/hull/README.md); setup_hull() is left pointing at its original author-machine
# location and will not resolve from a clone of this repo alone.
THREE_CITY = Path(r"D:\GEO SMILE CODE\Geo-SMILE-GeoShapley-3City")

SEED = 42
N_BACKGROUND = 100          # upstream README: background = X_train.sample(100).values
CHUNK = {"chicago": 200, "seattle": 500, "hull": 200}


def load_2024():
    """Import the vendored 0.0.2.2 module, importable in joblib's worker processes too."""
    vendor_dir = str(VENDOR.parent)
    if vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)
    existing = os.environ.get("PYTHONPATH", "")
    if vendor_dir not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = (vendor_dir + os.pathsep + existing).rstrip(os.pathsep)
    import geoshapley_2024  # noqa: PLC0415

    if Path(geoshapley_2024.__file__).resolve() != VENDOR.resolve():
        raise RuntimeError(f"imported {geoshapley_2024.__file__}, expected {VENDOR}")
    return geoshapley_2024


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup_chicago_seattle(city: str):
    sys.path.insert(0, str(V3_CODE))
    from city_data import load_city
    from models import black_box_splits, fit_black_box

    data = load_city(city)
    cols = list(data.players) + list(data.spatial_columns)  # coords last: GeoShapley API
    model = fit_black_box("xgboost", data.X, data.y, SEED)
    X_fit = black_box_splits(data.X, data.y, SEED)[0]

    units = pd.read_csv(V3_DATA / city / "units_explanations.csv",
                        dtype={"unit_id": str})
    X_gs = data.X[cols].reset_index(drop=True)

    def predict(arr):
        return model.predict(pd.DataFrame(np.asarray(arr, float), columns=cols))

    booster = model.get_booster()
    note = (f"predict honours best_iteration={model.best_iteration} "
            f"({model.best_iteration + 1} of {booster.num_boosted_rounds()} trees)")
    return {
        "players": list(data.players), "cols": cols, "X_gs": X_gs,
        "unit_ids": units["unit_id"].to_numpy(),
        "background": X_fit[cols].sample(N_BACKGROUND, random_state=SEED).to_numpy(float),
        # The pre-existing tree-explainer run this validates row-order against was not part of
        # this vendoring pass (a different, older computation than the 2024-kernel values this
        # script produces); left at its original author-machine location.
        "predict": predict, "published": Path(r"D:\GEO SMILE CODE\geosmile_v3") / "outputs" / city / "geoshapley",
        "geosmile": units[["unit_id", "geo_sensitivity", "feature_b__location"]],
        "model": model,
        "value_function": "model.predict (identity link)", "note": note,
    }


def setup_hull():
    sys.path.insert(0, str(THREE_CITY / "code"))
    from hull_geoshapley_benchmark import (  # noqa: PLC0415
        SPATIAL_COLUMNS, choose_feature_players, load_panel, predict_margin,
        train_joint_model,
    )

    panel = load_panel()
    players = choose_feature_players(panel)
    cols = players + list(SPATIAL_COLUMNS)
    model, train, _validation, _test, _m = train_joint_model(panel, players)

    X_gs = panel[cols].reset_index(drop=True)
    unit_ids = (panel["lsoa21cd"].astype(str) + "__"
                + panel["month"].dt.strftime("%Y-%m")).to_numpy()

    def predict(arr):
        return predict_margin(model, pd.DataFrame(np.asarray(arr, float), columns=cols))

    # Hull's Geo-SMILE responses are per panel row, not per LSOA: hull_units_explanations
    # is the 168-LSOA aggregate, so the row-level file is the one aligned to GeoShapley.
    rows = pd.read_csv(THREE_CITY / "outputs" / "hull" / "hull_row_level_explanations.csv",
                       dtype={"unit_id": str})
    return {
        "players": players, "cols": cols, "X_gs": X_gs, "unit_ids": unit_ids,
        "background": panel.loc[train, cols].sample(N_BACKGROUND,
                                                    random_state=SEED).to_numpy(float),
        "predict": predict, "published": THREE_CITY / "outputs" / "hull" / "geoshapley",
        "geosmile": rows[["unit_id", "geo_sensitivity", "feature_b__location"]],
        "model": model,
        "value_function": "predict_margin (output_margin=True, count:poisson)",
        "note": "no early_stopping_rounds is configured, so all trees are used",
    }


def setup_city(city: str) -> dict:
    """Build the model, background, units and Geo-SMILE responses for one city.

    Shared with `tree_vs_kernel_2024.py` so that the published tree values and the 2024
    kernel values are provably compared on the same fitted model, the same unit order and
    the same value function -- the whole point of the exercise is provenance, and two
    copies of this setup would be two chances to drift.
    """
    cfg = setup_hull() if city == "hull" else setup_chicago_seattle(city)

    if len(cfg["unit_ids"]) != len(cfg["X_gs"]):
        raise RuntimeError(f"{len(cfg['unit_ids'])} unit ids for {len(cfg['X_gs'])} rows")

    ours = [str(u) for u in cfg["unit_ids"]]
    if list(cfg["geosmile"]["unit_id"].astype(str)) != ours:
        raise RuntimeError(f"{city}: Geo-SMILE responses are not in the GeoShapley unit order")

    # The drop-in-replacement claim: our rows must land in the published row order.
    published = cfg["published"] / "geoshapley_values.csv"
    if published.exists():
        head = pd.read_csv(published, usecols=["unit_id"], dtype={"unit_id": str})
        if list(head["unit_id"]) != ours:
            raise RuntimeError(f"{city}: unit order differs from {published}")
    meta_path = cfg["published"] / "geoshapley_meta.json"
    if meta_path.exists():
        cfg["published_meta"] = json.loads(meta_path.read_text())
        if cfg["published_meta"].get("method") != "tree":
            raise RuntimeError(f"{city}: expected a published tree run, got "
                               f"{cfg['published_meta']}")
    return cfg


def frame_from(res, unit_ids: np.ndarray, players: list[str]) -> pd.DataFrame:
    """The published column schema, so these files are drop-in replacements."""
    primary = np.asarray(res.primary, float)
    geo_intera = np.asarray(res.geo_intera, float)
    frame = pd.DataFrame({"unit_id": unit_ids,
                          "base_value": float(np.ravel(res.base_value)[0])})
    for j, p in enumerate(players):
        frame[f"primary__{p}"] = primary[:, j]
        frame[f"geo_intera__{p}"] = geo_intera[:, j]
        # Li (2024): spatially varying effect = primary + interaction with location.
        frame[f"svc__{p}"] = primary[:, j] + geo_intera[:, j]
    frame["geo_intrinsic"] = np.asarray(res.geo, float).ravel()
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=["chicago", "seattle", "hull"])
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--chunk", type=int, default=0)
    args = ap.parse_args()

    city = args.city
    dest = OUT / city
    chunk_dir = dest / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    g2024 = load_2024()
    cfg = setup_city(city)
    players, X_gs, unit_ids = cfg["players"], cfg["X_gs"], cfg["unit_ids"]
    k, n = len(players), len(X_gs)
    chunk = args.chunk or CHUNK[city]

    log(f"{city}: {n:,} units, k = {k} players + 2 coords "
        f"-> {2 ** (k + 1):,} coalitions per unit (2024 enumerates the full powerset)")
    log(f"  value function: {cfg['value_function']}")
    log(f"  {cfg['note']}")
    log(f"  background: {cfg['background'].shape[0]} rows sampled from the training slice "
        f"(seed {SEED})")

    # 2024's GeoShapleyExplainer has no `exact` flag and no coalition sampling.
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
        done, secs = stop, time.perf_counter() - t0
        rate = secs / (stop - start)
        log(f"  rows {start:,}-{stop:,} of {n:,}: {secs / 60:.1f} min "
            f"({rate:.2f} s/unit); eta {(n - done) * rate / 3600:.1f} h")

    table = pd.concat(parts, ignore_index=True)
    table["unit_id"] = table["unit_id"].astype(str)
    if list(table["unit_id"]) != [str(u) for u in unit_ids]:
        raise RuntimeError("concatenated rows are not in the published unit order")
    values_path = dest / "geoshapley_values.csv"
    table.to_csv(values_path, index=False)

    # additivity: the efficiency axiom, against the model this run actually explains
    pri = [f"primary__{p}" for p in players]
    itr = [f"geo_intera__{p}" for p in players]
    recon = (table["base_value"] + table[pri].sum(axis=1)
             + table["geo_intrinsic"] + table[itr].sum(axis=1)).to_numpy(float)
    pred = np.asarray(cfg["predict"](X_gs.to_numpy(float)), float).ravel()
    err = np.abs(recon - pred)

    published = cfg["published"] / "geoshapley_values.csv"
    meta = {
        "city": city, "method": "kernel_2024",
        "geoshapley_version_emulated": "0.0.2.2 (PyPI 2024-04-14)",
        "vendored_module": str(VENDOR),
        "vendored_sha256": hashlib.sha256(VENDOR.read_bytes()).hexdigest(),
        "exact": True, "coalitions_per_unit": 2 ** (k + 1),
        "n_players": k, "units": n, "seed": SEED,
        "n_background": int(cfg["background"].shape[0]),
        "background_source": "training slice, .sample(100, random_state=42)",
        "value_function": cfg["value_function"], "model_note": cfg["note"],
        "additivity_max_abs_error": float(err.max()),
        "additivity_mean_abs_error": float(err.mean()),
        "minutes": (time.perf_counter() - t_start) / 60,
        "supersedes": str(published),
    }
    (dest / "geoshapley_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    log(f"  additivity vs the explained model: max {err.max():.3e} mean {err.mean():.3e}")
    log(f"  wrote {values_path} ({len(table):,} rows, {len(table.columns)} columns)")
    log(f"  wrote {dest / 'geoshapley_meta.json'}")


if __name__ == "__main__":
    main()
