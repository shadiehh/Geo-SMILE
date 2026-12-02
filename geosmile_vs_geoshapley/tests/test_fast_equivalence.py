"""Assert the hoisted kernel reproduces Li (2024) exactly, before it is used for any paper number.

Three cases, cheap to expensive:
  1. a deterministic non-linear predict_f at small k, where the 2024 class is affordable
  2. the same with an asymmetric background, to catch any x/reference column mix-up
  3. the real refit 9-player Hull model on a handful of rows -- the configuration paper 2 uses

Compares every component (primary, geo, geo_intera, base_value). The hoisted version performs the
same multiplications in the same order, so the expected agreement is near machine precision, not
merely "close"; the tolerance is set accordingly and a looser pass should be treated as a bug.

    py -3.13 test_fast_equivalence.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PKG = HERE.parent  # geosmile_vs_geoshapley/
REPO_ROOT = PKG.parent
VENDOR = PKG / "methods" / "vendor"  # geoshapley_2024_fast.py (this module's own hoisted reimplementation)
CANON_VENDOR = REPO_ROOT / "case_studies" / "_shared" / "vendor"  # geoshapley_2024.py (the reference, reused from the root repository)
HULL_CORE = REPO_ROOT / "case_studies" / "hull" / "core"  # reused from the root repository
HULL_PANEL = PKG / "case_studies" / "hull" / "reference_data" / "hull_lsoa_month_panel_with_covariates.csv"
OUT = PKG / "outputs"
SEED = 42
ATOL = 1e-10

sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(CANON_VENDOR))
sys.path.insert(0, str(HULL_CORE))
from geoshapley_2024 import GeoShapleyExplainer  # noqa: E402  (the reference implementation)
from geoshapley_2024_fast import GeoShapleyExplainerFast  # noqa: E402


def compare(label: str, X, background, predict_f, g: int = 2, ref_batch: int = 25) -> bool:
    t0 = time.perf_counter()
    ref = GeoShapleyExplainer(predict_f, background=background, g=g).explain(X, n_jobs=1)
    t_ref = time.perf_counter() - t0
    t0 = time.perf_counter()
    fast = GeoShapleyExplainerFast(predict_f, background=background, g=g,
                                   ref_batch=ref_batch).explain(X, n_jobs=1)
    t_fast = time.perf_counter() - t0
    n_batches = -(-len(np.asarray(background)) // ref_batch)
    print(f"\n  (ref_batch={ref_batch} -> {n_batches} reference batch(es))", end="")

    checks = {
        "primary": (np.asarray(ref.primary, float), np.asarray(fast.primary, float)),
        "geo": (np.asarray(ref.geo, float).ravel(), np.asarray(fast.geo, float).ravel()),
        "geo_intera": (np.asarray(ref.geo_intera, float), np.asarray(fast.geo_intera, float)),
        "base_value": (np.array([float(np.ravel(ref.base_value)[0])]),
                       np.array([float(fast.base_value)])),
    }
    print(f"\n{label}")
    print(f"  reference {t_ref:6.2f}s   hoisted {t_fast:6.2f}s   speedup {t_ref / max(t_fast, 1e-9):5.1f}x")
    ok = True
    for name, (a, b) in checks.items():
        if a.shape != b.shape:
            print(f"  {name:11s} SHAPE MISMATCH {a.shape} vs {b.shape}")
            ok = False
            continue
        d = np.abs(a - b).max() if a.size else 0.0
        scale = max(np.abs(a).max() if a.size else 1.0, 1.0)
        passed = d <= ATOL * scale
        ok &= passed
        print(f"  {name:11s} max|diff| = {d:.3e}  ({'ok' if passed else 'FAIL'})")
    return ok


def main() -> None:
    rng = np.random.default_rng(SEED)
    all_ok = True

    # --- 1. deterministic non-linear f, k = 4 ------------------------------------------------
    M, g = 6, 2
    bg = rng.normal(size=(8, M))
    X = pd.DataFrame(rng.normal(size=(5, M)))

    def f(a):
        a = np.asarray(a, float)
        return (a[:, 0] * a[:, 1] + np.sin(a[:, 2]) + 0.5 * a[:, -1] ** 2
                + np.tanh(a[:, -2] * a[:, 3]))

    all_ok &= compare("case 1: synthetic non-linear, k=4, 8 references, 5 rows", X, bg, f, g)

    # --- 2. asymmetric background (different column scales) ----------------------------------
    bg2 = bg * np.array([100.0, 0.01, 1.0, 50.0, 1e3, 1e-3])
    all_ok &= compare("case 2: same, strongly asymmetric column scales", X, bg2, f, g)

    # --- 2b. reference batching -----------------------------------------------------------------
    # The cases above all use fewer references than `ref_batch`, so they never cross a batch
    # boundary and do not test the batching added to bound peak memory. 60 references at
    # ref_batch=25 gives 3 batches, the last one short; ref_batch=1 forces 60 single-reference
    # batches. Both must still equal the reference exactly -- the per-reference solves are summed
    # in the same order regardless of how they are grouped.
    bg3 = rng.normal(size=(60, M))
    all_ok &= compare("case 2b: 60 references, ref_batch=25 (3 batches, last short)",
                      X, bg3, f, g, ref_batch=25)
    all_ok &= compare("case 2c: same, ref_batch=1 (60 batches)", X, bg3, f, g, ref_batch=1)
    all_ok &= compare("case 2d: same, ref_batch=60 (single batch, as before)",
                      X, bg3, f, g, ref_batch=60)

    # --- 3. the real configuration ------------------------------------------------------------
    from geosmile_hull_twobranch import SPATIAL_COLUMNS, make_model, metrics, temporal_split

    players = json.loads((PKG / "configs" / "hull_player_selection_spatial_gain9.json").read_text(encoding="utf-8"))["chosen"]
    panel = pd.read_csv(HULL_PANEL)
    panel["month"] = pd.to_datetime(panel["month"])
    panel = panel.sort_values(["month", "lsoa21cd"]).reset_index(drop=True)
    cols = players + SPATIAL_COLUMNS
    y_col = "target_next_month_crime"
    train, validation, _ = temporal_split(panel)
    model = make_model(SEED)
    model.fit(panel.loc[train, cols], panel.loc[train, y_col],
              eval_set=[(panel.loc[validation, cols], panel.loc[validation, y_col])], verbose=False)

    def predict_f(a):
        return np.asarray(model.predict(pd.DataFrame(a, columns=cols)), dtype=float)

    Xh = panel[cols].reset_index(drop=True)
    bg_rows = rng.choice(np.flatnonzero(train.to_numpy()), size=12, replace=False)
    all_ok &= compare("case 3: refit 9-player Hull model, k=9, 12 references, 4 rows",
                      Xh.iloc[:4], Xh.iloc[bg_rows].to_numpy(float), predict_f, len(SPATIAL_COLUMNS))

    print(f"\n{'=' * 72}\n{'ALL CASES EQUIVALENT' if all_ok else 'MISMATCH -- DO NOT USE'}\n{'=' * 72}")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
