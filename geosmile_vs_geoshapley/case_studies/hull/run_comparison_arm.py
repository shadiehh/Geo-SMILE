"""Paper 2's Hull comparison arm: Geo-SMILE vs Li (2024) GeoShapley on one refit 10-player model.

PLAYERS. 9 feature players + 1 joint location player, chosen by XGBoost gain on Hull's full
30-predictor joint model (`select_players_xgb.py`). GeoShapley's value function enumerates the
exact powerset of (features + 1 location), so k is capped by 2**(k+1); this is a property of the
game, present in the 2024 kernel estimator as well as the later tree explainer, not an artefact of
one implementation. k=9 gives 1,024 coalitions and matches Seattle's 8 / Chicago's 9.

THE MODEL IS REFIT on those 9 + the two BNG coordinates, because GeoShapley pins every non-player
column to the background reference in every coalition rather than holding it at its observed value.
Paper 2 therefore carries TWO Hull black boxes -- the 30-predictor methodology model and this
10-player comparison model -- and must label them as such. The refit costs no accuracy
(test R2 0.897 / MAE 4.893 vs the full model's 0.895 / 4.831).

ROWS. Both sides explain the SAME rows: the 672 test-period rows (168 LSOAs x 2026-01..04), which
is the set `Ctx` already explains. The earlier benchmark
(`Geo-SMILE-GeoShapley-3City/code/hull_geoshapley_benchmark.py`) ran GeoShapley over all 4,704
panel rows and compared it against a Geo branch computed on test rows only; the per-LSOA mean hid
the mismatch. Restricting GeoShapley to the test rows removes it and cuts the run to ~11 min.

SCALE. Every quantity here is on predicted COUNTS. The kernel estimator takes a user-supplied
`predict_f`, so the `model_output="raw"` constraint that forced the tree benchmark into log-count
margin space does not apply, and `model.predict` is also what SMILE's own convention gives. One
scale, both sides, no margin kludge.

OPERATORS, one per branch (they want opposite baselines and the paper says so):
  * Geo branch -- Hull's adopted design: whole-region random donors, K=50, N=4,000 coalitions of
    5-10 LSOAs. Imported from `hull_methodology_arm.Ctx2` so it is literally the same code that
    reproduced the published 0.9296 / 0.9045, not a re-implementation. Both responses are reported:
    pooled W1 and per-player W1 (per-player wins every criterion on the 30-predictor arm).
  * Coordinate-included Feature branch -- median-point baseline over train, as in the existing
    design. At 10 players the coalition space is 1,024, so it is ENUMERATED EXHAUSTIVELY rather
    than sampled: this arm has no coalition-sampling error on the Feature side, and sees exactly
    the coalitions GeoShapley sees.

WHAT IS COMPARED (per row, 672, and per LSOA, 168):
  1. feature attribution: local Ridge coefficient per feature vs GeoShapley `primary__<f>`
  2. location: `location` coefficient vs phi_GEO, and vs phi_GEO + 1/2 * sum_j phi_(GEO,j)
     -- the Location Feature Effect identity, which lifted Hull's r from 0.50 to 0.88
  3. GeoSensitivity (per-LSOA Geo-branch coefficient) vs |phi_GEO| and vs phi_GEO's within-LSOA SD

REPRODUCIBILITY. `_shapley_kernel` returns 1e8 for the empty and full coalitions, so the WLS normal
matrix has cond ~ 6.6e9 and phi values are reproducible to about 7 significant digits only; any
reordering of the arithmetic (BLAS layout, numpy build, thread count) moves the 8th. Reported
figures are rounded well inside that.

Reads only; writes into this project's outputs/. Not causal.

    py -3.13 run_comparison_arm.py [--n-perturb 4000] [--background 100] [--n-jobs 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wasserstein_distance
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]  # geosmile_vs_geoshapley/
REPO_ROOT = PKG.parent
HULL_CORE = REPO_ROOT / "case_studies" / "hull" / "core"  # reused from the root repository
HULL_PANEL = HERE / "reference_data" / "hull_lsoa_month_panel_with_covariates.csv"
OUT = PKG / "outputs"
SEED = 42
K_DONORS = 50

sys.path.insert(0, str(PKG / "methods" / "vendor"))
sys.path.insert(0, str(HERE))  # hull_methodology_arm.py is colocated here
sys.path.insert(0, str(HULL_CORE))

from geoshapley_2024_fast import GeoShapleyExplainerFast  # noqa: E402
# Importing the methodology arm puts Geo-SMILE/hull's core/ and experiments/ on the path and
# gives us Ctx2 -- the random-donor operator with both the pooled and the per-player response.
# Its own main() is guarded, so nothing runs on import and nothing it writes is touched here.
import hull_methodology_arm as marm  # noqa: E402

# SIGN CONVENTION -- the original author's two working Hull repos disagreed here. On the author's
# machine, `geosmile_hull_twobranch.py` existed in both Geo-SMILE-paper/hull/core (old, flipped)
# and Geo-SMILE/hull/core (fixed, matches Seattle/Chicago); the files differed on exactly 9 lines,
# all of them `local_effects`:
#     old, flipped   : y_i = original[i] - all_pert[tr, i]
#     fixed           : y_i = all_pert[tr, i] - original[i]      (matches Seattle/Chicago)
# PIPELINE/hull/core/geosmile_hull_twobranch.py (vendored below) is the FIXED copy. Everything else
# -- make_model, temporal_split, metrics, apply_kernel, SPATIAL_COLUMNS -- was byte-identical
# between the two originals, so it did not matter which one resolved for the imports below.
# It matters a great deal for the comparison: GeoShapley's phi is the contribution of the OBSERVED
# value relative to the reference, so positive phi means "the observed value raises the prediction".
# That is the fixed convention. `coordinate_included_branch` below therefore computes
# `pred - original` itself rather than calling `local_effects` at all, so this is belt-and-braces.
from eval_by_n_perturb import dehghani_fidelity  # noqa: E402
from geosmile_hull_twobranch import (  # noqa: E402
    SPATIAL_COLUMNS, apply_kernel, make_model, metrics, temporal_split,
)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_panel() -> pd.DataFrame:
    panel = pd.read_csv(HULL_PANEL)
    panel["month"] = pd.to_datetime(panel["month"])
    return panel.sort_values(["month", "lsoa21cd"]).reset_index(drop=True)


def refit(panel: pd.DataFrame, players: list[str]):
    """The 10-player comparison model: 9 chosen features + the two BNG coordinates."""
    cols = players + SPATIAL_COLUMNS
    y = "target_next_month_crime"
    tr, va, te = temporal_split(panel)
    model = make_model(SEED)
    model.fit(panel.loc[tr, cols], panel.loc[tr, y],
              eval_set=[(panel.loc[va, cols], panel.loc[va, y])], verbose=False)
    m = metrics(panel.loc[te, y], model.predict(panel.loc[te, cols]))
    log(f"refit 10-player model: test R2={m['r2']:.3f} MAE={m['mae']:.3f} "
        f"RMSE={m['rmse']:.3f} (n_test={int(te.sum())})")
    return model, cols, (tr, va, te), m


# ---------------------------------------------------------------------------
# GeoShapley, Li (2024) kernel estimator
# ---------------------------------------------------------------------------

def run_geoshapley(model, panel, players, cols, train_mask, test_mask, background_n, n_jobs,
                   ref_batch):
    """Exact-powerset kernel GeoShapley on the test rows; caches to CSV."""
    out = OUT / "geoshapley"
    out.mkdir(parents=True, exist_ok=True)
    # The background size is in the FILENAME, not just the meta: phi depends on it, and a cache
    # keyed on unit_id alone would have let a 6-reference smoke run stand in for the real 100.
    path = out / f"geoshapley_2024_kernel_test_rows_bg{background_n}.csv"

    frame = panel.loc[test_mask].reset_index(drop=True)
    unit_ids = (frame["lsoa21cd"].astype(str) + "__" + frame["month"].dt.strftime("%Y-%m")).to_numpy()
    if path.exists():
        cached = pd.read_csv(path, dtype={"unit_id": str})
        if list(cached["unit_id"]) == list(unit_ids):
            log(f"GeoShapley: reusing {path.name} ({len(cached)} rows)")
            return cached

    X = panel.loc[train_mask, cols].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    background = X.iloc[rng.choice(len(X), size=background_n, replace=False)].to_numpy(float)

    def predict_f(a):
        return np.asarray(model.predict(pd.DataFrame(a, columns=cols)), dtype=float)

    ex = GeoShapleyExplainerFast(predict_f, background=background, g=len(SPATIAL_COLUMNS),
                                 ref_batch=ref_batch)
    log(f"GeoShapley 2024 kernel: k={ex.k} + 1 joint location, {ex.n_coalitions:,} coalitions "
        f"per (row, reference), {background_n} references, {len(frame)} rows")
    t0 = time.perf_counter()
    res = ex.explain(frame[cols], n_jobs=n_jobs)
    log(f"GeoShapley done in {(time.perf_counter() - t0) / 60:.1f} min")

    primary = np.asarray(res.primary, float)
    intera = np.asarray(res.geo_intera, float)
    geo = np.asarray(res.geo, float).ravel()
    table = pd.DataFrame({"unit_id": unit_ids, "base_value": float(res.base_value)})
    for j, p in enumerate(players):
        table[f"primary__{p}"] = primary[:, j]
        table[f"geo_intera__{p}"] = intera[:, j]
        table[f"svc__{p}"] = primary[:, j] + intera[:, j]
    table["geo_intrinsic"] = geo
    # The Location Feature Effect identity: Geo-SMILE's joint location player absorbs half of each
    # location-feature synergy, because masking location also removes that shared contribution.
    table["geo_plus_half_synergy"] = geo + 0.5 * intera.sum(1)

    pred = predict_f(frame[cols].to_numpy(float))
    addi = float(np.abs(primary.sum(1) + geo + intera.sum(1) + float(res.base_value) - pred).max())
    log(f"additivity check: max |sum(phi) + base - predict| = {addi:.3e}")
    table.to_csv(path, index=False)
    (out / f"geoshapley_meta_bg{background_n}.json").write_text(json.dumps({
        "estimator": "Li (2024) kernel, exact powerset; hoisted copy verified bitwise equal "
                     "to geoshapley_provenance/vendor/geoshapley_2024.py by test_fast_equivalence.py",
        "k_feature_players": int(ex.k), "joint_location_player": True,
        "coalitions_per_row_per_reference": int(ex.n_coalitions),
        "background": {"n": int(background_n), "source": "seeded random sample of train rows",
                       "seed": SEED, "cost": "linear in n"},
        "response_scale": "model.predict (counts)",
        "rows_explained": int(len(frame)),
        "row_set": ("test period (2026-01..04), 672 LSOA-months" if len(frame) < 1000
                    else f"all {len(frame)} panel rows (168 LSOAs x 28 months)"),
        "additivity_max_abs_error": addi,
        "conditioning": "cond(A) ~ 6.6e9 from the 1e8 empty/full-coalition kernel weights; "
                        "phi reproducible to ~7 significant digits",
    }, indent=2), encoding="utf-8")
    return table


# ---------------------------------------------------------------------------
# Geo-SMILE, coordinate-included Feature branch (10 players, exhaustive coalitions)
# ---------------------------------------------------------------------------

def coordinate_included_branch(model, panel, players, cols, baseline, train_mask, test_mask):
    """Local Ridge coefficients for 9 features + 1 joint location, all 2**10 coalitions.

    At 10 players the coalition space is 1,024, so enumerating it is cheaper than the 3,000 random
    draws the earlier benchmark took (which `np.unique` collapsed to at most 1,024 anyway) and
    removes coalition-sampling error entirely. Masked players go to the train-period median --
    the Feature branch's baseline; the Geo branch's is random donors, and the two branches are
    not forced to share one, because they want opposite references.
    """
    all_players = players + ["location"]
    frame = panel.loc[test_mask, cols].reset_index(drop=True)
    n_obs, P = len(frame), len(all_players)

    masks = np.array([[(i >> j) & 1 for j in range(P)] for i in range(2 ** P)], dtype=np.int8)
    base_vec = baseline[cols].to_numpy(float)
    col_of = {c: i for i, c in enumerate(cols)}
    spatial_idx = [col_of[c] for c in SPATIAL_COLUMNS]
    x = frame.to_numpy(float)

    original = np.asarray(model.predict(frame), float)
    responses = np.zeros(len(masks))
    local_y = np.zeros((len(masks), n_obs), dtype=np.float32)
    for i, mask in enumerate(masks):
        p = x.copy()
        for j, player in enumerate(all_players):
            if mask[j]:
                continue
            if player == "location":
                p[:, spatial_idx] = base_vec[spatial_idx]
            else:
                p[:, col_of[player]] = base_vec[col_of[player]]
        pred = np.asarray(model.predict(pd.DataFrame(p, columns=cols)), float)
        local_y[i] = pred - original
        responses[i] = wasserstein_distance(original, pred)
        if (i + 1) % 256 == 0:
            log(f"  feature branch: {i + 1}/{len(masks)} coalitions")

    d = 1.0 - masks.mean(axis=1)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(masks))
    a, b = int(.6 * len(order)), int(.8 * len(order))
    tr, va, te = order[:a], order[a:b], order[b:]
    sigma = max(float(np.median(d[tr])), 1 / P)
    sc = {kk: r2_score(responses[va], Ridge(alpha=1.0).fit(
        masks[tr], responses[tr], sample_weight=apply_kernel(d[tr], kk, sigma)).predict(masks[va]))
        for kk in ("rbf", "laplace", "inverse")}
    best = max(sc, key=sc.get)
    trva = order[:b]
    glob = Ridge(alpha=1.0).fit(masks[trva], responses[trva],
                                sample_weight=apply_kernel(d[trva], best, sigma))
    test_r2 = r2_score(responses[te], glob.predict(masks[te]))

    importance = pd.DataFrame({"player": all_players, "coefficient": glob.coef_,
                               "abs_coefficient": np.abs(glob.coef_)})
    importance["share"] = importance["abs_coefficient"] / importance["abs_coefficient"].sum()
    importance = importance.sort_values("abs_coefficient", ascending=False)
    loc_share = importance.set_index("player").loc["location", "share"]
    log(f"feature branch: kernel={best}, test R2={test_r2:.4f}, location share={loc_share:.1%}")

    w = np.clip(apply_kernel(d[tr], best, sigma), 1e-8, None)
    local = np.zeros((n_obs, P), dtype=np.float32)
    for i in range(n_obs):
        local[i] = Ridge(alpha=1.0).fit(masks[tr], local_y[tr, i], sample_weight=w).coef_
    lf = pd.DataFrame(local, columns=[f"smile__{p}" for p in all_players])
    lf["lsoa21cd"] = panel.loc[test_mask, "lsoa21cd"].astype(str).to_numpy()
    lf["month"] = panel.loc[test_mask, "month"].dt.strftime("%Y-%m").to_numpy()
    lf["unit_id"] = lf["lsoa21cd"] + "__" + lf["month"]

    diag = {"n_coalitions": int(len(masks)), "enumeration": "exhaustive (2**10)",
            "best_kernel": best, "validation_r2_by_kernel": {k: float(v) for k, v in sc.items()},
            "test_r2": float(test_r2), "fidelity": dehghani_fidelity(masks, responses, d),
            "location_share": float(loc_share), "baseline": "train-period median (median point)"}
    return importance, lf, diag


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def corr(a: pd.Series, b: pd.Series) -> dict:
    m = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(m) < 3 or m["a"].nunique() < 2 or m["b"].nunique() < 2:
        return {"n": int(len(m)), "pearson": np.nan, "spearman": np.nan, "sign_agreement": np.nan}
    return {"n": int(len(m)), "pearson": float(pearsonr(m["a"], m["b"])[0]),
            "spearman": float(spearmanr(m["a"], m["b"])[0]),
            "sign_agreement": float(np.mean(np.sign(m["a"]) == np.sign(m["b"])))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-perturb", type=int, default=4000)
    ap.add_argument("--background", type=int, default=100)
    ap.add_argument("--n-jobs", type=int, default=2)
    # Peak memory in the kernel is bounded by ref_batch * 2**(k+1) * (k+2) floats, doubled by the
    # pandas Fortran-order copy in predict_f. On this 3.8 GB machine ref_batch=25 (2.15 MiB array)
    # succeeded once and then failed on a fresh process against the commit limit, so the default is
    # deliberately small. It does not affect the result (verified bitwise at 1/25/60 batches).
    ap.add_argument("--ref-batch", type=int, default=4)
    # Two player sets, each in its own folder so neither run overwrites the other and both can be
    # reported. `gain_top9` is the straight top-9 by gain; `spatial_gain9` drops month_sin and
    # crime_lag_3 for the next two by gain (see select_players_variant.py for the grounds, which
    # differ between the two exclusions).
    ap.add_argument("--player-set", choices=("gain_top9", "spatial_gain9"), default="gain_top9")
    # Which rows the attribution comparison explains. `test` = the 672 held-out LSOA-months, the
    # like-for-like set the Geo branch's Ctx explains. `all` = all 4,704 panel rows, for parity
    # with Chicago (795) and Seattle (16,581), which explain every unit. Explaining train rows is
    # fine HERE because this is an attribution-agreement correlation (does Geo-SMILE's location
    # track GeoShapley's), not a fidelity score -- the out-of-sample concern applies only to the
    # methodology trio's R², which is untouched by this flag.
    ap.add_argument("--rows", choices=("test", "all"), default="test")
    args = ap.parse_args()

    global OUT
    selection = {"gain_top9": "player_selection.json",
                 "spatial_gain9": "player_selection_spatial_gain9.json"}[args.player_set]
    base_out = OUT                        # the outputs dir that holds the selection JSONs
    players = json.loads((base_out / selection).read_text(encoding="utf-8"))["chosen"]
    OUT = OUT / args.player_set
    if args.rows == "all":
        OUT = OUT / "all_rows"            # keep the 672-row outputs intact alongside
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"player set: {args.player_set} (from {selection}), rows={args.rows} -> {OUT}")
    panel = load_panel()
    model, cols, (tr, va, te), test_metrics = refit(panel, players)
    baseline = panel.loc[tr, cols].median()
    # Rows to EXPLAIN. The GeoShapley background is always the train slice; `explain` only chooses
    # which rows get a per-row attribution.
    explain = te if args.rows == "test" else pd.Series(True, index=panel.index)
    log(f"players: {players}; explaining {int(explain.sum())} rows")

    gs = run_geoshapley(model, panel, players, cols, tr, explain, args.background, args.n_jobs,
                        args.ref_batch)

    # --- Geo branch: Hull's adopted random-donor operator, on the refit model ---------------
    hull = sorted(panel["lsoa21cd"].astype(str).unique())
    ctx = marm.Ctx2(model, panel, cols, hull)
    log(f"Geo branch: {len(ctx.orig)} test rows, {len(hull)} LSOA players, "
        f"random donor K={K_DONORS}, N={args.n_perturb:,}")
    geo = ctx.pool2(args.n_perturb, SEED, K_DONORS)
    for name, r in geo.items():
        r["coef"].to_csv(OUT / f"geo_{name}.csv", index=False)
        log(f"  geo {name}: fidelity R2={r['fidelity']['R2']:.4f}, kernel={r['kernel']}")

    # --- Coordinate-included Feature branch ---------------------------------------------------
    importance, local, feat_diag = coordinate_included_branch(
        model, panel, players, cols, baseline, tr, explain)
    importance.to_csv(OUT / "feature_branch_global_importance.csv", index=False)
    local.to_csv(OUT / "feature_branch_local_effects.csv", index=False)

    # --- Row-level join (both sides explain the same explained rows) -------------------------
    rows = local.merge(gs, on="unit_id", how="inner", validate="one_to_one")
    if len(rows) != len(local):
        raise SystemExit(f"row join lost rows: {len(rows)} vs {len(local)}")
    rows.to_csv(OUT / "row_level_comparison.csv", index=False)

    feature_rows = [{"feature": p, "level": "row",
                     **corr(rows[f"smile__{p}"], rows[f"primary__{p}"])} for p in players]
    feature_rows += [{"feature": p, "level": "row_vs_svc",
                      **corr(rows[f"smile__{p}"], rows[f"svc__{p}"])} for p in players]

    location_rows = [
        {"pairing": "location vs phi_GEO", "level": "row",
         **corr(rows["smile__location"], rows["geo_intrinsic"])},
        {"pairing": "location vs phi_GEO + 1/2 sum synergy", "level": "row",
         **corr(rows["smile__location"], rows["geo_plus_half_synergy"])},
    ]

    # --- Per-LSOA (168 units; the granularity of the maps and of GeoSensitivity) --------------
    by_lsoa = rows.groupby("lsoa21cd").mean(numeric_only=True)
    sd_geo = rows.groupby("lsoa21cd")["geo_intrinsic"].std(ddof=1)
    # Aggregating to one value per LSOA is only meaningful for players whose attribution actually
    # varies ACROSS space. `month_sin` takes the same value in every LSOA within a month, so its
    # per-LSOA mean over the four test months is near-constant and any correlation is noise -- the
    # smoke run returned row r=+0.93 but LSOA r=-0.70 for exactly that reason. Rather than
    # hard-coding one feature, record the share of each player's attribution variance that is
    # between-LSOA; rows below `BETWEEN_MIN` are marked and must not be quoted at LSOA level.
    BETWEEN_MIN = 0.50
    between = {}
    for p in players + ["location"]:
        v = rows[f"smile__{p}"].to_numpy(float)
        tot = float(np.var(v))
        bw = float(np.var(rows.groupby("lsoa21cd")[f"smile__{p}"].mean().to_numpy(float)))
        between[p] = bw / tot if tot > 0 else np.nan
    feature_rows += [{"feature": p, "level": "lsoa",
                      "between_lsoa_variance_share": between[p],
                      "lsoa_level_meaningful": bool(between[p] >= BETWEEN_MIN),
                      **corr(by_lsoa[f"smile__{p}"], by_lsoa[f"primary__{p}"])} for p in players]
    location_rows += [
        {"pairing": "location vs phi_GEO", "level": "lsoa",
         **corr(by_lsoa["smile__location"], by_lsoa["geo_intrinsic"])},
        {"pairing": "location vs phi_GEO + 1/2 sum synergy", "level": "lsoa",
         **corr(by_lsoa["smile__location"], by_lsoa["geo_plus_half_synergy"])},
    ]

    geosens_rows = []
    for name, r in geo.items():
        s = r["coef"].set_index("lsoa21cd")["geo_coefficient"]
        for label, other in (("|phi_GEO|", by_lsoa["geo_intrinsic"].abs()),
                             ("phi_GEO (signed)", by_lsoa["geo_intrinsic"]),
                             ("SD of phi_GEO within LSOA", sd_geo),
                             ("|phi_GEO + 1/2 synergy|", by_lsoa["geo_plus_half_synergy"].abs())):
            geosens_rows.append({"response": name, "vs": label, "level": "lsoa",
                                 **corr(s, other)})

    pd.DataFrame(feature_rows).to_csv(OUT / "corr_feature_attribution.csv", index=False)
    pd.DataFrame(location_rows).to_csv(OUT / "corr_location.csv", index=False)
    pd.DataFrame(geosens_rows).to_csv(OUT / "corr_geosensitivity.csv", index=False)

    summary = {
        "city": "hull", "arm": "paper 2 comparison",
        "player_set": args.player_set, "selection_file": selection,
        "selection_meta": json.loads((base_out / selection).read_text(encoding="utf-8")),
        "players": players, "n_players": len(players) + 1,
        "model": "refit XGBoost count:poisson on 9 gain-selected features + 2 BNG coordinates",
        "model_test_metrics": test_metrics,
        "rows_explained": int(len(rows)), "row_set": f"{args.rows} ({int(len(rows))} explained rows)",
        "response_scale": "model.predict (counts) on both sides",
        "geoshapley": json.loads(
            (OUT / "geoshapley" / f"geoshapley_meta_bg{args.background}.json").read_text()),
        "geo_branch": {name: {"fidelity": r["fidelity"], "kernel": r["kernel"]}
                       for name, r in geo.items()},
        "feature_branch": feat_diag,
        "corr_feature_attribution": feature_rows,
        "corr_location": location_rows,
        "corr_geosensitivity": geosens_rows,
        "between_lsoa_variance_share": between,
        "caveat_lsoa_aggregation": (
            f"Per-LSOA rows are only interpretable for players with a between-LSOA variance share "
            f">= {BETWEEN_MIN}; see `lsoa_level_meaningful`. month_sin is constant across LSOAs "
            f"within a month, so its per-LSOA correlation is noise and must not be quoted."),
        "caveat_autoregressive_players": (
            "6 of the 9 feature players are crime history or seasonality (3 lags, 2 rolling means, "
            "month_sin). The lags ARE the crime level, so the joint location player competes with "
            "an autoregressive block that already encodes where crime is high; location's "
            "attributed share is structurally suppressed in BOTH methods and a small share must "
            "not be read as geography not mattering in Hull."),
        "caveat_two_black_boxes": (
            "This 10-player model is not the 30-predictor methodology model. Fidelity/consistency/"
            "stability figures from the methodology arm do not transfer to it."),
        "elapsed_min": (time.time() - t0) / 60,
    }
    (OUT / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8")

    print(f"\n{'=' * 96}\nHull paper-2 comparison: Geo-SMILE vs GeoShapley (Li 2024 kernel), "
          f"10 players, {len(rows)} rows\n{'=' * 96}")
    print("\nfeature attribution (local Ridge coefficient vs GeoShapley primary):")
    print(pd.DataFrame(feature_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nlocation:")
    print(pd.DataFrame(location_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nGeoSensitivity (per-LSOA Geo-branch coefficient):")
    print(pd.DataFrame(geosens_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved to {OUT}")
    log(f"done in {summary['elapsed_min']:.1f} min")


if __name__ == "__main__":
    main()
