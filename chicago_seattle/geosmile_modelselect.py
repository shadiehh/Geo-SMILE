"""geosmile_modelselect.py -- two-stage model selection for the Geo-SMILE case studies.

Stage 1  Which black box? Held-out MAE / RMSE / R2 for ten candidate models, all
         trained on every feature including coordinates (the unified-model design).

Stage 2  Which surrogate? Fidelity of ~16 surrogate families fitted to one fixed
         perturbation pool drawn from the chosen black box, with degenerate controls
         and a permuted-response null for reference.

Stage 1 screens the black box; Stage 2 screens the explainer that sits on top of it.
They are independent: Stage 2 holds the black box fixed and varies only the surrogate.

Usage
-----
    py -3.13 geosmile_modelselect.py --city chicago
    py -3.13 geosmile_modelselect.py --city seattle --models xgboost lightgbm catboost
    py -3.13 geosmile_modelselect.py --city chicago --skip-neural

Writes to outputs/<city>/:  stage1_predictive.csv, stage2_surrogate_fidelity.csv,
and stage1/stage2 .tex fragments matching the thesis table skeletons.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from city_data import CITIES, load_city
from geosmile import GeoSMILE
from geosmile_eval import surrogate_comparison
from models import (
    FAMILY, LABEL, MODEL_NAMES, NEURAL_KERAS, SubsampleFit,
    black_box_splits, fit_black_box, fit_model, make_model,
)

ROOT = Path(__file__).resolve().parent
SEED = 42


def _log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------
# Stage 1: black-box predictive performance
# --------------------------------------------------------------------------

def _train_rows(model, n_offered: int) -> int:
    """Rows a model actually trained on (a subsampling wrapper may use fewer)."""
    for step in getattr(model, "named_steps", {}).values():
        inner = getattr(step, "regressor_", step)
        if isinstance(inner, SubsampleFit) and inner.subsampled_:
            return inner.max_train
    return n_offered


def stage1_predictive(data, model_names: list[str], seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Held-out MAE/RMSE/R2 per candidate, on an identical split for every model."""
    X_fit, X_val, X_te, y_fit, y_val, y_te = black_box_splits(data.X, data.y, seed)

    rows, fitted = [], {}
    for name in model_names:
        started = time.perf_counter()
        try:
            model = fit_model(name, make_model(name, seed), X_fit, y_fit, X_val, y_val)
            pred = np.asarray(model.predict(X_te), dtype=float)
            rows.append({
                "family": FAMILY[name],
                "model": LABEL[name],
                "key": name,
                "MAE": float(mean_absolute_error(y_te, pred)),
                "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
                "R2": float(r2_score(y_te, pred)),
                "train_rows": _train_rows(model, len(X_fit)),
                "test_rows": len(X_te),
                "fit_seconds": round(time.perf_counter() - started, 1),
            })
            fitted[name] = model
            _log(f"  {LABEL[name]:<18s} R2={rows[-1]['R2']: .4f}  "
                 f"MAE={rows[-1]['MAE']:.4f}  RMSE={rows[-1]['RMSE']:.4f}  "
                 f"({rows[-1]['fit_seconds']}s)")
        except Exception as exc:  # a missing optional dependency must not kill the sweep
            _log(f"  {LABEL[name]:<18s} FAILED: {type(exc).__name__}: {exc}")
            rows.append({"family": FAMILY[name], "model": LABEL[name], "key": name,
                         "MAE": np.nan, "RMSE": np.nan, "R2": np.nan,
                         "train_rows": np.nan, "test_rows": len(X_te), "fit_seconds": np.nan})

    order = {n: i for i, n in enumerate(MODEL_NAMES)}
    table = pd.DataFrame(rows).sort_values("key", key=lambda s: s.map(order)).reset_index(drop=True)
    return table, fitted


# --------------------------------------------------------------------------
# Stage 2: surrogate fidelity on the chosen black box
# --------------------------------------------------------------------------

def stage2_surrogate(data, model, branch: str = "feature", n_perturb: int = 4000,
                     seed: int = SEED) -> pd.DataFrame:
    """Draw one perturbation pool from the fitted model, then compare surrogates on it."""
    explainer = GeoSMILE(
        X=data.X, y=data.y,
        feature_columns=data.players,
        spatial_columns=data.spatial_columns,
        model=model,
        seed=seed,
    )
    result = (explainer.explain_feature_branch(n_perturb=n_perturb) if branch == "feature"
              else explainer.explain_geo_branch(n_perturb=n_perturb))
    s = result.surrogate
    _log(f"  pool: {len(s.masks)} distinct masks over {len(s.player_names)} players "
         f"| kernel={s.best_kernel} sigma={s.sigma:.4f}")
    table = surrogate_comparison(s.masks, s.responses, s.distances, s.best_kernel, s.sigma, seed=seed)
    table.insert(0, "branch", branch)
    return table


# --------------------------------------------------------------------------
# LaTeX emission
# --------------------------------------------------------------------------

def stage1_latex(table: pd.DataFrame, city: str) -> str:
    lines = [
        "\\begin{table}[H]", "\\centering",
        f"\\caption{{Stage 1, held-out predictive performance for candidate models "
        f"(all features, including coordinates), {city.title()}}}",
        f"\\label{{tab:sel_pred_{city}}}", "\\small",
        "\\begin{tabular}{llrrr}", "\\toprule",
        "Family & Model & MAE & RMSE & $R^2$ \\\\", "\\midrule",
    ]
    full = int(table["train_rows"].max()) if table["train_rows"].notna().any() else None
    notes = []
    for family, block in table.groupby("family", sort=False):
        lines.append(f"\\multirow{{{len(block)}}}{{*}}{{{family}}}")
        for _, r in block.iterrows():
            cells = ("--- & --- & ---" if pd.isna(r["R2"])
                     else f"{r['MAE']:.4f} & {r['RMSE']:.4f} & {r['R2']:.4f}")
            name = r["model"]
            if full and pd.notna(r["train_rows"]) and int(r["train_rows"]) < full:
                name += "$^\\dagger$"
                notes.append(
                    f"$^\\dagger${r['model']} trained on a random {int(r['train_rows']):,} of the "
                    f"{full:,} training rows (exact inference is $O(n^3)$); scored on the same "
                    f"{int(r['test_rows']):,}-row test set as every other model."
                )
            lines.append(f" & {name:<18s} & {cells} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    for note in notes:
        lines += ["\\par\\smallskip", f"{{\\footnotesize {note}}}"]
    lines.append("\\end{table}")
    return "\n".join(lines)


def stage2_latex(table: pd.DataFrame, city: str) -> str:
    roles = {"candidate": "Candidate surrogates", "control": "Controls", "baseline": "Null baseline"}
    lines = [
        "\\begin{table}[H]", "\\centering",
        f"\\caption{{Stage 2, surrogate fidelity on a fixed perturbation pool, {city.title()}}}",
        f"\\label{{tab:sel_surrogate_{city}}}", "\\small",
        "\\begin{tabular}{lrrr}", "\\toprule",
        "Surrogate & $R^2$ & Weighted $R^2$ & RMSE \\\\", "\\midrule",
    ]
    for role, heading in roles.items():
        block = table[table["role"] == role]
        if block.empty:
            continue
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{heading}}}}} \\\\")
        for _, r in block.iterrows():
            wr2 = "---" if pd.isna(r.get("weighted_r2")) else f"{r['weighted_r2']:.4f}"
            lines.append(f"{r['surrogate']:<24s} & {r['r2']:.4f} & {wr2} & {r['rmse']:.4f} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", choices=CITIES, required=True)
    ap.add_argument("--models", nargs="*", default=None, help="subset of model keys")
    ap.add_argument("--skip-neural", action="store_true", help="omit the Keras families")
    ap.add_argument("--n-perturb", type=int, default=4000)
    ap.add_argument("--branch", choices=["feature", "geo"], default="feature")
    ap.add_argument("--surrogate-model", default=None,
                    help="model to carry into Stage 2 (default: the published choice)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--stage", choices=["1", "2", "both"], default="both",
                    help="retrying one Stage-1 model should not redraw the Stage-2 pool")
    args = ap.parse_args()

    names = list(args.models) if args.models else list(MODEL_NAMES)
    if args.skip_neural:
        names = [n for n in names if n not in NEURAL_KERAS]
    unknown = [n for n in names if n not in MODEL_NAMES]
    if unknown:
        raise SystemExit(f"Unknown model keys: {unknown}")

    dest = ROOT / "outputs" / args.city
    dest.mkdir(parents=True, exist_ok=True)

    data = load_city(args.city)
    _log(f"\n=== {args.city.upper()} ===")
    _log(f"rows={len(data.X)}  players={len(data.players)}  "
         f"model columns={len(data.feature_columns)}  target={data.target}")

    fitted: dict = {}
    if args.stage in ("1", "both"):
        fitted = run_stage1(args, data, names, dest)
    if args.stage in ("2", "both"):
        run_stage2(args, data, fitted, dest)


def run_stage1(args, data, names: list[str], dest: Path) -> dict:
    _log(f"\n--- Stage 1: black-box predictive performance ({len(names)} candidates) ---")
    stage1, fitted = stage1_predictive(data, names, seed=args.seed)

    # Merge, don't clobber: re-running a subset of models refreshes only those rows, so a
    # single failed candidate can be retried without redoing the whole sweep.
    stage1_path = dest / "stage1_predictive.csv"
    if stage1_path.exists():
        previous = pd.read_csv(stage1_path)
        stage1 = pd.concat([previous[~previous["key"].isin(stage1["key"])], stage1],
                           ignore_index=True)
        order = {n: i for i, n in enumerate(MODEL_NAMES)}
        stage1 = stage1.sort_values("key", key=lambda s: s.map(order)).reset_index(drop=True)

    stage1.to_csv(stage1_path, index=False)
    (dest / "stage1_predictive.tex").write_text(stage1_latex(stage1, args.city), encoding="utf-8")

    ranked = stage1.dropna(subset=["R2"]).sort_values("R2", ascending=False)
    if not ranked.empty:
        best = ranked.iloc[0]
        _log(f"\n  best by held-out R2: {best['model']} (R2={best['R2']:.4f})")
    return fitted


def run_stage2(args, data, fitted: dict, dest: Path) -> None:
    # Stage 2 continues with XGBoost for both cities, not necessarily the Stage-1
    # winner: Li selected XGBoost in both published studies (Seattle out-of-sample
    # R2 = 0.908), so the explanations stay comparable with that work.
    default_surrogate_model = {"chicago": "xgboost", "seattle": "xgboost"}[args.city]
    chosen = args.surrogate_model or default_surrogate_model
    if chosen not in fitted:
        _log(f"\n  fitting {LABEL.get(chosen, chosen)} for Stage 2 ...")
        fitted[chosen] = fit_black_box(chosen, data.X, data.y, args.seed)

    _log(f"\n--- Stage 2: surrogate fidelity (black box = {LABEL.get(chosen, chosen)}, "
         f"{args.branch} branch) ---")
    stage2 = stage2_surrogate(data, fitted[chosen], branch=args.branch,
                              n_perturb=args.n_perturb, seed=args.seed)
    stage2.insert(0, "black_box", LABEL.get(chosen, chosen))
    stage2.to_csv(dest / "stage2_surrogate_fidelity.csv", index=False)
    (dest / "stage2_surrogate_fidelity.tex").write_text(stage2_latex(stage2, args.city), encoding="utf-8")

    best_surrogate = (stage2[stage2["role"] == "candidate"]
                      .sort_values("weighted_r2", ascending=False).iloc[0])
    _log(f"\n  best candidate surrogate by weighted R2: {best_surrogate['surrogate']} "
         f"({best_surrogate['weighted_r2']:.4f})")
    _log(f"\nWrote 4 files to {dest}")


if __name__ == "__main__":
    main()
