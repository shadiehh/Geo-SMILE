"""Run Geo-SMILE and its ATT metrics on any tabular dataset with coordinates.

    geosmile run data.csv --target price --coords easting northing --out results/my_run

The command fits a black box (XGBoost by default), explains it along the Feature branch
(one player per predictor) and the Geo branch (one player per spatial unit), and writes

====================  ======================================================================
``feature_global``    Feature coefficients and ranks (keep orientation, ranked by magnitude)
``feature_local``     per-row signed Feature coefficients
``geosensitivity``    per-unit GeoSensitivity (keep orientation, = minus the relocation
                      coefficient), its magnitude, rank and the unit's mean coordinates
``metrics.json``      held-out fidelity of both surrogates, the black box's own test error and,
                      on request, ATT consistency, accuracy, stability and a budget sweep
``maps/``             GeoSensitivity and leading local Feature effects as coordinate maps
====================  ======================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from geosmile._typing import Array
from geosmile.compat import GeoSMILE
from geosmile.evaluation import att
from geosmile.evaluation.stability import boundary_stability
from geosmile.spatial import kmeans_spatial_groups

MODELS = ("xgboost", "random_forest", "hist_gb")


def make_model(name: str, seed: int) -> Any:
    """An unfitted regressor: ``xgboost`` (falls back to ``hist_gb`` if absent)."""
    if name == "xgboost":
        try:
            from xgboost import XGBRegressor

            return XGBRegressor(
                n_estimators=400, learning_rate=0.05, max_depth=5, random_state=seed
            )
        except ImportError:
            print("xgboost is not installed; using hist_gb instead.", file=sys.stderr)
            name = "hist_gb"
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=1)
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(random_state=seed)


def read_table(
    path: Path, coords: Sequence[str] | None
) -> tuple[pd.DataFrame, list[str]]:
    """Read CSV/Parquet, or a vector file (centroids become the coordinates)."""
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        frame = pd.read_csv(path)
    elif suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        import geopandas as gpd

        geo = gpd.read_file(path)
        if not coords:
            centroids = geo.geometry.centroid
            geo["x_coord"], geo["y_coord"] = centroids.x, centroids.y
            coords = ["x_coord", "y_coord"]
        frame = pd.DataFrame(geo.drop(columns="geometry"))
    if not coords or len(coords) != 2:
        raise SystemExit("Give the two coordinate columns with --coords X Y.")
    return frame, list(coords)


def _round(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _fidelity(result: Any) -> dict[str, float]:
    return {k: float(v) for k, v in result.fidelity.items()}


def _scatter_map(ax: Any, x: Array, y: Array, v: Array, title: str) -> None:
    import matplotlib.colors as mc

    lim = float(np.nanmax(np.abs(v))) or 1.0
    sc = ax.scatter(x, y, c=v, s=14, cmap="RdBu_r", norm=mc.TwoSlopeNorm(0, -lim, lim))
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.figure.colorbar(sc, ax=ax, shrink=0.7)


def write_maps(
    out: Path,
    units: pd.DataFrame,
    local: pd.DataFrame,
    xy: list[str],
    frame: pd.DataFrame,
    top: int = 6,
) -> None:
    """GeoSensitivity map and maps of the leading local Feature effects."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    maps = out / "maps"
    maps.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5.2))
    _scatter_map(
        ax,
        units["x"].to_numpy(),
        units["y"].to_numpy(),
        units["geosensitivity"].to_numpy(),
        "GeoSensitivity (keep orientation)",
    )
    fig.savefig(maps / "geosensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    lead = local.abs().mean().sort_values(ascending=False).index[:top]
    cols = min(3, len(lead))
    rows = int(np.ceil(len(lead) / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.2 * cols, 3.8 * rows), squeeze=False
    )
    for ax, name in zip(axes.ravel(), lead, strict=False):
        _scatter_map(
            ax,
            frame[xy[0]].to_numpy(),
            frame[xy[1]].to_numpy(),
            local[name].to_numpy(),
            str(name),
        )
    for ax in axes.ravel()[len(lead) :]:
        ax.axis("off")
    fig.savefig(maps / "feature_local_effects.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> Path:
    """Execute one run; returns the output directory."""
    t0 = time.perf_counter()
    frame, xy = read_table(Path(args.data), args.coords)
    used = [args.target, *xy] + ([args.unit_id] if args.unit_id else [])
    features = args.features or [
        c for c in frame.select_dtypes("number").columns if c not in used
    ]
    features = [c for c in features if c not in used]
    frame = frame.dropna(subset=[*features, *used]).reset_index(drop=True)
    if len(features) < 2:
        raise SystemExit("At least two numeric predictors are needed.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # black box on predictors + coordinates, fitted on a random 80 % split
    rng = np.random.default_rng(args.seed)
    test = np.zeros(len(frame), dtype=bool)
    test[rng.choice(len(frame), size=max(1, len(frame) // 5), replace=False)] = True
    columns = [*features, *xy]
    model = make_model(args.model, args.seed)
    model.fit(frame.loc[~test, columns], frame.loc[~test, args.target])
    pred = np.asarray(model.predict(frame.loc[test, columns]), dtype=float)
    truth = frame.loc[test, args.target].to_numpy(dtype=float)
    ss = float(np.sum((truth - truth.mean()) ** 2))
    black_box = {
        "model": args.model,
        "n_train": int((~test).sum()),
        "n_test": int(test.sum()),
        "test_r2": 1.0 - float(np.sum((truth - pred) ** 2)) / ss
        if ss
        else float("nan"),
        "test_rmse": float(np.sqrt(np.mean((truth - pred) ** 2))),
        "test_mae": float(np.mean(np.abs(truth - pred))),
    }

    # geo players: the unit column, k-means groups, or one player per row
    unit_col = args.unit_id
    if unit_col is None and args.groups and args.groups < len(frame):
        frame["geo_group"] = kmeans_spatial_groups(frame, xy, args.groups, args.seed)
        unit_col = "geo_group"

    explained = (
        frame if args.explain == "all" else frame.loc[test].reset_index(drop=True)
    )
    gs = GeoSMILE(
        X=explained,
        y=explained[args.target],
        feature_columns=features,
        spatial_columns=xy,
        model=model,
        spatial_unit_id=unit_col,
        seed=args.seed,
    )
    feature = gs.explain_feature_branch(args.n_perturb, seed=args.seed)
    geo = gs.explain_geo_branch(args.n_perturb, seed=args.seed)

    # ---- tables -----------------------------------------------------------------
    fg = feature.importance[["player", "coefficient", "abs_coefficient"]].copy()
    fg["rank"] = np.arange(1, len(fg) + 1)
    fg.to_csv(out / "feature_global.csv", index=False)
    effects, _ = gs.local_effects(feature)
    local = effects.copy()
    local.insert(0, "row", explained.index)
    local.to_csv(out / "feature_local.csv", index=False)

    geo_tab = geo.importance[["player", "coefficient"]].copy()
    geo_tab["player"] = geo_tab["player"].astype(str)
    geo_tab["geosensitivity"] = -geo_tab["coefficient"]
    geo_tab["abs_geosensitivity"] = geo_tab["geosensitivity"].abs()
    geo_tab = geo_tab.drop(columns="coefficient")
    key = (
        explained[unit_col].astype(str)
        if unit_col
        else pd.Series(explained.index.astype(str))
    )
    centre = explained[xy].assign(player=key.to_numpy()).groupby("player").mean()
    geo_tab = geo_tab.join(centre.rename(columns={xy[0]: "x", xy[1]: "y"}), on="player")
    geo_tab = geo_tab.sort_values("abs_geosensitivity", ascending=False).reset_index(
        drop=True
    )
    geo_tab["rank"] = np.arange(1, len(geo_tab) + 1)
    geo_tab.to_csv(out / "geosensitivity.csv", index=False)

    # ---- metrics ----------------------------------------------------------------
    metrics: dict[str, Any] = {
        "black_box": black_box,
        "n_rows_explained": len(explained),
        "n_feature_players": len(features),
        "n_geo_players": len(geo_tab),
        "fidelity": {"feature": _fidelity(feature), "geo": _fidelity(geo)},
    }
    if args.seeds and len(args.seeds) >= 2:
        metrics["consistency"] = {}
        for branch in ("feature", "geo"):
            res = att.consistency(
                gs.explainer, gs.context, branch, args.seeds, args.n_perturb
            )
            metrics["consistency"][branch] = {
                k: v for k, v in res.items() if k not in {"per_player", "runs"}
            }
    if args.reference_features:
        metrics["accuracy_feature"] = att.accuracy(
            feature, set(args.reference_features)
        )
    if args.reference_units:
        metrics["accuracy_geo"] = att.accuracy(geo, set(args.reference_units))
    if args.stability:
        stab = boundary_stability(
            frame,
            args.target,
            features,
            xy,
            lambda X, y: make_model(args.model, args.seed).fit(X, y),
            unit_id=args.unit_id,
            n_groups=args.groups or 100,
            n_perturb=args.n_perturb,
            seed=args.seed,
        )
        stab.to_csv(out / "stability.csv", index=False)
        metrics["stability"] = stab.drop(columns="direction").mean().to_dict()
    if args.budget:
        sweep = []
        for n in args.budget:
            f, g = (
                gs.explain_feature_branch(n, seed=args.seed),
                gs.explain_geo_branch(n, seed=args.seed),
            )
            sweep.append(
                {
                    "n_perturb": n,
                    "feature_weighted_r2": _fidelity(f)["Weighted_R2"],
                    "geo_weighted_r2": _fidelity(g)["Weighted_R2"],
                }
            )
        metrics["budget_sweep"] = sweep
        pd.DataFrame(sweep).to_csv(out / "budget_sweep.csv", index=False)

    metrics["seconds"] = round(time.perf_counter() - t0, 1)
    (out / "metrics.json").write_text(
        json.dumps(_round(metrics), indent=2), encoding="utf-8"
    )
    config = {k: v for k, v in vars(args).items() if k != "func"}
    config["features"], config["coords"] = features, xy
    (out / "run_config.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )
    if not args.no_maps:
        write_maps(out, geo_tab, local.drop(columns="row"), xy, explained)

    print(
        f"Feature branch: weighted R2 {metrics['fidelity']['feature']['Weighted_R2']:.3f}; "
        f"top: {', '.join(fg['player'].head(3))}"
    )
    print(
        f"Geo branch ({len(geo_tab)} players): weighted R2 "
        f"{metrics['fidelity']['geo']['Weighted_R2']:.3f}; "
        f"top GeoSensitivity: {', '.join(geo_tab['player'].head(3))}"
    )
    print(f"Written to {out}")
    return out


def build_parser() -> argparse.ArgumentParser:
    """The ``geosmile`` command-line parser."""
    parser = argparse.ArgumentParser(
        prog="geosmile",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "run", help="explain a model on a dataset and compute the ATT metrics"
    )
    p.add_argument(
        "data", help="CSV, Parquet or vector file (GeoJSON, GeoPackage, Shapefile)"
    )
    p.add_argument("--target", required=True, help="target column")
    p.add_argument(
        "--coords",
        nargs=2,
        metavar=("X", "Y"),
        help="coordinate columns (optional for vector files: centroids are used)",
    )
    p.add_argument(
        "--features", nargs="+", help="predictor columns (default: all other numeric)"
    )
    p.add_argument("--unit-id", help="column of spatial units, one Geo player each")
    p.add_argument(
        "--groups",
        type=int,
        default=100,
        help="k-means groups as Geo players when no --unit-id is given (default 100)",
    )
    p.add_argument("--model", choices=MODELS, default="xgboost")
    p.add_argument(
        "--n-perturb", type=int, default=4000, help="perturbations per branch"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--explain",
        choices=("all", "test"),
        default="all",
        help="explain every row or only the held-out 20 %%",
    )
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="seeds of the ATT consistency reruns (at least two)",
    )
    p.add_argument(
        "--reference-features",
        nargs="+",
        help="expert-important predictors (ATT accuracy)",
    )
    p.add_argument(
        "--reference-units", nargs="+", help="expert-important unit ids (ATT accuracy)"
    )
    p.add_argument(
        "--stability", action="store_true", help="boundary hold-out ATT stability"
    )
    p.add_argument(
        "--budget", type=int, nargs="+", help="fidelity at these perturbation budgets"
    )
    p.add_argument("--no-maps", action="store_true")
    p.add_argument("--out", default="geosmile_results", help="output directory")
    p.set_defaults(func=run)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of the ``geosmile`` command."""
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
