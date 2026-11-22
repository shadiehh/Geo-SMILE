"""Chicago random-donor Geo branch: the diagnostics the published Geo branch carries beyond the core eval.

chicago_random_donor_eval.py produced fidelity, consistency, stability, intervention, single-unit
shift, budget sweep and the maps. This adds, for the same N = 4,000 explanation (the first 4,000
coalitions of outputs/chicago_random_donor/pool_10000.npz, refitted exactly as there):

  convergence     surrogate refitted on growing training prefixes, scored on validation
                  (geosmile_eval.convergence_table, the pipeline's sizes, kernel and sigma)
  distance        locality-distance ablation (geosmile_eval.distance_ablation_table):
                  cardinality (deployed), response (circular, scored for completeness),
                  euclidean = expected random-donor displacement (row-weighted mean, over the masked
                  tracts, of each tract's mean distance to every other centroid), combined = mean of
                  min-max scaled cardinality and euclidean. The package's coord_displacement and
                  cosine measure distance to the median point, which this operator never uses, so
                  they are not scored.
  weighting       surrogate family x weighting scheme grid (as chapter5_surrogate_weighting.py)
  sparsity        Hoyer / Gini / entropy of the positive part of the signed coefficient,
                  random donor beside median point
  location        Spearman of the coefficient with the Feature-B location player, |location|,
                  TreeSHAP phi_X + phi_Y and GeoShapley phi_GEO, and with the tract's outcome level
                  and its deviation from the city median; median point alongside. Map pair:
                  location player beside random-donor GeoSensitivity.

No black-box calls: everything is a refit of saved responses or a comparison of saved
attributions. Writes outputs/chicago_random_donor/extras/. Not causal.
    py -3.13 chicago_random_donor_extras.py
"""
from __future__ import annotations

import gc
import json
import textwrap
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import figure_style as fs  # noqa: E402
import geosmile_eval as ev  # noqa: E402
from chicago_random_donor_eval import CITY, DEST, N, SEED, centroids, fit, importance  # noqa: E402
from geo_operator_adequacy import explainer, setup  # noqa: E402
from geosmile import split_masks  # noqa: E402
from geosmile_pipeline import _convergence_sizes  # noqa: E402

OUT = DEST / "extras"
PUB = Path(__file__).resolve().parent / "outputs" / CITY


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    span = v.max() - v.min()
    return (v - v.min()) / span if span > 0 else np.zeros_like(v)


def rho(a, b) -> float:
    return float(spearmanr(a, b, nan_policy="omit")[0])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data, model, frame = setup(CITY)
    ex = explainer(data, model, frame)
    cent = centroids(ex)
    units = ex.context.units
    names = units.names

    with np.load(DEST / "pool_10000.npz") as pool:
        masks_n = pool["masks"][:N].astype(np.int8)
        responses_n = pool["responses"][:N].copy()
    gc.collect()
    res = fit(ex, masks_n, responses_n, SEED)
    s = res.surrogate
    saved = pd.read_csv(DEST / "geo_importance.csv", dtype={"player": str}).set_index("player")["coefficient"]
    cur = importance(res).set_index("player")["coefficient"]
    log(f"refit matches the eval run: max |diff| = {float((cur - saved.loc[cur.index]).abs().max()):.2e}")
    masks, responses = s.masks, s.responses
    tr, va, _ = split_masks(len(masks), res.seed)

    # convergence
    conv = ev.convergence_table(masks, responses, s.distances, s.best_kernel, s.sigma, tr, va,
                                _convergence_sizes(len(tr), units.n_players))
    conv.to_csv(OUT / "convergence.csv", index=False)
    log(f"convergence: val R2 {conv['R2'].iloc[0]:.4f} at {conv['#Perturb'].iloc[0]} -> "
        f"{conv['R2'].iloc[-1]:.4f} at {conv['#Perturb'].iloc[-1]}")

    # locality distance ablation
    pair = np.hypot(cent[:, None, 0] - cent[None, :, 0], cent[:, None, 1] - cent[None, :, 1])
    exp_disp = pair.sum(axis=1) / (units.n_players - 1)
    rows_per = units.rows_per_player.astype(float)
    m = np.asarray(masks, float)
    euclid = (m @ (exp_disp * rows_per)) / np.maximum(m @ rows_per, 1.0)
    card = m.mean(axis=1)
    variants = {"cardinality": card, "response": np.asarray(responses, float), "euclidean": euclid,
                "combined": (unit(card) + unit(euclid)) / 2.0}
    abl = ev.distance_ablation_table(masks, responses, variants, tr, va)
    abl.insert(0, "branch", "geo_random_donor")
    abl.insert(0, "city", CITY)
    abl.to_csv(OUT / "distance_diagnostics.csv", index=False)
    best = abl.loc[abl.groupby("distance")["val_R2"].idxmax()].sort_values("val_R2", ascending=False)
    log("distance ablation (best kernel per distance):\n" + best[["distance", "kernel", "val_R2"]].to_string(index=False))

    # surrogate family x weighting scheme
    grid = []
    for scheme in ("response", "euclidean", "combined"):
        d = variants[scheme]
        sigma = max(float(np.median(d[tr])), 1e-12)
        kernel = str(best.set_index("distance").loc[scheme, "kernel"])
        t = ev.surrogate_comparison(masks, responses, d, kernel, sigma, seed=SEED, n_permutations=3)
        grid.append(t.assign(scheme=scheme, kernel=kernel))
        log(f"  weighting {scheme}: best candidate {t[t.role == 'candidate'].nlargest(1, 'r2')['surrogate'].iloc[0]}")
    grid = pd.concat(grid, ignore_index=True)
    grid.to_csv(OUT / "surrogate_weighting_grid.csv", index=False)

    # sparsity
    med = pd.read_csv(PUB / "geo" / "global_importance.csv", dtype={"player": str}).set_index("player")["coefficient"]
    sparsity = {"random_donor": ev.sparsity_entropy_metrics(cur.loc[names].to_numpy(), signed=True),
                "median_point": ev.sparsity_entropy_metrics(med.loc[names].to_numpy(), signed=True)}
    pd.DataFrame(sparsity).T.to_csv(OUT / "sparsity.csv")

    # location constructs and outcome level
    u = pd.read_csv(PUB / "units_explanations.csv", dtype={"unit_id": str}).drop_duplicates("unit_id").set_index("unit_id")
    shap = pd.read_csv(PUB / "shap" / "treeshap_values.csv", dtype={"unit_id": str}).set_index("unit_id")["L_loc"]
    gsh = pd.read_csv(PUB / "geoshapley" / "geoshapley_values.csv", dtype={"unit_id": str}).set_index("unit_id")["geo_intrinsic"]
    ids = pd.Index(names)
    loc = u.loc[ids, "feature_b__location"]
    refs = {"Feature-B location player (signed)": loc, "|Feature-B location player|": loc.abs(),
            "TreeSHAP phi_X + phi_Y": shap.reindex(ids), "|TreeSHAP phi_X + phi_Y|": shap.reindex(ids).abs(),
            "GeoShapley phi_GEO": gsh.reindex(ids), "|GeoShapley phi_GEO|": gsh.reindex(ids).abs(),
            "observed outcome (log trips)": u.loc[ids, "target"],
            "|observed - city median|": (u.loc[ids, "target"] - u["target"].median()).abs(),
            "model prediction": u.loc[ids, "prediction"],
            "|prediction - city median|": (u.loc[ids, "prediction"] - u["prediction"].median()).abs()}
    loc_tab = pd.DataFrame([{"reference": k, "rho_random_donor": rho(cur.loc[ids], v),
                             "rho_median_point": rho(med.loc[ids], v)} for k, v in refs.items()])
    loc_tab.to_csv(OUT / "location_and_outcome_agreement.csv", index=False)
    log("agreement with location constructs and outcome level:\n" + loc_tab.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # map pair: location player vs random-donor GeoSensitivity
    tab = pd.DataFrame({"unit_id": data.unit_id.astype(str).to_numpy()})
    lv = tab["unit_id"].map(u["feature_b__location"]).to_numpy(float)
    gv = tab["unit_id"].map(cur).to_numpy(float)
    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 8.6))
        for ax, values, title, label, is_geo in (
                (axes[0], lv, "Feature-B: location player\n(signed local attribution)", "Signed feature SMILE coefficient", False),
                (axes[1], gv, "Geo branch, random donors\n(per-tract geographic sensitivity)", fs.GEO_SENS_LABEL, True)):
            norm = fs.geo_norm(values) if is_geo else fs.signed_norm(values)
            cmap = fs.GEO_SENS_CMAP if is_geo else fs.HULL_DIVERGING
            fs.draw_units(ax, CITY, tab, values, cmap, norm, edge_width=0.12)
            fs.add_basemap(ax, CITY)
            ax.set_axis_off()
            ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
            fs.hull_colorbar(fig, ax, cmap, norm, label, shrink=0.8)
        fig.suptitle("Chicago — location as a feature player vs the random-donor geo branch",
                     fontsize=14, fontweight="bold", color=fs.INK)
        fs.tight(fig)
        r_s, r_a = rho(cur.loc[ids], loc), rho(cur.loc[ids], loc.abs())
        fig.text(0.5, -0.005, textwrap.fill(fs.map_footer(
            CITY, len(tab),
            "Left: what a tract's own coordinates do to its own predicted demand. Right: how strongly the "
            f"random-donor geo branch responds there (K = 50, N = 4,000). Spearman {r_s:+.2f} signed; "
            f"{r_a:+.2f} between |location effect| and sensitivity. Not causal effects."), 120),
            ha="center", va="top", fontsize=8, color=fs.INK_MUTED)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"chi_geo_sens_vs_location_effect_random_donor.{ext}", dpi=250,
                        bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # convergence + distance figure
    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        axes[0].plot(conv["#Perturb"], conv["R2"], marker="o", color=fs.INK)
        axes[0].set_xlabel("Training coalitions")
        axes[0].set_ylabel("Validation R²")
        axes[0].set_title("Convergence (N = 4,000 pool)", fontsize=10)
        order = best.sort_values("val_R2")
        axes[1].barh(order["distance"], order["val_R2"], color=fs.vs.PINK)
        axes[1].set_xlim(max(0.0, order["val_R2"].min() - 0.05), min(1.0, order["val_R2"].max() + 0.02))
        axes[1].set_xlabel("Validation R² (best kernel)")
        axes[1].set_title("Locality distance ablation", fontsize=10)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"chi_random_donor_convergence_distance.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    summary = {"convergence": conv[["#Perturb", "R2"]].to_dict("records"),
               "distance_best": best[["distance", "kernel", "val_R2"]].to_dict("records"),
               "weighting_best_candidate": {sc: g[g.role == "candidate"].nlargest(1, "r2")[["surrogate", "r2"]].iloc[0].to_dict()
                                            for sc, g in grid.groupby("scheme")},
               "sparsity": sparsity,
               "agreement": loc_tab.to_dict("records")}
    (OUT / "extras_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    log(f"written: {OUT}")


if __name__ == "__main__":
    main()
