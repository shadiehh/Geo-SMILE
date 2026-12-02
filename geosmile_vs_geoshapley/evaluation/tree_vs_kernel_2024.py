"""How far do the paper's GeoShapley numbers move if we compute GeoShapley as Li (2024)?

`verify_2024_equivalence.py` establishes the provenance problem: the 2024 release (0.0.2.2)
ships only `GeoShapleyExplainer`, a KernelSHAP estimator over a user-supplied background
sample, and `GeoShapleyTreeExplainer` -- which every city in this project uses -- first
appears in 0.2.0.0 (2026-06-08). The package's own README says the two are "a different
value function". So "we compare against GeoShapley (Li 2024)" is currently not accurate.

This script prices the remedy, and it is the script that turns the remedy into a reportable
result: under the chosen design the 2024 kernel is the PRIMARY baseline and the tree
explainer is a documented second arm, so the agreement table below is not a diagnostic but
a finding.

It does NOT recompute the tree values: it reads the published `geoshapley_values.csv`
artefacts, so the comparison is against the exact numbers in the thesis and paper rather
than a re-run of them. The 2024 side comes from `compute_geoshapley_2024.py` -- either its
saved full-coverage output (reused when present, which makes this script free after the
overnight runs) or, with `--recompute`, a fresh subset run.

Both sides share `setup_city()` from `compute_geoshapley_2024`, so the same fitted model,
unit order, background sample and value function are used for each arm by construction.

Reported, per city:

  1. AGREEMENT PER COMPONENT. phi_GEO, each phi_j, each phi_(GEO,j), and the base value:
     Pearson, Spearman and max|diff|. This says whether the switch is cosmetic.
  2. THE MATCHED TARGET. phi_GEO + 1/2 sum_j phi_(GEO,j) -- the quantity paper 2 makes
     primary -- under both estimators.
  3. THE HEADLINE CORRELATION. r(Geo-SMILE Location Feature Effect, matched target) under
     the tree estimator (what Table 4 prints today) versus under 2024. This is the single
     number that decides whether the reframe survives the provenance fix.
  4. ADDITIVITY. base + sum phi_j + phi_GEO + sum phi_(GEO,j) against the model's
     prediction, for each estimator. For Chicago this is also where the early-stopping
     defect shows up: the tree arm is additive to a 285-tree function, the kernel arm to
     the 235-tree function `model.predict` returns.

    py -3.13 tree_vs_kernel_2024.py --city chicago
    py -3.13 tree_vs_kernel_2024.py --city seattle
    py -3.13 tree_vs_kernel_2024.py --city hull
    py -3.13 tree_vs_kernel_2024.py --city chicago --recompute --n-explain 200
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "methods"))
from compute_geoshapley_2024 import (
    OUT as COMPUTED,
    N_BACKGROUND,
    SEED,
    frame_from,
    load_2024,
    setup_city,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
LAMBDA = 0.5


def agreement(name: str, a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    d = np.abs(a - b)
    row = {"quantity": name, "n": int(a.size),
           "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
           "sd_tree": float(np.std(a, ddof=1)), "sd_kernel2024": float(np.std(b, ddof=1))}
    if np.std(a) > 0 and np.std(b) > 0:
        row["pearson_r"] = float(pearsonr(a, b)[0])
        row["spearman"] = float(spearmanr(a, b)[0])
        row["sign_agreement"] = float(np.mean(np.sign(a) == np.sign(b)))
    return row


def kernel_values(cfg: dict, city: str, idx: np.ndarray, args) -> tuple[pd.DataFrame, dict]:
    """The 2024 side: reuse the saved full-coverage run when it covers these rows."""
    saved = COMPUTED / city / "geoshapley_values.csv"
    if saved.exists() and not args.recompute:
        frame = pd.read_csv(saved, dtype={"unit_id": str})
        meta = json.loads((COMPUTED / city / "geoshapley_meta.json").read_text())
        if list(frame["unit_id"]) != [str(u) for u in cfg["unit_ids"]]:
            raise RuntimeError(f"{saved} is not in the current unit order")
        print(f"  2024 kernel: reusing {saved.name} "
              f"({len(frame):,} rows, additivity max "
              f"{meta['additivity_max_abs_error']:.2e})")
        return frame.iloc[idx].reset_index(drop=True), meta

    g2024 = load_2024()
    bg = cfg["background"][:args.n_background]
    # 2024 enumerates the full powerset unconditionally -- there is no `exact` flag to set.
    expl = g2024.GeoShapleyExplainer(cfg["predict"], bg, g=2)
    t0 = time.perf_counter()
    res = expl.explain(cfg["X_gs"].iloc[idx], n_jobs=args.n_jobs)
    secs = time.perf_counter() - t0
    print(f"  2024 kernel: computed {len(idx):,} units in {secs / 60:.1f} min "
          f"({secs / max(len(idx), 1):.2f} s/unit)")
    frame = frame_from(res, np.asarray(cfg["unit_ids"])[idx], cfg["players"])
    return frame, {"method": "kernel_2024", "recomputed": True, "seconds": secs,
                   "n_background": int(bg.shape[0]), "units": int(len(idx))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=["chicago", "seattle", "hull"])
    ap.add_argument("--n-explain", type=int, default=0, help="0 = every unit")
    ap.add_argument("--n-background", type=int, default=N_BACKGROUND)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--recompute", action="store_true",
                    help="ignore the saved full-coverage run and recompute the kernel arm")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    city = args.city
    cfg = setup_city(city)           # validates unit order against the published artefacts
    players, k = cfg["players"], len(cfg["players"])

    tree = pd.read_csv(cfg["published"] / "geoshapley_values.csv", dtype={"unit_id": str})
    gsm = cfg["geosmile"].reset_index(drop=True)

    n_all = len(cfg["X_gs"])
    rng = np.random.default_rng(SEED)
    idx = (np.arange(n_all) if args.n_explain in (0, n_all)
           else np.sort(rng.choice(n_all, min(args.n_explain, n_all), replace=False)))

    print(f"{city}: {n_all:,} units, k = {k} players + 2 coords "
          f"-> full powerset {2 ** (k + 1)} coalitions")
    print(f"  value function: {cfg['value_function']}")
    print(f"  {cfg['note']}")
    print(f"  published tree values: {len(tree):,} rows, "
          f"meta {cfg.get('published_meta')}")
    print(f"  comparing on {len(idx):,} units")

    kern, kmeta = kernel_values(cfg, city, idx, args)

    t = tree.iloc[idx].reset_index(drop=True)
    u = gsm.iloc[idx].reset_index(drop=True)
    pri = [f"primary__{p}" for p in players]
    itr = [f"geo_intera__{p}" for p in players]
    tp, ti = t[pri].to_numpy(float), t[itr].to_numpy(float)
    kp, ki = kern[pri].to_numpy(float), kern[itr].to_numpy(float)
    tg, kg = t["geo_intrinsic"].to_numpy(float), kern["geo_intrinsic"].to_numpy(float)
    tbase, kbase = float(t["base_value"].iloc[0]), float(kern["base_value"].iloc[0])

    rows = [agreement("geo_intrinsic (phi_GEO)", tg, kg)]
    rows += [agreement(f"primary__{p}", tp[:, j], kp[:, j]) for j, p in enumerate(players)]
    rows += [agreement(f"geo_intera__{p}", ti[:, j], ki[:, j])
             for j, p in enumerate(players)]

    tgt_tree = tg + LAMBDA * ti.sum(axis=1)
    tgt_k = kg + LAMBDA * ki.sum(axis=1)
    rows.append(agreement("MATCHED TARGET phi_GEO + 1/2 sum synergy", tgt_tree, tgt_k))
    rows.append(agreement("sum_j phi_(GEO,j)", ti.sum(axis=1), ki.sum(axis=1)))

    frame = pd.DataFrame(rows)
    frame.insert(0, "city", city)
    frame.to_csv(OUT / f"tree_vs_kernel2024_components_{city}.csv", index=False)

    print(f"\n{'=' * 78}\n1-2. Component agreement: published TREE vs 2024 KERNEL"
          f"\n{'=' * 78}")
    show = frame[["quantity", "pearson_r", "spearman", "sign_agreement",
                  "max_abs_diff", "sd_tree", "sd_kernel2024"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v: .4f}"))
    print(f"\n  base value: tree {tbase:.6f}   2024 kernel {kbase:.6f}   "
          f"diff {abs(tbase - kbase):.6f}")

    # 3. the headline Table 4 correlation, under each estimator
    head = []
    for response in ("feature_b__location", "geo_sensitivity"):
        y = u[response].to_numpy(float)
        for label, target in (("plain phi_GEO (tree)", tg),
                              ("plain phi_GEO (2024 kernel)", kg),
                              ("matched target (tree)", tgt_tree),
                              ("matched target (2024 kernel)", tgt_k)):
            head.append({"city": city, "geosmile": response, "target": label,
                         "pearson_r": float(pearsonr(y, target)[0]),
                         "spearman": float(spearmanr(y, target)[0])})
    hf = pd.DataFrame(head)
    hf.to_csv(OUT / f"tree_vs_kernel2024_headline_{city}.csv", index=False)
    print(f"\n{'=' * 78}\n3. The headline correlation Table 4 prints\n{'=' * 78}")
    print(hf.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    # 4. additivity -- a guard that both games were computed exactly, and for Chicago the
    #    place the early-stopping mismatch surfaces
    pred = np.asarray(cfg["predict"](cfg["X_gs"].iloc[idx].to_numpy(float)), float).ravel()
    add = []
    for label, base, P, G, I in (("tree", tbase, tp, tg, ti),
                                 ("2024 kernel", kbase, kp, kg, ki)):
        d = np.abs(base + P.sum(axis=1) + G + I.sum(axis=1) - pred)
        add.append({"city": city, "estimator": label,
                    "max_abs_additivity_error": float(d.max()),
                    "mean_abs_additivity_error": float(d.mean())})
    af = pd.DataFrame(add)
    af.to_csv(OUT / f"tree_vs_kernel2024_additivity_{city}.csv", index=False)
    print(f"\n{'=' * 78}\n4. Additivity against the model's own prediction\n{'=' * 78}")
    print(af.to_string(index=False, float_format=lambda v: f"{v: .2e}"))

    (OUT / f"tree_vs_kernel2024_meta_{city}.json").write_text(json.dumps({
        "city": city, "k_players": k, "full_powerset": 2 ** (k + 1),
        "n_explained": int(len(idx)), "n_units_total": int(n_all), "seed": SEED,
        "value_function": cfg["value_function"], "model_note": cfg["note"],
        "published_meta": cfg.get("published_meta"), "kernel_2024_meta": kmeta,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved tree_vs_kernel2024_*_{city}.csv/.json under {OUT}")


if __name__ == "__main__":
    main()
