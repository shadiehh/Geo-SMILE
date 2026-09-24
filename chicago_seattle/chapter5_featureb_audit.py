"""chapter5_featureb_audit.py -- recompute every number quoted in the coordinate-included
branch section (outputs/chapter5_featureb_section.tex) from the run outputs.

    py -3.13 chapter5_featureb_audit.py

Companion to chapter4_evaluation_audit.py and chapter5_diagnostics_audit.py.
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs"
checks = []


def check(label, stated, actual, tol=0.0006):
    checks.append((abs(stated - actual) <= tol, label, stated, actual))


def csv(city, branch, name):
    return pd.read_csv(OUT / city / branch / name)


def metric(city, branch, category, name):
    m = csv(city, branch, "metrics.csv")
    hit = m[(m["Category"] == category) & (m["Metric"] == name)]["Value"]
    return float(hit.iloc[0])


# ---------------- setup ----------------
SETUP = {"seattle": (9, 511, "laplace", 0.9644), "chicago": (10, 1007, "inverse", 0.9748)}
for city, (players, masks, kernel, val) in SETUP.items():
    check(f"{city}: {players} players with location", players,
          metric(city, "feature_b", "Setup", "players"))
    check(f"{city}: {masks} distinct masks", masks,
          metric(city, "feature_b", "Setup", "distinct perturbations"))
    k = csv(city, "feature_b", "kernel_selection.csv").set_index("kernel")["val_R2"]
    check(f"{city}: {kernel} is selected", 1, int(k.idxmax() == kernel))
    check(f"{city}: selected kernel validation R2 = {val}", val, k.max())
check("seattle: laplace beats inverse by 6e-06", 0.000006,
      csv("seattle", "feature_b", "kernel_selection.csv").set_index("kernel")["val_R2"]
      .pipe(lambda s: s["laplace"] - s["inverse"]), 0.0000005)
check("seattle: the two leading kernels are laplace then inverse", 1, int(
    list(csv("seattle", "feature_b", "kernel_selection.csv")
         .sort_values("val_R2", ascending=False)["kernel"])[:2] == ["laplace", "inverse"]))
check("seattle: laplace validation R2 = 0.964371", 0.964371,
      csv("seattle", "feature_b", "kernel_selection.csv").set_index("kernel")["val_R2"]["laplace"],
      0.0000006)
check("seattle: inverse validation R2 = 0.964364", 0.964364,
      csv("seattle", "feature_b", "kernel_selection.csv").set_index("kernel")["val_R2"]["inverse"],
      0.0000006)
check("chicago: inverse wins there", 1, int(
    csv("chicago", "feature_b", "kernel_selection.csv").set_index("kernel")["val_R2"].idxmax()
    == "inverse"))

ALT = {"seattle": (0.9642, 0.0002), "chicago": (0.9751, 0.0003)}
for city, (best_alt, move) in ALT.items():
    d = csv(city, "feature_b", "distance_ablation.csv")
    top = d.sort_values("val_R2", ascending=False).groupby("distance").first()["val_R2"]
    deployed = csv(city, "feature_b", "kernel_selection.csv")["val_R2"].max()
    check(f"{city}: best alternative weighting = {best_alt}", best_alt, top.max())
    check(f"{city}: alternatives move validation R2 by {move}", move,
          abs(top.max() - deployed), 0.00006)

# ---------------- fidelity ----------------
FIDELITY = {"seattle": (0.963, 0.963, 0.0101, 0.0121, 0.918),
            "chicago": (0.968, 0.968, 0.0379, 0.0506, 0.988)}
for city, (r2, wr2, wmae, wrmse, excluded) in FIDELITY.items():
    check(f"{city}: test R2 = {r2}", r2, metric(city, "feature_b", "Fidelity", "R2"))
    check(f"{city}: weighted R2 = {wr2}", wr2, metric(city, "feature_b", "Fidelity", "Weighted_R2"))
    check(f"{city}: WMAE = {wmae}", wmae, metric(city, "feature_b", "Fidelity", "WMAE"), 0.00006)
    check(f"{city}: WRMSE = {wrmse}", wrmse, metric(city, "feature_b", "Fidelity", "WRMSE"), 0.00006)
    check(f"{city}: coordinate-excluded test R2 = {excluded}", excluded,
          metric(city, "feature_a", "Fidelity", "R2"))
check("seattle: location lifts fidelity", 1, int(
    metric("seattle", "feature_b", "Fidelity", "R2") > metric("seattle", "feature_a", "Fidelity", "R2")))
check("chicago: location lowers fidelity", 1, int(
    metric("chicago", "feature_b", "Fidelity", "R2") < metric("chicago", "feature_a", "Fidelity", "R2")))
_all_six = [metric(c, b, "Fidelity", "R2") for c in ("seattle", "chicago")
            for b in ("feature_a", "feature_b", "geo")]
check("chicago feature-B is the second-highest of the six surrogates", 2,
      sorted(_all_six, reverse=True).index(metric("chicago", "feature_b", "Fidelity", "R2")) + 1)

# ---------------- local fidelity ----------------
LOCAL = {"seattle": (0.992, 0.997, 0.796), "chicago": (0.960, 0.921, 0.777)}
for city, (median, share, minimum) in LOCAL.items():
    r = csv(city, "feature_b", "local_fidelity.csv")["local_r2"]
    check(f"{city}: local median R2 = {median}", median, r.median())
    check(f"{city}: local share above 0.90 = {share}", share, (r > 0.90).mean())
    check(f"{city}: local minimum = {minimum}", minimum, r.min())
    check(f"{city}: no unit below 0.77", 1, int(r.min() >= 0.77))
    check(f"{city}: no constant-response unit", 0,
          metric(city, "feature_b", "Local fidelity", "units with constant response"))

# ---------------- faithfulness ----------------
FAITH = {"seattle": (0.171, 0.069, 0.006, 0.171, 0.036, 2.5),
         "chicago": (0.956, 0.410, 0.078, 0.886, 0.018, 2.3)}
for city, (top, rand, lo, hi, p, ratio) in FAITH.items():
    def f(name):
        return metric(city, "feature_b", "Faithfulness (ATT)", name)
    check(f"{city}: top-3 shift = {top}", top, f("top_response"))
    check(f"{city}: random mean = {rand}", rand, f("random_mean"))
    check(f"{city}: random CI low = {lo}", lo, f("random_ci95_low"))
    check(f"{city}: random CI high = {hi}", hi, f("random_ci95_high"))
    check(f"{city}: empirical p = {p}", p, f("empirical_p"))
    check(f"{city}: top-3 moves {ratio}x the random mean", ratio,
          f("top_response") / f("random_mean"), 0.05)
    check(f"{city}: k = 3", 3, f("k"))
check("seattle: the random 95% upper bound equals the top-3 shift", 0.0,
      metric("seattle", "feature_b", "Faithfulness (ATT)", "random_ci95_high")
      - metric("seattle", "feature_b", "Faithfulness (ATT)", "top_response"), 1e-12)
_ps = [metric(c, b, "Faithfulness (ATT)", "empirical_p") for c in ("seattle", "chicago")
       for b in ("feature_a", "feature_b", "geo")]
check("seattle feature-B carries the widest p in the chapter", 1,
      int(metric("seattle", "feature_b", "Faithfulness (ATT)", "empirical_p") == max(_ps)))
for city in ("seattle", "chicago"):
    check(f"{city} geo: p = 0.001 by contrast", 0.001,
          metric(city, "geo", "Faithfulness (ATT)", "empirical_p"), 0.0006)

# ---------------- consistency ----------------
CONS = {"seattle": (5.2e-4, 8.1e-4, 0.968, 1.000, 0.954, 0.989),
        "chicago": (1.7e-3, 2.8e-3, 0.988, 1.000, 0.996, 0.983)}
for city, (sd_mean, sd_max, rho, jac, local_rho, local_jac) in CONS.items():
    check(f"{city}: SD mean", sd_mean, metric(city, "feature_b", "Consistency (ATT)", "sd_mean"),
          0.06e-3)
    check(f"{city}: SD max", sd_max, metric(city, "feature_b", "Consistency (ATT)", "sd_max"),
          0.06e-3)
    check(f"{city}: rank rho", rho,
          metric(city, "feature_b", "Consistency (ATT)", "rank_spearman_mean"))
    check(f"{city}: top-20% Jaccard", jac,
          metric(city, "feature_b", "Consistency (ATT)", "top_20pct_jaccard_mean"))
    check(f"{city}: local rank rho", local_rho,
          metric(city, "feature_b", "Consistency (local effects)", "Rank Spearman Mean"))
    check(f"{city}: local Jaccard", local_jac,
          metric(city, "feature_b", "Consistency (local effects)", "Top-20% Jaccard Mean"))

# ---------------- sparsity, budget, substantive ----------------
SPARSITY = {"seattle": (0.807, 0.612), "chicago": (0.444, 0.291)}
for city, (glob, local) in SPARSITY.items():
    check(f"{city}: global Hoyer = {glob}", glob, metric(city, "feature_b", "Sparsity", "global hoyer"))
    check(f"{city}: mean-local Hoyer = {local}", local,
          metric(city, "feature_b", "Sparsity", "mean-local hoyer"))

BUDGET = {"seattle": (141, 306), "chicago": (270, 604)}
for city, (within, total) in BUDGET.items():
    cv = csv(city, "feature_b", "convergence.csv")
    final = cv["R2"].iloc[-1]
    check(f"{city}: within 0.005 of final from {within} coalitions", within,
          int(cv[cv["R2"] >= final - 0.005]["#Perturb"].min()))
    check(f"{city}: {total} training coalitions in total", total, int(cv["#Perturb"].iloc[-1]))
    check(f"{city}: the sweep starts at twice the player count", 2.0,
          cv["#Perturb"].iloc[0] / metric(city, "feature_b", "Setup", "players"), 0.01)

SHARE = {"seattle": (69.9, 1, 9), "chicago": (7.8, 5, 10)}
for city, (share, rank, n) in SHARE.items():
    g = csv(city, "feature_b", "global_importance.csv")
    pct = 100 * g.set_index("player")["abs_coefficient"]["location"] / g["abs_coefficient"].sum()
    check(f"{city}: location share = {share}%", share, pct, 0.05)
    order = g.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    check(f"{city}: location ranks {rank} of {n}", rank,
          int(order.index[order["player"] == "location"][0]) + 1)
    check(f"{city}: {n} players in the ranking", n, len(order))
for city, coef in (("seattle", -0.112), ("chicago", -0.390)):
    g = csv(city, "feature_b", "global_importance.csv").set_index("player")["coefficient"]
    leader = g.abs().idxmax() if city == "seattle" else g.abs().idxmax()
    check(f"{city}: leading coefficient = {coef}", coef, g[leader], 0.0006)

bad = [c for c in checks if not c[0]]
for ok, label, stated, actual in checks:
    if not ok:
        print(f"  MISMATCH  {label}: section says {stated}, runs give {actual}")
print(f"{len(checks) - len(bad)}/{len(checks)} claims verified; {len(bad)} mismatched")
