"""chapter4_evaluation_audit.py -- recompute every number quoted in the attribution-quality
section (outputs/chapter4_evaluation_section.tex) from the run outputs, and report mismatches.

    py -3.13 chapter4_evaluation_audit.py

The section reports the feature and geo branches only (the coordinate-included branch has its
own section) and, for stability, only the quiet-anchor runs, so this audit checks that scope.

Companion to chapter4_seattle_audit.py, chapter4_chicago_audit.py and
chapter4_benchmark_audit.py.
"""
import itertools
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent / "outputs"
POLICY = "unimportant"   # the quiet-anchor runs, the ones the section reports
checks = []


def check(label, stated, actual, tol=0.0006):
    checks.append((abs(stated - actual) <= tol, label, stated, actual))


def metric(city, branch, category, name):
    m = pd.read_csv(OUT / city / branch / "metrics.csv")
    hit = m[(m["Category"] == category) & (m["Metric"] == name)]["Value"]
    return float(hit.iloc[0])


def holdout(city):
    t = pd.read_csv(OUT / city / "stability_boundary_holdout.csv")
    t = t[t["anchor_policy"] == POLICY]
    return t.set_index("direction")


# ---------------- setup ----------------
for city, n_geo, n_feat, distinct in (("seattle", 100, 8, 256), ("chicago", 795, 9, 511)):
    check(f"{city}: geo players", n_geo, metric(city, "geo", "Setup", "players"))
    check(f"{city}: feature players", n_feat, metric(city, "feature_a", "Setup", "players"))
    check(f"{city}: distinct feature masks", distinct,
          metric(city, "feature_a", "Setup", "distinct perturbations"))
    check(f"{city}: 4,000 distinct geo masks", 4000,
          metric(city, "geo", "Setup", "distinct perturbations"))
    for branch in ("feature_a", "geo"):
        # the pool file holds the distinct masks the 4,000 draws produced
        check(f"{city}/{branch}: pool = its distinct masks",
              metric(city, branch, "Setup", "distinct perturbations"),
              pd.read_csv(OUT / city / branch / "perturbation_pool.csv").shape[0])
check("seattle n = 16,581", 16581,
      len(pd.read_csv(OUT / "seattle" / "units_explanations.csv", usecols=["unit_id"])))
check("chicago n = 795 tracts", 795,
      len(pd.read_csv(OUT / "chicago" / "units_explanations.csv", usecols=["unit_id"])))

# ---------------- fidelity table ----------------
FIDELITY = {
    ("seattle", "feature_a"): (0.918, 0.916, 0.0035, 0.0043, 0.994),
    ("seattle", "geo"): (0.924, 0.922, 0.0098, 0.0144, None),
    ("chicago", "feature_a"): (0.988, 0.989, 0.0251, 0.0303, 0.968),
    ("chicago", "geo"): (0.929, 0.929, 0.0090, 0.0118, None),
}
for (city, branch), (r2, wr2, wmae, wrmse, local) in FIDELITY.items():
    tag = f"{city}/{branch}"
    check(f"{tag}: R2 = {r2}", r2, metric(city, branch, "Fidelity", "R2"))
    check(f"{tag}: weighted R2 = {wr2}", wr2, metric(city, branch, "Fidelity", "Weighted_R2"))
    check(f"{tag}: WMAE = {wmae}", wmae, metric(city, branch, "Fidelity", "WMAE"), 0.00006)
    check(f"{tag}: WRMSE = {wrmse}", wrmse, metric(city, branch, "Fidelity", "WRMSE"), 0.00006)
    if local is not None:
        check(f"{tag}: local median R2 = {local}", local,
              metric(city, branch, "Local fidelity", "median R2"))
        check(f"{tag}: every unit R2 > 0.5", 1.0,
              metric(city, branch, "Local fidelity", "share R2 > 0.5"))
        check(f"{tag}: no constant-response unit", 0,
              metric(city, branch, "Local fidelity", "units with constant response"))

_r2 = [metric(c, b, "Fidelity", "R2") for c, b in FIDELITY]
_w = [metric(c, b, "Fidelity", "Weighted_R2") for c, b in FIDELITY]
check("all four surrogates exceed R2 = 0.91", 1, int(min(_r2) > 0.91))
check("weighted and unweighted agree to within 0.003", 1,
      int(max(abs(a - b) for a, b in zip(_r2, _w)) <= 0.003))
check("seattle's weaker branch is the feature one", 1,
      int(metric("seattle", "feature_a", "Fidelity", "R2") < metric("seattle", "geo", "Fidelity", "R2")))
check("chicago's weaker branch is the geo one", 1,
      int(metric("chicago", "geo", "Fidelity", "R2") < metric("chicago", "feature_a", "Fidelity", "R2")))
check("the geo branch fits no local surrogates", 0, sum(
    (pd.read_csv(OUT / c / "geo" / "metrics.csv")["Category"] == "Local fidelity").sum()
    for c in ("seattle", "chicago")))

# ---------------- stability table (quiet anchor only) ----------------
STABILITY = {  # city, direction: removed x median, feat J@3, feat rho, geo J@20, geo rho, rank
    ("seattle", "north"): (0.01, 1.000, 1.000, 0.905, 0.996, 56),
    ("seattle", "south"): (0.54, 1.000, 1.000, 0.905, 0.997, 34),
    ("seattle", "east"): (0.07, 1.000, 1.000, 0.739, 0.996, 47),
    ("seattle", "west"): (0.07, 1.000, 1.000, 0.905, 0.997, 37),
    ("chicago", "north"): (0.06, 1.000, 1.000, 0.818, 0.925, 419),
    ("chicago", "south"): (0.01, 1.000, 1.000, 0.739, 0.949, 142),
    ("chicago", "east"): (0.14, 1.000, 1.000, 0.739, 0.967, 85),
    ("chicago", "west"): (0.11, 1.000, 1.000, 0.818, 0.972, 239),
}
tables = {city: holdout(city) for city in ("seattle", "chicago")}
for (city, direction), row in STABILITY.items():
    removed, fj, frho, gj, grho, rank = row
    r = tables[city].loc[direction]
    tag = f"{city} {direction}"
    check(f"{tag}: removed {removed}x median", removed, r["heldout_signal_vs_median"], 0.005)
    check(f"{tag}: feature J@3 {fj}", fj, r["feature_jaccard_top3"])
    check(f"{tag}: feature rho {frho}", frho, r["feature_spearman"])
    check(f"{tag}: geo J@20 {gj}", gj, r["geo_jaccard_top20"])
    check(f"{tag}: geo rho {grho}", grho, r["geo_spearman"])
    check(f"{tag}: added rank {rank}", rank, r["geo_added_rank"])
    check(f"{tag}: prediction control 1.000", 1.0, r["prediction_spearman_control"])

MEANS = {  # city: removed, geo J@20, geo rho, added rank, rank SD, held out, players
    "seattle": (0.17, 0.863, 0.997, 43.5, 10, 166, 101),
    "chicago": (0.08, 0.779, 0.953, 221.2, 146, 1, 795),
}
for city, (removed, gj, grho, rank, sd, held, players) in MEANS.items():
    t = tables[city]
    check(f"{city} mean: removed {removed}x", removed, t["heldout_signal_vs_median"].mean(), 0.005)
    check(f"{city} mean: geo J@20 {gj}", gj, t["geo_jaccard_top20"].mean())
    check(f"{city} mean: geo rho {grho}", grho, t["geo_spearman"].mean())
    check(f"{city} mean: added rank {rank}", rank, t["geo_added_rank"].mean(), 0.06)
    check(f"{city}: added rank SD = {sd}", sd, t["geo_added_rank"].std(ddof=1), 0.5)
    check(f"{city}: {held} units held out", held, t["n_heldout"].iloc[0])
    check(f"{city}: {players} geo players with the added one", players, t["geo_n_players"].iloc[0])

_all = pd.concat(tables.values())
check("8 quiet-anchor runs in total", 8, len(_all))
check("feature J@3 = 1.000 in all 8", 1.0, _all["feature_jaccard_top3"].min())
check("feature rho = 1.000 in all 8", 1.0, _all["feature_spearman"].min())
check("prediction control = 1.000 in all 8", 1.0, _all["prediction_spearman_control"].min())
check("no run lands in the top 20", 0, int(_all["geo_added_in_top20"].sum()))
check("added coefficient negative in 3 of the 8 runs", 3,
      int((_all["geo_added_coefficient"] < 0).sum()))
check("every run removes at most 0.54x the median", 0.54,
      _all["heldout_signal_vs_median"].max(), 0.005)
check("every run removes at least 0.01x the median", 0.01,
      _all["heldout_signal_vs_median"].min(), 0.005)

# ---------------- consistency table ----------------
CONSISTENCY = {
    ("seattle", "feature_a"): (2.8e-4, 4.0e-4, 1.000, 1.000),
    ("seattle", "geo"): (9.8e-4, 2.2e-3, 0.996, 0.897),
    ("chicago", "feature_a"): (1.5e-3, 2.4e-3, 0.990, 1.000),
    ("chicago", "geo"): (7.5e-4, 1.6e-3, 0.947, 0.891),
}
for (city, branch), (sd_mean, sd_max, rho, jac) in CONSISTENCY.items():
    tag = f"{city}/{branch}"
    check(f"{tag}: SD mean", sd_mean, metric(city, branch, "Consistency (ATT)", "sd_mean"), 0.06e-3)
    check(f"{tag}: SD max", sd_max, metric(city, branch, "Consistency (ATT)", "sd_max"), 0.06e-3)
    check(f"{tag}: rank rho", rho, metric(city, branch, "Consistency (ATT)", "rank_spearman_mean"))
    check(f"{tag}: top-20% Jaccard", jac,
          metric(city, branch, "Consistency (ATT)", "top_20pct_jaccard_mean"))
check("both feature branches keep an identical top 20%", 2,
      sum(metric(c, "feature_a", "Consistency (ATT)", "top_20pct_jaccard_mean") == 1.0
          for c in ("seattle", "chicago")))

LOCAL = {"seattle": (0.956, 0.987), "chicago": (0.994, 0.983)}
for city, (rho, jac) in LOCAL.items():
    check(f"{city}: local rank agreement", rho,
          metric(city, "feature_a", "Consistency (local effects)", "Rank Spearman Mean"))
    check(f"{city}: local top-20% overlap", jac,
          metric(city, "feature_a", "Consistency (local effects)", "Top-20% Jaccard Mean"))

for city, weakest, rank20 in (("seattle", 0.994, 0.019), ("chicago", 0.944, 0.014)):
    runs = pd.read_csv(OUT / city / "geo" / "consistency_runs.csv")
    runs = runs.drop(columns=[c for c in ("seed",) if c in runs.columns])
    pairs = [spearmanr(runs.iloc[i], runs.iloc[j]).correlation
             for i, j in itertools.combinations(range(len(runs)), 2)]
    check(f"{city}: weakest seed pair rho = {weakest}", weakest, min(pairs))
    check(f"{city}: 5 seeded runs", 5, len(runs))
    g = pd.read_csv(OUT / city / "geo" / "global_importance.csv")
    coef20 = float(g.sort_values("coefficient", ascending=False)["coefficient"].iloc[19])
    check(f"{city}: coefficient at rank 20 = {rank20}", rank20, coef20, 0.0006)
    check(f"{city}: geo SD max is about a tenth of it", 0.1,
          metric(city, "geo", "Consistency (ATT)", "sd_max") / coef20, 0.02)

# ---------------- coefficients quoted in the prose ----------------
sea = pd.read_csv(OUT / "seattle" / "feature_a" / "global_importance.csv").set_index("player")
check("seattle: grade coefficient = -0.028", -0.028, sea.loc["grade", "coefficient"])
check("seattle: sqft_living coefficient = -0.018", -0.018, sea.loc["sqft_living", "coefficient"])
chi = pd.read_csv(OUT / "chicago" / "feature_a" / "global_importance.csv").set_index("player")
check("chicago: TripMiles_mean coefficient = -0.388", -0.388, chi.loc["TripMiles_mean", "coefficient"])
check("chicago: pct_bachelorORhigher coefficient = -0.334", -0.334,
      chi.loc["pct_bachelorORhigher", "coefficient"])

bad = [c for c in checks if not c[0]]
for ok, label, stated, actual in checks:
    if not ok:
        print(f"  MISMATCH  {label}: section says {stated}, runs give {actual}")
print(f"{len(checks) - len(bad)}/{len(checks)} claims verified; {len(bad)} mismatched")
