"""chapter5_diagnostics_audit.py -- recompute every number quoted in the design-diagnostic
section, the cross-experiment synthesis and the chapter conclusion
(outputs/chapter5_design_diagnostics_section.tex, outputs/chapter5_conclusion_section.tex).

    py -3.13 chapter5_diagnostics_audit.py

Companion to chapter4_seattle_audit.py, chapter4_chicago_audit.py,
chapter4_benchmark_audit.py and chapter4_evaluation_audit.py.
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs"
BR = [("seattle", "feature_a"), ("seattle", "geo"), ("chicago", "feature_a"), ("chicago", "geo")]
SCHEMES = ["response", "euclidean", "cosine", "combined"]
LINEAR = ["Weighted OLS", "Weighted Ridge", "Bayesian ridge", "Linear regression",
          "Ridge (unweighted)"]
checks = []


def check(label, stated, actual, tol=0.00006):
    checks.append((abs(stated - actual) <= tol, label, stated, actual))


def csv(city, branch, name):
    return pd.read_csv(OUT / city / branch / name)


def metric(city, branch, category, name):
    m = csv(city, branch, "metrics.csv")
    hit = m[(m["Category"] == category) & (m["Metric"] == name)]["Value"]
    return float(hit.iloc[0])


# ---------------- kernel selection ----------------
KERNELS = {
    ("seattle", "feature_a"): (0.9485, 0.9466, 0.9428),
    ("seattle", "geo"): (0.9269, 0.9264, 0.9212),
    ("chicago", "feature_a"): (0.9885, 0.9871, 0.9850),
    ("chicago", "geo"): (0.9138, 0.9134, 0.9119),
}
for (city, branch), (inv, lap, rbf) in KERNELS.items():
    k = csv(city, branch, "kernel_selection.csv").set_index("kernel")["val_R2"]
    for name, stated in (("inverse", inv), ("laplace", lap), ("rbf", rbf)):
        check(f"{city}/{branch}: {name} = {stated}", stated, k[name])
    check(f"{city}/{branch}: inverse is selected", 1, int(k.idxmax() == "inverse"))
    check(f"{city}/{branch}: rbf is last", 1, int(k.idxmin() == "rbf"))
SPREAD = {("seattle", "feature_a"): 0.0057, ("seattle", "geo"): 0.0057,
          ("chicago", "feature_a"): 0.0035, ("chicago", "geo"): 0.0019}
for (city, branch), stated in SPREAD.items():
    k = csv(city, branch, "kernel_selection.csv")["val_R2"]
    check(f"{city}/{branch}: kernel spread = {stated}", stated, k.max() - k.min())

# ---------------- locality weighting ----------------
DISTANCE = {  # deployed, response, euclidean, cosine, combined
    ("seattle", "feature_a"): (0.9485, 0.9457, 0.9490, 0.9478, 0.9486),
    ("seattle", "geo"): (0.9269, 0.9219, 0.9253, 0.9264, 0.9262),
    ("chicago", "feature_a"): (0.9885, 0.9872, 0.9888, 0.9884, 0.9886),
    ("chicago", "geo"): (0.9138, 0.9136, 0.9149, 0.9139, 0.9134),
}
ALT_SPAN = {("seattle", "feature_a"): 0.0033, ("seattle", "geo"): 0.0045,
            ("chicago", "feature_a"): 0.0016, ("chicago", "geo"): 0.0016}
GAP = {  # signed: positive = the best alternative leads the deployed cell
    ("seattle", "feature_a"): 0.0005, ("seattle", "geo"): -0.0005,
    ("chicago", "feature_a"): 0.0003, ("chicago", "geo"): 0.0011,
}
inverse_cells = total_cells = 0
for (city, branch), values in DISTANCE.items():
    d = csv(city, branch, "distance_diagnostics.csv")
    best = d.sort_values("val_R2", ascending=False).groupby("distance").first()
    for name, stated in zip(["cardinality"] + SCHEMES, values):
        check(f"{city}/{branch}: {name} = {stated}", stated, best.loc[name, "val_R2"])
    alts = best.drop(index="cardinality")["val_R2"]
    check(f"{city}/{branch}: alternatives span {ALT_SPAN[(city, branch)]}",
          ALT_SPAN[(city, branch)], alts.max() - alts.min())
    check(f"{city}/{branch}: best alternative vs deployed = {GAP[(city, branch)]}",
          GAP[(city, branch)], alts.max() - best.loc["cardinality", "val_R2"])
    inverse_cells += int((best["kernel"] == "inverse").sum())
    total_cells += len(best)
check("inverse best in 19 of 20 distance cells", 19, inverse_cells)
check("20 branch x distance cells", 20, total_cells)
check("seattle geo: the deployed weighting is the best cell in its column", 1, int(
    csv("seattle", "geo", "distance_diagnostics.csv")
    .sort_values("val_R2", ascending=False).groupby("distance").first()["val_R2"].idxmax()
    == "cardinality"))
_chi_geo = csv("chicago", "geo", "distance_diagnostics.csv")
_chi_geo = _chi_geo.sort_values("val_R2", ascending=False).groupby("distance").first()
check("the one non-inverse cell is chicago geo / euclidean (rbf)", 1,
      int(_chi_geo.loc["euclidean", "kernel"] == "rbf"))

# ---------------- surrogate x weighting ----------------
GRID = {  # city: {surrogate: (deployed, response, euclidean, cosine, combined)}
    "seattle": {
        "Weighted OLS": (0.9235, 0.9233, 0.9249, 0.9238, 0.9229),
        "Weighted Ridge": (0.9241, 0.9232, 0.9249, 0.9243, 0.9237),
        "Bayesian ridge": (0.9237, 0.9233, 0.9249, 0.9239, 0.9232),
        "Linear regression": (0.9247, 0.9247, 0.9247, 0.9247, 0.9247),
        "Ridge (unweighted)": (0.9248, 0.9248, 0.9248, 0.9248, 0.9248),
        "Elastic net (weak)": (0.8843, 0.8701, 0.8750, 0.8829, 0.8848),
        "Random forest": (0.3856, 0.3663, 0.3840, 0.3898, 0.3852),
        "Hist. grad. boosting": (0.7351, 0.7165, 0.7266, 0.7345, 0.7421),
        "Kernel ridge (RBF)": (0.8311, 0.8208, 0.8234, 0.8316, 0.8376),
        "Tweedie GLM": (0.8736, 0.8453, 0.8733, 0.8606, 0.8522),
        "Poisson GLM": (0.8958, 0.8814, 0.8958, 0.8887, 0.8842),
        "Unweighted OLS": (0.9247, 0.9247, 0.9247, 0.9247, 0.9247),
        "Ridge alpha = 0": (0.9235, 0.9233, 0.9249, 0.9238, 0.9229),
        "Shallow tree": (0.1322, 0.1322, 0.1322, 0.1322, 0.1322),
    },
    "chicago": {
        "Weighted OLS": (0.9286, 0.9288, 0.9297, 0.9287, 0.9282),
        "Weighted Ridge": (0.9291, 0.9291, 0.9300, 0.9293, 0.9289),
        "Bayesian ridge": (0.9293, 0.9290, 0.9300, 0.9294, 0.9291),
        "Linear regression": (0.9293, 0.9293, 0.9293, 0.9293, 0.9293),
        "Ridge (unweighted)": (0.9295, 0.9295, 0.9295, 0.9295, 0.9295),
        "Elastic net (weak)": (0.6480, 0.6374, 0.6373, 0.6461, 0.6496),
        "Random forest": (0.1577, 0.1521, 0.1569, 0.1580, 0.1569),
        "Hist. grad. boosting": (0.3250, 0.3330, 0.3304, 0.3313, 0.3320),
        "Kernel ridge (RBF)": (0.3133, 0.3031, 0.2473, 0.3131, 0.3182),
        "Tweedie GLM": (0.9173, 0.9172, 0.9205, 0.9174, 0.9153),
        "Poisson GLM": (0.9201, 0.9200, 0.9226, 0.9201, 0.9183),
        "Unweighted OLS": (0.9293, 0.9293, 0.9293, 0.9293, 0.9293),
        "Ridge alpha = 0": (0.9286, 0.9288, 0.9297, 0.9287, 0.9282),
        "Shallow tree": (0.0687, 0.0687, 0.0687, 0.0687, 0.0687),
    },
}
for city, rows in GRID.items():
    grid = csv(city, "geo", "surrogate_weighting_grid.csv") \
        .pivot_table(index="surrogate", columns="scheme", values="r2")
    deployed = csv(city, "geo", "surrogate_comparison.csv").set_index("surrogate")["r2"]
    for surrogate, values in rows.items():
        check(f"{city} geo / {surrogate}: deployed", values[0], deployed[surrogate])
        for scheme, stated in zip(SCHEMES, values[1:]):
            check(f"{city} geo / {surrogate}: {scheme}", stated, grid.loc[surrogate, scheme])
    cand = [s for s in rows if s not in ("Unweighted OLS", "Ridge alpha = 0", "Shallow tree")]
    full = grid[SCHEMES].join(deployed.rename("deployed"))
    for column in ["deployed"] + SCHEMES:
        top5 = set(full[column].loc[cand].nlargest(5).index)
        check(f"{city} geo / {column}: the five linear rows are the top five", 1,
              int(top5 == set(LINEAR)))
    span = (full.loc[LINEAR].max(axis=1) - full.loc[LINEAR].min(axis=1)).max()
    check(f"{city} geo: weighting moves the linear family by at most "
          f"{0.0019 if city == 'seattle' else 0.0016}",
          0.0019 if city == "seattle" else 0.0016, span)
    best_cell = full.loc[cand].max().max()
    check(f"{city} geo: deployed Ridge is within 0.0009 of the grid maximum", 1,
          int(best_cell - deployed["Weighted Ridge"] <= 0.0009))
    check(f"{city} geo: grid maximum = {0.9249 if city == 'seattle' else 0.9300}",
          0.9249 if city == "seattle" else 0.9300, best_cell)
    for surrogate in ("Linear regression", "Ridge (unweighted)", "Unweighted OLS", "Shallow tree"):
        check(f"{city} geo / {surrogate}: constant across schemes (ignores the weights)", 0.0,
              float(grid.loc[surrogate, SCHEMES].max() - grid.loc[surrogate, SCHEMES].min()))
check("chicago geo: family spans 0.86 in R2", 0.86,
      GRID["chicago"]["Ridge (unweighted)"][0] - GRID["chicago"]["Shallow tree"][0], 0.005)

FEATURE_TREES = {("seattle", "Random forest"): 0.9905, ("seattle", "Hist. grad. boosting"): 0.9887,
                 ("chicago", "Random forest"): 0.9989, ("chicago", "Hist. grad. boosting"): 0.9990}
for (city, surrogate), stated in FEATURE_TREES.items():
    s = csv(city, "feature_a", "surrogate_comparison.csv").set_index("surrogate")["r2"]
    check(f"{city} feature / {surrogate} = {stated}", stated, s[surrogate])
for city, stated in (("seattle", 0.9183), ("chicago", 0.9880)):
    s = csv(city, "feature_a", "surrogate_comparison.csv").set_index("surrogate")["r2"]
    check(f"{city} feature / deployed Ridge = {stated}", stated, s["Weighted Ridge"])
for city, stated in (("seattle", 256), ("chicago", 511)):
    check(f"{city}: feature mask space = {stated}", stated,
          metric(city, "feature_a", "Setup", "distinct perturbations"))

# ---------------- perturbation budget ----------------
BUDGET = {
    ("seattle", "feature_a"): ([16, 35, 55, 74, 94, 113, 133, 153],
                               [0.8264, 0.9155, 0.9405, 0.9453, 0.9489, 0.9476, 0.9477, 0.9485], 74),
    ("chicago", "feature_a"): ([18, 59, 100, 141, 182, 223, 264, 306],
                               [0.6019, 0.9540, 0.9815, 0.9855, 0.9872, 0.9879, 0.9887, 0.9885], 141),
    ("seattle", "geo"): ([200, 514, 828, 1142, 1457, 1771, 2085, 2400],
                         [0.8552, 0.9135, 0.9199, 0.9220, 0.9244, 0.9247, 0.9262, 0.9269], 1142),
    ("chicago", "geo"): ([1590, 1705, 1821, 1937, 2052, 2168, 2284, 2400],
                         [0.8856, 0.8919, 0.8946, 0.8987, 0.9037, 0.9074, 0.9089, 0.9138], 2284),
}
LAST_STEP = {("seattle", "feature_a"): 0.0008, ("chicago", "feature_a"): -0.0001,
             ("seattle", "geo"): 0.0007, ("chicago", "geo"): 0.0049}
for (city, branch), (sizes, values, within) in BUDGET.items():
    cv = csv(city, branch, "convergence.csv")
    for n, stated_n in zip(cv["#Perturb"], sizes):
        check(f"{city}/{branch}: budget point {stated_n}", stated_n, int(n))
    for v, stated_v in zip(cv["R2"], values):
        check(f"{city}/{branch}: R2 at that point = {stated_v}", stated_v, v)
    final = cv["R2"].iloc[-1]
    check(f"{city}/{branch}: within 0.005 of final from {within}", within,
          int(cv[cv["R2"] >= final - 0.005]["#Perturb"].min()))
    check(f"{city}/{branch}: last step = {LAST_STEP[(city, branch)]}",
          LAST_STEP[(city, branch)], cv["R2"].iloc[-1] - cv["R2"].iloc[-2])
    players = metric(city, branch, "Setup", "players")
    check(f"{city}/{branch}: sweep starts at twice the player count", 2.0,
          cv["#Perturb"].iloc[0] / players, 0.01)

# ---------------- local fidelity ----------------
LOCAL = {"seattle": (16581, 0.984, 0.994, 0.981, 0.997, 0.985, 0.640),
         "chicago": (795, 0.960, 0.968, 0.943, 0.983, 0.946, 0.712)}
for city, (n, mean, median, q25, q75, share, minimum) in LOCAL.items():
    r = csv(city, "feature_a", "local_fidelity.csv")["local_r2"]
    check(f"{city}: {n} local surrogates", n, len(r))
    check(f"{city}: local mean {mean}", mean, r.mean(), 0.0006)
    check(f"{city}: local median {median}", median, r.median(), 0.0006)
    check(f"{city}: local q25 {q25}", q25, r.quantile(0.25), 0.0006)
    check(f"{city}: local q75 {q75}", q75, r.quantile(0.75), 0.0006)
    check(f"{city}: local share > 0.90 = {share}", share, (r > 0.90).mean(), 0.0006)
    check(f"{city}: local minimum {minimum}", minimum, r.min(), 0.0006)
    check(f"{city}: no unit below 0.64", 1, int(r.min() >= 0.64))
check("local IQR width, seattle = 0.016", 0.016,
      csv("seattle", "feature_a", "local_fidelity.csv")["local_r2"].quantile(0.75)
      - csv("seattle", "feature_a", "local_fidelity.csv")["local_r2"].quantile(0.25), 0.0006)
check("local IQR width, chicago = 0.040", 0.040,
      csv("chicago", "feature_a", "local_fidelity.csv")["local_r2"].quantile(0.75)
      - csv("chicago", "feature_a", "local_fidelity.csv")["local_r2"].quantile(0.25), 0.0006)

# ---------------- faithfulness ----------------
FAITH = {  # k, top, random mean, ci low, ci high, bottom, p
    ("seattle", "feature_a"): (3, 0.063, 0.031, 0.006, 0.059, 0.010, 0.023),
    ("seattle", "geo"): (20, 0.331, 0.146, 0.091, 0.205, 0.019, 0.001),
    ("chicago", "feature_a"): (3, 0.972, 0.415, 0.068, 0.956, 0.058, 0.019),
    ("chicago", "geo"): (20, 1.344, 0.292, 0.163, 0.443, 0.329, 0.001),
}
for (city, branch), (k, top, rand, lo, hi, bottom, p) in FAITH.items():
    def f(name):
        return metric(city, branch, "Faithfulness (ATT)", name)
    tag = f"{city}/{branch}"
    check(f"{tag}: k = {k}", k, f("k"))
    check(f"{tag}: top-k shift {top}", top, f("top_response"), 0.0006)
    check(f"{tag}: random mean {rand}", rand, f("random_mean"), 0.0006)
    check(f"{tag}: random CI low {lo}", lo, f("random_ci95_low"), 0.0006)
    check(f"{tag}: random CI high {hi}", hi, f("random_ci95_high"), 0.0006)
    check(f"{tag}: bottom-k shift {bottom}", bottom, f("bottom_response"), 0.0006)
    check(f"{tag}: empirical p {p}", p, f("empirical_p"), 0.0006)
    check(f"{tag}: 1,000 random sets", 1000, f("n_random"))
for city, ratio in (("seattle", 2.3), ("chicago", 4.6)):
    check(f"{city} geo: top-20 moves {ratio}x the random mean", ratio,
          metric(city, "geo", "Faithfulness (ATT)", "top_response")
          / metric(city, "geo", "Faithfulness (ATT)", "random_mean"), 0.05)
for city, share in (("seattle", 0.42), ("chicago", 0.17)):
    grid = csv(city, "geo", "surrogate_comparison.csv").set_index("surrogate")["r2"]
    check(f"{city} geo: random forest reaches {share} of the linear fidelity", share,
          grid["Random forest"] / grid["Ridge (unweighted)"], 0.005)
    f = lambda n: metric(city, "geo", "Faithfulness (ATT)", n)  # noqa: E731
    check(f"{city} geo: top-20 shift is outside the random 95% interval", 1,
          int(f("top_response") > f("random_ci95_high")))
check("chicago geo: bottom-20 exceeds the random mean", 1, int(
    metric("chicago", "geo", "Faithfulness (ATT)", "bottom_response")
    > metric("chicago", "geo", "Faithfulness (ATT)", "random_mean")))
check("faithfulness p never exceeds 0.023", 1, int(max(
    metric(c, b, "Faithfulness (ATT)", "empirical_p") for c, b in BR) <= 0.0231))

# ---------------- synthesis and conclusion ----------------
for city, branch, stated in (("seattle", "feature_a", 0.918), ("chicago", "feature_a", 0.988),
                             ("seattle", "geo", 0.924), ("chicago", "geo", 0.929)):
    check(f"{city}/{branch}: test R2 = {stated}", stated,
          metric(city, branch, "Fidelity", "R2"), 0.0006)
for city, stated in (("seattle", 100), ("chicago", 795)):
    check(f"{city}: geo players = {stated}", stated, metric(city, "geo", "Setup", "players"))
for city, players, stated in (("seattle", "feature_a", 8), ("chicago", "feature_a", 9)):
    check(f"{city}: feature players = {stated}", stated, metric(city, players, "Setup", "players"))

sea_b = pd.read_csv(OUT / "seattle" / "feature_b" / "global_importance.csv")
chi_b = pd.read_csv(OUT / "chicago" / "feature_b" / "global_importance.csv")
for frame, city, stated, rank in ((sea_b, "seattle", 69.9, 1), (chi_b, "chicago", 7.8, 5)):
    share = 100 * frame.set_index("player")["abs_coefficient"]["location"] \
        / frame["abs_coefficient"].sum()
    check(f"{city}: location share = {stated}%", stated, share, 0.05)
    order = frame.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    check(f"{city}: location ranks {rank}", rank,
          int(order.index[order["player"] == "location"][0]) + 1)

STAB = {"seattle": (43.5, 10, 101), "chicago": (221.2, 146, 795)}
for city, (rank, sd, players) in STAB.items():
    t = pd.read_csv(OUT / city / "stability_boundary_holdout.csv")
    t = t[t["anchor_policy"] == "unimportant"]
    check(f"{city}: quiet-anchor mean added rank = {rank}", rank, t["geo_added_rank"].mean(), 0.06)
    check(f"{city}: quiet-anchor rank SD = {sd}", sd, t["geo_added_rank"].std(ddof=1), 0.5)
    check(f"{city}: {players} geo players with the added one", players, t["geo_n_players"].iloc[0])
    check(f"{city}: feature ranking identical in all 4 runs", 1.0, t["feature_jaccard_top3"].min())
    check(f"{city}: none enters the top 20", 0, int(t["geo_added_in_top20"].sum()))
for city, rho, jac in (("seattle", 0.996, 0.897), ("chicago", 0.947, 0.891)):
    check(f"{city} geo: seed rank rho = {rho}", rho,
          metric(city, "geo", "Consistency (ATT)", "rank_spearman_mean"), 0.0006)
    check(f"{city} geo: seed top-20% Jaccard = {jac}", jac,
          metric(city, "geo", "Consistency (ATT)", "top_20pct_jaccard_mean"), 0.0006)

# ---------------- synthesis claims that span all six branches ----------------
SIX = [(c, b) for c in ("seattle", "chicago") for b in ("feature_a", "feature_b", "geo")]
_kernels = {(c, b): csv(c, b, "kernel_selection.csv").set_index("kernel")["val_R2"] for c, b in SIX}
check("inverse wins 5 of the 6 kernel selections", 5,
      sum(int(k.idxmax() == "inverse") for k in _kernels.values()))
check("the exception is seattle's coordinate-included branch", 1,
      int(_kernels[("seattle", "feature_b")].idxmax() == "laplace"))
check("it loses by 6e-06", 0.000006,
      _kernels[("seattle", "feature_b")]["laplace"] - _kernels[("seattle", "feature_b")]["inverse"],
      0.0000005)

_r2 = {(c, b): metric(c, b, "Fidelity", "R2") for c, b in SIX}
check("six test R2 values, lowest 0.918", 0.918, min(_r2.values()), 0.0006)
check("six test R2 values, highest 0.988", 0.988, max(_r2.values()), 0.0006)
check("six branches fitted", 6, len(_r2))
check("seattle: location lifts fidelity to 0.963", 0.963, _r2[("seattle", "feature_b")], 0.0006)
check("chicago: location lowers fidelity to 0.968", 0.968, _r2[("chicago", "feature_b")], 0.0006)

_within = {}
for c, b in SIX:
    cv = csv(c, b, "convergence.csv")
    _within[(c, b)] = int(cv[cv["R2"] >= cv["R2"].iloc[-1] - 0.005]["#Perturb"].min())
for key, stated in ((("seattle", "feature_a"), 74), (("chicago", "feature_a"), 141),
                    (("seattle", "feature_b"), 141), (("chicago", "feature_b"), 270),
                    (("seattle", "geo"), 1142), (("chicago", "geo"), 2284)):
    check(f"{key[0]}/{key[1]}: within 0.005 of final from {stated}", stated, _within[key])

# the deployed weighting against the best alternative, in all six branches
_gaps = {}
for c, b in SIX:
    deployed = _kernels[(c, b)].max()
    if b == "feature_b":   # its ablation file holds the three alternatives
        alts = csv(c, b, "distance_ablation.csv")
        best = alts.sort_values("val_R2", ascending=False)["val_R2"].iloc[0]
    else:
        grid = csv(c, b, "distance_diagnostics.csv")
        grid = grid.sort_values("val_R2", ascending=False).groupby("distance").first()
        best = grid.drop(index="cardinality")["val_R2"].max()
    _gaps[(c, b)] = best - deployed
check("deployed weighting is within 0.0012 of the best alternative in all six", 1,
      int(max(_gaps.values()) <= 0.0012))
check("the widest gap is chicago's geo branch", 0.001112, max(_gaps.values()), 0.000006)
check("deployed weighting is the best cell in two of the six", 2,
      sum(int(g < 0) for g in _gaps.values()))

_p = {(c, b): metric(c, b, "Faithfulness (ATT)", "empirical_p") for c, b in SIX}
check("no branch exceeds p = 0.036", 0.036, max(_p.values()), 0.0006)
check("the widest p is seattle's coordinate-included branch", 1,
      int(max(_p, key=_p.get) == ("seattle", "feature_b")))
check("both geo branches reach p = 0.001", 2,
      sum(int(abs(_p[(c, "geo")] - 0.001) <= 0.0006) for c in ("seattle", "chicago")))
check("top-20% set identical across seeds in all four feature branches", 4,
      sum(int(metric(c, b, "Consistency (ATT)", "top_20pct_jaccard_mean") == 1.0)
          for c in ("seattle", "chicago") for b in ("feature_a", "feature_b")))
for city, hoyer in (("seattle", 0.807), ("chicago", 0.444)):
    check(f"{city}: coordinate-included global Hoyer = {hoyer}", hoyer,
          metric(city, "feature_b", "Sparsity", "global hoyer"), 0.0006)
for city, share, rank in (("seattle", 69.9, 1), ("chicago", 7.8, 5)):
    g = csv(city, "feature_b", "global_importance.csv")
    pct = 100 * g.set_index("player")["abs_coefficient"]["location"] / g["abs_coefficient"].sum()
    check(f"{city}: location share {share}%", share, pct, 0.05)

# ------- the General Design tables these sections have to agree with -------
# (outputs/chapter5_general_design_fixes.tex; the Chicago geo column and the
#  Chicago convergence row were computed under the superseded 100-group design)
MENU = {
    ("chicago", "geo"): {
        "Weighted OLS": (0.9286, 0.9289), "Weighted Ridge": (0.9291, 0.9290),
        "Bayesian ridge": (0.9293, 0.9289), "Linear regression": (0.9293, 0.9291),
        "Ridge (unweighted)": (0.9295, 0.9291), "Elastic net (weak)": (0.6480, 0.6428),
        "Random forest": (0.1577, 0.1569), "Hist. grad. boosting": (0.3250, 0.3222),
        "Kernel ridge (RBF)": (0.3133, 0.3088), "Tweedie GLM": (0.9173, 0.9198),
        "Poisson GLM": (0.9201, 0.9221), "Unweighted OLS": (0.9293, 0.9291),
        "Ridge alpha = 0": (0.9286, 0.9289), "Shallow tree": (0.0687, 0.0691)},
    ("chicago", "feature_a"): {
        "Weighted Ridge": (0.9880, 0.9887), "Random forest": (0.9989, 0.9988),
        "Hist. grad. boosting": (0.9990, 0.9989), "Shallow tree": (0.9197, 0.9188)},
    ("seattle", "geo"): {
        "Weighted Ridge": (0.9241, 0.9221), "Random forest": (0.3856, 0.3826),
        "Hist. grad. boosting": (0.7351, 0.7237), "Shallow tree": (0.1322, 0.1349)},
    ("seattle", "feature_a"): {
        "Weighted Ridge": (0.9183, 0.9160), "Random forest": (0.9905, 0.9895),
        "Hist. grad. boosting": (0.9887, 0.9873), "Shallow tree": (0.8398, 0.8373)},
}
for (city, branch), rows in MENU.items():
    menu = csv(city, branch, "surrogate_comparison.csv").set_index("surrogate")
    for surrogate, (r2, wr2) in rows.items():
        check(f"menu {city}/{branch} {surrogate}: R2", r2, menu.loc[surrogate, "r2"])
        check(f"menu {city}/{branch} {surrogate}: weighted R2", wr2,
              menu.loc[surrogate, "weighted_r2"])
_chi = csv("chicago", "geo", "surrogate_comparison.csv").set_index("surrogate")["r2"]
_lin = ["Weighted OLS", "Weighted Ridge", "Bayesian ridge", "Linear regression",
        "Ridge (unweighted)"]
check("chicago geo: linear estimators group at 0.929-0.930", 1,
      int(_lin and 0.9285 <= _chi[_lin].min() and _chi[_lin].max() <= 0.9305))
check("chicago geo: the deployed menu value matches the fidelity table",
      metric("chicago", "geo", "Fidelity", "R2"), _chi["Weighted Ridge"])
check("seattle geo: the deployed menu value matches the fidelity table",
      metric("seattle", "geo", "Fidelity", "R2"),
      csv("seattle", "geo", "surrogate_comparison.csv")
      .set_index("surrogate")["r2"]["Weighted Ridge"])
_cv = csv("chicago", "geo", "convergence.csv")
check("chicago geo convergence starts at 1,590 coalitions", 1590, int(_cv["#Perturb"].iloc[0]))
check("chicago geo convergence ends at 0.9138", 0.9138, _cv["R2"].iloc[-1], 0.0006)

bad = [c for c in checks if not c[0]]
for ok, label, stated, actual in checks:
    if not ok:
        print(f"  MISMATCH  {label}: section says {stated}, runs give {actual}")
print(f"{len(checks) - len(bad)}/{len(checks)} claims verified; {len(bad)} mismatched")
