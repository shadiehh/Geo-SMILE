"""chapter4_chicago_audit.py -- recompute every number quoted in the Chapter 4/5 Chicago
section straight from outputs/chicago/, and report any that no longer match.

    py -3.13 chapter4_chicago_audit.py

Each claim in outputs/chicago/chapter4_chicago_section.tex has one `check(...)` here,
with the tolerance set to the precision the sentence states. The Seattle equivalent is
chapter4_seattle_audit.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

B = Path(__file__).resolve().parent / "outputs" / "chicago"
u = pd.read_csv(B / "units_explanations.csv", dtype={"unit_id": str})
checks = []


def check(label, stated, actual, tol=0.0006):
    checks.append((abs(stated - actual) <= tol, label, stated, actual))


def metric(key, cat, name):
    m = pd.read_csv(B / key / "metrics.csv")
    return float(m[(m["Category"] == cat) & (m["Metric"] == name)]["Value"].iloc[0])


def eff(branch, player):
    return u[f"{branch}__{player}"]


def shares(key):
    g = pd.read_csv(B / key / "global_importance.csv")
    g["share"] = 100 * g["abs_coefficient"] / g["abs_coefficient"].sum()
    return dict(zip(g["player"], g["share"])), dict(zip(g["player"], g["abs_coefficient"]))


# --- intro
s1 = pd.read_csv(B / "stage1_predictive.csv").set_index("key").loc["xgboost"]
check("black box test R2 = 0.794", 0.794, s1["R2"])
check("black box MAE = 0.603", 0.603, s1["MAE"])
check("held-out tracts = 159", 159, s1["test_rows"])
check("tracts = 795", 795, len(u))

# --- coordinate-excluded branch
sa, ca = shares("feature_a")
for player, pct in (("TripMiles_mean", 34.9), ("pct_bachelorORhigher", 30.0),
                    ("pct_18to34", 12.7), ("pct_share", 12.5), ("log_population_den", 4.1),
                    ("pct_white", 3.1), ("job_entropy", 2.5), ("network_den", 0.2),
                    ("pct_no_vehicle", 0.01)):
    check(f"featA share {player} = {pct}%", pct, sa[player], 0.06)
check("pct_18to34 ahead of pct_share", 1.0, float(sa["pct_18to34"] > sa["pct_share"]))
check("featA top-3 shift = 0.972", 0.972, metric("feature_a", "Faithfulness (ATT)", "top_response"))
check("featA random mean = 0.415", 0.415, metric("feature_a", "Faithfulness (ATT)", "random_mean"))
check("featA bottom-3 = 0.058", 0.058, metric("feature_a", "Faithfulness (ATT)", "bottom_response"))
check("featA p = 0.019", 0.019, metric("feature_a", "Faithfulness (ATT)", "empirical_p"))
check("featA R2 = 0.988", 0.988, metric("feature_a", "Fidelity", "R2"))
check("featA weighted R2 = 0.989", 0.989, metric("feature_a", "Fidelity", "Weighted_R2"))
check("local fidelity mean = 0.960", 0.960, u["feature_a__local_r2"].mean())
check("local fidelity median = 0.968", 0.968, u["feature_a__local_r2"].median())

check("TripMiles mean |effect| = 0.46", 0.46, eff("feature_a", "TripMiles_mean").abs().mean(), 0.006)
check("bachelor mean |effect| = 0.45", 0.45, eff("feature_a", "pct_bachelorORhigher").abs().mean(), 0.006)
je = eff("feature_a", "job_entropy")
check("job_entropy positive at 28%", 28, 100 * (je > 0).mean(), 0.6)
check("job_entropy retains 81%", 81, 100 * abs(je.mean()) / je.abs().mean(), 0.6)
nv = eff("feature_a", "pct_no_vehicle")
check("no_vehicle mean |effect| = 0.131", 0.131, nv.abs().mean())
check("no_vehicle positive at 71%", 71, 100 * (nv > 0).mean(), 0.6)
order = pd.Series({p: eff("feature_a", p).abs().mean() for p in sa}).sort_values(ascending=False)
check("no_vehicle is 5th by mean |effect|", 5, list(order.index).index("pct_no_vehicle") + 1)
nd = eff("feature_a", "network_den").abs().sort_values(ascending=False)
check("network_den: 39% of mass on top 5%", 39,
      100 * nd.iloc[:int(0.05 * len(nd))].sum() / nd.sum(), 0.6)

# --- spatial gradients (map paragraph)
geom = pd.read_csv(B / "_units_latlon_tmp.csv", dtype={"unit_id": str}) \
    if (B / "_units_latlon_tmp.csv").exists() else None
if geom is None:
    import figure_style as fs
    points = fs.unit_geometry("chicago").set_index("unit_id").geometry.centroid.to_crs("EPSG:4326")
    geom = u.assign(lat=u["unit_id"].map(points.y), lon=u["unit_id"].map(points.x))
    geom["km_loop"] = np.hypot((geom["lat"] - 41.8827) * 111, (geom["lon"] + 87.6233) * 82.9)
check("TripMiles vs distance rho = -0.82", -0.82,
      spearmanr(eff("feature_a", "TripMiles_mean"), geom["km_loop"]).statistic, 0.006)
check("bachelor vs latitude rho = +0.43", 0.43,
      spearmanr(eff("feature_a", "pct_bachelorORhigher"), geom["lat"]).statistic, 0.006)
check("pct_18to34 vs latitude rho = +0.26", 0.26,
      spearmanr(eff("feature_a", "pct_18to34"), geom["lat"]).statistic, 0.006)
check("pct_white vs latitude rho = -0.49", -0.49,
      spearmanr(eff("feature_a", "pct_white"), geom["lat"]).statistic, 0.006)
check("no_vehicle vs latitude rho = -0.23", -0.23,
      spearmanr(nv, geom["lat"]).statistic, 0.006)

# --- geo branch
geo = pd.read_csv(B / "geo" / "global_importance.csv", dtype={"player": str})
geo["rank"] = np.arange(1, len(geo) + 1)
gs = u["geo_sensitivity"]
check("geo players = 795", 795, len(geo))
check("geo min = -0.012", -0.012, gs.min(), 0.0006)
check("geo max = +0.028", 0.028, gs.max(), 0.0006)
check("geo median = -0.002", -0.002, gs.median(), 0.0006)
check("geo vs distance rho = -0.13", -0.13, spearmanr(gs, geom["km_loop"]).statistic, 0.006)
se = (geom["lat"] < 41.76) & (geom["lon"] > -87.58)
check("south-east zone mean = +0.005", 0.005, gs[se].mean(), 0.0006)
check("south-east holds the top 4", 4, int(se[gs.nlargest(4).index].sum()))
check("south-east: 5 of the 20 most negative", 5, int(se[gs.nsmallest(20).index].sum()))
north = geom["lat"] > 41.90
check("north side: 12 of the top 20", 12, int(north[gs.nlargest(20).index].sum()))
check("north side has 320 tracts", 320, int(north.sum()))
central = ~north & ~(geom["lat"] < 41.76)
check("central/west: 12 of the 20 most negative", 12, int(central[gs.nsmallest(20).index].sum()))
check("geo top-20 shift = 1.344", 1.344, metric("geo", "Faithfulness (ATT)", "top_response"), 0.0006)
check("geo random mean = 0.292", 0.292, metric("geo", "Faithfulness (ATT)", "random_mean"))
check("geo CI low = 0.163", 0.163, metric("geo", "Faithfulness (ATT)", "random_ci95_low"))
check("geo CI high = 0.443", 0.443, metric("geo", "Faithfulness (ATT)", "random_ci95_high"))
check("geo bottom-20 = 0.329", 0.329, metric("geo", "Faithfulness (ATT)", "bottom_response"))
check("geo p = 0.001", 0.001, metric("geo", "Faithfulness (ATT)", "empirical_p"))
check("geo R2 = 0.929", 0.929, metric("geo", "Fidelity", "R2"))
check("geo weighted R2 = 0.929", 0.929, metric("geo", "Fidelity", "Weighted_R2"))
check("geo consistency = 0.947", 0.947, metric("geo", "Consistency (ATT)", "rank_spearman_mean"))

st = pd.read_csv(B / "stability_boundary_holdout_summary.csv").set_index("Metric")
check("hold-out = 1 tract", 1, st.loc["n_heldout", "Mean"])
check("stability geo Spearman = 0.956", 0.956, st.loc["geo_spearman", "Mean"])
check("stability geo Jaccard = 0.76", 0.76, st.loc["geo_jaccard_top20", "Mean"], 0.005)
check("re-added rank = 328", 328, st.loc["geo_added_rank", "Mean"], 0.5)
check("re-added rank SD = 265", 265, st.loc["geo_added_rank", "SD"], 0.5)
check("re-added in top-20 once in 8", 1, round(st.loc["geo_added_in_top20", "Mean"] * 8))

# the one top-20 landing, and what the run that produced it removed
_hd = pd.read_csv(B / "stability_boundary_holdout.csv").set_index(["direction", "anchor_policy"])
check("east edge hold-out removed 6.3x the median coefficient", 6.3,
      _hd.loc[("east", "edge"), "heldout_signal_vs_median"], 0.05)
check("east quiet hold-out removed 0.14x the median", 0.14,
      _hd.loc[("east", "unimportant"), "heldout_signal_vs_median"], 0.005)
check("east quiet re-added rank = 85", 85, _hd.loc[("east", "unimportant"), "geo_added_rank"])
_quiet = _hd.xs("unimportant", level="anchor_policy")
check("quiet-anchored mean re-added rank = 221", 221, _quiet["geo_added_rank"].mean(), 0.5)
check("quiet-anchored runs never enter the top-20", 0, int(_quiet["geo_added_in_top20"].sum()))

# --- coordinate-included branch
sb, cb_ = shares("feature_b")
for player, coef, pct in (("TripMiles_mean", 0.390, 31.6), ("pct_bachelorORhigher", 0.328, 26.5),
                          ("pct_share", 0.145, 11.8), ("pct_18to34", 0.137, 11.1),
                          ("location", 0.096, 7.8), ("log_population_den", 0.051, 4.1),
                          ("job_entropy", 0.042, 3.4), ("pct_white", 0.031, 2.5),
                          ("pct_no_vehicle", 0.008, 0.6), ("network_den", 0.005, 0.4)):
    check(f"table {player} |coef| = {coef}", coef, cb_[player], 0.0006)
    check(f"table {player} share = {pct}%", pct, sb[player], 0.06)
check("location ranks 5th of 10", 5,
      sorted(sb.values(), reverse=True).index(sb["location"]) + 1)
check("featB R2 = 0.968", 0.968, metric("feature_b", "Fidelity", "R2"))
check("featB weighted R2 = 0.968", 0.968, metric("feature_b", "Fidelity", "Weighted_R2"))
check("featB top-3 shift = 0.956", 0.956, metric("feature_b", "Faithfulness (ATT)", "top_response"))
check("featB random mean = 0.410", 0.410, metric("feature_b", "Faithfulness (ATT)", "random_mean"))
check("featB p = 0.018", 0.018, metric("feature_b", "Faithfulness (ATT)", "empirical_p"))

loc = eff("feature_b", "location")
check("location net = -0.195", -0.195, loc.mean())
check("location mean |.| = 0.223", 0.223, loc.abs().mean())
check("location retains 87%", 87, 100 * abs(loc.mean()) / loc.abs().mean(), 0.6)
check("15.6% of tracts positive", 15.6, 100 * (loc > 0).mean(), 0.06)
check("location min = -1.600", -1.600, loc.min())
check("location max = +0.342", 0.342, loc.max())
jeb = eff("feature_b", "job_entropy")
check("featB job_entropy net = -0.098", -0.098, jeb.mean())
check("featB job_entropy retains 93%", 93, 100 * abs(jeb.mean()) / jeb.abs().mean(), 0.6)
tm = eff("feature_b", "TripMiles_mean")
check("featB TripMiles net = -0.043", -0.043, tm.mean())
check("featB TripMiles mean |.| = 0.491", 0.491, tm.abs().mean())
check("featB TripMiles retains 9%", 9, 100 * abs(tm.mean()) / tm.abs().mean(), 0.6)
bch = eff("feature_b", "pct_bachelorORhigher")
check("featB bachelor net = +0.087", 0.087, bch.mean())
check("featB bachelor mean |.| = 0.476", 0.476, bch.abs().mean())
check("featB bachelor retains 18%", 18, 100 * abs(bch.mean()) / bch.abs().mean(), 0.6)

check("location vs geo rho = -0.77", -0.77, spearmanr(loc, gs).statistic, 0.006)
check("|location| vs geo rho = +0.75", 0.75, spearmanr(loc.abs(), gs).statistic, 0.006)
bench = pd.read_csv(B / "geoshapley" / "geoshapley_location_benchmark.csv").set_index("metric")["value"]
check("GeoShapley agreement = 0.399", 0.399, bench["GEO vs Feature-B location: Spearman"])

ranked = geo.set_index("player")
for tract, effect, rank in (("17031520600", -1.600, 1), ("17031430101", 0.342, 759)):
    row = u[u["unit_id"] == tract].iloc[0]
    check(f"tract {tract} location effect = {effect}", effect, row["feature_b__location"])
    check(f"tract {tract} geo rank = {rank}", rank, int(ranked.loc[tract, "rank"]))
check("tract 17031520600 geo = +0.028", 0.028, float(ranked.loc["17031520600", "coefficient"]), 0.0006)
check("tract 17031430101 geo = -0.007", -0.007, float(ranked.loc["17031430101", "coefficient"]), 0.0006)

bad = [c for c in checks if not c[0]]
for ok, label, stated, actual in checks:
    if not ok:
        print(f"  MISMATCH  {label:46s} stated {stated!s:>10}  actual {actual:.6g}")
print(f"\n{len(checks) - len(bad)}/{len(checks)} claims verified; {len(bad)} mismatched")

# --- Jaccard box figure (added to sec:chi-geo)
import chapter4_jaccard as _cj  # noqa: E402
_pairs = np.array(_cj.seed_pair_jaccard("chicago"))
_sb = pd.read_csv(B / "stability_boundary_holdout.csv")  # the per-run rows, not the summary
check("jaccard: geo hold-out median = 0.739", 0.739, float(np.median(_sb["geo_jaccard_top20"])), 0.005)
check("jaccard: geo seed-pair median = 0.887", 0.887, float(np.median(_pairs)), 0.005)
check("jaccard: feature top-3 = 1.000 in all runs", 1.0, float(_sb["feature_jaccard_top3"].min()))
bad = [c for c in checks if not c[0]]
print(f"(with Jaccard figure) {len(checks) - len(bad)}/{len(checks)} verified; {len(bad)} mismatched")

# --- locality distance diagnostic (sec:chi-distance)
_dd = pd.read_csv(B.parent / "distance_diagnostics.csv")
_dd = _dd[_dd["city"] == "chicago"]
for _branch, _stated in {"feature_a": {"cardinality": (0.9885, "inverse"), "response": (0.9872, "inverse"),
                "euclidean": (0.9888, "inverse"), "cosine": (0.9884, "inverse"),
                "combined": (0.9886, "inverse")},
 "geo": {"cardinality": (0.9138, "inverse"), "response": (0.9136, "inverse"),
         "euclidean": (0.9149, "rbf"), "cosine": (0.9139, "inverse"),
         "combined": (0.9134, "inverse")}}.items():
    _block = _dd[_dd["branch"] == _branch]
    _best = _block.loc[_block.groupby("distance")["val_R2"].idxmax()].set_index("distance")
    for _dist, (_r2, _kernel) in _stated.items():
        check(f"distance {_branch} {_dist} best R2", _r2, float(_best.loc[_dist, "val_R2"]), 0.00006)
        check(f"distance {_branch} {_dist} kernel", 1.0,
              float(_best.loc[_dist, "kernel"] == _kernel))
    _space = _best.drop(index="response")["val_R2"]
    check(f"distance {_branch} data-space spread", {"feature_a": 0.0004, "geo": 0.0016}[_branch],
          float(_space.max() - _space.min()), 0.00006)
    check(f"distance {_branch} cardinality gap", {"feature_a": 0.0003, "geo": 0.0011}[_branch],
          float(_space.max() - _best.loc["cardinality", "val_R2"]), 0.00006)
_widest = _dd[_dd["distance"] != "response"].groupby(["branch", "distance"])["val_R2"].agg(
    lambda s: s.max() - s.min()).max()
check("distance widest kernel spread", 0.0046, float(_widest), 0.00006)
bad = [c for c in checks if not c[0]]
print(f"(with distance diagnostic) {len(checks) - len(bad)}/{len(checks)} verified; {len(bad)} mismatched")
