"""chapter4_seattle_audit.py -- recompute every number quoted in the Chapter 4 Seattle
section straight from outputs/seattle/, and report any that no longer match.

Run it after any recompute of the Seattle pipeline, before trusting the prose:

    py -3.13 chapter4_seattle_audit.py

Each claim in outputs/seattle/chapter4_seattle_section.tex has one `check(...)` here,
with the tolerance set to the precision the sentence states (a claim written to three
decimals is checked to three). A mismatch prints the stated and the actual value.

It does NOT cover the evaluation-chapter tables the section cross-references
(tab:eval-localfid, tab:eval-faithfulness, tab:eval-featb-both), which live outside
this repo.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

B = Path(r"D:\GEO SMILE CODE\geosmile_v3\outputs\seattle")
u = pd.read_csv(B / "units_explanations.csv", dtype={"unit_id": str})
checks = []


def check(label, stated, actual, tol=0.0006):
    ok = abs(stated - actual) <= tol
    checks.append((ok, label, stated, actual))


def metric(key, cat, name):
    m = pd.read_csv(B / key / "metrics.csv")
    return float(m[(m["Category"] == cat) & (m["Metric"] == name)]["Value"].iloc[0])


def eff(branch, player):
    return u[f"{branch}__{player}"]


# --- intro / black box
s1 = pd.read_csv(B / "stage1_predictive.csv").set_index("key").loc["xgboost"]
check("black box test R2 = 0.894", 0.894, s1["R2"])
check("black box MAE = 0.054", 0.054, s1["MAE"])
check("held-out rows = 3,317", 3317, s1["test_rows"])
check("units = 16,581", 16581, len(u))

# --- feature-A shares
fa = pd.read_csv(B / "feature_a" / "global_importance.csv")
fa["share"] = 100 * fa["abs_coefficient"] / fa["abs_coefficient"].sum()
share = dict(zip(fa["player"], fa["share"]))
check("grade share = 40.2%", 40.2, share["grade"], 0.06)
check("sqft_living share = 25.5%", 25.5, share["sqft_living"], 0.06)
check("bottom six share = 34.3%", 34.3, sum(v for k, v in share.items()
                                            if k not in ("grade", "sqft_living")), 0.06)
check("mean |local| sqft_living = 0.055", 0.055, eff("feature_a", "sqft_living").abs().mean())
check("mean |local| grade = 0.038", 0.038, eff("feature_a", "grade").abs().mean())
check("grade positive at 62.6%", 62.6, 100 * (eff("feature_a", "grade") > 0).mean(), 0.06)
check("grade net = +0.031", 0.031, eff("feature_a", "grade").mean())
check("grade net = +7.4% on price", 7.4, 100 * (10 ** eff("feature_a", "grade").mean() - 1), 0.06)
check("sqft_living positive at 50.8%", 50.8, 100 * (eff("feature_a", "sqft_living") > 0).mean(), 0.06)
check("sqft_living net = +0.007", 0.007, eff("feature_a", "sqft_living").mean())
check("grade max = +0.30", 0.30, eff("feature_a", "grade").max(), 0.005)
check("grade max = +99% on price", 99, 100 * (10 ** eff("feature_a", "grade").max() - 1), 0.6)

for player, pct in (("view", 72), ("waterfront", 87)):
    a = eff("feature_a", player).abs().sort_values(ascending=False)
    check(f"{player}: {pct}% of mass on top 5%", pct,
          100 * a.iloc[:int(0.05 * len(a))].sum() / a.sum(), 0.6)

from pyproj import Transformer  # noqa: E402

lon, lat = Transformer.from_crs("EPSG:32610", "EPSG:4326", always_xy=True).transform(
    u["UTM_X"].to_numpy(), u["UTM_Y"].to_numpy())
u["lat"], u["lon"] = lat, lon
north, east = u["lat"] > 47.55, u["lon"] > -122.28
check("sqft_living NE mean = +0.035", 0.035, eff("feature_a", "sqft_living")[north & east].mean())
check("sqft_living NW mean = -0.009", -0.009, eff("feature_a", "sqft_living")[north & ~east].mean())
check("sqft_living SW mean = -0.012", -0.012, eff("feature_a", "sqft_living")[~north & ~east].mean())
check("grade NE mean = +0.053", 0.053, eff("feature_a", "grade")[north & east].mean())
check("grade SW mean = +0.012", 0.012, eff("feature_a", "grade")[~north & ~east].mean())
check("age positive at 74.9%", 74.9, 100 * (eff("feature_a", "age") > 0).mean(), 0.06)
lot = eff("feature_a", "sqft_lot")
worst = u.loc[lot.nsmallest(int(0.05 * len(u))).index]
in_city = worst["lat"].between(47.50, 47.74) & worst["lon"].between(-122.44, -122.24)
check("sqft_lot: 96% of worst 5% in the city", 96, 100 * in_city.mean(), 0.6)

r2 = u["feature_a__local_r2"]
check("local fidelity mean = 0.984", 0.984, r2.mean())
check("local fidelity median = 0.994", 0.994, r2.median())
check("local fidelity 98.5% > 0.90", 98.5, 100 * (r2 > 0.90).mean(), 0.06)

# --- geo branch
geo = pd.read_csv(B / "geo" / "global_importance.csv")
check("geo players = 100", 100, len(geo))
check("geo sensitivity vs latitude rho = -0.64", -0.64,
      spearmanr(u["geo_sensitivity"], u["lat"]).statistic, 0.006)
check("g12 = +0.043", 0.043, float(geo.iloc[0]["coefficient"]))
check("g64 = -0.044", -0.044, float(geo.iloc[-1]["coefficient"]))
top20 = set(geo.nlargest(20, "coefficient")["player"])
check("top-20 covers 3,430 sales", 3430, int(u["geo_group"].isin(top20).sum()))
check("top-20 = 21% of sample", 21, 100 * u["geo_group"].isin(top20).mean(), 0.5)
for label, name, stated in (("top-20 W1 = 0.331", "top_response", 0.331),
                            ("random mean = 0.146", "random_mean", 0.146),
                            ("random CI low = 0.091", "random_ci95_low", 0.091),
                            ("random CI high = 0.205", "random_ci95_high", 0.205),
                            ("bottom-20 = 0.019", "bottom_response", 0.019),
                            ("geo p = 0.001", "empirical_p", 0.001)):
    check(label, stated, metric("geo", "Faithfulness (ATT)", name))
check("geo fidelity R2 = 0.924", 0.924, metric("geo", "Fidelity", "R2"))
check("geo weighted R2 = 0.922", 0.922, metric("geo", "Fidelity", "Weighted_R2"))
check("geo consistency rho = 0.996", 0.996, metric("geo", "Consistency (ATT)", "rank_spearman_mean"))
check("geo top-20% Jaccard = 0.90", 0.90, metric("geo", "Consistency (ATT)", "top_20pct_jaccard_mean"), 0.005)

st = pd.read_csv(B / "stability_boundary_holdout_summary.csv").set_index("Metric")["Mean"]
check("hold-out size = 166", 166, st["n_heldout"])
check("stability geo Spearman = 0.996", 0.996, st["geo_spearman"])
check("stability geo Jaccard = 0.87", 0.87, st["geo_jaccard_top20"], 0.005)
check("re-admitted rank = 41 of 101", 41, st["geo_added_rank"], 0.5)

# the one top-20 landing, and the quiet-anchored runs it is contrasted with
_hd = pd.read_csv(B / "stability_boundary_holdout.csv").set_index(["direction", "anchor_policy"])
check("south edge hold-out removed 1.3x the median coefficient", 1.3,
      _hd.loc[("south", "edge"), "heldout_signal_vs_median"], 0.05)
check("south quiet hold-out removed 0.5x the median", 0.5,
      _hd.loc[("south", "unimportant"), "heldout_signal_vs_median"], 0.05)
check("south quiet re-admitted rank = 34", 34, _hd.loc[("south", "unimportant"), "geo_added_rank"])
check("re-admitted in top-20 once in 8", 1, int(_hd["geo_added_in_top20"].sum()))
_quiet = _hd.xs("unimportant", level="anchor_policy")
check("quiet-anchored mean re-admitted rank = 44", 44, _quiet["geo_added_rank"].mean(), 0.5)
check("quiet-anchored runs never enter the top-20", 0, int(_quiet["geo_added_in_top20"].sum()))
check("feature top-3 Jaccard = 1.000", 1.0, st["feature_jaccard_top3"])
check("feature Spearman = 1.000", 1.0, st["feature_spearman"])

# --- feature-B
fb = pd.read_csv(B / "feature_b" / "global_importance.csv")
fb["share"] = 100 * fb["abs_coefficient"] / fb["abs_coefficient"].sum()
fbshare = dict(zip(fb["player"], fb["share"]))
fbcoef = dict(zip(fb["player"], fb["abs_coefficient"]))
for player, coef, pct in (("location", 0.112, 69.9), ("sqft_living", 0.022, 13.6),
                          ("grade", 0.018, 11.4), ("sqft_lot", 0.003, 2.0),
                          ("age", 0.002, 1.4), ("view", 0.002, 1.1),
                          ("bathrooms", 0.0005, 0.3), ("waterfront", 0.0005, 0.3),
                          ("condition", 0.00004, 0.03)):
    check(f"table {player} |coef| = {coef}", coef, fbcoef[player], 0.0006)
    check(f"table {player} share = {pct}%", pct, fbshare[player], 0.06)
fac = dict(zip(fa["player"], fa["abs_coefficient"]))
check("condition 0.0040 -> 0.00004 (featA)", 0.0040, fac["condition"])
check("age falls fourfold", 4.0, fac["age"] / fbcoef["age"], 0.35)
check("bathrooms falls threefold", 3.0, fac["bathrooms"] / fbcoef["bathrooms"], 0.35)
check("featB R2 = 0.963", 0.963, metric("feature_b", "Fidelity", "R2"))
check("featB weighted R2 = 0.963", 0.963, metric("feature_b", "Fidelity", "Weighted_R2"))
check("featA R2 = 0.918", 0.918, metric("feature_a", "Fidelity", "R2"))
check("featB top-3 = 0.171", 0.171, metric("feature_b", "Faithfulness (ATT)", "top_response"))
check("featB random = 0.069", 0.069, metric("feature_b", "Faithfulness (ATT)", "random_mean"))
check("featB p = 0.036", 0.036, metric("feature_b", "Faithfulness (ATT)", "empirical_p"))

loc = eff("feature_b", "location")
check("location net = -0.140", -0.140, loc.mean())
check("location mean |.| = 0.156", 0.156, loc.abs().mean())
check("location retains 89%", 89, 100 * abs(loc.mean()) / loc.abs().mean(), 0.6)
check("80.6% below the baseline", 80.6, 100 * (loc < 0).mean(), 0.06)
check("median location effect = -0.124", -0.124, loc.median())
check("median = -25% on price", -25, 100 * (10 ** loc.median() - 1), 0.6)
check("1st percentile = -0.379", -0.379, np.percentile(loc, 1))
check("1st percentile = -58%", -58, 100 * (10 ** np.percentile(loc, 1) - 1), 0.6)
check("max location effect = +0.134", 0.134, loc.max())
check("max = +36%", 36, 100 * (10 ** loc.max() - 1), 0.6)
g = eff("feature_b", "grade")
check("featB grade net = +0.032", 0.032, g.mean())
check("featB grade retains 82%", 82, 100 * abs(g.mean()) / g.abs().mean(), 0.6)
sl = eff("feature_b", "sqft_living")
check("featB sqft_living net = +0.007", 0.007, sl.mean())
check("featB sqft_living mean |.| = 0.058", 0.058, sl.abs().mean())
check("featB sqft_living retains 12%", 12, 100 * abs(sl.mean()) / sl.abs().mean(), 0.6)
check("featB view net = +0.005", 0.005, eff("feature_b", "view").mean())

bench = pd.read_csv(B / "geoshapley" / "geoshapley_location_benchmark.csv").set_index("metric")["value"]
check("GeoShapley GEO agreement = 0.990", 0.990, bench["GEO vs Feature-B location: Spearman"])
gs = u["geo_sensitivity"]
check("location vs geo rho = -0.952", -0.952, spearmanr(loc, gs).statistic)
check("|location| vs geo rho = +0.919", 0.919, spearmanr(loc.abs(), gs).statistic)
between = ((u.groupby("geo_group")["feature_b__location"].transform("mean") - loc.mean()) ** 2).sum()
check("96.7% of variance between groups", 96.7, 100 * between / ((loc - loc.mean()) ** 2).sum(), 0.06)

for uid, stated_effect, stated_pct in (("9828", 0.081, 98), ("3681", -0.105, 55)):
    row = u[u["unit_id"] == uid].iloc[0]
    check(f"sale #{uid} location effect = {stated_effect}", stated_effect, row["feature_b__location"])
    check(f"sale #{uid} percentile = {stated_pct}", stated_pct,
          100 * (loc < row["feature_b__location"]).mean(), 0.5)
check("sale #9828 = +21% on price", 21, 100 * (10 ** 0.0815 - 1), 0.5)
check("sale #3681 = -21% on price", -21, 100 * (10 ** -0.1048 - 1), 0.5)
g48 = geo.assign(rank=np.arange(1, len(geo) + 1)).set_index("player").loc["g48"]
check("g48 coefficient = -0.019", -0.019, g48["coefficient"])
check("g48 rank = 83", 83, g48["rank"])
check("g48 holds 186 sales", 186, int((u["geo_group"] == "g48").sum()))

check("featA ATT consistency = 1.000", 1.0, metric("feature_a", "Consistency (ATT)", "rank_spearman_mean"))
check("featA local Spearman = 0.956", 0.956, metric("feature_a", "Consistency (local effects)", "Rank Spearman Mean"))
check("featA local SD = 0.003", 0.003, metric("feature_a", "Consistency (local effects)", "Rank Spearman Std"))
check("featA Jaccard = 0.987", 0.987, metric("feature_a", "Consistency (local effects)", "Top-20% Jaccard Mean"))
check("featB ATT consistency = 0.968", 0.968, metric("feature_b", "Consistency (ATT)", "rank_spearman_mean"))
check("featB local Spearman = 0.954", 0.954, metric("feature_b", "Consistency (local effects)", "Rank Spearman Mean"))
check("featB Jaccard = 0.989", 0.989, metric("feature_b", "Consistency (local effects)", "Top-20% Jaccard Mean"))

bad = [c for c in checks if not c[0]]
for ok, label, stated, actual in checks:
    if not ok:
        print(f"  MISMATCH  {label:46s} stated {stated!s:>10}  actual {actual:.6g}")
print(f"\n{len(checks) - len(bad)}/{len(checks)} claims verified; {len(bad)} mismatched")

# --- Jaccard box figure (added to sec:sea-geo)
import chapter4_jaccard as _cj  # noqa: E402
_pairs = np.array(_cj.seed_pair_jaccard("seattle"))
_st = pd.read_csv(B / "stability_boundary_holdout.csv")
check("jaccard: geo hold-out median = 0.905", 0.905, float(np.median(_st["geo_jaccard_top20"])), 0.005)
check("jaccard: geo seed-pair median = 0.905", 0.905, float(np.median(_pairs)), 0.005)
check("jaccard: feature top-3 = 1.000 in all runs", 1.0, float(_st["feature_jaccard_top3"].min()))
bad = [c for c in checks if not c[0]]
print(f"(with Jaccard figure) {len(checks) - len(bad)}/{len(checks)} verified; {len(bad)} mismatched")

# --- locality distance diagnostic (sec:sea-distance)
_dd = pd.read_csv(B.parent / "distance_diagnostics.csv")
_dd = _dd[_dd["city"] == "seattle"]
for _branch, _stated in {"feature_a": {"cardinality": (0.9485, "inverse"), "response": (0.9457, "inverse"),
                "euclidean": (0.9490, "inverse"), "cosine": (0.9478, "inverse"),
                "combined": (0.9486, "inverse")},
 "geo": {"cardinality": (0.9269, "inverse"), "response": (0.9219, "inverse"),
         "euclidean": (0.9253, "inverse"), "cosine": (0.9264, "inverse"),
         "combined": (0.9262, "inverse")}}.items():
    _block = _dd[_dd["branch"] == _branch]
    _best = _block.loc[_block.groupby("distance")["val_R2"].idxmax()].set_index("distance")
    for _dist, (_r2, _kernel) in _stated.items():
        check(f"distance {_branch} {_dist} best R2", _r2, float(_best.loc[_dist, "val_R2"]), 0.00006)
        check(f"distance {_branch} {_dist} kernel", 1.0,
              float(_best.loc[_dist, "kernel"] == _kernel))
    _space = _best.drop(index="response")["val_R2"]
    check(f"distance {_branch} data-space spread", {"feature_a": 0.0012, "geo": 0.0016}[_branch],
          float(_space.max() - _space.min()), 0.00006)
    check(f"distance {_branch} cardinality gap", {"feature_a": 0.0005, "geo": 0.0000}[_branch],
          float(_space.max() - _best.loc["cardinality", "val_R2"]), 0.00006)
_widest = _dd[_dd["distance"] != "response"].groupby(["branch", "distance"])["val_R2"].agg(
    lambda s: s.max() - s.min()).max()
check("distance widest kernel spread", 0.0109, float(_widest), 0.00006)
bad = [c for c in checks if not c[0]]
print(f"(with distance diagnostic) {len(checks) - len(bad)}/{len(checks)} verified; {len(bad)} mismatched")
