"""chapter4_benchmark_audit.py -- recompute every number quoted in the benchmark section
(outputs/chapter4_benchmark_section.tex) from the run outputs, and report mismatches.

    py -3.13 chapter4_benchmark_audit.py

Companion to chapter4_seattle_audit.py and chapter4_chicago_audit.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

OUT = Path(__file__).resolve().parent / "outputs"
checks = []


def check(label, stated, actual, tol=0.0006):
    checks.append((abs(stated - actual) <= tol, label, stated, actual))


def units(city):
    return pd.read_csv(OUT / city / "units_explanations.csv", dtype={"unit_id": str})


def geoshapley(city, u, players):
    cols = ["unit_id", "geo_intrinsic"] + [f"{p}__{q}" for p in ("primary", "svc") for q in players]
    gs = pd.read_csv(OUT / city / "geoshapley" / "geoshapley_values.csv",
                     dtype={"unit_id": str}, usecols=lambda c: c in cols)
    return gs.set_index("unit_id").loc[u["unit_id"]].reset_index()


def shares(city, key):
    g = pd.read_csv(OUT / city / key / "global_importance.csv")
    return dict(zip(g["player"], 100 * g["abs_coefficient"] / g["abs_coefficient"].sum()))


# ---------------- Seattle ----------------
SEA = ["bathrooms", "sqft_living", "sqft_lot", "grade", "condition", "waterfront", "view", "age"]
u = units("seattle")
gs = geoshapley("seattle", u, SEA)
check("seattle n = 16,581", 16581, len(u))

primary = {"sqft_living": (0.982, 0.990, 0.938, 0.938), "grade": (0.978, 0.873, 0.743, 0.129),
           "sqft_lot": (0.959, 0.938, 0.861, 0.425), "waterfront": (0.954, -0.137, 0.954, 0.188),
           "condition": (0.946, 0.752, 0.775, 0.586), "view": (0.925, 0.180, 0.927, 0.498),
           "age": (0.780, 0.737, 0.468, 0.119), "bathrooms": (0.776, 0.867, 0.628, 0.664)}
means = []
for p, (sp, ss, ap, asp) in primary.items():
    s, q = u[f"feature_a__{p}"].to_numpy(), gs[f"primary__{p}"].to_numpy()
    got = (pearsonr(s, q)[0], spearmanr(s, q).statistic,
           pearsonr(np.abs(s), np.abs(q))[0], spearmanr(np.abs(s), np.abs(q)).statistic)
    for label, stated, actual in zip(("signed r", "signed rho", "abs r", "abs rho"), (sp, ss, ap, asp), got):
        check(f"sea primary {p} {label} = {stated}", stated, actual, 0.0006)
    means.append(got)
means = np.array(means)
for i, stated in enumerate((0.912, 0.650, 0.787, 0.444)):
    check(f"sea primary mean col{i} = {stated}", stated, means[:, i].mean(), 0.0006)

svc = pd.read_csv(OUT / "seattle" / "geoshapley" / "geoshapley_vs_feature_a.csv").set_index("player")
for p, (sp, ss, asp, sa) in {"sqft_living": (0.997, 0.996, 0.974, 0.935),
                             "view": (0.995, 0.107, 0.225, 0.652),
                             "waterfront": (0.992, 0.003, 0.093, 0.535),
                             "grade": (0.984, 0.887, 0.232, 0.796),
                             "sqft_lot": (0.973, 0.906, 0.530, 0.711),
                             "condition": (0.971, 0.775, 0.424, 0.719),
                             "age": (0.893, 0.857, 0.268, 0.692),
                             "bathrooms": (0.884, 0.769, 0.619, 0.850)}.items():
    check(f"sea svc {p} signed r", sp, svc.loc[p, "signed_pearson"])
    check(f"sea svc {p} signed rho", ss, svc.loc[p, "signed_spearman"])
    check(f"sea svc {p} abs rho", asp, svc.loc[p, "abs_spearman"])
    check(f"sea svc {p} sign agr", sa, svc.loc[p, "sign_agreement"])
for col, stated in (("signed_pearson", 0.961), ("signed_spearman", 0.662),
                    ("abs_spearman", 0.421), ("sign_agreement", 0.736)):
    check(f"sea svc mean {col}", stated, svc[col].mean())
check("sea age smile SD = 0.0186", 0.0186, u["feature_a__age"].std(), 0.00006)
check("sea age primary SD = 0.0129", 0.0129, gs["primary__age"].std(), 0.00006)
check("sea age svc SD = 0.0178", 0.0178, gs["svc__age"].std(), 0.00006)

geo, loc = gs["geo_intrinsic"].to_numpy(), u["feature_b__location"].to_numpy()
diff = geo - loc
check("sea location r = 0.991", 0.991, pearsonr(geo, loc)[0])
check("sea location rho = 0.990", 0.990, spearmanr(geo, loc).statistic)
check("sea sign agreement = 63.2%", 63.2, 100 * np.mean(np.sign(geo) == np.sign(loc)), 0.06)
check("sea disagreement = 36.8%", 36.8, 100 * np.mean(np.sign(geo) != np.sign(loc)), 0.06)
check("sea offset = +0.140", 0.140, diff.mean())
check("sea offset SD = 0.019", 0.019, diff.std())
shifted = loc + diff.mean()
check("sea sign agr after offset = 95.5%", 95.5, 100 * np.mean(np.sign(geo) == np.sign(shifted)), 0.06)
check("sea mean |diff| = 0.140", 0.140, np.abs(diff).mean())
check("sea mean |diff| after = 0.015", 0.015, np.abs(geo - shifted).mean())
check("sea GEO positive = 56.2%", 56.2, 100 * np.mean(geo > 0), 0.06)
check("sea location positive = 19.4%", 19.4, 100 * np.mean(loc > 0), 0.06)
check("sea GEO p5 = -41%", -41, 100 * (10 ** np.percentile(geo, 5) - 1), 0.6)
check("sea GEO p95 = +58%", 58, 100 * (10 ** np.percentile(geo, 95) - 1), 0.6)
check("sea loc p5 = -56%", -56, 100 * (10 ** np.percentile(loc, 5) - 1), 0.6)
check("sea loc p95 = +15%", 15, 100 * (10 ** np.percentile(loc, 95) - 1), 0.6)
bench = pd.read_csv(OUT / "seattle" / "geoshapley" / "geoshapley_location_benchmark.csv").set_index("metric")["value"]
check("sea Moran I = 0.296", 0.296, bench["Moran's I of |standardised difference|"])
check("sea |GEO| vs geo sensitivity = 0.153", 0.153, bench["|GEO| vs geo-branch sensitivity: Spearman"])
ssh = shares("seattle", "feature_b")
for p, pct in (("location", 69.9), ("sqft_living", 13.6), ("grade", 11.4)):
    check(f"sea featB share {p}", pct, ssh[p], 0.06)

# ---------------- Chicago ----------------
CHI = ["pct_18to34", "pct_white", "pct_bachelorORhigher", "pct_no_vehicle", "log_population_den",
       "job_entropy", "network_den", "TripMiles_mean", "pct_share"]
c = units("chicago")
cgs = geoshapley("chicago", c, CHI)
check("chicago n = 795", 795, len(c))
shap = pd.read_csv(OUT / "chicago" / "shap" / "treeshap_values.csv", dtype={"unit_id": str})
shap = shap.set_index("unit_id").loc[c["unit_id"]]

# Table tab:chi-shap: Geo-SMILE vs the Li (2022) TreeSHAP benchmark, four columns.
table = {"TripMiles_mean": (0.981, 0.982, 0.941, 0.922),
         "pct_bachelorORhigher": (0.978, 0.985, 0.901, 0.881),
         "pct_18to34": (0.969, 0.942, 0.941, 0.914),
         "network_den": (0.966, 0.814, 0.960, 0.567),
         "pct_no_vehicle": (0.960, 0.967, 0.715, 0.583),
         "pct_share": (0.951, 0.921, 0.844, 0.785),
         "job_entropy": (0.930, 0.787, 0.819, -0.014),
         "pct_white": (0.924, 0.874, 0.771, 0.608),
         "log_population_den": (0.833, 0.824, 0.490, 0.441)}
cols = [[], [], [], []]
for p, stated in table.items():
    s, phi = c[f"feature_a__{p}"].to_numpy(), shap[f"phi__{p}"].to_numpy()
    got = (pearsonr(s, phi)[0], spearmanr(s, phi).statistic,
           pearsonr(np.abs(s), np.abs(phi))[0], spearmanr(np.abs(s), np.abs(phi)).statistic)
    for name, want, actual, bucket in zip(("signed r", "signed rho", "abs r", "abs rho"),
                                          stated, got, cols):
        check(f"chi treeshap {p} {name}", want, actual)
        bucket.append(actual)
for stated, bucket, name in zip((0.944, 0.900, 0.820, 0.632), cols,
                                ("signed r", "signed rho", "abs r", "abs rho")):
    check(f"chi treeshap mean {name} = {stated}", stated, float(np.mean(bucket)))
check("chi treeshap range low = 0.833", 0.833, float(np.min(cols[0])))
check("chi treeshap range high = 0.981", 0.981, float(np.max(cols[0])))
check("chi job_entropy abs rho vs treeshap = -0.014", -0.014,
      spearmanr(c["feature_a__job_entropy"].abs(), shap["phi__job_entropy"].abs()).statistic)
check("chi network_den abs rho vs treeshap = 0.567", 0.567,
      spearmanr(c["feature_a__network_den"].abs(), shap["phi__network_den"].abs()).statistic)

# Table tab:chi-li2022-location: the location comparison the section reports.
cloc, lloc = c["feature_b__location"].to_numpy(), shap["L_loc"].to_numpy()
check("chi smile vs treeshap r = 0.833", 0.833, pearsonr(cloc, lloc)[0])
check("chi smile vs treeshap rho = 0.872", 0.872, spearmanr(cloc, lloc).statistic)
check("chi smile vs treeshap sign = 70.4%", 70.4, 100 * np.mean(np.sign(cloc) == np.sign(lloc)), 0.06)
ldiff = lloc - cloc
check("chi treeshap offset = +0.202", 0.202, ldiff.mean())
check("chi treeshap offset SD = 0.153", 0.153, ldiff.std())
check("chi smile SD = 0.266", 0.266, cloc.std())
check("chi L_loc SD = 0.262", 0.262, lloc.std())
tloc = pd.read_csv(OUT / "chicago" / "shap" / "treeshap_location.csv", index_col=0)["value"]
check("chi Moran I vs L_loc = 0.744", 0.744, tloc["moran_I_standardised_difference"])
csh = shares("chicago", "feature_b")
check("chi location share = 7.8%", 7.8, csh["location"], 0.06)
check("chi location ranks 5th", 5, sorted(csh.values(), reverse=True).index(csh["location"]) + 1)
m = pd.read_csv(OUT / "chicago" / "feature_a" / "metrics.csv")
pick = lambda n: float(m[(m["Category"] == "Faithfulness (ATT)") & (m["Metric"] == n)]["Value"].iloc[0])  # noqa: E731
check("chi featA top-3 = 0.972", 0.972, pick("top_response"))
check("chi featA random = 0.415", 0.415, pick("random_mean"))
check("chi featA p = 0.019", 0.019, pick("empirical_p"))

bad = [x for x in checks if not x[0]]
for ok, label, stated, actual in checks:
    if not ok:
        print(f"  MISMATCH  {label:46s} stated {stated!s:>10}  actual {actual:.6g}")
print(f"\n{len(checks) - len(bad)}/{len(checks)} claims verified; {len(bad)} mismatched")
