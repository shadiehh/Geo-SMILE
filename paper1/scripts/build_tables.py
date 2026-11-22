import json, pandas as pd
from pathlib import Path
R = Path(r"D:\GEO SMILE CODE\paper1_smile_rebuild"); O = R / "out"; S = [42, 7, 123, 2024, 31415]
J = lambda p: json.load(open(p)) if Path(p).exists() else None
cfg = [("Chicago", "chicago_s{}_feature", "chicago_k160_s{}_geo", "160 KMeans groups"), ("Hull", "hull_s{}_feature", "hull_s{}_geo", "168 LSOAs"), ("Seattle", "seattle_s{}_feature", "seattle_s{}_geo", "100 KMeans groups")]
L = ["# TABLES_REBUILT (SMILE-aligned estimand; no stability, accuracy or budget table in this pass)\n", "Protocol hash and amendments: see RUN_MANIFEST.json. Seed 42 is primary; other seeds are the consistency set. PENDING = not computed.\n"]
L += ["## Table A. Surrogate fidelity (held-out weighted R2 = group split by distinct mask)\n", "| City | Branch | Players | Train | Validation | Test (seed 42) | Test mean ± sd (5 seeds) | WMAE test | ESS train |", "|---|---|---|---|---|---|---|---|---|"]
for nm, fp, gp, gd in cfg:
    for br, pat, pl in (("Feature", fp, ""), ("Geo", gp, gd)):
        r = {s: J(O / f"{pat.format(s)}_results.json") for s in S}
        if not r[42]: L.append(f"| {nm} | {br} | {pl} | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |"); continue
        f = r[42]["fidelity"]; t = [x["fidelity"]["test"]["wR2"] for x in r.values() if x]
        ms = f"{sum(t)/len(t):.3f} ± {pd.Series(t).std():.3f} (n={len(t)})" if len(t) > 1 else "PENDING (1 seed only)"
        L.append(f"| {nm} | {br} | {r[42]['n_players']} {pl} | {f['train']['wR2']:.3f} | {f['validation']['wR2']:.3f} | {f['test']['wR2']:.3f} | {ms} | {f['test']['WMAE']:.4g} | {r[42]['ESS_train']:.0f} |")
c = pd.read_csv(R / "tables" / "consistency_5seeds.csv")
L += [chr(10) + "## Table B. Cross-seed consistency (seeds 42, 7, 123, 2024, 31415)", "Seattle: PENDING (only seed 42 is feasible on this machine).", "```", c.round(3).to_string(index=False), "```"]
L += ["\n## Table C. Intervention faithfulness (seed-42 coefficients; hypotheses predeclared)\n", "| City | Branch | k | Δ top-|β| | Δ bottom-|β| | Δ top signed | Δ bottom signed | random mean |Δ| | random 95% |Δ| | magnitude hyp. | signed hyp. |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for nm, *_ in cfg:
    x = J(O / f"{nm.lower()}_intervention.json")
    if not x: L.append(f"| {nm} | both | PENDING |||||||||"); continue
    for br in ("geo", "feature"):
        v = x[br]; L.append(f"| {nm} | {br} | {v['k']} | {v['top_abs']:.4f} | {v['bottom_abs']:.4f} | {v['top_signed']:.4f} | {v['bottom_signed']:.4f} | {v['random_abs_mean']:.4f} | {v['random_abs_q95']:.4f} | {v['magnitude_hyp_top>random>bottom']} | {v['signed_hyp_top_signed<0_and_bottom_signed>0']} |")
a = J(O / "model_audit_chi_sea.json") or []
L += ["\n## Table D. Black-box audit (Chicago, Seattle; Hull audit PENDING: temporal split, see hull setup)\n", "| City | n | players | fit/val/test | test R2 | test MAE | test RMSE | R2 on all explained rows |", "|---|---|---|---|---|---|---|---|"]
for x in a: L.append(f"| {x['city']} | {x['n_rows']} | {x['n_players']} | {x['n_fit']}/{x['n_val']}/{x['n_test']} | {x['test_R2']:.3f} | {x['test_MAE']:.3f} | {x['test_RMSE']:.3f} | {x['all_rows_R2_explained_population']:.3f} |")
L.append("\nNote: Chicago and Seattle explain ALL rows, including rows the black box was trained on (Chicago R2 0.899 on all rows vs 0.794 on held-out). The explained population is the full data; Paper 1 predictive metrics must use the held-out column.")
(R / "TABLES_REBUILT.md").write_text("\n".join(L), encoding="utf-8"); print("ok")
