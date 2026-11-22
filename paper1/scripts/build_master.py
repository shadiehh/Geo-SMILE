import json, os, csv, hashlib, pandas as pd, numpy as np
from pathlib import Path
R = Path(r"D:\GEO SMILE CODE\paper1_smile_rebuild"); O = R / "out"; S = [42, 7, 123, 2024, 31415]
def J(p): return json.load(open(p)) if Path(p).exists() else None
cfg = {"chicago": ("chicago_s{}_feature", "chicago_k160_s{}_geo", "Chicago", "160 KMeans groups of tracts"),
       "hull": ("hull_s{}_feature", "hull_s{}_geo", "Hull", "168 LSOAs"),
       "seattle": ("seattle_s{}_feature", "seattle_s{}_geo", "Seattle", "100 KMeans groups of sales")}
rows, T = [], []
def add(city, branch, metric, value, seeds="42", status="COMPUTED", src=""):
    rows.append(dict(city=city, branch=branch, metric=metric, value=value, seeds=seeds, status=status, source=src))
for c, (fp, gp, nm, gd) in cfg.items():
    for br, pat in (("feature", fp), ("geo", gp)):
        res = {s: J(O / f"{pat.format(s)}_results.json") for s in S}
        r42 = res[42]
        if r42 is None:
            for m in ("test_wR2", "validation_wR2", "WMAE_test", "WRMSE_test", "ESS", "sigma", "consistency"):
                add(c, br, m, "", status="PENDING: run scripts/core_run.py %s 42 (seed-42 core run not finished)" % c)
            continue
        f = r42["fidelity"]
        for k in ("train", "validation", "test"):
            for m in ("wR2", "R2", "MAE", "RMSE", "WMAE", "WRMSE", "bias"): add(c, br, f"{k}_{m}", f[k][m], src=f"{pat.format(42)}_results.json")
        for m in ("sigma_train_median", "ESS_train", "corr_D_vs_mask_fraction", "n_players"): add(c, br, m, r42[m])
        add(c, br, "D_quantiles_0_5_25_50_75_95_100", json.dumps(r42["D_quantiles"])); add(c, br, "weight_quantiles", json.dumps(r42["w_quantiles"]))
        add(c, br, "design_rank_cond_maxcorr", json.dumps(r42["design"])); add(c, br, "split", json.dumps(r42["split"])); add(c, br, "coef_summary", json.dumps(r42["coef_summary"]))
        av = {s: x for s, x in res.items() if x}
        if len(av) > 1:
            t = [x["fidelity"]["test"]["wR2"] for x in av.values()]
            add(c, br, "test_wR2_mean_sd_over_seeds", f"{np.mean(t):.4f} +/- {np.std(t, ddof=1):.4f}", seeds=",".join(map(str, av)))
        else: add(c, br, "consistency_5_seeds", "", status="PENDING: seeds 7,123,2024,31415 not run for this city")
iv = {c: J(O / f"{c}_intervention.json") for c in cfg}
for c, x in iv.items():
    if not x: add(c, "both", "intervention", "", status=f"PENDING: scripts/intervention.py {c}"); continue
    for br in ("geo", "feature"):
        for k, v in x[br].items(): add(c, br, "intervention_" + k, json.dumps(v) if isinstance(v, list) else v, src=f"{c}_intervention.json")
cons = R / "tables" / "consistency_5seeds.csv"
if cons.exists():
    for _, r in pd.read_csv(cons).iterrows():
        for k, v in r.items():
            if k not in ("city", "branch") and pd.notna(v): add(r["city"], r["branch"], "consistency_" + k, v, seeds="42,7,123,2024,31415")
for a in (J(O / "model_audit_chi_sea.json") or []):
    for k, v in a.items():
        if k not in ("median_baseline", "players"): add(a["city"], "model", "audit_" + k, v if not isinstance(v, (list, dict)) else json.dumps(v))
for m in ("stability", "accuracy", "perturbation_budget_table"):
    for c in cfg: add(c, "both", m, "", status="EXCLUDED_BY_USER_THIS_PASS")
df = pd.DataFrame(rows); df.to_csv(R / "RESULTS_MASTER.csv", index=False); df.to_json(R / "RESULTS_MASTER.json", orient="records", indent=1)
files = sorted(p for p in O.glob("*") if p.suffix in (".json", ".csv"))
man = {"protocol_sha256": hashlib.sha256((R / "config/protocol_frozen.json").read_bytes()).hexdigest(),
       "amendments": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (R / "config").glob("protocol_amendment*.json")},
       "python": "3.13", "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in files}}
(R / "RUN_MANIFEST.json").write_text(json.dumps(man, indent=1)); print(len(df), "rows;", df.status.value_counts().to_dict())
