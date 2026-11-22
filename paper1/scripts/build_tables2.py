import json, numpy as np, pandas as pd
from pathlib import Path
R = Path(r"D:\GEO SMILE CODE\paper1_smile_rebuild"); O = R / "out"
exec(open(R / "scripts" / "budget_table.py").read().split("rows = []")[0])  # at(), GRID helpers
L = ["", "## Table E. Boundary hold-out stability (SMILE-aligned; quiet-anchor hold-outs; seed 42)", "", "Geo: signed/|β| Spearman on shared players, top-20 Jaccard / retention by |β|, rank of the added player. Feature: Spearman of global coefficients, top-3 Jaccard. Seattle Feature stability and edge anchors: not run (excluded).", "",
     "| City | Direction | Geo ρ signed | Geo ρ abs | Geo J20 | Geo retention | Added rank | Feature ρ | Feature J3 |", "|---|---|---|---|---|---|---|---|---|"]
for city, f, nm in (("Hull", "stability_hull.json", "added LSOA"), ("Seattle", "stability_seattle.json", "held-out cluster"), ("Chicago", "stability_chicago.json", "held-out cluster")):
    d = json.load(open(O / f))
    for k, v in d.items():
        g = v["geo"]; ft = v.get("feature"); L.append(f"| {city} | {k} | {g['spearman_signed_shared']:.3f} | {g['spearman_abs_shared']:.3f} | {g['top20_jaccard_abs']:.2f} | {g['top20_retention_abs']:.2f} | {g['added_rank_abs']}/{g['n_players_mod']} | " + (f"{ft['spearman']:.3f} | {ft['top3_jaccard_abs']:.2f} |" if ft else "n/a | n/a |"))
b = pd.read_csv(R / "tables" / "budget_table.csv")
L += ["", "## Table F. Surrogate fidelity by perturbation budget N (held-out weighted R²; first N coalitions of one N=10000 run per case)", "", "| Case | Branch | " + " | ".join(str(n) for n in GRID) + " |", "|---|---|" + "---|" * len(GRID)]
for _, r in b.iterrows():
    vals = [r.get(str(n)) for n in GRID]
    if r["case"] == "Seattle" and r["branch"] == "Feature":
        a = np.load(O / f"seattle_s42_{r['branch'].lower()}_arrays.npz"); vals = [at(a["masks"], a["y"], a["D"], n)[0] if n <= 4000 else None for n in GRID]; tag = " (N≤4000 from the core run; larger N not run: Feature cancelled; 256 distinct masks, expect flat)"
    else: tag = ""
    L.append(f"| {r['case']} | {r['branch']}{tag} | " + " | ".join("—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}" for v in vals) + " |")
t = pd.read_csv(R / "tables" / "hull_accuracy_primary.csv", index_col=0)
L += ["", "## Table G. Hull primary ATT accuracy (seed 42; ranking by |β|; Feature top-10 vs 10-predictor reference, Geo top-20 vs 58 expert LSOAs)", "", "| Metric | Feature | Geo |", "|---|---|---|"]
for m, r in t.iterrows(): L.append(f"| {m} | {r['Feature']:.4g} | {r['Geo']:.4g} |")
L += ["", "## Table H. Surrogate families", "", "See `tables/surrogate_families.tex` (ready to paste) and `tables/surrogate_families.csv`.", "",
      "## Figures", "", "`figures/geosens_magnitude_{hull,seattle,chicago}.png/.pdf`, `geosens_magnitude_3city.png`; `chicago_geo_coef_map_*`; `feature_local_maps_*`; `stability_holdout_3city.png`; `hull_top20_expert_map.png/.pdf`."]
open(R / "TABLES_REBUILT.md", "a", encoding="utf-8").write("\n".join(L)); print("appended")
