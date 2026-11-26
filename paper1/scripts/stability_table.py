"""Boundary / neighbour stability table from the stability runs (seed 42).

Reads out/stability_{hull,seattle,chicago}.json (written by hull_stability.py and
stability_run.py) and writes tables/stability.csv with, per case and direction: Geo signed and
absolute Spearman on shared players, top-20 Jaccard and retention by |beta|, rank of the added
(Hull) or re-admitted (Seattle, Chicago) player, and the Feature branch's Spearman and top-3
Jaccard where the Feature branch was run.

    py -3.13 stability_table.py
"""
import _paths  # noqa: F401  (puts the repository's code directories on sys.path)
import json

import pandas as pd

rows = []
for case, f in (("Hull", "stability_hull.json"), ("Seattle", "stability_seattle.json"), ("Chicago", "stability_chicago.json")):
    d = json.load(open(_paths.OUT / f))
    for direction, v in d.items():
        g, ft = v["geo"], v.get("feature")
        rows.append({
            "case": case, "direction": direction,
            "geo_spearman_signed": g["spearman_signed_shared"], "geo_spearman_abs": g["spearman_abs_shared"],
            "geo_top20_jaccard_abs": g["top20_jaccard_abs"], "geo_top20_retention_abs": g["top20_retention_abs"],
            "added_rank_abs": g["added_rank_abs"], "n_players_modified": g["n_players_mod"],
            "feature_spearman": ft["spearman"] if ft else None,
            "feature_top3_jaccard_abs": ft["top3_jaccard_abs"] if ft else None,
        })
df = pd.DataFrame(rows)
df.to_csv(_paths.TABLES / "stability.csv", index=False)
print(df.round(3).to_string(index=False))
