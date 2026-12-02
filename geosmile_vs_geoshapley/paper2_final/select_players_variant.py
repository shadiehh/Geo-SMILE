"""Second Hull player set: drop month_sin and crime_lag_3, take the next two by gain.

Derived deterministically from `player_selection.csv` (written by select_players_xgb.py), so the
ranking is not re-fit and this file cannot drift from it.

WHY DEVIATE FROM A STRAIGHT TOP-9 BY GAIN. Two reasons, and they are NOT equally strong -- the
paper must give both rather than present one rule:

  * `month_sin` (gain rank 6) has ZERO between-LSOA variance: every LSOA takes the same value in a
    given month. GeoShapley's decomposition and Geo-SMILE's Geo branch are both about spatial
    structure, so this player consumes one of the ten powerset dimensions (halving the affordable
    coalition count) while contributing nothing to the location player or to any
    location-feature synergy. Its per-LSOA attribution correlation is noise by construction: the
    first run measured row r=+0.93 against LSOA r=-0.70. This exclusion is principled.
  * `crime_lag_3` (gain rank 7) DOES vary spatially. Excluding it is a redundancy argument --
    crime_lag_1, crime_lag_2, crime_rolling_mean_3 and crime_rolling_mean_6 already carry crime
    history -- and redundancy is a weaker ground than irrelevance to the estimand. The paper should
    say so, and should report the first player set alongside this one rather than silently adopting
    whichever gives the better correlations.

WHAT IT BUYS. Crime-history/seasonality players drop from 6 of 9 to 4 of 9, and both incoming
features vary across space, so the joint location player competes against less of an
autoregressive block that already encodes where crime is high. In the first run location's share
of the Feature branch was 0.6%.

WHAT IT COSTS. Two things to report, not hide:
  * `month_sin` is the only seasonality control in a next-month target, so predictive accuracy may
    fall; the refit metrics are recorded by run_comparison_arm.py for both sets.
  * `retail_count` (gain 11) ranks 21/27/27 on total_gain/weight/cover -- the same few-splits,
    high-impact gain artefact as `nightlife_count`, so this set carries two fragile slots.
    `long_term_sick_disabled_pct` (10/10/12/5) is by contrast more cross-convention consistent
    than `owner_occupied_pct`, which was already in.

Writes player_selection_spatial_gain9.json; does not touch player_selection.json.

    py -3.13 select_players_variant.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "outputs"
DROP = ["month_sin", "crime_lag_3"]
N_PLAYERS = 9
CONVENTIONS = ("gain", "total_gain", "weight", "cover")


def main() -> None:
    feat = pd.read_csv(OUT / "player_selection.csv", index_col=0)
    base = json.loads((OUT / "player_selection.json").read_text(encoding="utf-8"))
    original = base["chosen"]

    missing = [d for d in DROP if d not in original]
    if missing:
        raise SystemExit(f"{missing} are not in the original top-{N_PLAYERS}; nothing to replace")

    kept = [p for p in original if p not in DROP]
    pool = feat.sort_values("gain", ascending=False).index.tolist()
    added = [p for p in pool if p not in original and p not in DROP][:len(DROP)]
    chosen = kept + added
    if len(chosen) != N_PLAYERS:
        raise SystemExit(f"got {len(chosen)} players, expected {N_PLAYERS}")

    rows = feat.loc[chosen, [f"rank_{c}" for c in CONVENTIONS]].copy()
    rows["status"] = ["added" if p in added else "kept" for p in chosen]
    autoreg = [p for p in chosen if p.startswith("crime_") or p.startswith("month_")]

    (OUT / "player_selection_spatial_gain9.json").write_text(json.dumps({
        "name": "spatial_gain9",
        "n_feature_players": N_PLAYERS, "joint_location_player": True,
        "players_total": N_PLAYERS + 1,
        "coalitions_per_row_per_reference": 2 ** (N_PLAYERS + 1),
        "selection": ("top 9 by XGBoost gain on the full 30-predictor model after excluding "
                      "month_sin (no between-LSOA variance) and crime_lag_3 (redundant with the "
                      "other crime-history players); the next two by gain take their places"),
        "chosen": chosen, "dropped": DROP, "added": added,
        "replaces": {d: a for d, a in zip(DROP, added)},
        "ranks": {p: {c: int(feat.loc[p, f"rank_{c}"]) for c in CONVENTIONS} for p in chosen},
        "autoregressive_players": autoreg,
        "autoregressive_share": f"{len(autoreg)}/{N_PLAYERS}",
        "exclusion_grounds": {
            "month_sin": "principled -- zero between-LSOA variance, contributes nothing to the "
                         "location player or its synergies, and its per-LSOA correlation is noise",
            "crime_lag_3": "weaker -- varies spatially; excluded as redundant with crime_lag_1, "
                           "crime_lag_2, crime_rolling_mean_3, crime_rolling_mean_6",
        },
        "fragile_slots": {p: "gain-only: low on total_gain/weight/cover"
                          for p in chosen
                          if int(feat.loc[p, "rank_weight"]) > 20 or int(feat.loc[p, "rank_total_gain"]) > 20},
        "report_alongside": "player_selection.json (gain_top9) -- do not adopt whichever set gives "
                            "the better correlations without reporting both",
    }, indent=2), encoding="utf-8")

    print(f"{'=' * 88}\nspatial_gain9: dropped {DROP} -> added {added}\n{'=' * 88}")
    print(rows.to_string())
    print(f"\nautoregressive/seasonal players: {len(autoreg)}/{N_PLAYERS} "
          f"(was 6/9) -- {autoreg}")
    print(f"\nchosen: {chosen}")
    print(f"\nSaved to {OUT / 'player_selection_spatial_gain9.json'}")


if __name__ == "__main__":
    main()
