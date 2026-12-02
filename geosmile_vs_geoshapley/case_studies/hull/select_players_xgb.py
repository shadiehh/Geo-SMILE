"""Pick paper 2's Hull players: the 9 most important predictors by XGBoost, + the joint location player.

WHY 9 + 1 AND NOT 30. GeoShapley's value function enumerates the exact powerset of
(non-spatial players + 1 joint location player), so cost is 2**(k+1) coalitions per explained row
per background reference. This is true of Li's 2024 KERNEL estimator as well as the later tree
explainer -- `geoshapley_2024.py` builds Z over `_powerset(range(k+1))` with no sampling path --
so it is a property of the game, not of one estimator. At Hull's full k=30 that is 2.1e9
coalitions and a 992 GB design matrix. k=9 gives 1,024 and is the scale Seattle (8) and Chicago
(9) already use.

WHY THE RANKING CHANGED. The existing benchmark took the top 10 by Hull's *expert* ranking
(`hull_geoshapley_benchmark.py:83-96`). Paper 2 uses the 9 most important by the model's own
XGBoost importance instead, so the retained players are the ones the black box actually relies
on rather than the ones a domain reader nominated -- the comparison is about explaining a model,
and an expert ranking imports an outside criterion into the player set.

IMPORTANCE IS REPORTED FOUR WAYS, and the top-9 set is checked for agreement across them, because
`feature_importances_` exposes one convention (gain) and gain is known to favour features used in
few, high-impact splits. If the four conventions disagree about the 9th slot the choice is
fragile and the paper should say so; `selection_agreement.csv` records it either way.

NOTE ON THE MODEL. Importance is read from the FULL 30-predictor joint model -- the published one,
the one whose Geo branch reproduces 0.9296 / 0.9045 -- so the selection is a property of Hull's
real model. The comparison model is then REFIT on the 9 chosen predictors + the two BNG
coordinates, because GeoShapley requires every non-spatial model input to be a player: columns
that are not players get pinned to the background reference in every coalition, not held at their
observed values. That refit is a second, smaller Hull black box and paper 2 must label it as such
rather than implying one model throughout.

Reads only; writes player_selection.csv, selection_agreement.csv, player_selection.json.

    py -3.13 select_players_xgb.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]  # geosmile_vs_geoshapley/
REPO_ROOT = PKG.parent
HULL_CORE = REPO_ROOT / "case_studies" / "hull" / "core"  # reused from the root repository
HULL_PANEL = HERE / "reference_data" / "hull_lsoa_month_panel_with_covariates.csv"
HULL_EXPERT_RANKING = Path(r"D:\GEO SMILE CODE\Geo-SMILE-paper\hull\outputs\feature_expert_ranking_v2.csv")  # defined but unused in this script; left as the author had it rather than vendored
OUT = PKG / "outputs"
SEED = 42
N_PLAYERS = 9                      # + 1 joint location player = 10, Seattle 8 / Chicago 9 scale
CONVENTIONS = ("gain", "total_gain", "weight", "cover")

sys.path.insert(0, str(HULL_CORE))
from geosmile_hull_twobranch import (  # noqa: E402
    SPATIAL_COLUMNS, ID_COLUMNS, temporal_split, make_model, metrics, choose_feature_players,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(HULL_PANEL)
    panel["month"] = pd.to_datetime(panel["month"])
    panel = panel.sort_values(["month", "lsoa21cd"]).reset_index(drop=True)

    full = choose_feature_players(panel)        # every non-spatial numeric column: Hull's 30
    cols = full + SPATIAL_COLUMNS
    y_col = "target_next_month_crime"
    train, validation, test = temporal_split(panel)
    log(f"full joint model: {len(full)} feature predictors + {len(SPATIAL_COLUMNS)} coordinates")

    model = make_model(SEED)
    model.fit(panel.loc[train, cols], panel.loc[train, y_col],
              eval_set=[(panel.loc[validation, cols], panel.loc[validation, y_col])], verbose=False)
    m = metrics(panel.loc[test, y_col], model.predict(panel.loc[test, cols]))
    log(f"  test R2={m['r2']:.3f} MAE={m['mae']:.3f} RMSE={m['rmse']:.3f} (n_test={int(test.sum())})")

    booster = model.get_booster()
    imp = pd.DataFrame(index=cols)
    for conv in CONVENTIONS:
        s = pd.Series(booster.get_score(importance_type=conv), dtype=float)
        imp[conv] = s.reindex(cols).fillna(0.0)    # a feature never split on is absent, not NaN
    feat = imp.drop(index=SPATIAL_COLUMNS).copy()
    for conv in CONVENTIONS:
        feat[f"rank_{conv}"] = feat[conv].rank(ascending=False, method="min").astype(int)

    chosen = feat.sort_values("gain", ascending=False).head(N_PLAYERS).index.tolist()
    sets = {c: set(feat.sort_values(c, ascending=False).head(N_PLAYERS).index) for c in CONVENTIONS}
    agree = pd.DataFrame([
        {"convention": c, "overlap_with_gain_top9": len(sets[c] & sets["gain"]),
         "only_in_this": ", ".join(sorted(sets[c] - sets["gain"])),
         "missing_vs_gain": ", ".join(sorted(sets["gain"] - sets[c]))}
        for c in CONVENTIONS])

    expert = pd.read_csv(HULL_EXPERT_RANKING).sort_values("expert_rank")
    expert_top10 = [f for f in expert["feature"] if f in panel.columns][:10]

    feat.sort_values("gain", ascending=False).to_csv(OUT / "player_selection.csv")
    agree.to_csv(OUT / "selection_agreement.csv", index=False)
    (OUT / "player_selection.json").write_text(json.dumps({
        "n_feature_players": N_PLAYERS, "joint_location_player": True,
        "players_total": N_PLAYERS + 1, "coalitions_per_row_per_reference": 2 ** (N_PLAYERS + 1),
        "selection": "top 9 by XGBoost gain on the full 30-predictor joint model",
        "chosen": chosen, "spatial_columns": SPATIAL_COLUMNS,
        "full_model_test_metrics": m, "n_full_predictors": len(full),
        "expert_top10_previously_used": expert_top10,
        "chosen_not_in_expert_top10": sorted(set(chosen) - set(expert_top10)),
        "expert_top10_dropped": sorted(set(expert_top10) - set(chosen)),
        "cross_convention_overlap": {c: len(sets[c] & sets["gain"]) for c in CONVENTIONS},
    }, indent=2, default=float), encoding="utf-8")

    print(f"\n{'=' * 92}\nHull paper-2 players: top {N_PLAYERS} by XGBoost gain + joint location "
          f"= {N_PLAYERS + 1} players, {2 ** (N_PLAYERS + 1):,} coalitions\n{'=' * 92}")
    show = feat.sort_values("gain", ascending=False).head(14)[
        ["gain", "total_gain", "weight", "cover", "rank_total_gain", "rank_weight", "rank_cover"]]
    print(show.to_string(float_format=lambda v: f"{v:,.1f}"))
    print(f"\nchosen: {chosen}")
    print(f"\n{agree.to_string(index=False)}")
    print(f"\nvs the expert top-10 the benchmark used:"
          f"\n  newly in  : {sorted(set(chosen) - set(expert_top10))}"
          f"\n  dropped   : {sorted(set(expert_top10) - set(chosen))}")
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
