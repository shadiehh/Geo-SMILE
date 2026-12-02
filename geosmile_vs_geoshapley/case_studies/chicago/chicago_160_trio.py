"""Chicago Geo-branch trio at 159 balanced groups (the ~160-190 granularity, user 2026-11-14).

The published Chicago Geo-SMILE used n_geo_groups=null -> 795 one-tract players; its trio is
0.918 / 0.916 / (J 0.84, rho 0.93). The user moved Chicago to ~160-190 coefficients, and the
three-city stability harness already measured stability at 159 balanced groups (per=5):
per-player J 0.885, rho 0.978 in outputs/stability_chicago.json. This script fills the only
missing pieces -- fidelity and consistency -- at the SAME 159-group partition, so Chicago's trio
is one internally consistent config like Hull's and Seattle's.

It reuses stability_geo_branch.grouping() (balanced per=5, giving f"c{g:03d}" labels) and
per_player_response.Engine verbatim, so the grouping and the random-donor per-player response are
identical to the stability run -- no second definition to drift. The only difference from the
stability run is that this pools the FULL 795 tracts (no boundary hold-out, no refit), which is
what a fidelity/consistency number is supposed to be.

Operator random donor K=50, N=4000, seeds 100-104 for consistency -- the unified Geo-branch design.

    py -3.13 chicago_160_trio.py        # run SOLO; 3.8 GB machine, do not overlap other jobs
"""
from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "methods"))
import stability_geo_branch as sgb  # sets up the Chicago/Seattle + balanced paths; main() guarded
from stability_geo_branch import GeoSMILE, fit_black_box, pp  # noqa: F401

OUT = Path(__file__).resolve().parents[2] / "outputs"
SEED = sgb.pp.SEED
CONS = tuple(range(100, 105))


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    t0 = time.time()
    data, _, _ = sgb.ga.setup("chicago")
    labels_fn, per, n_players = sgb.grouping("chicago", data)
    labels = labels_fn(data.X)
    log(f"chicago: {len(data.X):,} tracts -> {n_players} balanced groups of {per} "
        f"(random donor K=50, N={sgb.pp.N:,})")

    model = fit_black_box("xgboost", data.X, data.y, SEED)
    bf = data.X.assign(geo_group=labels)
    common = dict(feature_columns=data.players, spatial_columns=data.spatial_columns,
                  model=model, spatial_unit_id="geo_group", seed=SEED)
    ex = GeoSMILE(X=bf, y=data.y, **common)
    eng = pp.Engine(ex, "random", 50)

    main_pool = eng.pool(SEED)
    log(f"  fidelity: pooled R2={main_pool['pooled'].fidelity['R2']:.4f} "
        f"per-player R2={main_pool['per_player'].fidelity['R2']:.4f}")

    cons_runs = {"pooled": [], "per_player": []}
    for s in CONS:
        r = eng.pool(s)
        for n in cons_runs:
            cons_runs[n].append(sgb.pp.score(r[n]))
        log(f"  consistency seed {s} done")

    stab = json.loads((OUT / "stability_chicago.json").read_text(encoding="utf-8"))

    res = {"city": "chicago", "grouping": f"{n_players} balanced groups (per={per})",
           "operator": "random donor", "K": 50, "N": sgb.pp.N, "seeds": list(CONS)}
    for n in ("pooled", "per_player"):
        mat = pd.concat(cons_runs[n], axis=1)
        res[n] = {
            "fidelity_R2": float(main_pool[n].fidelity["R2"]),
            "consistency": {
                "rank_spearman_mean": float(np.mean([spearmanr(mat.iloc[:, a], mat.iloc[:, b])[0]
                                                     for a, b in combinations(range(len(CONS)), 2)])),
                "mean_sd": float(mat.std(axis=1, ddof=1).mean())},
            "stability": {"jaccard_mean": stab[n]["jaccard_mean"],
                          "spearman_mean": stab[n]["spearman_mean"],
                          "source": "stability_chicago.json (159 balanced groups, refit protocol)"},
        }
    res["elapsed_min"] = (time.time() - t0) / 60
    (OUT / "chicago_trio_159groups.json").write_text(json.dumps(res, indent=2, default=float),
                                                     encoding="utf-8")

    table = pd.DataFrame([{"response": n, "fidelity_R2": res[n]["fidelity_R2"],
                           "consistency_rho": res[n]["consistency"]["rank_spearman_mean"],
                           "stability_rho": res[n]["stability"]["spearman_mean"],
                           "stability_J": res[n]["stability"]["jaccard_mean"]}
                          for n in ("pooled", "per_player")])
    table.to_csv(OUT / "chicago_trio_159groups.csv", index=False)
    print(f"\n{'=' * 80}\nChicago Geo-branch trio at {n_players} balanced groups\n{'=' * 80}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved to {OUT}")
    log(f"done in {res['elapsed_min']:.1f} min")


if __name__ == "__main__":
    main()
