"""Hull coordinate-included Feature branch, SMILE-aligned (paper1_smile_rebuild protocol),
against Paper 2's CURRENT Hull joint model: the spatial_gain9 9-feature player set plus a joint
"location" player, refit via run_comparison_arm.refit() -- the same model/player set/baseline
collect_paper2_numbers.py's Hull headline numbers are built from (NOT
Geo-SMILE-GeoShapley-3City/code/hull_geoshapley_benchmark.py's older 10-expert-ranked-player
model, which paper2_numbers.json does not read).

N=4000, M=10 Gaussian jitter at 0.1 column SD applied uniformly to every player including the
joint "location" player, expected-prediction response (model.predict, counts -- no margin
kludge needed, since this model's own GeoShapley arm also calls model.predict directly),
input-marginal-W1 locality kernel, weighted Ridge. Explains all 4,704 panel rows, matching the
`spatial_gain9/all_rows` GeoShapley cache this comparison uses.

usage: py -3.13 hull_coord_included_smile_aligned.py [seed]
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # run_comparison_arm.py is colocated here
from run_comparison_arm import load_panel, refit, OUT, SPATIAL_COLUMNS  # noqa: E402

import os as _os
N, M, S2, ALPHA = int(_os.environ.get("NBUDGET", 4000)), 10, 0.1, 1.0
PLAYER_SET = "spatial_gain9"
SELECTION_FILE = HERE.parents[1] / "configs" / "hull_player_selection_spatial_gain9.json"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def split(masks, seed):
    uniq, gid = np.unique(masks, axis=0, return_inverse=True); gid = gid.ravel()
    perm = np.random.default_rng(seed).permutation(len(uniq)); a, b = int(.6 * len(uniq)), int(.8 * len(uniq))
    part = np.empty(len(uniq), int); part[perm[:a]], part[perm[a:b]], part[perm[b:]] = 0, 1, 2
    rp = part[gid]
    return [np.flatnonzero(rp == k) for k in range(3)], rp


def wr2(y, yh, w):
    w = np.clip(w, 1e-12, None); return float(1 - np.sum(w * (y - yh) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))


def main(seed: int) -> None:
    panel = load_panel()
    players = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))["chosen"]
    log(f"players (spatial_gain9): {players}")
    model, cols, (tr, va, te), test_metrics = refit(panel, players)
    baseline = panel.loc[tr, cols].median()

    xv = panel[cols].to_numpy(dtype=float)
    n, d = xv.shape
    mu, s = xv.mean(0), xv.std(0)
    med = baseline[cols].to_numpy(dtype=float)
    pidx = [cols.index(p) for p in players]
    cix = [cols.index(c) for c in SPATIAL_COLUMNS]
    groups = [[i] for i in pidx] + [cix]
    all_idx = [i for g in groups for i in g]
    all_players = players + ["location"]
    P = len(groups)

    def predict(a):
        return np.asarray(model.predict(pd.DataFrame(a, columns=cols)), dtype=float)

    rng = np.random.default_rng(seed)

    def noise():
        e = np.zeros((M, n, d))
        e[:, :, all_idx] = S2 * s[all_idx] * rng.standard_normal((M, n, len(all_idx)))
        return e

    ref = xv[None] + noise()
    zref = (ref - mu) / s
    refc = {c: np.sort(zref[:, :, c].ravel()) for c in all_idx}
    masks = rng.binomial(1, .5, size=(N, P)).astype(np.int8); masks[0, :] = 1
    Yl = np.zeros((N, n)); D = np.zeros(N); t0 = time.time()
    for j in range(N):
        pt = xv.copy()
        for q in range(P):
            if masks[j, q] == 0:
                for c in groups[q]:
                    pt[:, c] = med[c]
        samp = pt[None] + noise()
        Yl[j] = predict(samp.reshape(-1, d)).reshape(M, n).mean(0)
        zs = (samp - mu) / s
        D[j] = sum(wasserstein_distance(refc[c], zs[:, :, c].ravel()) for c in all_idx)
        if (j + 1) % 500 == 0:
            log(f"  featci {j + 1}/{N} ({(time.time() - t0) / 60:.1f} min)")
    y = Yl.mean(1)
    I, rp = split(masks, seed)
    X = masks.astype(float)
    tr_i, va_i, te_i = I
    trva = np.concatenate([tr_i, va_i])
    sig = float(np.median(D[tr_i])); w = np.exp(-(D ** 2) / sig ** 2)
    r = Ridge(alpha=ALPHA).fit(X[tr_i], y[tr_i], sample_weight=w[tr_i])
    test_wr2 = wr2(y[te_i], r.predict(X[te_i]), w[te_i])
    rf = Ridge(alpha=ALPHA).fit(X[trva], y[trva], sample_weight=w[trva])

    out_dir = OUT / PLAYER_SET / "smile_aligned"
    out_dir.mkdir(parents=True, exist_ok=True)
    global_coef = pd.Series(rf.coef_, index=all_players)
    global_coef.to_csv(out_dir / f"hull_s{seed}_featci_coef_global.csv", header=["coef"])

    trva_loc = np.concatenate(I[:2])
    weights_loc = w[trva_loc]
    local = np.zeros((n, P), dtype=np.float32)
    for i in range(n):
        y_i = Yl[trva_loc, i]
        ridge = Ridge(alpha=ALPHA).fit(X[trva_loc], y_i, sample_weight=weights_loc)
        local[i] = ridge.coef_
    local_frame = pd.DataFrame(local, columns=all_players)
    local_frame["lsoa21cd"] = panel["lsoa21cd"].astype(str).to_numpy()
    local_frame["month"] = panel["month"].dt.strftime("%Y-%m").to_numpy()
    local_frame["unit_id"] = local_frame["lsoa21cd"] + "__" + local_frame["month"]
    local_frame.to_csv(out_dir / f"hull_s{seed}_featci_coef_local.csv", index=False)

    res = {"tag": "featci", "player_set": PLAYER_SET, "seed": seed, "n_players": len(all_players),
           "N": N, "M": M, "predictors": all_players, "test_wR2": test_wr2,
           "global_coef": {p: float(c) for p, c in global_coef.items()},
           "model_test_metrics": test_metrics,
           "minutes": (time.time() - t0) / 60}
    (out_dir / f"hull_s{seed}_featci_results.json").write_text(json.dumps(res, indent=1, default=float))
    log(f"Hull featci s{seed} ({PLAYER_SET}) done: test wR2 {test_wr2:.4f}; location coef {global_coef['location']:+.5f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 42)
