"""Confidence intervals for the paper's headline comparison statistics.

Every correlation, slope and rank agreement in the paper is a point estimate.
Neighbouring spatial units are not independent, so an ordinary bootstrap that
resamples units one at a time understates the uncertainty: it treats each
unit as carrying a full observation's worth of information when nearby units
largely repeat one another.

This resamples contiguous spatial BLOCKS instead. Units are grouped by k-means
on their coordinates, blocks are drawn with replacement, and the statistic is
recomputed on the concatenated draw. Spatial dependence within a block is
carried along intact, so the resulting interval reflects the effective rather
than the nominal sample size. The ordinary bootstrap is reported alongside it,
because the gap between the two is itself the evidence that the adjustment
matters.

Interaction rank agreement is bootstrapped over units on the already-fitted
per-unit coefficients: the statistic is a mean over units, so no refit is
needed, and the interval covers sampling of units, not of coalitions --
coalition coverage is what Table 5 already reports.

    py -3.13 build_uncertainty_intervals.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans

PROJECT = Path(__file__).resolve().parents[1]
CHI_SEA = Path(r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle\outputs")
GEOSMILE_V3 = Path(r"D:\GEO SMILE CODE\geosmile_v3")
HULL_CORE = Path(r"D:\GEO SMILE CODE\Geo-SMILE-paper\hull\core")
OUT = PROJECT / "results" / "cross_case_comparison" / "tables"

REPS = 2000
SEED = 20261112
# enough blocks that the draw is variable, few enough that each carries real
# spatial extent; ~25 units per block at these sample sizes
N_BLOCKS = {"hull": 30, "seattle": 60, "chicago": 40}


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def blocks(coords: np.ndarray, k: int) -> np.ndarray:
    z = (coords - coords.mean(0)) / (coords.std(0) + 1e-12)
    return KMeans(n_clusters=k, n_init=4, random_state=0).fit_predict(z)


def boot(stat, n: int, block_id: np.ndarray | None, reps: int = REPS):
    """Percentile interval for stat(idx); block_id=None gives the iid bootstrap."""
    rng = np.random.default_rng(SEED)
    out = []
    if block_id is None:
        for _ in range(reps):
            out.append(stat(rng.integers(0, n, n)))
    else:
        groups = [np.flatnonzero(block_id == b) for b in np.unique(block_id)]
        nb = len(groups)
        for _ in range(reps):
            pick = rng.integers(0, nb, nb)
            out.append(stat(np.concatenate([groups[i] for i in pick])))
    a = np.asarray(out, float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def load(city: str):
    """lfe, geo, coords, per-feature (geosmile, geoshapley) matrices, names."""
    if city == "hull":
        sys.path.insert(0, str(HULL_CORE))
        from hull_geoshapley_benchmark import load_panel, choose_feature_players
        panel = load_panel()
        players = choose_feature_players(panel)
        u = pd.read_csv(PROJECT / "outputs" / "hull" / "hull_units_explanations.csv")
        coords = u[["centroid_easting", "centroid_northing"]].to_numpy(float)
        lfe = u["feature_b__location"].to_numpy(float)
        geo = u["geoshapley_geo"].to_numpy(float)
        sens = u["geo_sensitivity"].to_numpy(float)

        # per-feature, aggregated to the same 168 LSOAs
        loc = pd.read_csv(PROJECT / "outputs" / "hull" / "geo_branch" /
                          "coordinate_included_local_effects.csv")
        gs = pd.read_csv(PROJECT / "outputs" / "hull" / "geoshapley" /
                         "geoshapley_values.csv", dtype={"unit_id": str})
        ids = panel["lsoa21cd"].astype(str) + "__" + panel["month"].dt.strftime("%Y-%m")
        gs = gs.set_index("unit_id").loc[ids].reset_index()
        key = panel["lsoa21cd"].astype(str).to_numpy()
        A = pd.DataFrame({p: loc[f"feature_b__{p}"].to_numpy(float) for p in players})
        B = pd.DataFrame({p: gs[f"primary__{p}"].to_numpy(float)
                          + gs[f"geo_intera__{p}"].to_numpy(float) for p in players})
        A["k"], B["k"] = key, key
        A = A.groupby("k").mean().loc[u["lsoa21cd"]]
        B = B.groupby("k").mean().loc[u["lsoa21cd"]]
        return lfe, geo, sens, coords, A.to_numpy(float), B.to_numpy(float), players

    sys.path.insert(0, str(GEOSMILE_V3))
    from city_data import load_city
    d = load_city(city)
    u = pd.read_csv(CHI_SEA / city / "units_explanations.csv", dtype={"unit_id": str})
    gs = pd.read_csv(CHI_SEA / city / "geoshapley" / "geoshapley_values.csv",
                     dtype={"unit_id": str}).set_index("unit_id").loc[
        u["unit_id"]].reset_index()
    coords = d.X[d.spatial_columns].to_numpy(float)
    lfe = u["feature_b__location"].to_numpy(float)
    geo = gs["geo_intrinsic"].to_numpy(float)
    sens = None
    A = np.column_stack([u[f"feature_b__{p}"].to_numpy(float) for p in d.players])
    B = np.column_stack([gs[f"primary__{p}"].to_numpy(float)
                         + gs[f"geo_intera__{p}"].to_numpy(float) for p in d.players])
    return lfe, geo, sens, coords, A, B, d.players


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for city in ("hull", "seattle", "chicago"):
        log(f"{city}: loading")
        lfe, geo, sens, coords, A, B, players = load(city)
        bid = blocks(coords, N_BLOCKS[city])
        n = len(lfe)
        log(f"  {n} units, {len(np.unique(bid))} spatial blocks "
            f"(median {int(np.median(np.bincount(bid)))} units each)")

        def add(name, point, stat):
            lo_b, hi_b = boot(stat, n, bid)
            lo_i, hi_i = boot(stat, n, None)
            rows.append({"city": city, "statistic": name, "estimate": point,
                         "block_lo": lo_b, "block_hi": hi_b,
                         "iid_lo": lo_i, "iid_hi": hi_i,
                         "width_ratio": (hi_b - lo_b) / max(hi_i - lo_i, 1e-12)})
            log(f"  {name:34s} {point: .3f}  block [{lo_b: .3f},{hi_b: .3f}]"
                f"  iid [{lo_i: .3f},{hi_i: .3f}]")

        add("Location player, Pearson r", pearsonr(lfe, geo)[0],
            lambda i: pearsonr(lfe[i], geo[i])[0])
        add("Location player, fitted slope",
            float(np.polyfit(geo, lfe, 1)[0]),
            lambda i: float(np.polyfit(geo[i], lfe[i], 1)[0]))
        add("Location player, SD ratio",
            lfe.std(ddof=1) / geo.std(ddof=1),
            lambda i: lfe[i].std(ddof=1) / max(geo[i].std(ddof=1), 1e-12))

        def mean_abs_r(i):
            return float(np.mean([abs(pearsonr(A[i, j], B[i, j])[0])
                                  for j in range(A.shape[1])]))
        add("Mean per-feature |r|", mean_abs_r(np.arange(n)), mean_abs_r)

        if sens is not None:
            add("GeoSensitivity vs |phi_GEO|, Pearson r",
                pearsonr(sens, np.abs(geo))[0],
                lambda i: pearsonr(sens[i], np.abs(geo[i]))[0])

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "uncertainty_intervals.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + out.to_string(index=False, float_format=lambda v: f"{v: .3f}"))
    print(f"\nSaved {OUT / 'uncertainty_intervals.csv'}")


if __name__ == "__main__":
    main()
