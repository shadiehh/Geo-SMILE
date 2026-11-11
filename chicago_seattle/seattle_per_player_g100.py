"""Seattle random-donor, per-player Geo branch at G = 100: boundary hold-out stability and maps.

Design (seattle_per_player_fast.py, G = 100): XGBoost seed 42, 100 KMeans groups, package coalitions,
each masked group's rows moved to the centroid of a random other group (K = 50, donor_pool streams),
per-player W1 response, kernel-weighted Ridge. Pooled W1 is scored alongside for comparison.

Stability: the published procedure (geosmile_stability) in the four directions under both anchor
policies, edge (the edge-most sale) and quiet (the boundary cluster with the lowest mean |coefficient|
under this design, widening the band as QUIET_FRACS). The held-out cluster (holdout_size sales) is
removed, the model retrained without it, the 100 groups re-clustered on the rest; the baseline run is
explained on those, then the cluster is added back as player 101 with the same model and baseline.
Top-20 Jaccard, Spearman on the 100 common players and the added player's rank.

Maps: per-player GeoSensitivity of each group drawn on its member sales, alone (annotated and plain)
and beside single-sale sensitivity (seattle_support_sweep part A).
Writes outputs/seattle_per_player/g100/. Not causal.
    py -3.13 seattle_per_player_g100.py [--parts stability maps]
"""
from __future__ import annotations

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import figure_style as fs  # noqa: E402
import geosmile_stability as gs  # noqa: E402
from geosmile import GeoSMILE  # noqa: E402
from geosmile.enums import Branch  # noqa: E402
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation, selection_bounds  # noqa: E402
from geosmile_eval import kmeans_spatial_groups  # noqa: E402
from models import fit_black_box  # noqa: E402
from per_player_design import fit_per_player  # noqa: E402
from seattle_per_player_fast import DEST as PP, RESP, Engine  # noqa: E402
from seattle_support_sweep import DEST as SWEEP, Base, w1_rows  # noqa: E402

DEST = PP / "g100"
CITY, SEED, G, N, K, TOP = "seattle", 42, 100, 4000, 50, 20
DIRS = ("north", "south", "east", "west")


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


class FrameEngine:
    """Look-up engine for any explained frame (its own model, rows and players)."""

    def __init__(self, ex: GeoSMILE) -> None:
        self.gx, self.ctx = ex.explainer, ex.context
        u = self.ctx.units
        self.units, self.L, self.names, self.r2p = u, u.n_players, u.names, u.row_to_player
        X = self.ctx.model_input
        cols = list(X.columns)
        cix = [cols.index(c) for c in self.ctx.spatial_columns]
        xv = X.to_numpy(float)
        self.orig = np.asarray(self.ctx.predictions, float)
        cent = np.vstack([xv[self.r2p == i][:, cix].mean(axis=0) for i in range(self.L)])
        self.table = np.empty((len(xv), self.L))
        for d in range(self.L):
            arr = xv.copy()
            arr[:, cix] = cent[d]
            self.table[:, d] = np.asarray(self.gx.model.predict(pd.DataFrame(arr, columns=cols)), float)
        self.span = float(np.ptp(np.concatenate([self.orig, self.table.ravel()]))) + 1.0

    def scores(self) -> dict[str, pd.Series]:
        bounds = selection_bounds(self.L, None, None, self.gx.config.geo_selection_fraction, self.gx.config.geo_selection_floor)
        masks = SpatialCoalitionPerturbation(self.units, self.ctx.spatial_columns, self.ctx.baseline, bounds).generate(
            N, np.random.default_rng(SEED))
        drng = np.random.default_rng(SEED + 7_000_003)
        y = np.empty((N, 2))
        for j, m in enumerate(masks):
            sel = np.flatnonzero(m)
            rows = np.flatnonzero(np.isin(self.r2p, sel))
            pos = np.searchsorted(sel, self.r2p[rows])
            dd = drng.integers(self.L - 1, size=(K, len(sel)))
            dd += dd >= sel
            pred = self.table[rows[None, :], dd[:, pos]]
            o = self.orig[rows]
            off = pos * self.span
            y[j] = (w1_rows(np.sort(o), pred).mean(), np.abs(np.sort(pred + off, axis=1) - np.sort(o + off)).mean())
        out = {}
        for i, r in enumerate(RESP):
            res = (self.gx._fit(self.ctx, Branch.GEO, masks, y[:, i], self.names, N, SEED, None) if r == "pooled"
                   else fit_per_player(self.gx, self.ctx, masks, y[:, i], self.names, SEED))
            out[r] = res.importance.set_index("player")["score"].astype(float)
        return out


def top(s: pd.Series) -> set:
    return set(s.sort_values(ascending=False).head(TOP).index)


def stability(b: Base, coef_rows: np.ndarray) -> pd.DataFrame:
    data = b.data
    coords = data.X[data.spatial_columns].to_numpy(float)
    size = gs.holdout_size(len(data.X), G)
    rows = []
    for policy, imp in (("edge", None), ("quiet", coef_rows)):
        for d in DIRS:
            t0 = time.time()
            anchor, band = gs.anchor_band(coords, d, importance=imp, size=size, frac=gs.BOUNDARY_FRAC, widen=gs.QUIET_FRACS)
            held = gs.boundary_cluster(coords, d, size, anchor=anchor)
            keep = np.setdiff1d(np.arange(len(data.X)), held)
            Xk, yk = data.X.iloc[keep].reset_index(drop=True), data.y.iloc[keep].reset_index(drop=True)
            Xh, yh = data.X.iloc[held].reset_index(drop=True), data.y.iloc[held].reset_index(drop=True)
            model = fit_black_box("xgboost", Xk, yk, SEED)
            bf = Xk.assign(geo_group=kmeans_spatial_groups(Xk, data.spatial_columns, G, SEED))
            added = f"added_{d}"
            mf = pd.concat([bf, Xh.assign(geo_group=added)], ignore_index=True)
            common = dict(feature_columns=data.players, spatial_columns=data.spatial_columns, model=model,
                          spatial_unit_id="geo_group", seed=SEED)
            base = GeoSMILE(X=bf, y=yk, **common)
            mod = GeoSMILE(X=mf, y=pd.concat([yk, yh], ignore_index=True), baseline=base.baseline, **common)
            sb, sm = FrameEngine(base).scores(), FrameEngine(mod).scores()
            for r in RESP:
                bs, ms = sb[r], sm[r]
                cp = bs.index.intersection(ms.index)
                rows.append({"policy": policy, "direction": d, "band": band, "response": r, "n_heldout": len(held),
                             "jaccard_top20": len(top(bs) & top(ms)) / len(top(bs) | top(ms)),
                             "top20_retained": len(top(bs) & top(ms)) / TOP,
                             "spearman_common": float(spearmanr(bs.loc[cp], ms.loc[cp])[0]),
                             "added_rank": int(ms.sort_values(ascending=False).index.get_loc(added) + 1),
                             "n_players": len(ms)})
            pp = rows[-1]
            log(f"  {policy} {d}: per-player J {pp['jaccard_top20']:.3f}, rho {pp['spearman_common']:.3f}, "
                f"added rank {pp['added_rank']}/101; pooled J {rows[-2]['jaccard_top20']:.3f} ({(time.time() - t0) / 60:.1f} min)")
    return pd.DataFrame(rows)


# Place names for the groups the annotated map calls out, read off each group centroid's
# latitude/longitude (UTM 10N -> WGS84); they label areas, not administrative boundaries.
PLACES = {"g64": "Madison Park–Washington Park", "g81": "Medina–Clyde Hill", "g33": "Queen Anne",
          "g05": "West Seattle", "g58": "North Seattle", "g12": "Federal Way (Dash Point)",
          "g54": "Hunts Point–Yarrow Point", "g24": "Richmond Beach (Shoreline)"}


def place(g: str) -> str:
    """Place name for a group, or the group id when none has been assigned."""
    return PLACES.get(g, g)
NORTH_CENTRAL = ("g64", "g50", "g00", "g20", "g33", "g90", "g63", "g09")   # Lake Union / Ship Canal ring
SOUTH_KING = ("g12", "g08", "g62", "g41", "g39", "g31", "g43", "g91", "g13")
WEST_SEATTLE = ("g05", "g76", "g40")
NORTH_SHORELINE = ("g94", "g35", "g85", "g58")


def annotate_map(ax, ranked: pd.Series, cent: pd.DataFrame) -> None:
    """Named callouts for both ends of the ranking and its regional pattern; top 20 numbered."""
    import matplotlib.patheffects as pe

    n = len(ranked)
    rank = pd.Series(np.arange(1, n + 1), index=ranked.index)
    top20 = list(ranked.index[:TOP])
    for p in top20:
        x, y = cent.loc[p]
        ax.text(x, y, str(rank[p]), fontsize=6.5, fontweight="bold", color="white", ha="center", va="center",
                zorder=6, path_effects=[pe.withStroke(linewidth=1.8, foreground=fs.INK)])

    def ranks(groups) -> str:
        r = sorted(int(rank[g]) for g in groups)
        return f"{r[0]}–{r[-1]}" if len(r) > 1 else str(r[0])

    def n_top(groups, k) -> int:
        return sum(rank[g] <= k for g in groups)

    box = dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=fs.BORDER, alpha=0.93)
    arrow = dict(arrowstyle="-|>", color=fs.INK, linewidth=1.0, connectionstyle="arc3,rad=0.15", shrinkB=5)
    first, second, last = ranked.index[0], ranked.index[1], ranked.index[-1]
    # Left-hand callouts sit in the water margin that maps() adds west of the data.
    notes = (
        (first, (0.60, 0.935), f"Rank 1 of {n}: {place(first)}\n({first}, {ranked[first]:+.4f}): the group\n"
                               "whose own predictions move\nmost on relocation"),
        (second, (0.72, 0.47), f"Rank 2: {place(second)}\n({second}, {ranked[second]:+.4f})"),
        (NORTH_SHORELINE[-1], (0.01, 0.90), f"North Seattle–Shoreline:\nranks {ranks(NORTH_SHORELINE)}, among\n"
                                            "the least sensitive"),
        ("g33", (0.01, 0.70), f"Lake Union–Ship Canal ring\n(Queen Anne, Fremont,\nCapitol Hill, Laurelhurst):\n"
                              f"{n_top(NORTH_CENTRAL, 10)} of the top 10"),
        ("g05", (0.01, 0.47), f"West Seattle: ranks {ranks(WEST_SEATTLE)}\n(lowest overall: {place(last)},\n"
                              f"{last}, {ranked[last]:+.4f})"),
        ("g12", (0.01, 0.13), f"South King County\n(Federal Way–Kent–Auburn):\n{n_top(SOUTH_KING, TOP)} of the top 20"),
    )
    for p, xytext, text in notes:
        ax.annotate(text, xy=tuple(cent.loc[p]), xycoords="data", xytext=xytext, textcoords="axes fraction",
                    fontsize=7.8, color=fs.INK, bbox=box, arrowprops=arrow, zorder=7)


def maps(pts: pd.DataFrame, coef: pd.Series, r2p: np.ndarray, names: list[str]) -> None:
    beta = coef.loc[names].to_numpy()[r2p]
    u = pts[["unit_id", "UTM_X", "UTM_Y"]].astype({"unit_id": str})
    ranked = coef.sort_values(ascending=False)
    n = len(ranked)
    cent = pts.groupby(r2p)[["UTM_X", "UTM_Y"]].mean().set_axis(names)
    lo, hi = float(coef.min()), float(coef.max())
    note = ("One coefficient per KMeans spatial group (100 groups), drawn on its member sales. Random-donor "
            "relocation: each masked group moves to the centroid of a random other group, K = 50 draws, "
            "N = 4,000 coalitions; per-player response (each group's own W1, row-weighted). Lighter = lower, "
            "darker = higher sensitivity of the group's own predictions to relocation; the sign is not a "
            f"direction of prediction change. Coefficients run {lo:+.4f} to {hi:+.4f}; colour capped at the "
            "98th percentile. Sensitivity is relative to relocation anywhere in the study area: restricting donors "
            "to one part of it changes the ranking. Numbers: the 20 highest-ranked groups. Not causal effects.")

    for annotate in (True, False):
        with fs.hull_style():
            w, h = fs.CITY_MAP_FIGSIZE[CITY]
            fig, ax = plt.subplots(figsize=(w * 1.3, h) if annotate else (w, h))
            norm = fs.geo_norm(beta)
            fs.draw_units(ax, CITY, u, beta, fs.GEO_SENS_CMAP, norm)
            if annotate:  # open water west of the sales holds the callouts
                x0, x1 = ax.get_xlim()
                ax.set_xlim(x0 - 0.45 * (x1 - x0), x1)
            fs.add_basemap(ax, CITY)
            ax.set_axis_off()
            ax.set_title("Seattle — GeoSensitivity, random donors (per-player)", fontsize=12,
                         fontweight="bold", color=fs.INK, pad=8)
            fs.hull_colorbar(fig, ax, fs.GEO_SENS_CMAP, norm, fs.GEO_SENS_LABEL)
            if annotate:
                annotate_map(ax, ranked, cent)
            fs.add_footer(fig, ax, fs.map_footer(CITY, len(u), note))
            stem = DEST / f"sea_geo_sensitivity_per_player{'' if annotate else '_plain'}"
            fig.savefig(stem.with_suffix(".png"), dpi=fs.MAP_DPI, bbox_inches="tight", facecolor="white")
            fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
            plt.close(fig)
        log(f"  saved {stem.name}")

    sens = pts["sensitivity"].to_numpy()
    rho = float(spearmanr(coef.loc[names], pts["sensitivity"].groupby(r2p).mean().to_numpy())[0])
    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 8.6))
        for ax, values, title, label in (
                (axes[0], beta, "Per-player GeoSensitivity\n(100 groups, coalition surrogate)", fs.GEO_SENS_LABEL),
                (axes[1], sens, "Single-sale sensitivity\n(each sale alone, 100 real-location donors)",
                 "Mean |prediction shift| (log price)")):
            norm = fs.geo_norm(values)
            fs.draw_units(ax, CITY, u, values, fs.GEO_SENS_CMAP, norm)
            fs.add_basemap(ax, CITY)
            ax.set_axis_off()
            ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
            fs.hull_colorbar(fig, ax, fs.GEO_SENS_CMAP, norm, label, shrink=0.75)
        fig.suptitle("Seattle — group GeoSensitivity vs single-sale sensitivity", fontsize=14,
                     fontweight="bold", color=fs.INK)
        fs.tight(fig)
        fs.add_footer(fig, axes[0], fs.map_footer(CITY, len(u), (
            f"Left: per-player random-donor coefficient of each sale's group. Right: each sale moved alone to the "
            f"coordinates of 100 random other sales. Spearman between the coefficient and the group mean of the "
            f"right panel {rho:+.2f}. Each panel has its own scale, capped at the 98th percentile. Not causal effects.")))
        for ext in ("png", "pdf"):
            fig.savefig(DEST / f"sea_geo_per_player_vs_single_sale.{ext}", dpi=fs.MAP_DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    log("  saved sea_geo_per_player_vs_single_sale")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", default=["maps", "stability"], choices=["maps", "stability"])
    a = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    b = Base()
    eng = Engine(b, G)
    names = list(eng.names)
    coef = pd.read_csv(PP / f"geo_per_player_G{G}.csv", dtype={"player": str}).set_index("player")["coefficient"]
    coef.index = coef.index.astype(str)
    names = [str(p) for p in names]
    check = FrameEngine(ga_explainer(b)).scores()["per_player"]
    check.index = check.index.astype(str)
    log(f"full-data per-player run reproduced: max |diff| = {float((check.loc[names] - coef.loc[names]).abs().max()):.2e}")
    imp = coef.loc[names].sort_values(ascending=False)
    imp.rename("coefficient").to_frame().assign(rank=np.arange(1, len(imp) + 1)).to_csv(DEST / "geo_importance.csv")
    pts = pd.read_csv(SWEEP / "point_sensitivity.csv")
    if "maps" in a.parts:
        maps(pts, coef, eng.r2p, names)
    if "stability" in a.parts:
        tab = stability(b, coef.loc[names].to_numpy()[eng.r2p])
        tab.to_csv(DEST / "stability_runs.csv", index=False)
        summ = tab.groupby(["response", "policy"])[["jaccard_top20", "top20_retained", "spearman_common", "added_rank"]].agg(["mean", "min", "max"])
        summ.to_csv(DEST / "stability_summary.csv")
        overall = tab.groupby("response")[["jaccard_top20", "top20_retained", "spearman_common", "added_rank"]].mean()
        overall.to_csv(DEST / "stability_overall.csv")
        log("stability:\n" + overall.to_string(float_format=lambda x: f"{x:.3f}"))


def ga_explainer(b: Base) -> GeoSMILE:
    import geo_operator_adequacy as ga
    return ga.explainer(b.data, b.model, b.data.X.assign(geo_group=b.groups(G)))


if __name__ == "__main__":
    main()
