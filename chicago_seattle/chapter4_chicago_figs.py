"""chapter4_chicago_figs.py -- the figure set cited by the Chapter 4/5 Chicago section.

The Chicago counterpart of chapter4_seattle_figs.py, drawn from the per-tract run
(outputs/chicago/...): XGBoost black box, 795 census tracts, 4,000 perturbations per
branch, geo branch = one player per tract ranked by the SIGNED coefficient.

Written into outputs/chicago/chapter4_figs/ under the names the section's
\\includegraphics lines use:

  Local_FI_chicago_location_excluded.pdf      beeswarm (chapter4_beeswarm)
  geosmile_feature_effects_chicago_3x3.png    9-player signed local-effect grid (copied)
  chi_geo_sensitivity_signed.pdf              per-tract geographic sensitivity map, annotated
  chi_geo_top20.pdf                           the 20 top-ranked tracts in place (copied)
  chi_global_feature_importance.pdf           signed net attribution, coordinate-included
  chi_geo_sens_vs_location_effect.pdf         location effect beside geo sensitivity
  chi_att_faithfulness.pdf                    ATT faithfulness, three branches

Run: py -3.13 chapter4_chicago_figs.py
"""

from __future__ import annotations

import shutil
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chapter4_attribution_pairs as ap  # noqa: E402
import chapter4_beeswarm as cb  # noqa: E402
import figure_style as fs  # noqa: E402
import figures_pipeline as fp  # noqa: E402

CITY = "chicago"
SRC = fs.OUT / CITY
DEST = SRC / "chapter4_figs"
WIDTH_IN = 170 / 25.4

# The annotated pair. Both extremes at once vs. the reverse dissociation.
TRACT_BOTH = "17031520600"   # Hegewisch--East Side: min location effect, max sensitivity
TRACT_SPLIT = "17031430101"  # South Shore: max location effect, geo rank 759/795


def units() -> pd.DataFrame:
    return pd.read_csv(SRC / "units_explanations.csv", dtype={"unit_id": str})


def geo_importance() -> pd.DataFrame:
    imp = pd.read_csv(SRC / "geo" / "global_importance.csv", dtype={"player": str})
    return imp.assign(rank=np.arange(1, len(imp) + 1))


def copy_existing() -> None:
    for src, name in (
        (SRC / "figures" / "map_local_effects_feature_a.png", "geosmile_feature_effects_chicago_3x3.png"),
        (SRC / "figures" / "map_geo_top20.png", "chi_geo_top20.png"),
        (SRC / "figures" / "map_geo_top20.pdf", "chi_geo_top20.pdf"),
    ):
        if src.exists():
            shutil.copyfile(src, DEST / name)
            print(f"Copied: {DEST / name}")


def from_pipeline() -> None:
    figures = fp.CityFigures(CITY, pdf=True)
    figures.save = lambda fig, name, pdf=False: fs.save(fig, DEST / "chi_att_faithfulness.png", pdf=True)
    figures.faithfulness()


def signed_global_importance(text_pt: float = cb.TEXT_PT) -> None:
    """Net mean local attribution per coordinate-included player, one bar each."""
    u = units()
    columns = [c for c in u.columns if c.startswith("feature_b__") and not c.endswith("local_r2")]
    effects = u[columns]
    effects.columns = [c.split("__")[1] for c in columns]
    order = effects.abs().mean().sort_values(ascending=True).index
    net = effects[order].mean()

    sizes = {"font.size": text_pt, "axes.labelsize": text_pt, "axes.titlesize": text_pt,
             "xtick.labelsize": text_pt, "ytick.labelsize": text_pt}
    with fs.hull_style(), plt.rc_context(sizes):
        fig, ax = plt.subplots(figsize=(WIDTH_IN, 0.42 * len(order) + 1.7))
        y = np.arange(len(order))
        colours = [fs.SECOND if v > 0 else fs.ACCENT for v in net]
        span = float(net.max() - net.min())
        drawn = np.where(np.abs(net.to_numpy()) < 0.008 * span,
                         np.sign(net.to_numpy()) * 0.008 * span, net.to_numpy())
        ax.barh(y, drawn, height=0.62, color=colours, edgecolor=fs.PANEL, linewidth=1.0)
        ax.axvline(0, color=fs.INK_MUTED, linewidth=0.9)
        ax.set_yticks(y, ["\n".join(textwrap.wrap(fs.PLAYER_LABELS.get(p, p), 20)) for p in order])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Net mean local attribution (log trips)")
        for yi, (value, bar) in enumerate(zip(net.to_numpy(), drawn)):
            ax.text(bar - 0.006 if value < 0 else bar + 0.006, yi, f"{value:+.3f}", va="center",
                    ha="right" if value < 0 else "left", fontsize=text_pt * 0.8, color=fs.INK)
        ax.set_xlim(float(net.min()) - 0.075, float(net.max()) + 0.06)
        ax.set_title("Chicago: signed global player attributions", loc="left", fontsize=text_pt)
        fs.tight(fig)
        out = DEST / "chi_global_feature_importance.png"
        fig.savefig(out, dpi=fs.MAP_DPI, facecolor="white")
        fig.savefig(out.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)
    print(f"Saved: {DEST / 'chi_global_feature_importance.pdf'}")


def centroids(u: pd.DataFrame) -> pd.DataFrame:
    """Tract centroids in the map CRS, for anchoring annotations."""
    geometry = fs.unit_geometry(CITY).set_index("unit_id")
    points = geometry.geometry.centroid
    return pd.DataFrame({"x": u["unit_id"].map(points.x).to_numpy(),
                         "y": u["unit_id"].map(points.y).to_numpy()}, index=u["unit_id"])


def _note(ax, on: bool, *args, **kwargs) -> None:
    """ax.annotate, skipped for the plain (unannotated) map variants."""
    if on:
        ax.annotate(*args, **kwargs)


def _suffix(annotate: bool) -> str:
    return "" if annotate else "_plain"


def geo_map_annotated(annotate: bool = True) -> None:
    """Per-tract Geo-SMILE geographic sensitivity (signed coefficient, sequential scale),
    with both ends of the ranking named. The sign is not a direction of prediction change."""
    u = units()
    imp = geo_importance()
    top, bottom = imp.iloc[0], imp.iloc[-1]
    point = centroids(u)
    values = u["geo_sensitivity"].to_numpy()

    with fs.hull_style():
        fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE[CITY])
        norm = fs.geo_norm(values)
        fs.draw_units(ax, CITY, u, values, fs.GEO_SENS_CMAP, norm, edge_width=0.12)
        fs.add_basemap(ax, CITY)
        ax.set_axis_off()
        ax.set_title(f"Chicago — {fs.GEO_SENS_LABEL}", fontsize=12,
                     fontweight="bold", color=fs.INK, pad=8)
        fs.hull_colorbar(fig, ax, fs.GEO_SENS_CMAP, norm, fs.GEO_SENS_LABEL)

        box = dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=fs.BORDER, alpha=0.93)
        arrow = dict(arrowstyle="-|>", color=fs.INK, linewidth=1.1,
                     connectionstyle="arc3,rad=0.15", shrinkB=6)
        _note(ax, annotate, f"Rank 1 of 795 ({top['coefficient']:+.3f})\nHegewisch--East Side: the highest\n"
                    "relative contribution to the\ncoalition W1 response",
                    xy=(point.loc[top["player"], "x"], point.loc[top["player"], "y"]), xycoords="data",
                    xytext=(0.03, 0.06), textcoords="axes fraction",
                    fontsize=8.5, color=fs.INK, bbox=box, arrowprops=arrow)
        _note(ax, annotate, f"Rank 795 ({bottom['coefficient']:+.3f})\nLoop and Near North: the lowest\n"
                    "relative contribution to the\ncoalition W1 response",
                    xy=(point.loc[bottom["player"], "x"], point.loc[bottom["player"], "y"]),
                    xycoords="data", xytext=(0.52, 0.86), textcoords="axes fraction",
                    fontsize=8.5, color=fs.INK, bbox=box, arrowprops=arrow)

        fs.add_footer(fig, ax, fs.map_footer(
            CITY, len(u), "One coefficient per census tract (795 geo players, no clustering). "
            f"{fs.GEO_SENS_NOTE} Across all players the coefficient runs "
            f"{imp['coefficient'].min():+.4f} to {imp['coefficient'].max():+.4f}. Not causal effects."))
        fig.savefig(DEST / f"chi_geo_sensitivity_signed{_suffix(annotate)}.png", dpi=fs.MAP_DPI,
                    bbox_inches="tight", facecolor="white")
        fig.savefig(DEST / f"chi_geo_sensitivity_signed{_suffix(annotate)}.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved: {DEST / ('chi_geo_sensitivity_signed' + _suffix(annotate) + '.pdf')}")


def location_vs_geo_annotated(annotate: bool = True) -> None:
    """Location effect beside geo sensitivity, with the two tracts that separate them."""
    u = units()
    imp = geo_importance().set_index("player")
    point = centroids(u)
    loc = u["feature_b__location"].to_numpy()
    geo = u["geo_sensitivity"].to_numpy()
    rows = {t: u[u["unit_id"] == t].iloc[0] for t in (TRACT_BOTH, TRACT_SPLIT)}

    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 8.6))
        for ax, values, title, label in (
                (axes[0], loc, "Feature-B: location player\n(signed local attribution)",
                 "Signed feature SMILE coefficient"),
                (axes[1], geo, "Geo branch\n(per-tract geographic sensitivity)",
                 fs.GEO_SENS_LABEL)):
            # Location effect is a signed attribution (diverging); the geo coefficient is
            # not directional, so it takes the sequential geo scale.
            is_geo = values is geo
            norm = fs.geo_norm(values) if is_geo else fs.signed_norm(values)
            cmap = fs.GEO_SENS_CMAP if is_geo else fs.HULL_DIVERGING
            fs.draw_units(ax, CITY, u, values, cmap, norm, edge_width=0.12)
            fs.add_basemap(ax, CITY)
            ax.set_axis_off()
            ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
            fs.hull_colorbar(fig, ax, cmap, norm, label, shrink=0.8)

        box = dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=fs.BORDER, alpha=0.93)
        arrow = dict(arrowstyle="-|>", color=fs.INK, linewidth=1.1,
                     connectionstyle="arc3,rad=0.15", shrinkB=5)
        both, split = rows[TRACT_BOTH], rows[TRACT_SPLIT]
        for ax, note, row, xytext in (
                (axes[0], f"Hegewisch--East Side\nlocation effect {both['feature_b__location']:+.2f},\n"
                          "the lowest in the city", both, (0.03, 0.10)),
                (axes[0], f"South Shore\nlocation effect {split['feature_b__location']:+.2f},\n"
                          "the highest in the city", split, (0.46, 0.90)),
                (axes[1], f"Same tract: rank 1 of 795\n({imp.loc[TRACT_BOTH, 'coefficient']:+.3f})",
                 both, (0.03, 0.10)),
                (axes[1], f"Same tract: rank {int(imp.loc[TRACT_SPLIT, 'rank'])} of 795\n"
                          f"({imp.loc[TRACT_SPLIT, 'coefficient']:+.3f})", split, (0.46, 0.90))):
            _note(ax, annotate, note, xy=(point.loc[row["unit_id"], "x"], point.loc[row["unit_id"], "y"]),
                        xycoords="data", xytext=xytext, textcoords="axes fraction",
                        fontsize=8.5, color=fs.INK, bbox=box, arrowprops=arrow)

        fig.suptitle("Chicago — location as a feature player vs the geo branch",
                     fontsize=14, fontweight="bold", color=fs.INK)
        fs.tight(fig)
        fig.text(0.5, -0.005, textwrap.fill(fs.map_footer(
            CITY, len(u),
            "Left: what a tract's own coordinates do to its own predicted demand. Right: how "
            "strongly the geo branch responds there, one coefficient per tract. The two agree "
            "on the broad pattern (Spearman −0.77 signed; +0.75 between |location effect| "
            "and sensitivity) but answer different questions. Not causal effects."), 120),
            ha="center", va="top", fontsize=8, color=fs.INK_MUTED)
        fig.savefig(DEST / f"chi_geo_sens_vs_location_effect{_suffix(annotate)}.png", dpi=250,
                    bbox_inches="tight", facecolor="white")
        fig.savefig(DEST / f"chi_geo_sens_vs_location_effect{_suffix(annotate)}.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved: {DEST / ('chi_geo_sens_vs_location_effect' + _suffix(annotate) + '.pdf')}")


def location_three_ways() -> None:
    """The three location constructs on one shared scale.

    Geo-SMILE's joint location player, GeoShapley's joint GEO, and Li (2022)'s summed
    coordinate attributions phi_X + phi_Y. Sharing the scale is the point: the three
    disagree in Chicago, and the pairwise correlations in the footer say by how much.
    """
    u = units()
    gs = pd.read_csv(SRC / "geoshapley" / "geoshapley_values.csv", dtype={"unit_id": str},
                     usecols=["unit_id", "geo_intrinsic"]).set_index("unit_id")
    shap = pd.read_csv(SRC / "shap" / "treeshap_values.csv", dtype={"unit_id": str},
                       usecols=["unit_id", "L_loc"]).set_index("unit_id")
    panels = [
        (u["feature_b__location"].to_numpy(), "Geo-SMILE\njoint location player"),
        (u["unit_id"].map(gs["geo_intrinsic"]).to_numpy(dtype=float),
         "GeoShapley\n$\\phi_{\\mathrm{GEO}}$ (joint player)"),
        (u["unit_id"].map(shap["L_loc"]).to_numpy(dtype=float),
         "Li (2022) TreeSHAP\n$\\phi_X + \\phi_Y$ (summed)"),
    ]
    # One scale over all three: the constructs differ in level as well as in pattern, and
    # separate scales would hide exactly that.
    norm = fs.signed_norm(np.concatenate([p[0] for p in panels]), pct=98)

    with fs.hull_style():
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 7.4))
        for ax, (values, title) in zip(axes, panels):
            fs.draw_units(ax, CITY, u, values, fs.HULL_DIVERGING, norm, edge_width=0.12)
            fs.add_basemap(ax, CITY)
            ax.set_axis_off()
            ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
        fig.suptitle("Chicago — three location constructs, one shared scale",
                     fontsize=14, fontweight="bold", color=fs.INK)
        fs.tight(fig)
        # After tight_layout, or the bar keeps the position the panels have since left.
        fs.hull_colorbar(fig, list(axes), fs.HULL_DIVERGING, norm,
                         "Location attribution (log trips)", shrink=0.7)
        fig.text(0.5, -0.005, textwrap.fill(fs.map_footer(
            CITY, len(u),
            "Same fitted XGBoost model and the same 795 tracts throughout. Spearman between "
            "the panels: Geo-SMILE and TreeSHAP 0.87, Geo-SMILE and GeoShapley 0.40, "
            "TreeSHAP and GeoShapley 0.62 — the two external benchmarks agree with each "
            "other no better than either agrees with Geo-SMILE. Not causal effects."), 150),
            ha="center", va="top", fontsize=8, color=fs.INK_MUTED)
        fig.savefig(DEST / "chi_location_three_ways.png", dpi=250,
                    bbox_inches="tight", facecolor="white")
        fig.savefig(DEST / "chi_location_three_ways.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved: {DEST / 'chi_location_three_ways.pdf'}")


def location_vs_treeshap() -> None:
    """Geo-SMILE's location player beside Li (2022)'s summed-coordinate SHAP effect.

    The benchmark of the study the Chicago data and model come from: location taken as
    phi_X + phi_Y from TreeSHAP on the same fitted XGBoost. Each panel carries its own
    symmetric scale, so what the pair compares is spatial pattern, not level.
    """
    u = units()
    shap = pd.read_csv(SRC / "shap" / "treeshap_values.csv", dtype={"unit_id": str},
                       usecols=["unit_id", "L_loc"]).set_index("unit_id")
    panels = [
        (u["feature_b__location"].to_numpy(),
         "(A) Geo-SMILE\njoint location player"),
        (u["unit_id"].map(shap["L_loc"]).to_numpy(dtype=float),
         "(B) Li (2022) TreeSHAP\n$\\phi_X + \\phi_Y$"),
    ]

    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 7.4))
        for ax, (values, title) in zip(axes, panels):
            # Own scale per panel: the two constructs are measured against different
            # reference points, so a shared scale spends most of its range on the 0.20
            # offset between them and flattens the pattern each one actually shows. The
            # cost is that colour is no longer comparable across the pair, which the
            # colourbars and the footer state.
            own = fs.signed_norm(values, pct=98)
            fs.draw_units(ax, CITY, u, values, fs.HULL_DIVERGING, own, edge_width=0.12)
            fs.add_basemap(ax, CITY)
            ax.set_axis_off()
            ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
            fs.hull_colorbar(fig, ax, fs.HULL_DIVERGING, own,
                             "Location attribution (log trips)", shrink=0.72)
        fig.suptitle("Chicago — location attribution compared",
                     fontsize=14, fontweight="bold", color=fs.INK)
        fs.tight(fig)
        fig.text(0.5, -0.005, textwrap.fill(fs.map_footer(
            CITY, len(u),
            "Same fitted XGBoost model and the same 795 tracts. Each panel has its own "
            "symmetric scale, capped at the 98th percentile of |value|, so the two are "
            "comparable in pattern but not in level: Geo-SMILE masks both coordinates "
            "jointly and is measured against the median tract, the SHAP effect sums two "
            "independently estimated coordinate attributions against the average "
            "prediction, and their means differ by 0.20. Spearman 0.87. Not causal "
            "effects."), 120),
            ha="center", va="top", fontsize=8, color=fs.INK_MUTED)
        fig.savefig(DEST / "chi_location_vs_treeshap.png", dpi=250,
                    bbox_inches="tight", facecolor="white")
        fig.savefig(DEST / "chi_location_vs_treeshap.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved: {DEST / 'chi_location_vs_treeshap.pdf'}")


def maps_feature_vs_treeshap(**kwargs) -> None:
    """All nine players: Geo-SMILE beside TreeSHAP, tract by tract.

    Thin wrapper over chapter4_attribution_pairs, which draws the same figure for
    Seattle against GeoShapley; keeping one implementation stops the two drifting.
    The file name is the one the benchmark section's \includegraphics uses.
    """
    ap.attribution_map_pairs(CITY, DEST, name="chi_feature_maps_vs_treeshap.png", **kwargs)


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    copy_existing()
    cb.beeswarm_signed(CITY, DEST, width_in=WIDTH_IN)
    signed_global_importance()
    from_pipeline()
    geo_map_annotated()
    location_vs_geo_annotated()
    geo_map_annotated(annotate=False)      # plain variants, no callouts
    location_vs_geo_annotated(annotate=False)
    location_three_ways()
    print(f"\nAll Chapter 4/5 Chicago figures in {DEST}")


if __name__ == "__main__":
    main()
