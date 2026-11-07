"""chapter4_seattle_figs.py -- the exact figure set cited by the Chapter 4 Seattle section.

Everything here is redrawn (or copied) from the geosmile_v3 Seattle run
(outputs/seattle/...), so the section's figures and its numbers come from the same
computation: XGBoost black box, 16,581 sales, 4,000 perturbations per branch, signed
geo coefficient.

Written into outputs/seattle/chapter4_figs/ under the file names the thesis
\\includegraphics lines use, so the folder can be dropped straight into Chapter4/Figs/.

  Local_FI_seattle_location_excluded.pdf   Feature-A beeswarm (8 non-spatial players)
  seattle_feature_maps.png                 Feature-A signed local-effect map grid (copied)
  sea_geo_sensitivity_signed.pdf           geographic sensitivity map, annotated
  sea_geo_top20.png                        the 20 top-ranked geo players in place (copied)
  sea_global_feature_importance.pdf        Feature-B signed net attribution vs mean |effect|
  sea_geo_sens_vs_location_effect.pdf      location effect beside geo sensitivity, annotated
  sea_att_faithfulness.pdf                 ATT faithfulness, three branches

Run: py -3.13 chapter4_seattle_figs.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figure_style as fs  # noqa: E402
import figures_pipeline as fp  # noqa: E402
import chapter4_beeswarm as cb  # noqa: E402  (shared with Chicago)
from chapter4_beeswarm import beeswarm_signed  # noqa: E402

CITY = "seattle"
SRC = fs.OUT / CITY
DEST = SRC / "chapter4_figs"

# The annotated pair: two sales in one geo group, so the group's single geo coefficient
# is held fixed while the location effect swings from the top 2% to mid-pack.
PAIR_GROUP = "g48"
PAIR_HIGH, PAIR_LOW = "9828", "3681"


def units(prefix: str | None = None) -> pd.DataFrame:
    """The per-unit explanation table; `prefix` reads just one branch's columns.

    The full table is 14 MB over 44 columns and this machine runs close to its memory
    limit, so a figure that needs one branch asks for one branch.
    """
    keep = None if prefix is None else (lambda c: c.startswith(prefix) and not c.endswith("local_r2"))
    reader = pd.read_csv(SRC / "units_explanations.csv", dtype={"unit_id": str},
                         usecols=keep, chunksize=2000)
    return pd.concat(reader, ignore_index=True)


def geo_importance() -> pd.DataFrame:
    imp = pd.read_csv(SRC / "geo" / "global_importance.csv")
    return imp.assign(rank=np.arange(1, len(imp) + 1))


def copy_existing() -> None:
    """Two figures are the pipeline's own, unchanged; copy rather than re-render."""
    for src, name in (
        (fs.OUT / "seattle_feature_maps.png", "seattle_feature_maps.png"),
        (SRC / "figures" / "map_geo_top20.png", "sea_geo_top20.png"),
        (SRC / "figures" / "map_geo_top20.pdf", "sea_geo_top20.pdf"),
    ):
        if src.exists():
            shutil.copyfile(src, DEST / name)
            print(f"Copied: {DEST / name}")


def from_pipeline() -> None:
    """Redraw the ATT faithfulness chart straight into DEST, as PDF as well as PNG.

    The pipeline saves PNG only; rather than edit it, its `save` is redirected here
    (same drawing code, different destination and vector output).
    """
    figures = fp.CityFigures(CITY, pdf=True)
    figures.save = lambda fig, name, pdf=False: fs.save(fig, DEST / "sea_att_faithfulness.png", pdf=True)
    figures.faithfulness()


def signed_global_importance(width_in: float = 170 / 25.4, text_pt: float = cb.TEXT_PT) -> None:
    """Feature-B: the net mean local attribution of each player, one bar each.

    One bar, one colour, no second series: pink raises the predicted price on average,
    blue lowers it. How much of each player's magnitude survives the sign is a ratio the
    prose quotes directly, and it does not need a second shade of the same colour here.

    Drawn at the beeswarm's width and body size so the two sit together in the chapter.
    """
    effects = units("feature_b__")
    effects.columns = [c.split("__")[1] for c in effects.columns]
    order = effects.abs().mean().sort_values(ascending=True).index
    net = effects[order].mean()

    sizes = {"font.size": text_pt, "axes.labelsize": text_pt, "axes.titlesize": text_pt,
             "xtick.labelsize": text_pt, "ytick.labelsize": text_pt}
    with fs.hull_style(), plt.rc_context(sizes):
        fig, ax = plt.subplots(figsize=(width_in, 0.42 * len(order) + 1.7))
        y = np.arange(len(order))
        colours = [fs.SECOND if v > 0 else fs.ACCENT for v in net]
        # Bathrooms (+0.0004) and waterfront (+0.0007) are three orders below location, so
        # their true length is sub-pixel and reads as a missing bar rather than a tiny one.
        # They get a minimum stub; the exact value is labelled on every bar regardless.
        span = float(net.max() - net.min())
        drawn = np.where(np.abs(net.to_numpy()) < 0.008 * span,
                         np.sign(net.to_numpy()) * 0.008 * span, net.to_numpy())
        ax.barh(y, drawn, height=0.62, color=colours, edgecolor=fs.PANEL, linewidth=1.0)
        ax.axvline(0, color=fs.INK_MUTED, linewidth=0.9)
        ax.set_yticks(y, [fs.PLAYER_LABELS.get(p, p) for p in order])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Net mean local attribution (log$_{10}$ price)")
        for yi, (value, bar) in enumerate(zip(net.to_numpy(), drawn)):
            # A player an order of magnitude below the rest still gets a readable figure.
            digits = 4 if abs(value) < 0.001 else 3
            ax.text(bar - 0.004 if value < 0 else bar + 0.004, yi, f"{value:+.{digits}f}",
                    va="center", ha="right" if value < 0 else "left",
                    fontsize=text_pt * 0.8, color=fs.INK)
        ax.set_xlim(float(net.min()) - 0.045, float(net.max()) + 0.035)
        ax.set_title("Seattle: signed global player attributions", loc="left", fontsize=text_pt)
        fs.tight(fig)
        out = DEST / "sea_global_feature_importance.png"
        fig.savefig(out, dpi=fs.MAP_DPI, facecolor="white")
        fig.savefig(out.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)
    print(f"Saved: {DEST / 'sea_global_feature_importance.pdf'}  ({width_in:.2f} in at {text_pt:g} pt)")


def _note(ax, on: bool, *args, **kwargs) -> None:
    """ax.annotate, skipped for the plain (unannotated) map variants."""
    if on:
        ax.annotate(*args, **kwargs)


def _suffix(annotate: bool) -> str:
    return "" if annotate else "_plain"


def geo_map_annotated(annotate: bool = True) -> None:
    """Geo-SMILE geographic sensitivity map with the two ends of the ranking named.

    Signed coefficient on one sequential scale (smallest lightest, largest darkest). The
    geo response is a W1 distance, so the sign is not a direction of prediction change:
    a lower value is a lower relative contribution to the coalition W1 response.
    """
    u = units()
    imp = geo_importance()
    top, bottom = imp.iloc[0], imp.iloc[-1]
    centroid = u.groupby("geo_group")[["UTM_X", "UTM_Y"]].mean()
    values = u["geo_sensitivity"].to_numpy()
    n_top20 = int(u["geo_group"].isin(imp.head(20)["player"]).sum())

    with fs.hull_style():
        fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE[CITY])
        norm = fs.geo_norm(values)
        fs.draw_units(ax, CITY, u, values, fs.GEO_SENS_CMAP, norm, edge_width=0.12)
        fs.add_basemap(ax, CITY)
        ax.set_axis_off()
        ax.set_title(f"Seattle — {fs.GEO_SENS_LABEL}", fontsize=12,
                     fontweight="bold", color=fs.INK, pad=8)
        fs.hull_colorbar(fig, ax, fs.GEO_SENS_CMAP, norm, fs.GEO_SENS_LABEL)

        box = dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=fs.BORDER, alpha=0.92)
        arrow = dict(arrowstyle="-|>", color=fs.INK, linewidth=1.1,
                     connectionstyle="arc3,rad=0.15", shrinkB=6)
        _note(ax, annotate, f"{top['player']} — rank 1 of 100 ({top['coefficient']:+.3f})\n"
                    "South King County: the highest\nrelative contribution to the\n"
                    "coalition W1 response",
                    xy=tuple(centroid.loc[top["player"]]), xycoords="data",
                    xytext=(0.02, 0.24), textcoords="axes fraction",
                    fontsize=8.5, color=fs.INK, bbox=box, arrowprops=arrow)
        _note(ax, annotate, f"{bottom['player']} — rank 100 ({bottom['coefficient']:+.3f})\n"
                    "Central and north Seattle: the\nlowest relative contribution to\n"
                    "the coalition W1 response",
                    xy=tuple(centroid.loc[bottom["player"]]), xycoords="data",
                    xytext=(0.47, 0.90), textcoords="axes fraction",
                    fontsize=8.5, color=fs.INK, bbox=box, arrowprops=arrow)

        fs.add_footer(fig, ax, fs.map_footer(
            CITY, len(u), f"One coefficient per KMeans group (k=100), shown on its members. "
            f"{fs.GEO_SENS_NOTE} The 20 top-ranked players cover {n_top20:,} sales "
            f"({100 * n_top20 / len(u):.0f}% of the sample) and are the set ATT faithfulness "
            f"intervenes on. Not causal effects."))
        fig.savefig(DEST / f"sea_geo_sensitivity_signed{_suffix(annotate)}.png", dpi=fs.MAP_DPI,
                    bbox_inches="tight", facecolor="white")
        fig.savefig(DEST / f"sea_geo_sensitivity_signed{_suffix(annotate)}.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved: {DEST / ('sea_geo_sensitivity_signed' + _suffix(annotate) + '.pdf')}")


def location_vs_geo_annotated(annotate: bool = True) -> None:
    """Location effect beside geo sensitivity, with the pair that separates them.

    Both sales sit in one geo group, so the right panel gives them the same value while
    the left panel puts one in the top 2% of location effects and the other mid-pack.
    """
    u = units()
    imp = geo_importance().set_index("player")
    loc = u["feature_b__location"].to_numpy()
    geo = u["geo_sensitivity"].to_numpy()
    rows = {uid: u[u["unit_id"] == uid].iloc[0] for uid in (PAIR_HIGH, PAIR_LOW)}
    group = u[u["geo_group"] == PAIR_GROUP]
    pct = {uid: 100 * float((loc < row["feature_b__location"]).mean()) for uid, row in rows.items()}

    with fs.hull_style():
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 8.2))
        panels = [
            (axes[0], loc, "Feature-B: location player\n(signed local attribution)",
             "Signed feature SMILE coefficient"),
            (axes[1], geo, "Geo branch\n(geographic sensitivity)", fs.GEO_SENS_LABEL),
        ]
        for ax, values, title, label in panels:
            # Location effect: signed attribution (diverging). Geo: not directional (sequential).
            is_geo = values is geo
            norm = fs.geo_norm(values) if is_geo else fs.signed_norm(values)
            cmap = fs.GEO_SENS_CMAP if is_geo else fs.HULL_DIVERGING
            fs.draw_units(ax, CITY, u, values, cmap, norm, edge_width=0.12, point_size=2.0)
            fs.add_basemap(ax, CITY)
            ax.set_axis_off()
            ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
            fs.hull_colorbar(fig, ax, cmap, norm, label, shrink=0.8)

        box = dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=fs.BORDER, alpha=0.93)
        arrow = dict(arrowstyle="-|>", color=fs.INK, linewidth=1.1,
                     connectionstyle="arc3,rad=0.15", shrinkB=5)
        high, low = rows[PAIR_HIGH], rows[PAIR_LOW]
        _note(axes[0], annotate,
            f"Sale #{PAIR_HIGH} (Kirkland)\nlocation effect {high['feature_b__location']:+.3f} "
            f"({10 ** high['feature_b__location'] * 100 - 100:+.0f}% on price),\n"
            f"{pct[PAIR_HIGH]:.0f}th percentile of the sample",
            xy=(high["UTM_X"], high["UTM_Y"]), xycoords="data",
            xytext=(0.02, 0.78), textcoords="axes fraction",
            fontsize=8.5, color=fs.INK, bbox=box, arrowprops=arrow)
        _note(axes[0], annotate,
            f"Sale #{PAIR_LOW} (Kenmore), 5 km north\n"
            f"location effect {low['feature_b__location']:+.3f} "
            f"({10 ** low['feature_b__location'] * 100 - 100:+.0f}%),\n"
            f"{pct[PAIR_LOW]:.0f}th percentile — mid-pack",
            xy=(low["UTM_X"], low["UTM_Y"]), xycoords="data",
            xytext=(0.02, 0.93), textcoords="axes fraction",
            fontsize=8.5, color=fs.INK, bbox=box, arrowprops=arrow)
        _note(axes[1], annotate,
            f"Both sales fall in geo group {PAIR_GROUP}\n"
            f"({len(group)} sales, one coefficient "
            f"{imp.loc[PAIR_GROUP, 'coefficient']:+.3f}, rank {int(imp.loc[PAIR_GROUP, 'rank'])}/100):\n"
            "the geo branch cannot separate them",
            xy=(group["UTM_X"].mean(), group["UTM_Y"].mean()), xycoords="data",
            xytext=(0.40, 0.93), textcoords="axes fraction",
            fontsize=8.5, color=fs.INK, bbox=box, arrowprops=arrow)

        fig.suptitle("Seattle — location as a feature player vs the geo branch",
                     fontsize=14, fontweight="bold", color=fs.INK)
        fs.tight(fig)
        import textwrap

        fig.text(0.5, -0.005, textwrap.fill(fs.map_footer(
            CITY, len(u),
            "Left: what a sale's own coordinates do to its own predicted price, one value per "
            "sale. Right: how strongly the geo branch responds where it sits, one value per "
            "KMeans group (k=100). Across the sample the two agree closely (Spearman −0.95 "
            "signed; +0.92 between |location effect| and geo sensitivity) but they answer "
            "different questions. Not causal effects."), 120),
            ha="center", va="top", fontsize=8, color=fs.INK_MUTED)
        fig.savefig(DEST / f"sea_geo_sens_vs_location_effect{_suffix(annotate)}.png", dpi=250,
                    bbox_inches="tight", facecolor="white")
        fig.savefig(DEST / f"sea_geo_sens_vs_location_effect{_suffix(annotate)}.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved: {DEST / ('sea_geo_sens_vs_location_effect' + _suffix(annotate) + '.pdf')}")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    copy_existing()
    signed_global_importance()
    beeswarm_signed(CITY, DEST)
    from_pipeline()
    geo_map_annotated()
    location_vs_geo_annotated()
    geo_map_annotated(annotate=False)      # plain variants, no callouts
    location_vs_geo_annotated(annotate=False)
    print(f"\nAll Chapter 4 Seattle figures in {DEST}")


if __name__ == "__main__":
    main()
