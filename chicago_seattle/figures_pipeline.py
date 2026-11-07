"""figures_pipeline.py -- every map and plot for one city's Geo-SMILE pipeline run.

Reads only the tables written by geosmile_pipeline.py (outputs/<city>/...), so figures
can be restyled or regenerated without recomputing a single explanation. Both cities get
exactly the same figure set; only the geometry differs (Chicago tract polygons, Seattle
sale points).

Figures, all in outputs/<city>/figures/:
  branch charts   importance, ATT faithfulness, convergence, surrogate
                  comparison, distance ablation, consistency, branch fidelity
  maps            geo sensitivity, Feature-A and Feature-B local-effect grids, location
                  vs geo sensitivity, local fidelity, dominant player, co-salience
  distributions   beeswarm; Li (2024) Fig. 9-style partial dependence (Geo-SMILE and GeoShapley)
  GeoShapley      importance comparison, per-player agreement, GEO/location/geo-branch
                  triptych, top-player side-by-side
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figure_style as fs  # noqa: E402

BRANCHES = {"feature_a": "Feature-A", "feature_b": "Feature-B", "geo": "Geo"}
# Comparison maps cap colour at a lower percentile than Hull's 98th: most contributions sit near
# 30% of the 98th-percentile value, which left side-by-side panels pale. Stated in each footnote.
COMPARISON_PCT = 90
SUBTITLE = {
    "feature_a": "non-spatial players",
    "feature_b": "players + joint location",
    "geo": "k=100 spatial groups",
}


class CityFigures:
    def __init__(self, city: str, pdf: bool = False):
        self.city = city
        self.pdf = pdf
        self.base = fs.OUT / city
        self.dest = self.base / "figures"
        self.units = pd.read_csv(self.base / "units_explanations.csv", dtype={"unit_id": str})
        self.noun = fs.UNIT_NOUN[city]
        self._X = None

    # ---- data access ------------------------------------------------------

    def csv(self, key: str, name: str) -> pd.DataFrame:
        return pd.read_csv(self.base / key / f"{name}.csv")

    def metric(self, key: str, category: str, name: str) -> float:
        m = self.csv(key, "metrics")
        hit = m[(m["Category"] == category) & (m["Metric"] == name)]["Value"]
        return float(hit.iloc[0]) if len(hit) else float("nan")

    def players(self, key: str) -> list[str]:
        prefix = f"{key}__"
        return [c[len(prefix):] for c in self.units.columns
                if c.startswith(prefix) and not c.endswith("local_r2")]

    def effects(self, key: str) -> pd.DataFrame:
        players = self.players(key)
        frame = self.units[[f"{key}__{p}" for p in players]]
        frame.columns = players
        return frame

    @property
    def X(self) -> pd.DataFrame:
        if self._X is None:
            from city_data import load_city

            self._X = load_city(self.city).X.reset_index(drop=True)
            if len(self._X) != len(self.units):
                raise ValueError("units_explanations.csv does not match the city data; rerun the pipeline")
        return self._X

    def save(self, fig, name: str, pdf: bool = False) -> None:
        fs.save(fig, self.dest / f"{name}.png", pdf=pdf and self.pdf)

    def title(self, text: str) -> str:
        return f"{self.city.title()}: {text}"

    # ---- branch charts ----------------------------------------------------

    def importance(self) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
        for ax, key in zip(axes, ("feature_a", "feature_b")):
            mean_abs = self.effects(key).abs().mean().sort_values(ascending=False)
            highlight = "location" if key == "feature_b" else mean_abs.index[0]
            fs.emphasis_barh(ax, list(mean_abs.index), mean_abs.to_numpy(), highlight=highlight,
                             xlim=(0, float(mean_abs.max()) * 1.18), note={highlight, mean_abs.index[0]})
            ax.set_xlabel("Mean |local effect| (target units)")
            ax.set_title(f"{BRANCHES[key]} ({SUBTITLE[key]})", loc="left", fontsize=11)
        fig.suptitle(self.title("global player importance, mean of per-unit local effects"),
                     x=0.01, ha="left", fontweight="bold")
        fs.tight(fig)
        self.save(fig, "importance_feature_branches")

    def faithfulness(self) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
        for ax, key in zip(axes, BRANCHES):
            get = lambda n: self.metric(key, "Faithfulness (ATT)", n)  # noqa: E731
            k = int(get("k"))
            rows = [("Top-%d" % k, get("top_response")), ("Random-%d (mean)" % k, get("random_mean")),
                    ("Bottom-%d" % k, get("bottom_response"))]
            y = np.arange(len(rows))[::-1]
            lo, hi = get("random_ci95_low"), get("random_ci95_high")
            ax.hlines(y[1], lo, hi, color=fs.MUTED_MARK, linewidth=2)
            for yi, (label, value) in zip(y, rows):
                colour = fs.ACCENT if label.startswith("Top") else fs.MUTED_MARK
                ax.scatter([value], [yi], s=70, color=colour, edgecolor=fs.PANEL, linewidth=2, zorder=3)
            ax.set_yticks(y, [r[0] for r in rows])
            ax.set_ylim(-0.6, len(rows) - 0.4)
            ax.margins(x=0.1)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("W1 shift after masking the set")
            p = get("empirical_p")
            ax.set_title(f"{BRANCHES[key]}  (empirical p = {p:.3f})", loc="left", fontsize=11)
        fig.suptitle(self.title("ATT faithfulness, masking the top-ranked players vs random and bottom sets "
                                "(bar = random 95% interval)"), x=0.01, ha="left", fontweight="bold")
        fs.tight(fig)
        self.save(fig, "faithfulness_att")

    def convergence(self) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
        for i, (ax, key) in enumerate(zip(axes, BRANCHES)):
            table = self.csv(key, "convergence")
            ends = (table["R2"].iloc[-1], table["Weighted R2"].iloc[-1])
            overlap = abs(ends[0] - ends[1]) < 0.005
            for column, colour, label in (("R2", fs.ACCENT, "R²"), ("Weighted R2", fs.SECOND, "Weighted R²")):
                ax.plot(table["#Perturb"], table[column], color=colour, linewidth=2, marker="o",
                        markersize=5, markeredgecolor=fs.PANEL, markeredgewidth=1.5, label=label)
                if overlap and column == "Weighted R2":
                    continue  # the lines end on top of each other; one label reads for both
                ax.annotate(f"{table[column].iloc[-1]:.3f}", (table["#Perturb"].iloc[-1], table[column].iloc[-1]),
                            xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=fs.INK)
            ax.set_xlabel("Training perturbations")
            ax.set_ylabel("Validation fidelity")
            ax.set_title(f"{BRANCHES[key]}  (kernel {table['Kernel'].iloc[0]})", loc="left", fontsize=11)
            if i == 0:
                ax.legend(frameon=False, fontsize=9, loc="lower right")
        fig.suptitle(self.title("surrogate convergence, fidelity vs number of training perturbations"),
                     x=0.01, ha="left", fontweight="bold")
        fs.tight(fig)
        self.save(fig, "convergence")

    def surrogates(self) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(17, 6.2))
        for ax, key in zip(axes, BRANCHES):
            t = self.csv(key, "surrogate_comparison")
            null = float(t.loc[t["surrogate"] == "Null (permuted mean)", "weighted_r2"].iloc[0])
            shown = pd.concat([
                t[t["role"] == "candidate"].sort_values("weighted_r2", ascending=False),
                t[t["role"] == "control"].sort_values("weighted_r2", ascending=False),
            ])
            labels = [s if r == "candidate" else f"{s} (control)" for s, r in zip(shown["surrogate"], shown["role"])]
            values = shown["weighted_r2"].to_numpy()
            low = min(-0.1, null - 0.05, float(np.nanmin(values)) - 0.05)
            fs.emphasis_barh(ax, labels, values, "Weighted Ridge", (low, 1.05), {"Weighted Ridge", labels[0]})
            n_cand = int((shown["role"] == "candidate").sum())
            ax.axhline(len(labels) - n_cand - 0.5, color=fs.BORDER, linewidth=1.0)
            ax.axvline(null, color=fs.INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)))  # threshold, not grid
            ax.text(null, len(labels) - 0.3, " permuted null", fontsize=8, color=fs.INK_MUTED, va="bottom")
            ax.set_xlabel("Weighted R² on held-out perturbations")
            ax.set_title(BRANCHES[key], loc="left", fontsize=11)
        fig.suptitle(self.title("surrogate-family fidelity per branch (Weighted Ridge = Geo-SMILE surrogate)"),
                     x=0.01, ha="left", fontweight="bold")
        fs.tight(fig)
        self.save(fig, "surrogate_comparison")

    def distance_ablation(self) -> None:
        # A dot plot, not a heatmap: the values differ in the third decimal, and on an
        # honest 0-1 colour scale every cell rendered the same. Position on a zoomed axis
        # shows both findings -- the distance choice barely matters, the kernel does a little.
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
        kernel_colour = dict(zip(("inverse", "laplace", "rbf"), fs.MAP_CATEGORIES))
        for i, (ax, key) in enumerate(zip(axes, BRANCHES)):
            t = self.csv(key, "distance_ablation")
            order = t.groupby("distance")["val_R2"].max().sort_values(ascending=True).index
            y = {d: j for j, d in enumerate(order)}
            ax.hlines(list(y.values()), t["val_R2"].min(), t["val_R2"].max(), color=fs.BORDER, linewidth=1)
            for kernel, block in t.groupby("kernel"):
                ax.scatter(block["val_R2"], block["distance"].map(y), s=64,
                           color=kernel_colour.get(kernel, fs.MUTED_MARK), edgecolor=fs.PANEL, linewidth=2,
                           zorder=3, label=kernel)
            ax.set_yticks(list(y.values()), list(y.keys()))
            ax.margins(x=0.15, y=0.12)
            ax.grid(axis="y", visible=False)
            spread = t["val_R2"].max() - t["val_R2"].min()
            ax.set_xlabel("Validation R²")
            ax.set_title(f"{BRANCHES[key]}  (spread {spread:.3f})", loc="left", fontsize=11)
            if i == 0:  # below the axis, so it can never sit on top of a dot
                ax.legend(title="kernel", frameon=False, fontsize=9, title_fontsize=9, ncols=3,
                          loc="upper left", bbox_to_anchor=(0.0, -0.28), alignment="left")
        fig.suptitle(self.title("distance-definition ablation, validation R² per locality distance and kernel "
                                "(axis zoomed to the data)"), x=0.01, ha="left", fontweight="bold")
        fs.tight(fig)
        self.save(fig, "distance_ablation")

    def consistency(self) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        for ax, key in zip(axes, ("feature_a", "feature_b")):
            t = self.csv(key, "consistency_per_player")
            t = t.assign(abs_mean=t["mean_coefficient"].abs()).sort_values("abs_mean", ascending=True)
            y = np.arange(len(t))
            ax.barh(y, t["abs_mean"], height=0.62, color=fs.ACCENT, edgecolor=fs.PANEL)
            ax.errorbar(t["abs_mean"], y, xerr=t["sd"], fmt="none", ecolor=fs.INK, elinewidth=1.2, capsize=3)
            ax.set_yticks(y, t["player"])
            ax.grid(axis="y", visible=False)
            rho = self.metric(key, "Consistency (ATT)", "rank_spearman_mean")
            ax.set_xlabel("|Surrogate coefficient|, mean ± SD over 5 seeds")
            ax.set_title(f"{BRANCHES[key]}  (mean rank Spearman {rho:.3f})", loc="left", fontsize=11)
        fig.suptitle(self.title("ATT consistency across independently seeded runs"),
                     x=0.01, ha="left", fontweight="bold")
        fs.tight(fig)
        self.save(fig, "consistency_att")

    def branch_fidelity(self) -> None:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        width = 0.34
        x = np.arange(len(BRANCHES))
        for offset, (name, colour, label) in zip((-width / 2, width / 2), (
                ("R2", fs.ACCENT, "Test R²"), ("Weighted_R2", fs.SECOND, "Test weighted R²"))):
            values = [self.metric(key, "Fidelity", name) for key in BRANCHES]
            ax.bar(x + offset, values, width=width - 0.04, color=colour, edgecolor=fs.PANEL, label=label)
            for xi, v in zip(x + offset, values):
                ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=fs.INK)
        ax.set_xticks(x, [f"{BRANCHES[k]}\n{SUBTITLE[k]}" for k in BRANCHES])
        ax.set_ylim(min(0.0, ax.get_ylim()[0]), 1.08)
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False, fontsize=9, ncols=2, loc="upper left")
        ax.set_title(self.title("global surrogate fidelity on held-out perturbations"), loc="left")
        fs.tight(fig)
        self.save(fig, "branch_fidelity")

    # ---- maps: Hull style (hull/geosmile_hull_twobranch.py:plot_choropleth) + basemap ------

    def label(self, player: str) -> str:
        return fs.PLAYER_LABELS.get(player, player)

    def hull_title(self, text: str) -> str:
        return f"{self.city.title()} \u2014 {text}"

    def maps_signed(self) -> None:
        """One signed map per player plus the geo branch, the set Hull publishes."""
        signed_dir = self.dest / "maps_signed"
        fs.hull_map(
            self.city, self.units, self.units["geo_sensitivity"].to_numpy(),
            title=self.hull_title(fs.GEO_SENS_LABEL),
            cbar_label=fs.GEO_SENS_LABEL, signed=False,
            norm=fs.geo_norm(self.units["geo_sensitivity"].to_numpy()),
            path=signed_dir / "geo_coefficient_signed.png", pdf=self.pdf,
            footer=fs.map_footer(self.city, len(self.units), self.geo_player_note + " "
                                 + fs.GEO_SENS_NOTE + " Not causal effects."),
        )
        for key, subtitle in (("feature_a", "Feature SMILE coefficient (signed)"),
                              ("feature_b", "Feature SMILE coefficient with location (signed)")):
            effects = self.effects(key)
            for player in effects.abs().mean().sort_values(ascending=False).index:
                fs.hull_map(
                    self.city, self.units, effects[player].to_numpy(),
                    title=self.hull_title(f"{self.label(player)}\n{subtitle}"),
                    cbar_label="Signed feature SMILE coefficient",
                    path=signed_dir / f"{key}_{player}_signed.png", pdf=self.pdf,
                )

    @property
    def geo_player_note(self) -> str:
        n_players = self.units["geo_group"].nunique()
        if n_players == len(self.units):
            return f"One coefficient per {self.noun.rstrip('s')} ({n_players} geo players, no clustering)."
        return f"One coefficient per KMeans group (k={n_players}), shown on its members."

    def map_geo_top20(self, k: int = 20) -> None:
        """The k geo players the branch ranks highest, in place; the rest as context.

        The stability and faithfulness tests are both stated over this set, so it is
        worth seeing which part of the city it actually is.
        """
        imp = self.csv("geo", "global_importance")
        imp["player"] = imp["player"].astype(str)
        top = imp.nlargest(k, "score")
        member_of = self.units["geo_group"].astype(str)
        rank = {p: i + 1 for i, p in enumerate(top["player"])}
        values = member_of.map(top.set_index("player")["coefficient"]).to_numpy(dtype=float)
        shown = int(np.isfinite(values).sum())
        lo, hi = float(imp["coefficient"].min()), float(imp["coefficient"].max())
        # Same sequential scale as the full geo map, so a colour means the same value.
        fs.hull_map(
            self.city, self.units, values,
            title=self.hull_title(f"Top {k} geo players by {fs.GEO_SENS_LABEL}"),
            cbar_label=fs.GEO_SENS_LABEL,
            signed=False,
            norm=fs.geo_norm(imp["coefficient"].to_numpy()),
            path=self.dest / "map_geo_top20.png", pdf=self.pdf,
            footer=fs.map_footer(
                self.city, len(self.units),
                f"{self.geo_player_note} The {k} highest-ranked players are drawn in colour "
                f"({shown} {self.noun}, {100 * shown / len(self.units):.0f}% of the study area); "
                f"the rest are context. Across all {len(imp)} players the coefficient runs "
                f"{lo:+.4f} to {hi:+.4f}. This is the set ATT faithfulness intervenes on and ATT "
                f"stability compares as top-{k} Jaccard."),
        )
        rank_frame = top.assign(rank=[rank[p] for p in top["player"]],
                                n_units=[int((member_of == p).sum()) for p in top["player"]])
        rank_frame.to_csv(self.dest / "map_geo_top20_players.csv", index=False)

    def maps_feature_compare(self, key: str = "feature_a") -> None:
        """One figure per player: GeoShapley beside Geo-SMILE, on a shared colour scale.

        The two are put on one scale deliberately. Each method centres its effects on its
        own reference (GeoShapley on the average prediction, Geo-SMILE on the median
        feature value), so separate scales would hide exactly the offset a reader needs
        to see, and would make two different magnitudes look alike.
        """
        loaded = self._geoshapley()
        if loaded is None:
            return
        values, _ = loaded
        if len(values) != len(self.units):
            raise ValueError(f"GeoShapley covers {len(values)} of {len(self.units)} units; rerun the pipeline")
        aligned = values.set_index("unit_id").loc[self.units["unit_id"]]
        effects = self.effects(key)
        out = self.dest / "maps_compare"
        for player in effects.abs().mean().sort_values(ascending=False).index:
            column = f"svc__{player}"
            if column not in aligned:
                continue
            shap = aligned[column].to_numpy(dtype=float)
            smile = effects[player].to_numpy(dtype=float)
            # One scale over both, capped like the other comparison maps so a handful of
            # extreme units cannot wash the pair out.
            norm = fs.signed_norm(np.concatenate([shap, smile]), pct=COMPARISON_PCT)
            panels = [
                (shap, "GeoShapley\nprimary + location interaction", "Contribution (target units)", norm),
                (smile, f"Geo-SMILE {BRANCHES[key]}\nlocal Ridge coefficient", "Contribution (target units)", norm),
            ]
            self._map_panels(
                panels, self.title(f"{self.label(player)} — feature effect, two methods compared"),
                f"maps_compare/{key}_{player}_compare", n_cols=2, dpi=fs.MAP_DPI,
                footer=fs.map_footer(
                    self.city, len(self.units),
                    "Same XGBoost model, same units, one shared scale capped at the "
                    f"{COMPARISON_PCT}th percentile of |value| over both panels. GeoShapley is "
                    "measured against the average prediction and Geo-SMILE against the median "
                    "feature value, so compare pattern and relative magnitude, not the exact "
                    "zero crossing. These are attributions, not causal effects."),
            )
        (out / "README.txt").write_text(
            "One figure per player: GeoShapley (primary + location interaction) beside the\n"
            f"Geo-SMILE {BRANCHES[key]} local coefficient, on a shared, percentile-capped scale.\n"
            "Generated by figures_pipeline.CityFigures.maps_feature_compare.\n", encoding="utf-8")

    def _map_panels(self, panels, suptitle: str, name: str, *, n_cols: int, dpi: int,
                    panel_size=(5.2, 5.6), footer: str | None = None) -> None:
        """Small multiples in Hull map style. `panels`: (values, title, colourbar label, norm or None[, cmap])."""
        n_rows = int(np.ceil(len(panels) / n_cols))
        with fs.hull_style():
            fig, axes = plt.subplots(n_rows, n_cols, squeeze=False,
                                     figsize=(panel_size[0] * n_cols, panel_size[1] * n_rows))
            for ax, (values, title, label, norm, *cmap) in zip(axes.flat, panels):
                # Optional 5th element: a colormap (geo panels use the sequential geo scale).
                cmap = cmap[0] if cmap else fs.HULL_DIVERGING
                norm = norm or fs.signed_norm(values)
                fs.draw_units(ax, self.city, self.units, values, cmap, norm, edge_width=0.12,
                              point_size=2.0 if len(self.units) > 5000 else None)
                fs.add_basemap(ax, self.city)
                ax.set_axis_off()
                ax.set_title(title, fontsize=11, fontweight="bold", color=fs.INK, pad=6)
                fs.hull_colorbar(fig, ax, cmap, norm, label, shrink=0.8)
            for ax in list(axes.flat)[len(panels):]:
                ax.set_visible(False)
            fig.suptitle(suptitle, fontsize=14, fontweight="bold", color=fs.INK)
            fs.tight(fig)
            import textwrap

            fig.text(0.5, -0.005, textwrap.fill(footer or fs.map_footer(self.city, len(self.units)), 60 * n_cols),
                     ha="center", va="top", fontsize=8, color=fs.INK_MUTED)
            out = self.dest / f"{name}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
            plt.close(fig)
        print(f"Saved: {self.dest / (name + '.png')}")

    def map_effect_grid(self, key: str) -> None:
        effects = self.effects(key)
        players = list(effects.abs().mean().sort_values(ascending=False).index)
        panels = [(effects[p].to_numpy(), self.label(p), "Signed feature SMILE coefficient", None) for p in players]
        subtitle = "Feature SMILE coefficients" if key == "feature_a" else "Feature SMILE coefficients with location"
        self._map_panels(panels, self.hull_title(f"{subtitle} (signed), ordered by mean |coefficient|"),
                         f"map_local_effects_{key}", n_cols=3, dpi=200)

    def map_location_vs_geo(self) -> None:
        # Left: a signed feature attribution (diverging). Right: the geo branch's signed
        # coefficient, which is not directional, on the sequential geo scale.
        geo = self.units["geo_sensitivity"].to_numpy()
        panels = [
            (self.units["feature_b__location"].to_numpy(), "Feature-B: location player\n(signed feature coefficient)",
             "Signed feature SMILE coefficient", None),
            (geo, "Geo branch\n(geographic sensitivity)", fs.GEO_SENS_LABEL, fs.geo_norm(geo), fs.GEO_SENS_CMAP),
        ]
        self._map_panels(panels, self.hull_title("location as a feature player vs geo branch"),
                         "map_location_vs_geo", n_cols=2, dpi=250, panel_size=(7.0, 7.6))

    def map_local_fidelity(self) -> None:
        r2 = self.units["feature_a__local_r2"].to_numpy(dtype=float)
        excluded = int(np.sum(r2 < 0) + np.isnan(r2).sum())
        shown = np.where(r2 < 0, np.nan, r2)
        # On a 0-1 scale a uniformly high-fidelity city renders as one flat colour; start just
        # below the 2nd percentile (to 0.1) instead. The colourbar states the range.
        low = max(0.0, np.floor(np.nanpercentile(shown, 2) * 10) / 10) if np.isfinite(shown).any() else 0.0
        fs.hull_map(
            self.city, self.units, shown, signed=False, norm=mcolors.Normalize(low, 1.0),
            title=self.hull_title("Feature-A local surrogate fidelity (R\u00b2)"),
            cbar_label="Local R\u00b2 on held-out perturbations",
            path=self.dest / "map_local_fidelity.png", pdf=self.pdf,
            footer=fs.map_footer(self.city, len(self.units),
                                 f"Grey: R\u00b2 < 0 or constant response ({excluded} {self.noun}). "
                                 "Per-unit Ridge fit scored on held-out perturbations."),
        )

    def map_dominant_player(self) -> None:
        labels = self.units["dominant_player"].astype(str).map(self.label)
        top = list(labels.value_counts().index[:3])
        with fs.hull_style():
            fig, ax = plt.subplots(figsize=fs.CITY_MAP_FIGSIZE.get(self.city, fs.MAP_FIGSIZE))
            fs.draw_categories(ax, self.city, self.units, labels, top)
            fs.add_basemap(ax, self.city)
            ax.set_axis_off()
            ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0),
                      title="Largest |local coefficient|", title_fontsize=9, alignment="left")
            ax.set_title(self.hull_title("dominant Feature-A player\ntop three by count; all others grey"),
                         fontsize=12, fontweight="bold", color=fs.INK, pad=8)
            fs.add_footer(fig, ax, fs.map_footer(self.city, len(self.units),
                                                 "Player with the largest |local SMILE coefficient| per unit. "
                                                 "Not causal effects."))
            self.dest.mkdir(parents=True, exist_ok=True)
            fig.savefig(self.dest / "map_dominant_player.png", dpi=fs.MAP_DPI, bbox_inches="tight", facecolor="white")
            if self.pdf:
                fig.savefig(self.dest / "map_dominant_player.pdf", bbox_inches="tight", facecolor="white")
            plt.close(fig)
        print(f"Saved: {self.dest / 'map_dominant_player.png'}")

    def map_cosalience_top(self) -> None:
        top = self.effects("feature_a").abs().mean().idxmax()
        fs.hull_map(
            self.city, self.units, self.units[f"cosal_signed__{top}"].to_numpy(),
            title=self.hull_title(f"geo x feature co-salience: {self.label(top)}\n(signed by the local coefficient)"),
            cbar_label="Signed co-salience score",
            path=self.dest / "map_cosalience_top_player.png", pdf=self.pdf,
            footer=fs.map_footer(self.city, len(self.units),
                                 "Normalised geo coefficient x normalised |local coefficient|: a derived score, "
                                 "not an estimated interaction. Not causal effects."),
        )

    def cosalience_heatmap(self) -> None:
        players = self.players("feature_a")
        top = self.units.nlargest(30, "geo_sensitivity")
        grid = top[[f"cosal__{p}" for p in players]].to_numpy()
        norm = mcolors.Normalize(0, max(float(grid.max()), 1e-9))
        fig, ax = plt.subplots(figsize=(1.0 * len(players) + 3, 8.2))
        ax.imshow(grid, cmap=fs.SEQ_BLUE, norm=norm, aspect="auto")
        ax.set_xticks(range(len(players)), [self.label(p) for p in players], rotation=35, ha="right")
        ax.set_yticks(range(len(top)), top["unit_id"], fontsize=7)
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fs.colorbar(fig, ax, fs.SEQ_BLUE, norm, "co-salience (unsigned)", orientation="vertical")
        ax.set_title(self.title(f"co-salience, top 30 {self.noun} by {fs.GEO_SENS_LABEL}"), loc="left", fontsize=11)
        fs.tight(fig)
        self.save(fig, "cosalience_heatmap_top30")

    # ---- distributions ----------------------------------------------------

    def _sample(self, n: int) -> np.ndarray:
        return np.sort(np.random.default_rng(42).choice(len(self.units), size=min(n, len(self.units)), replace=False))

    def beeswarm(self, key: str = "feature_a") -> None:
        effects = self.effects(key)
        players = list(effects.abs().mean().sort_values(ascending=True).index)
        idx = self._sample(2000)
        rng = np.random.default_rng(0)
        fig, ax = plt.subplots(figsize=(10, 0.62 * len(players) + 1.6))
        norm = mcolors.Normalize(0, 1)
        for row, player in enumerate(players):
            if player == "location":
                continue
            values = effects[player].to_numpy()[idx]
            rank = self.X[player].rank(pct=True).to_numpy()[idx]
            ax.scatter(values, row + rng.uniform(-0.32, 0.32, len(idx)), c=rank, cmap=fs.SEQ_BLUE, norm=norm,
                       s=7, alpha=0.7, linewidths=0, rasterized=True)
        ax.axvline(0, color=fs.INK_MUTED, linewidth=0.8)
        ax.set_yticks(range(len(players)), players)
        ax.set_ylim(-0.6, len(players) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Local effect (target units)")
        fs.colorbar(fig, ax, fs.SEQ_BLUE, norm, "feature value, percentile rank (low → high)",
                    orientation="vertical")
        shown = f"{len(idx):,} sampled {self.noun}" if len(idx) < len(self.units) else f"all {len(idx):,} {self.noun}"
        ax.set_title(self.title(f"{BRANCHES[key]} local effects by player ({shown})"), loc="left", fontsize=11)
        fs.tight(fig)
        self.save(fig, f"beeswarm_{key}")

    @staticmethod
    def _trend(x: np.ndarray, y: np.ndarray):
        """Smooth trend with a 95% band, as in Li (2024) Fig. 9.

        Few distinct feature values (grade, condition, view, waterfront): per-value means with
        a 95% confidence interval, joined by lines. Otherwise: a penalised cubic B-spline GAM
        (statsmodels) with the penalty chosen by GCV, and its 95% mean confidence band.
        """
        from statsmodels.gam.api import BSplines, GLMGam

        levels = np.unique(x)
        if len(levels) <= 12:
            stats = pd.DataFrame({"x": x, "y": y}).groupby("x")["y"].agg(["mean", "std", "count"])
            half = 1.96 * stats["std"].fillna(0.0) / np.sqrt(stats["count"])
            grid = stats.index.to_numpy(dtype=float)
            return grid, stats["mean"].to_numpy(), (stats["mean"] - half).to_numpy(), (stats["mean"] + half).to_numpy()

        smoother = BSplines(x.reshape(-1, 1), df=[10], degree=[3])
        best = None
        for alpha in np.logspace(-2, 9, 12):
            fit = GLMGam(y, exog=np.ones((len(y), 1)), smoother=smoother, alpha=np.array([alpha])).fit()
            if best is None or fit.gcv < best.gcv:
                best = fit
        # Trend only where the data support it: a spline through the last handful of extreme
        # units (e.g. 7.5 bathrooms) swings wildly. Every point is still plotted.
        lo_x, hi_x = np.percentile(x, [0.5, 99.5])
        grid = np.linspace(lo_x, hi_x, 200)
        frame = best.get_prediction(exog=np.ones((len(grid), 1)), exog_smooth=grid.reshape(-1, 1)).summary_frame(alpha=0.05)
        return grid, frame["mean"].to_numpy(), frame["mean_ci_lower"].to_numpy(), frame["mean_ci_upper"].to_numpy()

    def _dependence_series(self, source: str) -> dict[str, tuple[np.ndarray, np.ndarray | None]] | None:
        """Per player: (main points, optional background points), in % change."""
        label, to_pct = fs.TARGET_PERCENT[self.city]
        players = [p for p in self.players("feature_a")]
        if source == "geosmile":
            effects = self.effects("feature_a")
            return {p: (to_pct(effects[p].to_numpy()), None) for p in players}
        loaded = self._geoshapley()
        if loaded is None or len(loaded[0]) != len(self.units):
            return None
        values = loaded[0].set_index("unit_id").loc[self.units["unit_id"]]
        return {p: (to_pct(values[f"primary__{p}"].to_numpy()), to_pct(values[f"svc__{p}"].to_numpy()))
                for p in players}

    def partial_dependence(self) -> None:
        """Li (2024) Fig. 9-style partial dependence plots, for Geo-SMILE and for GeoShapley.

        Both figures share layout and, per feature, the y-axis range, so they can be read
        side by side. Geo-SMILE points are per-unit local coefficients (contribution relative
        to the median feature value, already spatially varying); GeoShapley blue points are
        primary effects and grey points primary + location interaction.
        """
        label, _ = fs.TARGET_PERCENT[self.city]
        series = {src: self._dependence_series(src) for src in ("geosmile", "geoshapley")}
        players = list(series["geosmile"])
        n_cols = 4 if len(players) <= 8 else 3
        n_rows = int(np.ceil(len(players) / n_cols))
        big = len(self.units) > 5000

        # Shared per-feature y-range covering every main (blue) point in BOTH figures, so no
        # point or trend is clipped. Grey interaction points are context: they are allowed to
        # set the range only up to their 0.5-99.5 percentiles.
        limits = {}
        for p in players:
            lows, highs = [np.nanmin(series["geosmile"][p][0])], [np.nanmax(series["geosmile"][p][0])]
            if series["geoshapley"] is not None:
                main, grey = series["geoshapley"][p]
                glo, ghi = np.nanpercentile(grey, [0.5, 99.5])
                lows += [np.nanmin(main), glo]
                highs += [np.nanmax(main), ghi]
            lo, hi = min(lows), max(highs)
            pad = 0.06 * (hi - lo if hi > lo else 1.0)
            limits[p] = (min(lo, 0.0) - pad, max(hi, 0.0) + pad)

        titles = {
            "geosmile": "Geo-SMILE Feature-A local coefficients",
            "geoshapley": "GeoShapley primary effects (blue) and primary + location interaction (grey)",
        }
        for source, data in series.items():
            if data is None:
                continue
            with fs.hull_style():
                fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 2.8 * n_rows), squeeze=False)
                for ax, p in zip(axes.flat, players):
                    x = self.X[p].to_numpy(dtype=float)
                    main, background = data[p]
                    ax.axhline(0, color="black", linestyle=":", linewidth=1.0, zorder=1)
                    if background is not None:
                        ax.scatter(x, background, s=4 if big else 10, color="#9E9E9E", alpha=0.35,
                                   linewidths=0, rasterized=True, zorder=2)
                    ax.scatter(x, main, s=5 if big else 14, color="#2196F3", edgecolors="white",
                               linewidths=0.15 if big else 0.3, alpha=0.9, rasterized=True, zorder=3)
                    grid, mean, lo, hi = self._trend(x, main)
                    ax.fill_between(grid, lo, hi, color="lightgray", alpha=0.6, linewidth=0, zorder=2.5)
                    ax.plot(grid, mean, color="red", linestyle="--", linewidth=1.5, zorder=4)
                    ax.set_ylim(*limits[p])
                    ax.set_xlabel(f"Feature: {p}", fontsize=9)
                    ax.set_ylabel(label, fontsize=9)
                    ax.tick_params(labelsize=8)
                for ax in list(axes.flat)[len(players):]:
                    ax.set_visible(False)
                fig.suptitle(self.hull_title(titles[source]), fontsize=12, fontweight="bold", color=fs.INK)
                fs.tight(fig, reserve=0.3)  # no panel titles here, so a smaller reserve suffices
                note = (f"{len(self.units):,} {self.noun}. Red dashed: GAM (penalised spline, GCV; drawn over the "
                        "central 99% of each feature) or per-value mean; grey band: 95% confidence interval. "
                        "Y-axes match the "
                        + ("GeoShapley" if source == "geosmile" else "Geo-SMILE") + " figure. Not causal effects.")
                fig.text(0.5, -0.01, note, ha="center", va="top", fontsize=7.5, color=fs.INK_MUTED)
                self.dest.mkdir(parents=True, exist_ok=True)
                path = self.dest / f"partial_dependence_{source}.png"
                fig.savefig(path, dpi=fs.MAP_DPI, bbox_inches="tight", facecolor="white")
                if self.pdf:
                    # PDF keeps text and curves vector; each rasterised point layer gets a full-page
                    # raster, so 300 dpi x 18 layers exhausts memory here -- 150 dpi is ample for points.
                    fig.savefig(path.with_suffix(".pdf"), dpi=150, bbox_inches="tight", facecolor="white")
                plt.close(fig)
            print(f"Saved: {path}")

    # ---- GeoShapley -------------------------------------------------------

    def _geoshapley(self) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        path = self.base / "geoshapley" / "geoshapley_values.csv"
        if not path.exists():
            return None
        values = pd.read_csv(path, dtype={"unit_id": str})
        sub = self.units.set_index("unit_id").loc[values["unit_id"]].reset_index()
        return values, sub

    def geoshapley_importance(self) -> None:
        loaded = self._geoshapley()
        if loaded is None:
            return
        values, sub = loaded
        players = [c[len("svc__"):] for c in values.columns if c.startswith("svc__")]
        smile = pd.Series({p: sub[f"feature_a__{p}"].abs().mean() for p in players}).sort_values()
        shap = pd.Series({p: values[f"svc__{p}"].abs().mean() for p in players}).loc[smile.index]
        y = np.arange(len(players))
        h = 0.36
        fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(players) + 1.8))
        ax.barh(y + h / 2, smile, height=h - 0.03, color=fs.ACCENT, edgecolor=fs.PANEL, label="Geo-SMILE Feature-A")
        ax.barh(y - h / 2, shap, height=h - 0.03, color=fs.SECOND, edgecolor=fs.PANEL,
                label="GeoShapley (primary + location interaction)")
        ax.set_yticks(y, smile.index)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Mean |per-unit contribution| (target units)")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        ax.set_title(self.title(f"importance, Geo-SMILE vs GeoShapley on the same {len(values):,} {self.noun}"),
                     loc="left", fontsize=11)
        fs.tight(fig)
        self.save(fig, "geoshapley_importance_comparison")

    def geoshapley_agreement(self) -> None:
        path = self.base / "geoshapley" / "geoshapley_vs_feature_a.csv"
        if not path.exists():
            return
        t = pd.read_csv(path).sort_values("signed_spearman")
        y = np.arange(len(t))
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(t) + 1.6))
        ax.barh(y, t["signed_spearman"], height=0.62, color=fs.ACCENT, edgecolor=fs.PANEL)
        ax.axvline(0, color=fs.INK_MUTED, linewidth=0.8)
        ax.set_xlim(min(-0.1, float(t["signed_spearman"].min()) - 0.05), 1.05)
        ax.set_yticks(y, t["player"])
        ax.grid(axis="y", visible=False)
        for yi, (rho, agree) in enumerate(zip(t["signed_spearman"], t["sign_agreement"])):
            ax.text(max(rho, 0) + 0.02, yi, f"{rho:.2f}  ({agree:.0%} same sign)", va="center", fontsize=8,
                    color=fs.INK_MUTED)
        ax.set_xlabel("Spearman, GeoShapley vs Geo-SMILE per-unit effects")
        ax.set_title(self.title("per-player agreement with GeoShapley"), loc="left", fontsize=11)
        fs.tight(fig)
        self.save(fig, "geoshapley_agreement")

    def _geoshapley_on_units(self, column: str) -> np.ndarray | None:
        """A GeoShapley column aligned to units_explanations.csv (every unit is explained)."""
        loaded = self._geoshapley()
        if loaded is None:
            return None
        values, _ = loaded
        if len(values) != len(self.units):
            raise ValueError(f"GeoShapley covers {len(values)} of {len(self.units)} units; rerun the pipeline")
        aligned = values.set_index("unit_id").loc[self.units["unit_id"]]
        return aligned[column].to_numpy(dtype=float)

    def maps_geoshapley(self) -> None:
        """Individual Hull-style GeoShapley maps, next to the Geo-SMILE ones in maps_signed/."""
        geo = self._geoshapley_on_units("geo_intrinsic")
        if geo is None:
            return
        signed_dir = self.dest / "maps_signed"
        fs.hull_map(self.city, self.units, geo, title=self.hull_title("GeoShapley GEO effect (signed)"),
                    cbar_label="GeoShapley intrinsic location contribution",
                    path=signed_dir / "geoshapley_geo_signed.png", pdf=self.pdf,
                    footer=fs.map_footer(self.city, len(self.units),
                                         "Tree-path GeoShapley (Li 2024) on the same XGBoost model. "
                                         "Not causal effects."))
        top = self.effects("feature_a").abs().mean().idxmax()
        fs.hull_map(self.city, self.units, self._geoshapley_on_units(f"svc__{top}"),
                    title=self.hull_title(f"{self.label(top)}\nGeoShapley effect (signed)"),
                    cbar_label="GeoShapley primary + location-interaction contribution",
                    path=signed_dir / f"geoshapley_{top}_signed.png", pdf=self.pdf,
                    footer=fs.map_footer(self.city, len(self.units),
                                         "Tree-path GeoShapley (Li 2024) on the same XGBoost model. "
                                         "Not causal effects."))

    def map_geoshapley_triptych(self) -> None:
        geo = self._geoshapley_on_units("geo_intrinsic")
        if geo is None:
            return
        loc = self.units["feature_b__location"].to_numpy()
        sens = self.units["geo_sensitivity"].to_numpy()  # signed geo coefficient
        shared = fs.signed_norm(np.concatenate([geo, loc]), pct=COMPARISON_PCT)
        panels = [
            (geo, "GeoShapley GEO\n(intrinsic location effect)", "Contribution (shared scale)", shared),
            (loc, "Geo-SMILE Feature-B\n(location player coefficient)", "Contribution (shared scale)", shared),
            (sens, "Geo-SMILE geo branch\n(geographic sensitivity)", fs.GEO_SENS_LABEL,
             fs.geo_norm(sens, pct=COMPARISON_PCT), fs.GEO_SENS_CMAP),
        ]
        self._map_panels(panels, self.hull_title(f"three views of location, all {len(self.units):,} {self.noun}"),
                         "map_geoshapley_triptych", n_cols=3, dpi=220, panel_size=(6.4, 7.2),
                         footer=fs.map_footer(self.city, len(self.units),
                                              f"First two panels share one diverging scale, capped at the "
                                              f"{COMPARISON_PCT}th percentile of |value|. Third panel: "
                                              f"{fs.GEO_SENS_NOTE} Not causal effects."))

    def map_top_player_compare(self) -> None:
        shap = self._geoshapley_on_units(f"svc__{self.effects('feature_a').abs().mean().idxmax()}")
        if shap is None:
            return
        top = self.effects("feature_a").abs().mean().idxmax()
        smile = self.units[f"feature_a__{top}"].to_numpy()
        shared = fs.signed_norm(np.concatenate([shap, smile]), pct=COMPARISON_PCT)
        panels = [
            (smile, f"Geo-SMILE Feature-A\n{self.label(top)}", "Contribution (shared scale)", shared),
            (shap, f"GeoShapley\n{self.label(top)} (primary + location interaction)", "Contribution (shared scale)",
             shared),
        ]
        self._map_panels(panels, self.hull_title(f"top Geo-SMILE player vs GeoShapley, all {len(self.units):,} "
                                                 f"{self.noun}"),
                         "map_top_player_vs_geoshapley", n_cols=2, dpi=250, panel_size=(7.0, 7.6),
                         footer=fs.map_footer(self.city, len(self.units),
                                              f"Both panels share one colour scale, capped at the {COMPARISON_PCT}th "
                                              "percentile of |value|. Not causal effects."))

    # ---- all --------------------------------------------------------------

    def all(self) -> None:
        """Draw everything. A figure that fails (this machine runs close to its memory
        limit) does not stop the rest: failures are retried once at the end, and anything
        still failing is raised so it can never pass unnoticed."""
        import gc

        steps = [
            self.importance, self.faithfulness, self.convergence, self.surrogates,
            self.distance_ablation, self.consistency, self.branch_fidelity,
            self.maps_signed, lambda: self.map_effect_grid("feature_a"), lambda: self.map_effect_grid("feature_b"),
            self.map_location_vs_geo, self.map_local_fidelity, self.map_dominant_player, self.map_cosalience_top,
            self.cosalience_heatmap, self.beeswarm, self.partial_dependence,
            self.geoshapley_importance, self.geoshapley_agreement, self.map_geoshapley_triptych,
            self.map_top_player_compare, self.maps_geoshapley, self.map_geo_top20,
        ]

        def run(pending):
            failed = []
            for step in pending:
                name = getattr(step, "__name__", "map_effect_grid")
                try:
                    step()
                except Exception as exc:
                    print(f"  FAILED {name}: {type(exc).__name__}: {exc}")
                    failed.append(step)
                finally:
                    plt.close("all")
                    gc.collect()
            return failed

        failed = run(steps)
        if failed:
            print(f"  retrying {len(failed)} failed figure(s) ...")
            failed = run(failed)
        if failed:
            names = ", ".join(getattr(f, "__name__", "map_effect_grid") for f in failed)
            raise RuntimeError(f"{self.city}: figures still failing after a retry: {names}")
