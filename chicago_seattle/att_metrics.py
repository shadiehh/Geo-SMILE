"""att_metrics.py -- one consolidated ATT results table per city, and both cities together.

Fidelity, Faithfulness, Stability and Consistency are computed in three different places
(geosmile_pipeline.py per branch, geosmile_stability.py per direction) and land in half a
dozen CSVs. This collects the reported value of each into one table, so the thesis section
and its LaTeX come from a single file rather than from manual transcription.

ATT Accuracy is deliberately absent: neither city has a ground-truth attribution to score
against, so it is never computed (see the chapter's evaluation section).

Stability has two anchor policies (see geosmile_stability.choose_anchor). The reported one
is whichever holds up better on the headline geo top-k Jaccard, which differs by city, and
the table records which was used rather than leaving the choice implicit.

Usage:  py -3.13 att_metrics.py [--city chicago seattle]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from city_data import CITIES
from geosmile_stability import best_anchor_policy, read_holdout

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
BRANCHES = {"feature_a": "Feature-A", "feature_b": "Feature-B", "geo": "Geo"}


def _metric(frame: pd.DataFrame, category: str, name: str) -> float:
    hit = frame[(frame["Category"] == category) & (frame["Metric"] == name)]["Value"]
    return float(hit.iloc[0]) if len(hit) else float("nan")


def city_table(city: str) -> pd.DataFrame:
    rows: list[dict] = []

    def add(prop: str, branch: str, metric: str, value: float, anchor: str = "") -> None:
        rows.append({"city": city, "property": prop, "branch": branch,
                     "metric": metric, "value": value, "anchor": anchor})

    for key, label in BRANCHES.items():
        path = OUT / city / key / "metrics.csv"
        if not path.exists():
            continue
        m = pd.read_csv(path)

        add("Fidelity", label, "held-out R2", _metric(m, "Fidelity", "R2"))
        add("Fidelity", label, "held-out weighted R2", _metric(m, "Fidelity", "Weighted_R2"))
        add("Fidelity", label, "held-out WMAE", _metric(m, "Fidelity", "WMAE"))
        add("Fidelity", label, "held-out WRMSE", _metric(m, "Fidelity", "WRMSE"))
        if key != "geo":
            add("Fidelity", label, "median local R2", _metric(m, "Local fidelity", "median R2"))

        k = int(_metric(m, "Faithfulness (ATT)", "k"))
        add("Faithfulness", label, f"top-{k} minus random-{k} response",
            _metric(m, "Faithfulness (ATT)", "top_minus_random"))
        add("Faithfulness", label, f"top-{k} minus bottom-{k} response",
            _metric(m, "Faithfulness (ATT)", "top_minus_bottom"))
        add("Faithfulness", label, "empirical p (1,000 random draws)",
            _metric(m, "Faithfulness (ATT)", "empirical_p"))

        add("Consistency", label, "across-seed SD, mean over players",
            _metric(m, "Consistency (ATT)", "sd_mean"))
        add("Consistency", label, "across-seed SD, max over players",
            _metric(m, "Consistency (ATT)", "sd_max"))
        add("Consistency", label, "mean pairwise rank Spearman",
            _metric(m, "Consistency (ATT)", "rank_spearman_mean"))
        add("Consistency", label, "mean pairwise top-20 pct Jaccard",
            _metric(m, "Consistency (ATT)", "top_20pct_jaccard_mean"))
        if key != "geo":
            add("Consistency", label, "local effects, mean rank Spearman",
                _metric(m, "Consistency (local effects)", "Rank Spearman Mean"))

    stab_path = OUT / city / "stability_boundary_holdout.csv"
    if stab_path.exists():
        policy = best_anchor_policy(stab_path)
        t = read_holdout(stab_path, policy)
        fk = next(c for c in t.columns if c.startswith("feature_jaccard_top"))
        gk = next(c for c in t.columns if c.startswith("geo_jaccard_top"))
        geo_k = gk.removeprefix("geo_jaccard_top")
        # Metric names stay policy-free so the two cities line up column by column; which
        # anchor rule produced each row travels in its own field, and in the LaTeX caption.
        over = "mean of 4 directions"
        add("Stability", "Feature", f"top-{fk.removeprefix('feature_jaccard_top')} Jaccard, {over}",
            float(t[fk].mean()), policy)
        add("Stability", "Feature", f"rank Spearman, {over}", float(t["feature_spearman"].mean()), policy)
        add("Stability", "Geo", f"top-{geo_k} Jaccard, {over}", float(t[gk].mean()), policy)
        add("Stability", "Geo", f"rank Spearman, {over}", float(t["geo_spearman"].mean()), policy)
        add("Stability", "Geo", f"added player's rank, {over}", float(t["geo_added_rank"].mean()), policy)
        add("Stability", "Geo", f"directions where the added player enters the top {geo_k}",
            float(t[f"geo_added_in_top{geo_k}"].sum()), policy)
        add("Stability", "Both", "units held out per direction", float(t["n_heldout"].iloc[0]), policy)
    return pd.DataFrame(rows)


def _fmt(v: float) -> str:
    if pd.isna(v):
        return "--"
    if v != 0 and abs(v) < 1e-3:
        return f"{v:.2e}"
    return f"{v:.3f}" if abs(v) < 1000 else f"{v:.0f}"


def latex(table: pd.DataFrame, city: str) -> str:
    anchors = sorted({a for a in table["anchor"].fillna("") if a})
    rule = {"edge": "the edge-most boundary unit",
            "unimportant": "the boundary unit whose cluster the baseline ranks least important"}
    note = (" Stability is reported with the hold-out anchored on "
            + " and ".join(rule.get(a, a) for a in anchors) + ".") if anchors else ""
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        rf"\caption{{ATT evaluation, {city.title()}: every reported attribution-quality measure "
        r"in one place. Accuracy is omitted, the dataset carrying no ground-truth attribution "
        rf"to score against.{note}}}",
        rf"\label{{tab:att-{city}}}", r"\small",
        r"\begin{tabular}{lllr}", r"\toprule",
        r"Property & Branch & Measure & Value \\", r"\midrule",
    ]
    last = None
    for _, r in table.iterrows():
        if last is not None and r["property"] != last:
            lines.append(r"\midrule")
        shown = r["property"] if r["property"] != last else ""
        last = r["property"]
        metric = str(r["metric"]).replace("%", r"\%").replace("_", r"\_")
        lines.append(f"{shown} & {r['branch']} & {metric} & {_fmt(r['value'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", nargs="*", choices=CITIES, default=list(CITIES))
    args = ap.parse_args()

    combined = []
    for city in args.city:
        table = city_table(city)
        if table.empty:
            print(f"{city}: nothing to collect yet")
            continue
        dest = OUT / city
        table.to_csv(dest / "att_metrics.csv", index=False)
        (dest / "att_metrics.tex").write_text(latex(table, city), encoding="utf-8")
        combined.append(table)
        print(f"Saved: {dest / 'att_metrics.csv'}  ({len(table)} rows)")
        print(f"Saved: {dest / 'att_metrics.tex'}")
    if len(combined) > 1:
        wide = (pd.concat(combined)
                .pivot_table(index=["property", "branch", "metric"], columns="city",
                             values="value", sort=False)
                .reset_index())
        wide.to_csv(OUT / "att_metrics_both_cities.csv", index=False)
        print(f"Saved: {OUT / 'att_metrics_both_cities.csv'}")


if __name__ == "__main__":
    main()
