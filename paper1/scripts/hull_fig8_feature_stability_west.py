"""fig8: Feature attribution stability under the west-neighbour addition (SMILE-aligned estimand).
Paired bars: baseline coefficient vs. after-west-addition coefficient, for the baseline top-3
predictors (the stability check's own top-k). Saved as fig8.png/.pdf.
"""
import sys
sys.path.append(r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import viz_style as vs

R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"
OUT = r"D:\GEO SMILE CODE\thesis_chapter4_paper1_update\Chapter4\Figs"
LABELS = {
    "crime_rolling_mean_6": "6-month rolling\ncrime mean",
    "crime_rolling_mean_3": "3-month rolling\ncrime mean",
    "long_term_sick_disabled_pct": "Long-term\nsick/disabled (%)",
}

base = pd.read_csv(f"{R}/out/hull_s42_feature_coef_global.csv", index_col=0)["coef"]
mod = pd.read_csv(f"{R}/out/stab_hull_west_mod_s42_feature_coef.csv", index_col=0)["coef"]
top3 = base.abs().sort_values(ascending=False).head(3).index.tolist()
assert set(top3) == set(mod.abs().sort_values(ascending=False).head(3).index.tolist()), "top-3 set changed"

labels = [LABELS[k] for k in top3]
b_vals = [base[k] for k in top3]
m_vals = [mod[k] for k in top3]

x = np.arange(len(top3))
w = 0.32
fig, ax = plt.subplots(figsize=(6.2, 4.4))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
bars_b = ax.bar(x - w / 2, b_vals, width=w, color=vs.PINK, edgecolor=vs.INK, linewidth=0.6, label="Baseline (Hull-only)")
bars_m = ax.bar(x + w / 2, m_vals, width=w, color="#F7B2C8", edgecolor=vs.INK, linewidth=0.6, label="West addition (+E01013112)")
for bar in list(bars_b) + list(bars_m):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + (0.03 if h >= 0 else -0.03), f"{h:+.3f}",
            ha="center", va="bottom" if h >= 0 else "top", fontsize=8.5, color=vs.INK)
ax.set_xticks(x, labels, fontsize=10, color=vs.INK)
ax.axhline(0, color=vs.INK, linewidth=0.9)
ax.set_ylabel("Fitted Feature coefficient", fontsize=10.5, color=vs.INK)
ax.set_title("Feature attribution stability under the west-neighbour addition\n(top-3 set retained, Jaccard $=1.00$), Hull, SMILE-aligned estimand",
             fontsize=11.5, fontweight="bold", color=vs.INK, pad=10)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color(vs.INK_MUTED)
ax.tick_params(colors=vs.INK)
ax.legend(frameon=False, fontsize=9.5, loc="upper right")
fig.text(0.01, -0.03,
         "Full-vector Spearman correlation (all 30 predictors), baseline vs.\\ west addition: $\\rho=0.9737$.\n"
         "Source: paper1_smile_rebuild/out/hull_s42_feature_coef_global.csv, stab_hull_west_mod_s42_feature_coef.csv.",
         fontsize=7, color=vs.INK_MUTED, ha="left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/fig8.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved fig8.png / fig8.pdf")
