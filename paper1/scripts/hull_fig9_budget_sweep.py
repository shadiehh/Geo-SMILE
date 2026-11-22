"""fig9: Hull fidelity-by-perturbation-budget sweep (SMILE-aligned estimand). Only fidelity was
swept at multiple N in this rebuild (accuracy/intervention/stability/consistency were computed
once, at N=4000, only) -- see the scope note in Section 'Behaviour across perturbation budgets'.
Saved as fig9.png/.pdf into the thesis chapter's Figs folder.
"""
import sys
sys.path.append(r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import viz_style as vs

R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"
OUT = r"D:\GEO SMILE CODE\thesis_chapter4_paper1_update\Chapter4\Figs"

b = pd.read_csv(f"{R}/tables/budget_table.csv")
row_feat = b[(b["case"] == "Hull") & (b["branch"] == "Feature")].iloc[0]
row_geo = b[(b["case"] == "Hull") & (b["branch"] == "Geo")].iloc[0]
Ns = [1000, 2000, 3000, 4000, 5000, 7500, 10000]
feat = [row_feat[str(n)] for n in Ns]
geo = [row_geo[str(n)] for n in Ns]

fig, ax = plt.subplots(figsize=(7.0, 4.6))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.plot(Ns, feat, marker="o", color=vs.PINK, linewidth=2.0, markersize=6, label="Feature")
ax.plot(Ns, geo, marker="o", color=vs.BLUE, linewidth=2.0, markersize=6, label="Geo")
ax.axvline(4000, color=vs.INK_MUTED, linewidth=1.0, linestyle="--", zorder=0)
ax.text(4000, min(feat + geo) - 0.012, "$N{=}4{,}000$\n(reporting design)", ha="center", va="top",
        fontsize=8.5, color=vs.INK_MUTED)
ax.set_xlabel("Perturbation budget $N$", fontsize=11, color=vs.INK)
ax.set_ylabel("Held-out weighted $R^2$", fontsize=11, color=vs.INK)
ax.set_title("Hull surrogate fidelity across perturbation budgets\n(SMILE-aligned estimand, XGBoost, seed 42)",
             fontsize=12.5, fontweight="bold", color=vs.INK, pad=10)
ax.set_xticks(Ns)
ax.set_xticklabels([f"{n:,}" for n in Ns], rotation=35, ha="right", fontsize=9)
ax.tick_params(colors=vs.INK)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color(vs.INK_MUTED)
ax.legend(frameon=False, fontsize=10, loc="center right")
ax.set_ylim(min(feat + geo) - 0.03, max(feat + geo) + 0.02)
fig.text(0.01, -0.05,
         "Only fidelity was swept across budgets under the realigned estimand; ATT accuracy, intervention,\n"
         "stability and consistency were computed once, at N=4,000 (see the scope note in the text).\n"
         "Source: paper1_smile_rebuild/tables/budget_table.csv.",
         fontsize=7, color=vs.INK_MUTED, ha="left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/fig9.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved fig9.png / fig9.pdf")
print("Feature:", feat)
print("Geo:", geo)
