"""fig1: Global Feature-SMILE top-10 bar chart for Hull, SMILE-aligned estimand (seed 42).
Signed fitted coefficient, pink=raises the expected prediction, blue=lowers it (matches the
pink/blue convention already used by feature_local_maps_hull.png). Saved as fig1.png/.pdf into
the thesis chapter's Figs folder.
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

LABELS = {
    "crime_rolling_mean_6": "6-month rolling crime mean",
    "crime_rolling_mean_3": "3-month rolling crime mean",
    "long_term_sick_disabled_pct": "Long-term sick/disabled (%)",
    "month_sin": "Calendar month (sine)",
    "crime_lag_3": "3-month crime lag",
    "green_space_pct": "Green space (%)",
    "crime_lag_2": "2-month crime lag",
    "social_rented_pct": "Social renting (%)",
    "month_cos": "Calendar month (cosine)",
    "private_rented_pct": "Private renting (%)",
}

c = pd.read_csv(f"{R}/out/hull_s42_feature_coef_global.csv", index_col=0)["coef"]
top = c.reindex(c.abs().sort_values(ascending=False).index).head(10)
top = top.iloc[::-1]  # largest at top of the barh

labels = [LABELS[k] for k in top.index]
values = top.to_numpy()
colors = [vs.PINK if v > 0 else vs.BLUE for v in values]

fig, ax = plt.subplots(figsize=(7.5, 5.2))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
y = range(len(labels))
ax.barh(y, values, height=0.62, color=colors, edgecolor=vs.INK, linewidth=0.6)
ax.set_yticks(list(y), labels, fontsize=10.5, color=vs.INK)
ax.axvline(0, color=vs.INK, linewidth=0.9)
ax.set_xlabel("Fitted Feature coefficient (expected-prediction response)", fontsize=10, color=vs.INK)
ax.set_title("Leading global Feature-SMILE drivers, Hull XGBoost\n(SMILE-aligned estimand, $N{=}4{,}000$, $M{=}10$)",
             fontsize=12.5, fontweight="bold", color=vs.INK, pad=10)
xmin, xmax = min(values.min(), 0), max(values.max(), 0)
pad = 0.05 * (xmax - xmin)
for yi, v in zip(y, values):
    if v >= 0:
        ax.text(v + pad * 0.3, yi, f"{v:+.3f}", va="center", ha="left", fontsize=9, color=vs.INK)
    else:
        # Negative bars sit near the left margin where the row labels are drawn (outside the
        # axes), so their value label goes on the clear positive side of the zero line instead
        # of past the bar's own (left) end.
        ax.text(pad * 0.3, yi, f"{v:+.3f}", va="center", ha="left", fontsize=9, color=vs.INK)
ax.set_xlim(xmin - pad * 1.6, xmax + pad * 3.2)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color(vs.INK_MUTED)
ax.tick_params(colors=vs.INK)
fig.text(0.01, -0.02,
         "Pink = keeping the predictor at its true value raises the expected prediction; blue = lowers it.\n"
         "Seed 42; source: paper1_smile_rebuild/out/hull_s42_feature_coef_global.csv.",
         fontsize=7, color=vs.INK_MUTED, ha="left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/fig1.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved fig1.png / fig1.pdf")
