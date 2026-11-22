"""fig7: Geo-SMILE top-20 ranking before and after the west cardinal-neighbour addition
(SMILE-aligned estimand; ranked by |beta_keep|). Paired slope/bump chart: baseline rank 1-20 on
the left, rank after the west addition on the right, one line per LSOA. The one baseline LSOA
that drops out of the top 20 and the one new entrant are marked separately; the added neighbour
LSOA's own rank (142 of 169) is noted in the footer rather than drawn to scale.
Saved as fig7.png/.pdf.
"""
import sys
sys.path.append(r"D:\GEO SMILE CODE\Geo-SMILE\chicago_seattle")
sys.path[:0] = [r"D:\GEO SMILE CODE\Geo-SMILE\hull\%s" % d for d in ("core", "experiments", "evaluation", "figures", "legacy")]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import viz_style as vs
from geo_random_donor_eval import setup

R = r"D:\GEO SMILE CODE\paper1_smile_rebuild"
OUT = r"D:\GEO SMILE CODE\thesis_chapter4_paper1_update\Chapter4\Figs"

_, _, _, _, names, _, _ = setup()

base = -pd.read_csv(f"{R}/out/hull_s42_geo_coef.csv", dtype={"unit": str}).set_index("unit")["coef"]
mod = pd.read_csv(f"{R}/out/stab_hull_west_mod_s42_geo_coef.csv", index_col=0)["coef"]
mod.index = mod.index.astype(str)

base_rank = base.abs().sort_values(ascending=False)
mod_rank = mod.abs().sort_values(ascending=False)
base_top20 = list(base_rank.index[:20])
mod_top20 = list(mod_rank.index[:20])
mod_rank_of = {u: i + 1 for i, u in enumerate(mod_rank.index)}
added_rank = mod_rank_of["E01013112"]

dropped = [u for u in base_top20 if u not in mod_top20]
entered = [u for u in mod_top20 if u not in base_top20]
shared = [u for u in base_top20 if u in mod_top20]
assert len(dropped) == len(entered) == 1, (dropped, entered)

def short(u):
    nm = names.get(u, u)
    return nm.replace("Kingston upon Hull ", "")

fig, ax = plt.subplots(figsize=(8.0, 10.2))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

for u in shared:
    r0 = base_top20.index(u) + 1
    r1 = mod_top20.index(u) + 1
    ax.plot([0, 1], [-r0, -r1], color=vs.INK_MUTED, linewidth=1.1, alpha=0.75, zorder=1)
    ax.scatter([0], [-r0], color=vs.PINK, s=28, zorder=2)
    ax.scatter([1], [-r1], color=vs.PINK, s=28, zorder=2)

DROP_Y = -22.2  # extra row below rank 20, clearly separated

# dropped: baseline rank -> "out of top 20" (placed below rank 20 on the right)
u = dropped[0]
r0 = base_top20.index(u) + 1
ax.plot([0, 1], [-r0, DROP_Y], color=vs.BLUE, linewidth=1.6, linestyle="--", zorder=1)
ax.scatter([0], [-r0], color=vs.BLUE, s=42, zorder=3)
ax.scatter([1], [DROP_Y], marker="x", color=vs.BLUE, s=55, zorder=3)
ax.text(1.08, DROP_Y, f"{short(u)} — out of top 20\n(new rank {mod_rank_of[u]} of 169)",
        va="center", ha="left", fontsize=9, color=vs.BLUE, fontweight="bold")

# entered: "new entrant" (placed below rank 20 on the left) -> rank 20 on the right
u = entered[0]
r1 = mod_top20.index(u) + 1
ax.plot([0, 1], [DROP_Y, -r1], color=vs.PINK, linewidth=1.6, linestyle="--", zorder=1)
ax.scatter([0], [DROP_Y], marker="o", facecolors="none", edgecolors=vs.PINK, s=55, zorder=3)
ax.scatter([1], [-r1], color=vs.PINK, s=42, zorder=3)
ax.text(-0.08, DROP_Y, f"new entrant\n{short(u)} (baseline rank {base_rank.index.get_loc(u) + 1} of 168)",
        va="center", ha="right", fontsize=9, color=vs.PINK, fontweight="bold")

# labels at each rank position
for i, u in enumerate(base_top20, start=1):
    ax.text(-0.08, -i, f"{i}. {short(u)}", va="center", ha="right", fontsize=9, color=vs.INK)
for i, u in enumerate(mod_top20, start=1):
    ax.text(1.08, -i, f"{i}. {short(u)}", va="center", ha="left", fontsize=9, color=vs.INK)

# column headers, above the data rather than as axis tick labels
ax.text(0, 1.3, "Baseline\n(Hull-only)", ha="center", va="bottom", fontsize=12, fontweight="bold", color=vs.INK)
ax.text(1, 1.3, "+ West neighbour\n(E01013112 added)", ha="center", va="bottom", fontsize=12, fontweight="bold", color=vs.INK)

ax.set_xlim(-0.85, 1.85)
ax.set_ylim(DROP_Y - 2.2, 3.0)
ax.set_xticks([])
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
fig.suptitle("Hull Geo top-20 ranking before and after the west-neighbour addition\n"
             r"(ranked by $|\beta_{\mathrm{keep}}|$, SMILE-aligned estimand)",
             fontsize=13.5, fontweight="bold", color=vs.INK, y=0.985)
fig.text(0.5, 0.035,
         "19 of 20 baseline LSOAs retained (Jaccard $=0.90$); the added neighbour LSOA (E01013112)\n"
         "itself ranks 142nd of 169 and remains far outside the high-attribution set.",
         ha="center", fontsize=9.5, color=vs.INK_MUTED)
fig.text(0.01, 0.003, "Source: paper1_smile_rebuild/out/hull_s42_geo_coef.csv, stab_hull_west_mod_s42_geo_coef.csv.",
          fontsize=7, color=vs.INK_MUTED, ha="left")
fig.subplots_adjust(top=0.90, bottom=0.08, left=0.03, right=0.97)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/fig7.{ext}", dpi=300, facecolor="white")
plt.close(fig)
print("saved fig7.png / fig7.pdf")
print("dropped:", dropped, "entered:", entered, "added_rank:", added_rank)
